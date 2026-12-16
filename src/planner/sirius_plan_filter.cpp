/*
 * Copyright 2025, Sirius Contributors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "duckdb/common/exception.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "expression/ast/from_duckdb.hpp"
#include "expression/ast/node.hpp"
#include "helper/type_conversions.hpp"
#include "op/sirius_physical_filter.hpp"
#include "op/sirius_physical_window.hpp"
#include "planner/sirius_physical_plan_generator.hpp"
#include "planner/sirius_plan_projection_utils.hpp"

#include <cudf/types.hpp>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace sirius::planner {

namespace {

// Translate a vector of DuckDB expressions into Sirius AST nodes at the planner
// boundary. The source vector is drained; size and order are preserved, with a
// null slot wherever from_duckdb declines an unsupported shape (a fallback
// signal) — matching the prior bulk-translation null-skip semantics.
duckdb::vector<std::unique_ptr<sirius::ast::node>> translate_expressions(
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> exprs)
{
  duckdb::vector<std::unique_ptr<sirius::ast::node>> out;
  out.reserve(exprs.size());
  for (auto& e : exprs) {
    out.push_back(e ? sirius::ast::from_duckdb(*e) : nullptr);
  }
  return out;
}

// Whether column @p slot of @p op is the result of a window that computes nothing else, reached
// through projections that only forward it. The window may compute that result more than once:
// DuckDB repeats `row_number()` when a query both returns it and filters on it.
bool is_lone_window_result(duckdb::LogicalOperator const& op, duckdb::idx_t slot)
{
  auto const* node = &op;
  while (node->type == duckdb::LogicalOperatorType::LOGICAL_PROJECTION) {
    if (slot >= node->expressions.size() ||
        node->expressions[slot]->GetExpressionClass() != duckdb::ExpressionClass::BOUND_REF) {
      return false;
    }
    slot = node->expressions[slot]->Cast<duckdb::BoundReferenceExpression>().Index();
    node = node->children[0].get();
  }
  return node->type == duckdb::LogicalOperatorType::LOGICAL_WINDOW &&
         slot >= node->children[0]->types.size() &&
         std::ranges::all_of(node->expressions, [&](auto const& expression) {
           return expression->Equals(*node->expressions.front());
         });
}

// The highest window result that @p filter can keep, from its conjuncts of the form `result <= n`,
// `result < n` and `result = n`. Must run before the child is planned, which can change its types.
std::optional<std::int64_t> window_result_limit(duckdb::LogicalFilter const& filter)
{
  std::optional<std::int64_t> limit;
  for (auto const& predicate : filter.expressions) {
    if (!duckdb::BoundComparisonExpression::IsComparison(*predicate)) { continue; }
    auto const& comparison = predicate->Cast<duckdb::BoundFunctionExpression>();
    auto const& left       = duckdb::BoundComparisonExpression::Left(comparison);
    auto const& right      = duckdb::BoundComparisonExpression::Right(comparison);
    if (left.GetExpressionClass() != duckdb::ExpressionClass::BOUND_REF ||
        right.GetExpressionClass() != duckdb::ExpressionClass::BOUND_CONSTANT) {
      continue;
    }
    auto const& value = right.Cast<duckdb::BoundConstantExpression>().GetValue();
    if (value.IsNull() || value.type() != duckdb::LogicalType::BIGINT) { continue; }
    if (!is_lone_window_result(*filter.children[0],
                               left.Cast<duckdb::BoundReferenceExpression>().Index())) {
      continue;
    }
    auto bound = value.GetValue<std::int64_t>();
    switch (predicate->GetExpressionType()) {
      case duckdb::ExpressionType::COMPARE_EQUAL:
      case duckdb::ExpressionType::COMPARE_LESSTHANOREQUALTO: break;
      case duckdb::ExpressionType::COMPARE_LESSTHAN:
        if (bound < 2) { continue; }
        --bound;
        break;
      default: continue;
    }
    // A bound below 1 keeps nothing. The filter handles it.
    if (bound < 1) { continue; }
    limit = limit ? std::min(*limit, bound) : bound;
  }
  return limit;
}

// Records @p limit on the ranking window below @p plan, if projections alone lie between them.
void set_group_limit(op::sirius_physical_operator& plan, std::int64_t limit)
{
  auto* node = &plan;
  while (node->type == op::SiriusPhysicalOperatorType::PROJECTION && node->children.size() == 1) {
    node = node->children[0].get();
  }
  if (node->type != op::SiriusPhysicalOperatorType::WINDOW) { return; }
  auto& window = node->Cast<op::sirius_physical_window>();
  if (window.single_ranking()) { window.group_limit = limit; }
}

}  // namespace

duckdb::unique_ptr<sirius::op::sirius_physical_operator>
sirius_physical_plan_generator::create_plan(duckdb::LogicalFilter& op)
{
  D_ASSERT(op.children.size() == 1);
  // Reject nested filter predicates before planning the child.
  for (auto const& predicate : op.expressions) {
    reject_nested_column_operation(*predicate, "a filter predicate");
  }
  auto const group_limit                                        = window_result_limit(op);
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> plan = create_plan(*op.children[0]);
  if (group_limit) { set_group_limit(*plan, *group_limit); }

  // A filter that carries a projection map drops/reorders columns on its way out. When there is a
  // predicate to evaluate, fold that gather into the filter's select(): the predicate runs over the
  // full input, but only the projected columns are materialized, so columns referenced only by the
  // predicate are never materialized and no trailing projection is needed. A projection map with no
  // predicate to absorb it (below) still emits a standalone projection.
  if (!op.expressions.empty()) {
    D_ASSERT(plan->types.size() > 0);
    // If the filter carries multiple predicates, AND them together into a single expression so
    // the operator only ever owns one Sirius AST node.
    duckdb::unique_ptr<duckdb::Expression> combined;
    if (op.expressions.size() > 1) {
      auto conjunction = duckdb::make_uniq<duckdb::BoundConjunctionExpression>(
        duckdb::ExpressionType::CONJUNCTION_AND);
      for (auto& expr : op.expressions) {
        conjunction->GetChildrenMutable().push_back(std::move(expr));
      }
      combined = std::move(conjunction);
    } else {
      combined = std::move(op.expressions[0]);
    }

    duckdb::vector<sirius::logical_type> filter_types = plan->types;  // identity: keep all columns
    std::vector<cudf::size_type> output_indices;                      // empty ⇒ keep all columns
    if (op.HasProjectionMap()) {
      filter_types = sirius::from_duckdb_vec(op.types);  // the projected output types, in order
      output_indices.reserve(op.projection_map.size());
      for (duckdb::idx_t const idx : op.projection_map) {
        output_indices.push_back(static_cast<cudf::size_type>(idx));
      }
    }

    auto predicate = sirius::ast::from_duckdb(*combined);
    if (predicate == nullptr) {
      throw duckdb::NotImplementedException("Unsupported filter predicate (falling back to CPU): " +
                                            combined->ToString());
    }
    auto filter = duckdb::make_uniq<sirius::op::sirius_physical_filter>(std::move(filter_types),
                                                                        std::move(predicate),
                                                                        op.estimated_cardinality,
                                                                        std::move(output_indices));
    filter->children.push_back(std::move(plan));
    plan = std::move(filter);
  } else if (op.HasProjectionMap()) {
    // Projection map with no predicate to fold it into: emit a standalone projection.
    duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> select_list;
    for (std::size_t i = 0; i < op.projection_map.size(); i++) {
      select_list.push_back(
        duckdb::make_uniq<duckdb::BoundReferenceExpression>(op.types[i], op.projection_map[i]));
    }
    plan = push_projection(std::move(plan),
                           sirius::from_duckdb_vec(op.types),
                           translate_expressions(std::move(select_list)),
                           op.estimated_cardinality);
  }
  return plan;
}

}  // namespace sirius::planner
