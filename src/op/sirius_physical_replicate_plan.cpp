/*
 * Copyright 2026, Sirius Contributors.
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

#include "op/sirius_physical_replicate_plan.hpp"

#include "op/sirius_physical_replicate.hpp"
#include "sirius/exception.hpp"
#include "telemetry/nvtx.hpp"

#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/data/data_batch.hpp>
#include <cucascade/memory/memory_space.hpp>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace sirius {
namespace op {
namespace {

//! Share of a GPU's memory limit one slice may take, as for a PARTITION input group: a retry
//! repeats the same slice, so only a smaller target helps. It wins over the planner's
//! `replicate_min_slice_bytes` floor.
constexpr std::size_t gpu_memory_share = 8;

//! @p caps with the byte cap lowered for a batch in @p space. Caps that skip byte accounting, as
//! `concat_batch_bytes = 0` gives, stay as they are.
gpu_replicate_impl::limits capped_for(gpu_replicate_impl::limits caps,
                                      cucascade::memory::memory_space const& space) noexcept
{
  if (!gpu_replicate_impl::accounts_bytes(caps) ||
      space.get_tier() != cucascade::memory::Tier::GPU || space.get_max_memory() == 0) {
    return caps;
  }
  caps.max_bytes =
    std::min(caps.max_bytes, std::max<std::size_t>(1, space.get_max_memory() / gpu_memory_share));
  return caps;
}

}  // namespace

replicate_plan_data::replicate_plan_data(
  std::vector<std::shared_ptr<::cucascade::data_batch>> batches,
  std::vector<std::vector<gpu_replicate_impl::slice>> slices)
  : pipelineable_operator_data(std::move(batches)), _slices(std::move(slices))
{
  if (get_data_batches().size() != _slices.size()) {
    throw std::invalid_argument("replicate_plan_data: batch/slice list count mismatch");
  }
}

std::unique_ptr<pipelineable_operator_data> replicate_plan_data::with_batches_preserving_rows(
  std::vector<std::shared_ptr<::cucascade::data_batch>> batches) const
{
  auto replacement = std::make_unique<replicate_plan_data>(std::move(batches), _slices);
  replacement->adopt_row_identity(*this);
  return replacement;
}

sirius_physical_replicate_plan::sirius_physical_replicate_plan(
  duckdb::vector<sirius::logical_type> types,
  gpu_replicate_impl::limits output_limits,
  std::size_t estimated_cardinality)
  : sirius_physical_operator(
      SiriusPhysicalOperatorType::REPLICATE_PLAN, std::move(types), estimated_cardinality),
    _output_limits(output_limits)
{
  if (this->types.size() < 2) {
    throw internal_exception("REPLICATE_PLAN: expected output columns and a count column");
  }
  gpu_replicate_impl::validate(_output_limits);
}

std::string sirius_physical_replicate_plan::params_to_string() const
{
  return " (" + gpu_replicate_impl::to_string(_output_limits) + ")";
}

std::unique_ptr<operator_data> sirius_physical_replicate_plan::execute(
  const operator_data& input_data, ::cuda::stream_ref stream)
{
  nvtx_scoped_range nvtx_range{"sirius_physical_replicate_plan::execute"};
  auto const& input        = dynamic_cast<const pipelineable_operator_data&>(input_data);
  auto const& batches      = input.get_data_batches();
  auto const input_batches = input.get_read_only_batches();
  if (input_batches.size() != batches.size()) {
    throw internal_exception("REPLICATE_PLAN: input holds a null batch");
  }
  auto const width = static_cast<cudf::size_type>(types.size());

  std::vector<std::vector<gpu_replicate_impl::slice>> slices;
  slices.reserve(input_batches.size());
  for (auto const& batch : input_batches) {
    auto const view =
      batch.get_data()->cast<cucascade::gpu_table_representation>().get_table_view();
    if (view.num_columns() != width) {
      throw internal_exception(
        "REPLICATE_PLAN: input batch has {} columns, expected {}", view.num_columns(), width);
    }
    cudf::table_view const data{std::vector<cudf::column_view>(view.begin(), view.end() - 1)};
    auto const& space = *batch.get_memory_space();
    slices.push_back(gpu_replicate_impl::plan_slices(data,
                                                     view.column(width - 1),
                                                     capped_for(_output_limits, space),
                                                     stream,
                                                     space.get_default_allocator()));
  }
  return std::make_unique<replicate_plan_data>(batches, std::move(slices));
}

void sirius_physical_replicate_plan::sink(const operator_data& output_data,
                                          ::cuda::stream_ref /*stream*/)
{
  auto const* planned = dynamic_cast<const replicate_plan_data*>(&output_data);
  if (planned == nullptr) {
    throw internal_exception("REPLICATE_PLAN: sink input is not a replicate_plan_data");
  }
  auto const& next_ports = get_next_ports_after_sink();
  auto* replicate        = next_ports.size() == 1
                             ? dynamic_cast<sirius_physical_replicate*>(next_ports.front().next_operator)
                             : nullptr;
  if (replicate == nullptr) {
    throw internal_exception("REPLICATE_PLAN: sink must feed exactly one REPLICATE");
  }
  // Not the base sink: a batch published alone would reach REPLICATE without its slices.
  auto const& batches = planned->get_data_batches();
  for (std::size_t i = 0; i < batches.size(); ++i) {
    replicate->enqueue(batches[i], planned->slices()[i]);
  }
}

}  // namespace op
}  // namespace sirius
