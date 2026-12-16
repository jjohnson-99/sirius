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

#include "op/sirius_physical_window_group_limit.hpp"

#include "data/data_batch_utils.hpp"
#include "log/logging.hpp"
#include "telemetry/nvtx.hpp"

#include <cstdlib>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace sirius::op {

group_limit_mode group_limit_mode_from_env()
{
  auto const* value = std::getenv("SIRIUS_GROUP_LIMIT");
  if (!value) { return group_limit_mode::adaptive; }
  std::string_view const mode{value};
  if (mode == "off") { return group_limit_mode::off; }
  if (mode == "always") { return group_limit_mode::always; }
  if (mode == "adaptive") { return group_limit_mode::adaptive; }
  throw std::invalid_argument("SIRIUS_GROUP_LIMIT must be off, always or adaptive");
}

sirius_physical_window_group_limit::sirius_physical_window_group_limit(
  duckdb::vector<logical_type> types,
  std::size_t estimated_cardinality,
  std::vector<cudf::size_type> partition_columns,
  window_order order,
  ranking_function function,
  std::int64_t limit,
  group_limit_mode mode)
  : sirius_physical_operator(TYPE, std::move(types), estimated_cardinality),
    _partition_columns(std::move(partition_columns)),
    _order(std::move(order)),
    _function(function),
    _limit(limit),
    _mode(mode)
{
}

bool sirius_physical_window_group_limit::passes_through() const noexcept
{
  if (_mode != group_limit_mode::adaptive) { return false; }
  // Dropping under a quarter of the rows is assumed not to repay the sort. Not measured.
  auto const ranked = _rows_ranked.load(std::memory_order_relaxed);
  return ranked > 0 && _rows_kept.load(std::memory_order_relaxed) > ranked / 4 * 3;
}

std::unique_ptr<operator_data> sirius_physical_window_group_limit::execute(
  operator_data const& input_data, ::cuda::stream_ref stream)
{
  nvtx_scoped_range nvtx_range{"sirius_physical_window_group_limit::execute"};
  auto const& input = dynamic_cast<pipelineable_operator_data const&>(input_data);
  if (passes_through()) {
    SIRIUS_LOG_INFO("[group_limit] passed through");
    return std::make_unique<pipelineable_operator_data>(input.get_data_batches(),
                                                        input.get_position());
  }

  auto const& batches = input.get_read_only_batches();
  std::vector<std::shared_ptr<cucascade::data_batch>> output;
  output.reserve(batches.size());
  for (auto const& batch : batches) {
    auto& space      = *batch.get_memory_space();
    auto const table = get_cudf_table_view(batch);
    auto kept        = limit_rows_by_rank(
      table, _partition_columns, _order, _function, _limit, stream, space.get_default_allocator());
    auto const ranked_rows = static_cast<std::size_t>(table.num_rows());
    auto const kept_rows   = static_cast<std::size_t>(kept->num_rows());
    // Kept first: a concurrent reader may then pass through early, never rank longer than needed.
    _rows_kept.fetch_add(kept_rows, std::memory_order_relaxed);
    _rows_ranked.fetch_add(ranked_rows, std::memory_order_relaxed);
    SIRIUS_LOG_INFO("[group_limit] kept {} of {} rows", kept_rows, ranked_rows);
    output.push_back(make_data_batch(std::move(kept), space, stream, batch_telemetry()));
  }
  return std::make_unique<pipelineable_operator_data>(std::move(output), input.get_position());
}

}  // namespace sirius::op
