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

#pragma once

#include "op/sirius_physical_operator.hpp"
#include "op/window/aggregate_types.hpp"
#include "op/window/ranking.hpp"

#include <cudf/types.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace sirius::op {

/// When a group limit ranks its batches.
enum class group_limit_mode : std::uint8_t {
  /// The planner adds no group limit.
  off,
  /// Every batch.
  always,
  /// Until the batches seen so far show that too few rows are dropped. Later batches pass through.
  adaptive,
};

/// Reads `SIRIUS_GROUP_LIMIT` (`off`, `always` or `adaptive`). Unset means `adaptive`.
/// @throws std::invalid_argument for any other value.
[[nodiscard]] group_limit_mode group_limit_mode_from_env();

/**
 * @brief Drops rows that a ranking window's filter would drop anyway, before the window's exchange.
 *
 * Ranks each batch on its own and keeps the rows ranked within the limit. The window above still
 * ranks what is left, and its filter still runs, so passing a batch through unchanged is always
 * correct.
 */
class sirius_physical_window_group_limit final : public sirius_physical_operator {
 public:
  static constexpr auto TYPE = SiriusPhysicalOperatorType::WINDOW_GROUP_LIMIT;

  [[nodiscard]] sirius::OrderPreservationType output_order_preservation() const override
  {
    return sirius::OrderPreservationType::NO_ORDER;
  }

  sirius_physical_window_group_limit(duckdb::vector<logical_type> types,
                                     std::size_t estimated_cardinality,
                                     std::vector<cudf::size_type> partition_columns,
                                     window_order order,
                                     ranking_function function,
                                     std::int64_t limit,
                                     group_limit_mode mode);

  std::unique_ptr<operator_data> execute(operator_data const& input_data,
                                         ::cuda::stream_ref stream) override;

 private:
  [[nodiscard]] bool passes_through() const noexcept;

  std::vector<cudf::size_type> _partition_columns;
  window_order _order;
  ranking_function _function;
  std::int64_t _limit;
  group_limit_mode _mode;
  /// Rows ranked and rows kept so far. Concurrent tasks may each rank a batch before either counts.
  std::atomic<std::size_t> _rows_ranked{0};
  std::atomic<std::size_t> _rows_kept{0};
};

}  // namespace sirius::op
