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

#include <cudf/column/column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>

#include <cuda/memory_resource>
#include <cuda/stream>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

/**
 * @brief Device work behind @c sirius_physical_replicate
 *
 * Repeats each row of a table by a count column. @c plan_slices cuts the whole expansion into
 * slices of consecutive output rows before any row is copied, and @c materialize copies one slice.
 * Output row `j` is a copy of input row `i` when `S[i-1] <= j < S[i]`, where `S` is the inclusive
 * prefix sum of the counts. A slice carries `S` just before its first input row, so @c materialize
 * rebuilds the rest of `S` from the slice's own counts and needs no device state from @c
 * plan_slices.
 */
namespace sirius::op::gpu_replicate_impl {

/**
 * @brief Caps on one output table
 *
 * Both caps are positive. A @c max_bytes past @c INT64_MAX acts as @c INT64_MAX. Setting @c
 * max_bytes to `SIZE_MAX` skips byte accounting.
 */
struct limits {
  cudf::size_type max_rows;  ///< Rows per output table
  std::size_t max_bytes;     ///< Bytes per output table, exceeded by at most one row
};

/**
 * @brief Checks that both caps in @p caps are positive
 *
 * @throws sirius::internal_exception if a cap in @p caps is not positive
 */
void validate(limits const& caps);

/**
 * @brief Whether @c plan_slices weighs rows in bytes under @p caps
 *
 * False when @c max_bytes is 1, which limits each slice to one row, or `SIZE_MAX`.
 */
[[nodiscard]] bool accounts_bytes(limits const& caps) noexcept;

/**
 * @brief Formats @p caps as `max_rows=<rows>, max_bytes=<bytes>`
 */
std::string to_string(limits const& caps);

/**
 * @brief Output rows `[output_begin, output_end)` of the whole expansion, and the input rows
 *        `[input_begin, input_end)` they copy
 */
struct slice {
  std::int64_t output_begin;    ///< First output row
  std::int64_t output_end;      ///< One past the last output row
  cudf::size_type input_begin;  ///< First input row with a copy in the slice
  cudf::size_type input_end;    ///< One past the last input row with a copy in the slice
  std::int64_t prefix_before;   ///< Copies of the input rows before @c input_begin
  std::optional<std::int64_t> output_bytes;  ///< Estimated bytes of the output rows; empty when
                                             ///< `limits::max_bytes` is 1 or `SIZE_MAX`
};

/**
 * @brief Cuts the expansion of @p data by @p counts into slices within @p caps
 *
 * Estimate each output copy's size by rounding its @c cudf::row_bit_count up to bytes, with a
 * minimum of one byte. The total estimated bytes across all copies must fit in a signed 64-bit
 * integer. Overflow is not checked.
 *
 * @throws sirius::internal_exception if @p counts is not an integer column, differs from @p data in
 *         length, or has a null or a negative value
 * @throws sirius::internal_exception if a cap in @p caps is not positive
 *
 * @param data Rows to repeat
 * @param counts Copies of each row of @p data
 * @param caps Caps on each slice
 * @param stream CUDA stream for device work and copies
 * @param mr Memory resource for temporary device memory
 * @return Non-empty slices in output order, tiling `[0, S[last])`; empty if there are no copies
 */
std::vector<slice> plan_slices(cudf::table_view const& data,
                               cudf::column_view const& counts,
                               limits const& caps,
                               ::cuda::stream_ref stream,
                               ::cuda::mr::device_resource_ref mr);

/**
 * @brief Copies one slice of an expansion
 *
 * Reads only rows `[part.input_begin, part.input_end)` of @p data and @p counts.
 *
 * @param data The table @p part was planned for
 * @param counts The counts @p part was planned with
 * @param part One of the slices @c plan_slices returned for @p data and @p counts
 * @param stream CUDA stream for device work
 * @param mr Memory resource for the returned table and temporary device memory
 * @return Output rows `[part.output_begin, part.output_end)` of the expansion
 */
std::unique_ptr<cudf::table> materialize(cudf::table_view const& data,
                                         cudf::column_view const& counts,
                                         slice const& part,
                                         ::cuda::stream_ref stream,
                                         ::cuda::mr::device_resource_ref mr);

}  // namespace sirius::op::gpu_replicate_impl
