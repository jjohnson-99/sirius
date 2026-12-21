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

#include "op/replicate/gpu_replicate_impl.hpp"
#include "op/sirius_physical_operator.hpp"

#include <cudf/types.hpp>

#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace sirius {
namespace op {

class sirius_physical_replicate_plan;

namespace detail {
struct replicate_test_access;
}  // namespace detail

/**
 * @brief Task input of @c sirius_physical_replicate: one input batch and the one slice of its
 * expansion the task copies
 *
 * No slice means the batch has no copies, and the task emits one empty batch.
 */
class replicate_work : public pipelineable_operator_data {
 public:
  replicate_work(std::shared_ptr<::cucascade::data_batch> batch,
                 std::optional<gpu_replicate_impl::slice> part);

  /**
   * @brief The slice to copy, or none for a batch with no copies
   */
  [[nodiscard]] std::optional<gpu_replicate_impl::slice> const& part() const noexcept
  {
    return _part;
  }

  /**
   * @brief The reservation basis: the slice's output bytes, a 4-byte gather map entry per output
   * row and an 8-byte count prefix entry per input row of the slice
   *
   * Falls back to the input batch's bytes when the slice has no byte estimate.
   */
  [[nodiscard]] std::size_t get_estimated_size_in_bytes() const override;

  /**
   * @brief Keeps the slice; see `pipelineable_operator_data::with_batches_preserving_rows`
   */
  [[nodiscard]] std::unique_ptr<pipelineable_operator_data> with_batches_preserving_rows(
    std::vector<std::shared_ptr<::cucascade::data_batch>> batches) const override;

 private:
  std::optional<gpu_replicate_impl::slice> _part;
};

/**
 * @brief A physical operator that replicates rows based on a count column, dropping that column in
 *        the process.
 *
 * The input batches are the output columns followed by the count column, which must be last. Row
 * `i` of an input batch appears `count[i]` times in the output, with the copies adjacent and in
 * input order.
 *
 * The planner puts a `sirius_physical_replicate_plan` below this operator, at the end of the
 * previous pipeline. That operator cuts each input batch into slices within
 * `gpu_replicate_impl::limits` and passes the batch and its slices to `enqueue`. This operator
 * heads the next pipeline and gives each task one slice, so one task holds one output batch. An
 * input batch stays in the input port until its last slice is claimed, so a non-empty port means
 * unclaimed slices remain. `get_next_task_hint`, `all_ports_empty` and the pipeline-finish check
 * rely on that.
 */
class sirius_physical_replicate : public sirius_physical_operator {
 public:
  static constexpr SiriusPhysicalOperatorType TYPE = SiriusPhysicalOperatorType::REPLICATE;

  [[nodiscard]] sirius::OrderPreservationType output_order_preservation() const override
  {
    // Expansion can split one input batch into several outputs without destination positions.
    return sirius::OrderPreservationType::NO_ORDER;
  }

  /**
   * @brief Construct a new sirius_physical_replicate object.
   *
   * @param types The types of the output columns (the input schema without the count column).
   * @param output_limits The limits for the output batches.
   * @param estimated_cardinality The estimated cardinality of the output.
   * @throws sirius::internal_exception if @p types is empty or a limit in @p output_limits is not
   *         positive.
   */
  sirius_physical_replicate(duckdb::vector<sirius::logical_type> types,
                            gpu_replicate_impl::limits output_limits,
                            std::size_t estimated_cardinality);

  /**
   * @brief Get the output limits (maximum rows, maximum bytes) set for this operator.
   *
   * @return The output limits.
   */
  [[nodiscard]] gpu_replicate_impl::limits const& output_limits() const noexcept
  {
    return _output_limits;
  }

  std::string params_to_string() const override;

  bool is_source() const override { return true; }

  /**
   * @brief `PARTIAL` for a @c sirius_physical_replicate_plan, so tasks start as soon as one batch
   * is queued
   */
  [[nodiscard]] MemoryBarrierType input_barrier_for(
    sirius_physical_operator const& producer) const override;

  /**
   * @brief The one port is read as its batches arrive: they are claimed slice by slice as they
   * are queued
   */
  [[nodiscard]] port_residency_policy input_residency_policy(
    std::string_view /*port_id*/) const override
  {
    return {.consumed_as_it_arrives = true};
  }

  /**
   * @brief Claims the next slice of the oldest queued batch
   *
   * @throws sirius::internal_exception if a queued batch is missing from the input port, or the
   * port holds a batch after every queued batch has been claimed
   *
   * @return A @c replicate_work, or null when nothing is queued
   */
  std::unique_ptr<operator_data> get_next_task_input_data() override;

  /**
   * @brief Copies the slice that @p input_data names
   *
   * @throws sirius::internal_exception if @p input_data is not a @c replicate_work, or does not
   * hold exactly one batch one column wider than the output
   */
  std::unique_ptr<operator_data> execute(const operator_data& input_data,
                                         ::cuda::stream_ref stream) override;

 private:
  friend class sirius_physical_replicate_plan;
  friend struct detail::replicate_test_access;

  /**
   * @brief Queues @p batch with its slices, then publishes it to the input port
   *
   * Called by @c sirius_physical_replicate_plan::sink. An empty @p slices queues one task that
   * emits an empty batch.
   *
   * @param batch Input batch: the output columns, then the count column
   * @param slices What @c gpu_replicate_impl::plan_slices returned for @p batch
   */
  void enqueue(std::shared_ptr<::cucascade::data_batch> batch,
               std::vector<gpu_replicate_impl::slice> slices);

  /**
   * @brief A queued input batch and its slices
   */
  struct pending_batch {
    std::uint64_t batch_id;                         ///< ID of the batch in the input port
    std::vector<gpu_replicate_impl::slice> slices;  ///< Every slice of the batch, in output order
    std::size_t next = 0;                           ///< Index of the next slice to claim
  };

  gpu_replicate_impl::limits _output_limits;  ///< Caps on each output batch.
  std::deque<pending_batch> _pending;         ///< Batches in arrival order; guarded by @c lock
};

namespace detail {

/**
 * @brief Test access to `sirius_physical_replicate::enqueue`, for tests that queue slices without
 * planning them
 */
struct replicate_test_access {
  static void enqueue(sirius_physical_replicate& op,
                      std::shared_ptr<::cucascade::data_batch> batch,
                      std::vector<gpu_replicate_impl::slice> slices)
  {
    op.enqueue(std::move(batch), std::move(slices));
  }
};

}  // namespace detail

}  // namespace op
}  // namespace sirius
