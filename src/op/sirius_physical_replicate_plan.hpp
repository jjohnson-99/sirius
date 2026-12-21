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

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace sirius {
namespace op {

/**
 * @brief Output of @c sirius_physical_replicate_plan: its input batches, unchanged, each with the
 * slices of its expansion
 */
class replicate_plan_data : public pipelineable_operator_data {
 public:
  /**
   * @throws std::invalid_argument if @p batches and @p slices differ in length
   */
  replicate_plan_data(std::vector<std::shared_ptr<::cucascade::data_batch>> batches,
                      std::vector<std::vector<gpu_replicate_impl::slice>> slices);

  /**
   * @brief The slices of each batch, at the batch's position
   */
  [[nodiscard]] std::vector<std::vector<gpu_replicate_impl::slice>> const& slices() const noexcept
  {
    return _slices;
  }

  /**
   * @brief Keeps the slices; see `pipelineable_operator_data::with_batches_preserving_rows`
   */
  [[nodiscard]] std::unique_ptr<pipelineable_operator_data> with_batches_preserving_rows(
    std::vector<std::shared_ptr<::cucascade::data_batch>> batches) const override;

 private:
  std::vector<std::vector<gpu_replicate_impl::slice>> _slices;
};

/**
 * @brief The planning half of `REPLICATE`: a pipeline sink that cuts each input batch's expansion
 * into slices and queues the batch at its parent `sirius_physical_replicate`
 *
 * `sirius_physical_plan_generator` inserts it below every `sirius_physical_replicate`, so it ends
 * the pipeline that computes the counts. Its input and output schema is the replicate's output
 * columns followed by the count column. It copies no rows: `sirius_physical_replicate` copies one
 * slice per task in the next pipeline.
 */
class sirius_physical_replicate_plan : public sirius_physical_operator {
 public:
  static constexpr SiriusPhysicalOperatorType TYPE = SiriusPhysicalOperatorType::REPLICATE_PLAN;

  [[nodiscard]] sirius::OrderPreservationType output_order_preservation() const override
  {
    return sirius::OrderPreservationType::INSERTION_ORDER;
  }

  /**
   * @brief Construct a new sirius_physical_replicate_plan object
   *
   * @throws sirius::internal_exception if `types` has no output column or a limit in
   * `output_limits` is not positive
   *
   * @param types The output columns of the replicate, then the count column
   * @param output_limits Caps on each slice
   * @param estimated_cardinality The estimated cardinality of the input
   */
  sirius_physical_replicate_plan(duckdb::vector<sirius::logical_type> types,
                                 gpu_replicate_impl::limits output_limits,
                                 std::size_t estimated_cardinality);

  std::string params_to_string() const override;

  /**
   * @brief True, as for `PASSTHROUGH_SINK`, so it can head its own pipeline when its child is also
   * a sink
   */
  bool is_source() const override { return true; }
  bool is_sink() const override { return true; }

  /**
   * @brief Plans the slices of each input batch
   *
   * On a GPU, each batch's byte cap is lowered to an eighth of that GPU's memory limit, unless the
   * caps skip byte accounting. `params_to_string` still shows the caps given to the constructor.
   *
   * @throws sirius::internal_exception if a batch is null or not as wide as @c types, or
   * `gpu_replicate_impl::plan_slices` rejects its count column
   *
   * @return A @c replicate_plan_data over the same batches
   */
  std::unique_ptr<operator_data> execute(const operator_data& input_data,
                                         ::cuda::stream_ref stream) override;

  /**
   * @brief Passes each batch and its slices to `sirius_physical_replicate::enqueue`
   *
   * @throws sirius::internal_exception if @p output_data is not a @c replicate_plan_data or the
   * sink does not feed exactly one `sirius_physical_replicate`
   */
  void sink(const operator_data& output_data, ::cuda::stream_ref stream) override;

 private:
  gpu_replicate_impl::limits _output_limits;  ///< Caps on each slice
};

}  // namespace op
}  // namespace sirius
