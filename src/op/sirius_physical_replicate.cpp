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

#include "op/sirius_physical_replicate.hpp"

#include "data/data_batch_utils.hpp"
#include "memory/size_arithmetic.hpp"
#include "sirius/exception.hpp"
#include "telemetry/nvtx.hpp"

#include <cudf/copying.hpp>

#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/data/data_batch.hpp>

#include <mutex>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace sirius {
namespace op {

namespace {

constexpr std::string_view input_port = "default";

}  // namespace

replicate_work::replicate_work(std::shared_ptr<::cucascade::data_batch> batch,
                               std::optional<gpu_replicate_impl::slice> part)
  : pipelineable_operator_data(
      std::vector<std::shared_ptr<::cucascade::data_batch>>{std::move(batch)}),
    _part(std::move(part))
{
}

std::size_t replicate_work::get_estimated_size_in_bytes() const
{
  if (!_part) { return pipelineable_operator_data::get_estimated_size_in_bytes(); }
  auto const rows             = static_cast<std::size_t>(_part->output_end - _part->output_begin);
  auto const gather_map_bytes = memory::saturating_mul(rows, sizeof(cudf::size_type));
  auto const input_rows       = static_cast<std::size_t>(_part->input_end - _part->input_begin);
  auto const prefix_bytes     = memory::saturating_mul(input_rows, sizeof(std::int64_t));
  auto const output_bytes     = _part->output_bytes
                                  ? static_cast<std::size_t>(*_part->output_bytes)
                                  : pipelineable_operator_data::get_estimated_size_in_bytes();
  return memory::saturating_add(memory::saturating_add(output_bytes, gather_map_bytes),
                                prefix_bytes);
}

std::unique_ptr<pipelineable_operator_data> replicate_work::with_batches_preserving_rows(
  std::vector<std::shared_ptr<::cucascade::data_batch>> batches) const
{
  if (batches.size() != 1) {
    throw std::invalid_argument("replicate_work: expected one replacement batch");
  }
  auto replacement = std::make_unique<replicate_work>(std::move(batches.front()), _part);
  replacement->adopt_row_identity(*this);
  return replacement;
}

sirius_physical_replicate::sirius_physical_replicate(duckdb::vector<sirius::logical_type> types,
                                                     gpu_replicate_impl::limits output_limits,
                                                     std::size_t estimated_cardinality)
  : sirius_physical_operator(
      SiriusPhysicalOperatorType::REPLICATE, std::move(types), estimated_cardinality),
    _output_limits(output_limits)
{
  // A table with no columns has no row count to repeat.
  if (this->types.empty()) { throw internal_exception("REPLICATE: no output columns"); }
  gpu_replicate_impl::validate(_output_limits);
}

std::string sirius_physical_replicate::params_to_string() const
{
  return " (" + gpu_replicate_impl::to_string(_output_limits) + ")";
}

MemoryBarrierType sirius_physical_replicate::input_barrier_for(
  sirius_physical_operator const& producer) const
{
  return producer.type == SiriusPhysicalOperatorType::REPLICATE_PLAN
           ? MemoryBarrierType::PARTIAL
           : sirius_physical_operator::input_barrier_for(producer);
}

void sirius_physical_replicate::enqueue(std::shared_ptr<::cucascade::data_batch> batch,
                                        std::vector<gpu_replicate_impl::slice> slices)
{
  if (!batch) { throw internal_exception("REPLICATE: enqueued a null batch"); }
  std::lock_guard<std::mutex> guard(lock);
  _pending.push_back({.batch_id = batch->get_batch_id(), .slices = std::move(slices)});
  try {
    push_data_batch(input_port, std::move(batch));
  } catch (...) {
    _pending.pop_back();
    throw;
  }
}

std::unique_ptr<operator_data> sirius_physical_replicate::get_next_task_input_data()
{
  std::lock_guard<std::mutex> guard(lock);
  auto& repo = *get_port(input_port)->repo;
  if (_pending.empty()) {
    // Only enqueue fills the port, so a batch without an entry has no slices to hand out.
    if (repo.total_size() != 0) {
      throw internal_exception("REPLICATE: a batch reached the input port without its slices");
    }
    return nullptr;
  }
  auto& front     = _pending.front();
  bool const last = front.next + 1 >= front.slices.size();
  // Pop only on the last claim, so the port stays non-empty while slices remain.
  auto batch =
    last ? repo.pop_data_batch_by_id(front.batch_id) : repo.get_data_batch_by_id(front.batch_id);
  if (!batch) {
    throw internal_exception("REPLICATE: queued batch {} is missing from its port", front.batch_id);
  }
  std::optional<gpu_replicate_impl::slice> part;
  if (!front.slices.empty()) { part = front.slices[front.next++]; }
  if (last) { _pending.pop_front(); }
  return std::make_unique<replicate_work>(std::move(batch), std::move(part));
}

std::unique_ptr<operator_data> sirius_physical_replicate::execute(const operator_data& input_data,
                                                                  ::cuda::stream_ref stream)
{
  nvtx_scoped_range nvtx_range{"sirius_physical_replicate::execute"};
  auto const* work = dynamic_cast<const replicate_work*>(&input_data);
  if (work == nullptr) { throw internal_exception("REPLICATE: input is not a replicate_work"); }
  auto const input_batches = work->get_read_only_batches();
  if (input_batches.size() != 1) {
    throw internal_exception("REPLICATE: {} input batches, expected one", input_batches.size());
  }
  auto const& batch = input_batches.front();
  auto const view  = batch.get_data()->cast<cucascade::gpu_table_representation>().get_table_view();
  auto const width = static_cast<cudf::size_type>(types.size());
  if (view.num_columns() != width + 1) {
    throw internal_exception(
      "REPLICATE: input batch has {} columns, expected {}", view.num_columns(), width + 1);
  }
  auto& space   = *batch.get_memory_space();
  auto const mr = space.get_default_allocator();
  cudf::table_view const data{std::vector<cudf::column_view>(view.begin(), view.end() - 1)};

  auto table = work->part() ? gpu_replicate_impl::materialize(
                                data, view.column(width), *work->part(), stream, mr)
                            : cudf::empty_like(data);
  return std::make_unique<pipelineable_operator_data>(
    std::vector<std::shared_ptr<cucascade::data_batch>>{
      sirius::make_data_batch(std::move(table), space, stream, batch_telemetry())});
}

}  // namespace op
}  // namespace sirius
