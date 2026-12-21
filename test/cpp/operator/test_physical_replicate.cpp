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

/**
 * @file test_physical_replicate.cpp
 * @brief Tests `gpu_replicate_impl::plan_slices` and `materialize` on plain cuDF tables, then
 * `sirius_physical_replicate_plan` and `sirius_physical_replicate` on data batches.
 */

#include "helper/type_conversions.hpp"
#include "operator_test_utils.hpp"
#include "operator_type_traits.hpp"

#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/table/table.hpp>
#include <cudf/transform.hpp>
#include <cudf/utilities/error.hpp>

#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <cuda/memory_resource>

#include <catch.hpp>
#include <cucascade/data/data_repository.hpp>
#include <op/replicate/gpu_replicate_impl.hpp>
#include <op/sirius_physical_replicate.hpp>
#include <op/sirius_physical_replicate_plan.hpp>
#include <sirius/exception.hpp>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace sirius::test::operator_utils;
using sirius::op::pipelineable_operator_data;
using sirius::op::replicate_work;
using sirius::op::sirius_physical_replicate;
using sirius::op::sirius_physical_replicate_plan;
using replicate_access = sirius::op::detail::replicate_test_access;
namespace replicate    = sirius::op::gpu_replicate_impl;
using batch_ptr        = std::shared_ptr<cucascade::data_batch>;

constexpr std::size_t unbounded_bytes = std::size_t{1} << 62;

//! An `INT64` column; row `i` is NULL when `valid` is given and `valid[i]` is false.
std::unique_ptr<cudf::column> int64_column(
  std::vector<std::int64_t> const& values,
  std::optional<std::vector<bool>> const& valid = {},
  cucascade::memory::memory_space& space        = *get_default_gpu_space())
{
  auto mr     = get_resource_ref(space);
  auto stream = default_stream();
  auto size   = static_cast<cudf::size_type>(values.size());
  auto column = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT64}, size, cudf::mask_state::UNALLOCATED, stream, mr);
  if (size > 0) {
    CUDF_CUDA_TRY(cudaMemcpy(column->mutable_view().data<std::int64_t>(),
                             values.data(),
                             values.size() * sizeof(std::int64_t),
                             cudaMemcpyHostToDevice));
  }
  if (valid) {
    auto mask             = cudf::create_null_mask(size, cudf::mask_state::ALL_VALID, stream, mr);
    cudf::size_type nulls = 0;
    for (cudf::size_type i = 0; i < size; ++i) {
      if (!(*valid)[i]) {
        cudf::set_null_mask(static_cast<cudf::bitmask_type*>(mask.data()), i, i + 1, false, stream);
        ++nulls;
      }
    }
    column->set_null_mask(std::move(mask), nulls);
  }
  return column;
}

std::unique_ptr<cudf::column> string_column(
  std::vector<std::string> const& values,
  cucascade::memory::memory_space& space = *get_default_gpu_space())
{
  return make_string_column(values, default_stream(), get_resource_ref(space));
}

std::shared_ptr<cucascade::data_batch> batch_of(
  std::vector<std::unique_ptr<cudf::column>> columns,
  cucascade::memory::memory_space& space = *get_default_gpu_space())
{
  return sirius::make_data_batch(std::make_unique<cudf::table>(std::move(columns)),
                                 space,
                                 default_stream(),
                                 sirius::telemetry::batch_telemetry_info{});
}

std::vector<replicate::slice> plan_of(cudf::table_view const& data,
                                      cudf::column_view const& counts,
                                      replicate::limits const& caps)
{
  return replicate::plan_slices(
    data, counts, caps, default_stream(), get_resource_ref(*get_default_gpu_space()));
}

std::unique_ptr<cudf::table> materialize_one(cudf::table_view const& data,
                                             cudf::column_view const& counts,
                                             replicate::slice const& part)
{
  return replicate::materialize(
    data, counts, part, default_stream(), get_resource_ref(*get_default_gpu_space()));
}

//! Every slice in @p slices, materialized and concatenated in order.
std::unique_ptr<cudf::table> materialize_all(cudf::table_view const& data,
                                             cudf::column_view const& counts,
                                             std::vector<replicate::slice> const& slices)
{
  std::vector<std::unique_ptr<cudf::table>> parts;
  std::vector<cudf::table_view> views;
  for (auto const& part : slices) {
    parts.push_back(materialize_one(data, counts, part));
    views.push_back(parts.back()->view());
  }
  return cudf::concatenate(views, default_stream(), get_resource_ref(*get_default_gpu_space()));
}

//! Checks that @p slices tile `[0, sum(counts))` in non-empty slices within @p caps, each naming
//! exactly the input rows its output rows copy, the copies before them, and the bytes of its
//! output; `row_bytes[i]` is one copy of row `i`.
void require_exact_tiling(std::vector<replicate::slice> const& slices,
                          std::vector<std::int64_t> const& counts,
                          std::vector<std::int64_t> const& row_bytes,
                          replicate::limits const& caps)
{
  std::vector<std::int64_t> output_row_source;
  std::vector<std::int64_t> output_row_bytes;
  for (std::size_t i = 0; i < counts.size(); ++i) {
    output_row_source.insert(output_row_source.end(), counts[i], static_cast<std::int64_t>(i));
    output_row_bytes.insert(output_row_bytes.end(), counts[i], row_bytes[i]);
  }
  auto const max_bytes = static_cast<std::int64_t>(
    std::min<std::size_t>(caps.max_bytes, std::numeric_limits<std::int64_t>::max()));
  bool const byte_accounting = replicate::accounts_bytes(caps);

  std::int64_t next = 0;
  for (auto const& part : slices) {
    REQUIRE(part.output_begin == next);
    REQUIRE(part.output_end > part.output_begin);
    CHECK(part.output_end - part.output_begin <= caps.max_rows);
    std::int64_t bytes = 0;
    for (auto row = part.output_begin; row < part.output_end; ++row) {
      bytes += output_row_bytes[row];
    }
    // Only the slice's last row may cross the byte cap.
    CHECK(bytes - output_row_bytes[part.output_end - 1] < max_bytes);
    CHECK(part.input_begin == output_row_source[part.output_begin]);
    CHECK(part.input_end == output_row_source[part.output_end - 1] + 1);
    CHECK(part.prefix_before ==
          std::accumulate(counts.begin(), counts.begin() + part.input_begin, std::int64_t{0}));
    if (byte_accounting) {
      CHECK(part.output_bytes == bytes);
    } else {
      CHECK_FALSE(part.output_bytes.has_value());
    }
    next = part.output_end;
  }
  CHECK(next == static_cast<std::int64_t>(output_row_source.size()));
}

//! Bytes of one copy of each row of @p data, as `plan_slices` weighs it.
std::vector<std::int64_t> row_bytes_of(cudf::table_view const& data)
{
  auto const bits =
    cudf::row_bit_count(data, default_stream(), get_resource_ref(*get_default_gpu_space()));
  std::vector<std::int64_t> bytes;
  for (auto const row_bits : copy_column_to_host<std::int32_t>(bits->view())) {
    bytes.push_back(std::max<std::int64_t>(1, (std::int64_t{row_bits} + 7) / 8));
  }
  return bytes;
}

duckdb::vector<sirius::logical_type> logical_types(std::vector<duckdb::LogicalType> const& types)
{
  return sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>(types.begin(), types.end()));
}

//! @p types followed by the `BIGINT` count column.
duckdb::vector<sirius::logical_type> with_count(std::vector<duckdb::LogicalType> types)
{
  types.push_back(duckdb::LogicalType::BIGINT);
  return logical_types(types);
}

//! A `REPLICATE_PLAN` feeding the `REPLICATE` above it, wired as the pipeline converter wires them.
struct fanout {
  cucascade::shared_data_repository repo;
  sirius_physical_replicate source;
  sirius_physical_replicate_plan plan_sink;

  fanout(std::vector<duckdb::LogicalType> const& types, replicate::limits caps)
    : source(logical_types(types), caps, 0), plan_sink(with_count(types), caps, 0)
  {
    auto port  = std::make_unique<sirius::op::sirius_physical_operator::port>();
    port->type = source.input_barrier_for(plan_sink);
    port->repo = &repo;
    source.add_port("default", std::move(port));
    plan_sink.add_next_port_after_sink({&source, "default", {}});
  }

  //! Plans @p inputs in one task and queues them at `source`.
  void plan_and_queue(std::vector<batch_ptr> inputs)
  {
    auto const planned =
      plan_sink.execute(pipelineable_operator_data(std::move(inputs)), default_stream());
    plan_sink.sink(*planned, default_stream());
  }

  //! Claims every queued slice and copies each in a task of its own, in claim order.
  std::vector<batch_ptr> drain()
  {
    std::vector<batch_ptr> outputs;
    while (auto work = source.get_next_task_input_data()) {
      auto const output = source.execute(*work, default_stream());
      auto const& batches =
        dynamic_cast<pipelineable_operator_data const&>(*output).get_data_batches();
      REQUIRE(batches.size() == 1);
      outputs.push_back(batches.front());
    }
    return outputs;
  }

  std::vector<batch_ptr> run(std::vector<batch_ptr> inputs)
  {
    plan_and_queue(std::move(inputs));
    return drain();
  }
};

//! A one-row slice of a one-row input, for tests that drive the queue without planning.
replicate::slice copy_slice(std::int64_t output_begin)
{
  return {.output_begin  = output_begin,
          .output_end    = output_begin + 1,
          .input_begin   = 0,
          .input_end     = 1,
          .prefix_before = 0,
          .output_bytes  = 8};
}

//! A one-row `BIGINT` input batch with a count column.
batch_ptr one_row_input(std::int64_t value, std::int64_t count)
{
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(int64_column({value}));
  columns.push_back(int64_column({count}));
  return batch_of(std::move(columns));
}

}  // namespace

TEST_CASE("gpu_replicate_impl - slices tile the expansion within both caps",
          "[operator][replicate]")
{
  std::mt19937 rng(20261005);
  std::uniform_int_distribution<std::int64_t> count_of(0, 9);
  std::vector<std::int64_t> counts(300);
  for (auto& count : counts) {
    count = count_of(rng);
  }
  std::vector<std::int64_t> values(counts.size(), 7);
  auto data_column   = int64_column(values);
  auto counts_column = int64_column(counts);
  cudf::table_view const data{{data_column->view()}};
  // A non-nullable INT64 row is 64 bits.
  std::vector<std::int64_t> const row_bytes(counts.size(), 8);

  SECTION("the row cap binds")
  {
    replicate::limits const caps{4, unbounded_bytes};
    require_exact_tiling(plan_of(data, counts_column->view(), caps), counts, row_bytes, caps);
  }
  SECTION("one row per slice skips byte accounting")
  {
    replicate::limits const caps{1000, 1};
    require_exact_tiling(plan_of(data, counts_column->view(), caps), counts, row_bytes, caps);
  }
  SECTION("the byte cap binds")
  {
    replicate::limits const caps{1000, 44};
    require_exact_tiling(plan_of(data, counts_column->view(), caps), counts, row_bytes, caps);
  }
  SECTION("both caps bind in turn")
  {
    replicate::limits const caps{7, 50};
    require_exact_tiling(plan_of(data, counts_column->view(), caps), counts, row_bytes, caps);
  }
}

TEST_CASE("gpu_replicate_impl - a total past INT32_MAX is planned in 64 bits",
          "[operator][replicate]")
{
  // Planned only: materializing 2^31 rows is the overflow the plan exists to avoid.
  auto data_column   = int64_column({42});
  auto counts_column = int64_column({(std::int64_t{1} << 31) + 5});
  replicate::limits const caps{1 << 30, unbounded_bytes};
  auto const slices = plan_of(cudf::table_view{{data_column->view()}}, counts_column->view(), caps);

  REQUIRE(slices.size() == 3);
  CHECK(slices[0].output_begin == 0);
  CHECK(slices[1].output_begin == std::int64_t{1} << 30);
  CHECK(slices[2].output_begin == std::int64_t{1} << 31);
  CHECK(slices[2].output_end == (std::int64_t{1} << 31) + 5);
  for (auto const& part : slices) {
    CHECK(part.input_begin == 0);
    CHECK(part.input_end == 1);
    CHECK(part.prefix_before == 0);
    // A non-nullable INT64 row is 8 bytes.
    CHECK(part.output_bytes == (part.output_end - part.output_begin) * 8);
  }
}

TEST_CASE("gpu_replicate_impl - a byte cap past INT64_MAX leaves only the row cap",
          "[operator][replicate]")
{
  auto data_column = int64_column({10, 20});
  std::vector<std::int64_t> const counts{3, 5};
  auto counts_column = int64_column(counts);
  cudf::table_view const data{{data_column->view()}};
  replicate::limits const caps{4, std::numeric_limits<std::size_t>::max()};
  auto const slices = plan_of(data, counts_column->view(), caps);

  REQUIRE(slices.size() == 2);
  require_exact_tiling(slices, counts, row_bytes_of(data), caps);
  auto const output = materialize_all(data, counts_column->view(), slices);
  CHECK(copy_column_to_host<std::int64_t>(output->get_column(0).view()) ==
        std::vector<std::int64_t>{10, 10, 10, 20, 20, 20, 20, 20});
}

TEST_CASE("gpu_replicate_impl - a sliced input materializes a small slice past INT32_MAX",
          "[operator][replicate]")
{
  auto values = int64_column({99, 10, 20, 30, 40, 50, 99});
  auto counts = int64_column({0, std::int64_t{1} << 31, 0, 3, 0, 2, 0});
  auto const data =
    cudf::slice(cudf::table_view{{values->view()}}, {1, 6}, default_stream()).front();
  auto const count_view = cudf::slice(counts->view(), {1, 6}, default_stream()).front();
  auto const slices = plan_of(data, count_view, {1 << 30, std::numeric_limits<std::size_t>::max()});

  REQUIRE(slices.size() == 3);
  auto const& part = slices.back();
  REQUIRE(part.output_begin == std::int64_t{1} << 31);
  REQUIRE(part.output_end - part.output_begin == 5);
  CHECK(part.input_begin == 2);
  CHECK(part.input_end == 5);
  CHECK(part.prefix_before == std::int64_t{1} << 31);

  // Only the small final slice is materialized; the preceding rows remain a prefix count.
  auto const output = materialize_one(data, count_view, part);
  CHECK(copy_column_to_host<std::int64_t>(output->get_column(0).view()) ==
        std::vector<std::int64_t>{30, 30, 30, 50, 50});
}

TEST_CASE("gpu_replicate_impl - sliced nullable strings preserve split runs with no byte cap",
          "[operator][replicate]")
{
  auto names = string_column({"prefix", "a", "bb", "ccc", "dddd", "eeeee", "suffix"});
  auto mask  = cudf::create_null_mask(
    7, cudf::mask_state::ALL_VALID, default_stream(), get_resource_ref(*get_default_gpu_space()));
  cudf::set_null_mask(static_cast<cudf::bitmask_type*>(mask.data()), 3, 4, false, default_stream());
  names->set_null_mask(std::move(mask), 1);
  auto counts = int64_column({0, 0, 2, 3, 0, 1, 0});
  auto const data =
    cudf::slice(cudf::table_view{{names->view()}}, {1, 6}, default_stream()).front();
  auto const count_view = cudf::slice(counts->view(), {1, 6}, default_stream()).front();
  replicate::limits const caps{4, std::numeric_limits<std::size_t>::max()};
  auto const slices = plan_of(data, count_view, caps);
  require_exact_tiling(slices, {0, 2, 3, 0, 1}, row_bytes_of(data), caps);
  auto const output  = materialize_all(data, count_view, slices);
  auto const& column = output->get_column(0);

  REQUIRE(column.size() == 6);
  CHECK(copy_validity_to_host(column.view()) ==
        std::vector<bool>{true, true, false, false, false, true});
  auto const strings = copy_column_to_host<std::string>(column.view());
  CHECK(strings[0] == "bb");
  CHECK(strings[1] == "bb");
  CHECK(strings[5] == "eeeee");
}

TEST_CASE("gpu_replicate_impl - one count above the row cap splits that row",
          "[operator][replicate]")
{
  auto data_column   = int64_column({10, 20, 30});
  auto counts_column = int64_column({0, 13, 0});
  cudf::table_view const data{{data_column->view()}};
  auto const slices = plan_of(data, counts_column->view(), {4, unbounded_bytes});

  REQUIRE(slices.size() == 4);
  std::vector<std::int64_t> sizes;
  for (auto const& part : slices) {
    sizes.push_back(part.output_end - part.output_begin);
    CHECK(part.input_begin == 1);
    CHECK(part.input_end == 2);
    CHECK(part.prefix_before == 0);
  }
  CHECK(sizes == std::vector<std::int64_t>{4, 4, 4, 1});
  auto const output = materialize_all(data, counts_column->view(), slices);
  CHECK(copy_column_to_host<std::int64_t>(output->get_column(0).view()) ==
        std::vector<std::int64_t>(13, 20));
}

TEST_CASE("gpu_replicate_impl - zero counts produce no slices", "[operator][replicate]")
{
  auto const max_bytes = GENERATE(unbounded_bytes, std::numeric_limits<std::size_t>::max());
  replicate::limits const caps{4, max_bytes};
  SECTION("every count is zero")
  {
    auto data_column   = int64_column({1, 2, 3});
    auto counts_column = int64_column({0, 0, 0});
    CHECK(plan_of(cudf::table_view{{data_column->view()}}, counts_column->view(), caps).empty());
  }
  SECTION("the input is empty")
  {
    auto data_column   = int64_column({});
    auto counts_column = int64_column({});
    CHECK(plan_of(cudf::table_view{{data_column->view()}}, counts_column->view(), caps).empty());
  }
}

TEST_CASE("gpu_replicate_impl - an expansion within both caps is one slice over its nonzero rows",
          "[operator][replicate]")
{
  // Five 8-byte copies, 40 bytes. A 39-byte cap still fits one slice, because its last row may
  // cross the cap.
  auto const [caps, slice_count] = GENERATE(
    std::pair{replicate::limits{5, 40}, std::size_t{1}},
    std::pair{replicate::limits{5, 39}, std::size_t{1}},
    std::pair{replicate::limits{100, 32}, std::size_t{2}},
    std::pair{replicate::limits{5, unbounded_bytes}, std::size_t{1}},
    std::pair{replicate::limits{4, unbounded_bytes}, std::size_t{2}},
    std::pair{replicate::limits{5, std::numeric_limits<std::size_t>::max()}, std::size_t{1}});
  std::vector<std::int64_t> const counts{0, 2, 0, 3, 0};
  auto data_column   = int64_column({10, 20, 30, 40, 50});
  auto counts_column = int64_column(counts);
  cudf::table_view const data{{data_column->view()}};

  auto const slices = plan_of(data, counts_column->view(), caps);
  CHECK(slices.size() == slice_count);
  require_exact_tiling(slices, counts, std::vector<std::int64_t>(counts.size(), 8), caps);
  auto const output = materialize_all(data, counts_column->view(), slices);
  CHECK(copy_column_to_host<std::int64_t>(output->get_column(0).view()) ==
        std::vector<std::int64_t>{20, 20, 40, 40, 40});
}

TEST_CASE("gpu_replicate_impl - an expansion within both caps skips the cut kernels",
          "[operator][replicate]")
{
  auto data_column   = int64_column({10, 20, 30, 40, 50});
  auto counts_column = int64_column({0, 2, 0, 3, 0});
  cudf::table_view const data{{data_column->view()}};
  auto allocations = [&](replicate::limits const& caps) {
    rmm::mr::statistics_resource_adaptor stats{cuda::mr::any_resource<cuda::mr::device_accessible>{
      get_resource_ref(*get_default_gpu_space())}};
    auto const slices = replicate::plan_slices(
      data, counts_column->view(), caps, default_stream(), ::cuda::mr::device_resource_ref{stats});
    REQUIRE(slices.size() == 1);
    return stats.get_allocations_counter().total;
  };
  // {5, 39} plans the same one slice through the cuts, which allocate a byte cut, the slice ranges
  // and their extents.
  CHECK(allocations({5, 40}) + 2 <= allocations({5, 39}));
  // Both caps met exactly take the shortcut, as caps one larger do.
  CHECK(allocations({5, 40}) == allocations({6, 40}));
  CHECK(allocations({5, 40}) == allocations({5, 41}));
}

TEST_CASE("gpu_replicate_impl - a long string row is cut by bytes", "[operator][replicate]")
{
  // One copy is 1 MiB of characters plus a 4-byte offset, so two copies cross 2 MiB.
  auto data_column   = string_column({std::string(std::size_t{1} << 20, 'x')});
  auto counts_column = int64_column({10});
  cudf::table_view const data{{data_column->view()}};
  replicate::limits const caps{std::numeric_limits<cudf::size_type>::max(), std::size_t{2} << 20};
  auto const slices = plan_of(data, counts_column->view(), caps);

  REQUIRE(slices.size() == 5);
  for (auto const& part : slices) {
    CHECK(part.output_end - part.output_begin == 2);
    CHECK(part.output_bytes == 2 * ((std::int64_t{1} << 20) + 4));
  }
  auto const first = materialize_one(data, counts_column->view(), slices.front());
  REQUIRE(first->num_rows() == 2);
  CHECK(copy_column_to_host<std::string>(first->get_column(0).view()) ==
        std::vector<std::string>(2, std::string(std::size_t{1} << 20, 'x')));
}

TEST_CASE("gpu_replicate_impl - wide rows avoid redundant byte-cut scratch",
          "[operator][replicate]")
{
  auto const max_bytes      = GENERATE(std::size_t{1}, std::size_t{31});
  std::int64_t const copies = max_bytes == 1 ? 1 : 4;
  auto data_column          = string_column({std::string(std::size_t{1} << 20, 'x')});
  auto counts_column        = int64_column({copies});
  cudf::table_view const data{{data_column->view()}};
  replicate::limits const caps{std::numeric_limits<cudf::size_type>::max(), max_bytes};
  auto mr = get_resource_ref(*get_default_gpu_space());
  rmm::mr::statistics_resource_adaptor stats{::cuda::mr::any_device_resource{mr}};

  auto const slices = replicate::plan_slices(
    data, counts_column->view(), caps, default_stream(), ::cuda::mr::device_resource_ref{stats});

  REQUIRE(slices.size() == static_cast<std::size_t>(copies));
  require_exact_tiling(slices, {copies}, {(std::int64_t{1} << 20) + 4}, caps);
  // Count planner allocations only; the string and counts were allocated before the adaptor.
  CHECK(stats.get_bytes_counter().peak < (std::int64_t{1} << 20));
}

TEST_CASE("gpu_replicate_impl - adaptive byte cuts preserve mixed row widths and zero counts",
          "[operator][replicate]")
{
  std::string const wide(120, 'x');
  auto data_column   = string_column({"unused", "a", wide, "unused", "b"});
  auto counts_column = int64_column({0, 2, 3, 0, 1});
  cudf::table_view const data{{data_column->view()}};
  replicate::limits const caps{3, 31};

  auto const slices = plan_of(data, counts_column->view(), caps);
  require_exact_tiling(slices, {0, 2, 3, 0, 1}, {10, 5, 124, 10, 5}, caps);
  // Keep the global byte grid: the first slice contains both narrow copies and one wide copy.
  std::vector<std::int64_t> ends;
  for (auto const& part : slices) {
    ends.push_back(part.output_end);
  }
  CHECK(ends == std::vector<std::int64_t>{3, 4, 5, 6});
  auto const output = materialize_all(data, counts_column->view(), slices);
  CHECK(copy_column_to_host<std::string>(output->get_column(0).view()) ==
        std::vector<std::string>{"a", "a", wide, wide, wide, "b"});
}

TEST_CASE("gpu_replicate_impl - slices concatenate to the whole expansion", "[operator][replicate]")
{
  std::mt19937 rng(7);
  std::uniform_int_distribution<std::int64_t> count_of(0, 6);
  std::vector<std::int64_t> counts(64);
  std::vector<std::int64_t> values(counts.size());
  std::vector<bool> valid(counts.size());
  std::vector<std::string> names(counts.size());
  for (std::size_t i = 0; i < counts.size(); ++i) {
    counts[i] = count_of(rng);
    values[i] = static_cast<std::int64_t>(i) * 3;
    valid[i]  = i % 5 != 0;
    names[i]  = std::string(i % 11, static_cast<char>('a' + i % 26));
  }
  auto value_column  = int64_column(values, valid);
  auto name_column   = string_column(names);
  auto counts_column = int64_column(counts);
  cudf::table_view const data{{value_column->view(), name_column->view()}};

  std::vector<std::int64_t> expected_values;
  std::vector<bool> expected_valid;
  std::vector<std::string> expected_names;
  for (std::size_t i = 0; i < counts.size(); ++i) {
    expected_values.insert(expected_values.end(), counts[i], values[i]);
    expected_valid.insert(expected_valid.end(), counts[i], valid[i]);
    expected_names.insert(expected_names.end(), counts[i], names[i]);
  }

  auto const caps   = GENERATE(replicate::limits{4, unbounded_bytes}, replicate::limits{1000, 64});
  auto const slices = plan_of(data, counts_column->view(), caps);
  require_exact_tiling(slices, counts, row_bytes_of(data), caps);
  auto const output = materialize_all(data, counts_column->view(), slices);
  REQUIRE(output->num_rows() == static_cast<cudf::size_type>(expected_values.size()));
  auto const host_valid = copy_validity_to_host(output->get_column(0).view());
  CHECK(host_valid == expected_valid);
  auto const host_values = copy_column_to_host<std::int64_t>(output->get_column(0).view());
  for (std::size_t row = 0; row < expected_values.size(); ++row) {
    if (expected_valid[row]) { CHECK(host_values[row] == expected_values[row]); }
  }
  CHECK(copy_column_to_host<std::string>(output->get_column(1).view()) == expected_names);
}

TEST_CASE("gpu_replicate_impl - an invalid count column throws", "[operator][replicate]")
{
  auto data_column = int64_column({1, 2});
  cudf::table_view const data{{data_column->view()}};
  replicate::limits const caps{4, unbounded_bytes};
  SECTION("a null count")
  {
    auto counts_column = int64_column({1, 2}, std::vector<bool>{true, false});
    CHECK_THROWS_AS(plan_of(data, counts_column->view(), caps), sirius::internal_exception);
  }
  SECTION("a negative count")
  {
    auto counts_column = int64_column({1, -1});
    CHECK_THROWS_AS(plan_of(data, counts_column->view(), caps), sirius::internal_exception);
  }
  SECTION("a non-integer count")
  {
    CHECK_THROWS_AS(plan_of(data, string_column({"1", "2"})->view(), caps),
                    sirius::internal_exception);
  }
  SECTION("a count column of another length")
  {
    auto counts_column = int64_column({1, 2, 3});
    CHECK_THROWS_AS(plan_of(data, counts_column->view(), caps), sirius::internal_exception);
  }
}

TEST_CASE("gpu_replicate_impl - a zero cap throws", "[operator][replicate]")
{
  auto data_column   = int64_column({1, 2});
  auto counts_column = int64_column({1, 1});
  cudf::table_view const data{{data_column->view()}};
  CHECK_THROWS_AS(plan_of(data, counts_column->view(), {0, unbounded_bytes}),
                  sirius::internal_exception);
  CHECK_THROWS_AS(plan_of(data, counts_column->view(), {4, 0}), sirius::internal_exception);
}

TEST_CASE("gpu_replicate_impl - accounts_bytes is false only for a one-byte or unbounded cap",
          "[operator][replicate]")
{
  CHECK_FALSE(replicate::accounts_bytes({4, 1}));
  CHECK_FALSE(replicate::accounts_bytes({4, std::numeric_limits<std::size_t>::max()}));
  CHECK(replicate::accounts_bytes({4, 2}));
  CHECK(replicate::accounts_bytes(
    {4, static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())}));
}

TEST_CASE("gpu_replicate_impl - a narrower integer count column is widened",
          "[operator][replicate]")
{
  auto data_column = int64_column({5, 6, 7});
  auto counts      = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT8},
                                          3,
                                          cudf::mask_state::UNALLOCATED,
                                          default_stream(),
                                          get_resource_ref(*get_default_gpu_space()));
  std::vector<std::int8_t> const host_counts{3, 1, 1};
  CUDF_CUDA_TRY(cudaMemcpy(counts->mutable_view().data<std::int8_t>(),
                           host_counts.data(),
                           host_counts.size(),
                           cudaMemcpyHostToDevice));
  cudf::table_view const data{{data_column->view()}};
  auto const slices = plan_of(data, counts->view(), {3, unbounded_bytes});
  // The second slice starts at input row 1, so it widens only its own counts.
  REQUIRE(slices.size() == 2);
  CHECK(slices[1].input_begin == 1);
  auto const output = materialize_all(data, counts->view(), slices);
  CHECK(copy_column_to_host<std::int64_t>(output->get_column(0).view()) ==
        std::vector<std::int64_t>{5, 5, 5, 6, 7});
}

TEMPLATE_TEST_CASE("sirius_physical_replicate repeats every column type",
                   "[operator][replicate]",
                   int32_t,
                   int64_t,
                   float,
                   double,
                   int16_t,
                   bool,
                   decimal64_tag,
                   string_tag,
                   timestamp_us_tag,
                   date32_tag)
{
  using Traits = gpu_type_traits<TestType>;
  auto* space  = get_default_gpu_space();
  auto values  = Traits::sample_values();
  values.resize(3, values.back());
  std::vector<std::int64_t> const counts{0, 1, 3};

  std::shared_ptr<cucascade::data_batch> input;
  if constexpr (Traits::is_decimal) {
    input = make_two_column_batch<std::int64_t, typename Traits::type>(
      *space, counts, values, Traits::cudf_type, Traits::scale, cudf::type_id::INT64);
  } else {
    input = make_two_column_batch<std::int64_t, typename Traits::type>(
      *space, counts, values, Traits::cudf_type, std::nullopt);
  }
  // The helper puts the counts first; REPLICATE takes them last.
  auto swapped = cudf::table{sirius::get_cudf_table_view(*input).select({1, 0})}.release();

  fanout op({Traits::logical_type()}, {4, unbounded_bytes});
  auto const outputs = op.run({batch_of(std::move(swapped))});
  REQUIRE(outputs.size() == 1);
  auto const view = sirius::get_cudf_table_view(*outputs[0]);
  REQUIRE(view.num_columns() == 1);
  std::vector<typename Traits::type> expected{values[1], values[2], values[2], values[2]};
  CHECK(copy_column_to_host<typename Traits::type>(view.column(0)) == expected);
}

TEST_CASE("sirius_physical_replicate repeats NULL data values and drops the count column",
          "[operator][replicate]")
{
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(int64_column({1, 2}, std::vector<bool>{true, false}));
  columns.push_back(string_column({"a", "bb"}));
  columns.push_back(int64_column({2, 1}));

  fanout op({duckdb::LogicalType::BIGINT, duckdb::LogicalType::VARCHAR}, {4, unbounded_bytes});
  auto const outputs = op.run({batch_of(std::move(columns))});
  REQUIRE(outputs.size() == 1);
  auto const view = sirius::get_cudf_table_view(*outputs[0]);
  REQUIRE(view.num_columns() == 2);
  CHECK(copy_validity_to_host(view.column(0)) == std::vector<bool>{true, true, false});
  CHECK(copy_column_to_host<std::int64_t>(view.column(0)).front() == 1);
  CHECK(copy_column_to_host<std::string>(view.column(1)) ==
        std::vector<std::string>{"a", "a", "bb"});
}

TEST_CASE("sirius_physical_replicate splits and keeps batches apart", "[operator][replicate]")
{
  fanout op({duckdb::LogicalType::BIGINT}, {4, unbounded_bytes});

  auto make_input = [](std::vector<std::int64_t> values, std::vector<std::int64_t> counts) {
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(int64_column(values));
    columns.push_back(int64_column(counts));
    return batch_of(std::move(columns));
  };
  auto const outputs = op.run({make_input({1, 2}, {5, 4}), make_input({3}, {2})});

  std::vector<std::int64_t> sizes;
  std::vector<std::int64_t> rows;
  for (auto const& batch : outputs) {
    auto const view = sirius::get_cudf_table_view(*batch);
    sizes.push_back(view.num_rows());
    auto const host = copy_column_to_host<std::int64_t>(view.column(0));
    rows.insert(rows.end(), host.begin(), host.end());
  }
  CHECK(sizes == std::vector<std::int64_t>{4, 4, 1, 2});
  CHECK(rows == std::vector<std::int64_t>{1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3});
}

TEST_CASE("sirius_physical_replicate emits one empty batch for an input with no copies",
          "[operator][replicate]")
{
  fanout op({duckdb::LogicalType::VARCHAR}, {4, unbounded_bytes});
  auto const counts = GENERATE(std::vector<std::int64_t>{}, std::vector<std::int64_t>{0, 0});

  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(string_column(std::vector<std::string>(counts.size(), "x")));
  columns.push_back(int64_column(counts));
  auto const outputs = op.run({batch_of(std::move(columns))});
  REQUIRE(outputs.size() == 1);
  auto const view = sirius::get_cudf_table_view(*outputs[0]);
  CHECK(view.num_rows() == 0);
  REQUIRE(view.num_columns() == 1);
  CHECK(view.column(0).type().id() == cudf::type_id::STRING);
}

TEST_CASE("sirius_physical_replicate_plan rejects a bad count, and both operators an empty schema",
          "[operator][replicate]")
{
  fanout op({duckdb::LogicalType::BIGINT}, {4, unbounded_bytes});
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(int64_column({1, 2}));
  columns.push_back(int64_column({1, -3}));
  CHECK_THROWS_AS(op.run({batch_of(std::move(columns))}), sirius::internal_exception);

  CHECK_THROWS_AS(sirius_physical_replicate(logical_types({}), {4, 1}, 0),
                  sirius::internal_exception);
  CHECK_THROWS_AS(sirius_physical_replicate_plan(with_count({}), {4, 1}, 0),
                  sirius::internal_exception);
}

TEST_CASE("sirius_physical_replicate_plan keeps a slice under an eighth of its batch's GPU",
          "[operator][replicate]")
{
  // A GPU of 64 MiB, 90% of it usable. The default GPU space is larger, so a cap read from it
  // would cut fewer slices.
  auto manager = initialize_memory_manager(
    1, {.gpu_bytes = std::size_t{64} << 20, .gpu_reservation_fraction = 0.9});
  auto const* gpu = manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
  REQUIRE(gpu != nullptr);
  auto& space = *const_cast<cucascade::memory::memory_space*>(gpu);
  REQUIRE(space.get_max_memory() > 0);
  auto const gpu_cap = space.get_max_memory() / 8;
  REQUIRE(gpu_cap > (std::size_t{1} << 20));

  // 20,000 copies of one row of 1 KiB of characters plus a 4-byte offset: about 20 MB.
  constexpr std::int64_t copies      = 20'000;
  constexpr std::int64_t row_bytes   = 1024 + 4;
  constexpr std::int64_t total_bytes = copies * row_bytes;
  auto const plan                    = [&](fanout& op) {
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(string_column({std::string(1024, 'x')}, space));
    columns.push_back(int64_column({copies}, {}, space));
    auto const planned = op.plan_sink.execute(
      pipelineable_operator_data(std::vector<batch_ptr>{batch_of(std::move(columns), space)}),
      default_stream());
    auto const& per_batch = dynamic_cast<sirius::op::replicate_plan_data const&>(*planned).slices();
    REQUIRE(per_batch.size() == 1);
    return per_batch.front();
  };
  // Copies of one row are cut at each multiple of the byte cap, so the cap alone fixes the count.
  auto const require_cut_at = [&](std::vector<replicate::slice> const& slices,
                                  std::int64_t max_bytes) {
    REQUIRE(slices.size() == static_cast<std::size_t>((total_bytes - 1) / max_bytes + 1));
    std::int64_t next = 0;
    for (auto const& part : slices) {
      CHECK(part.output_begin == next);
      REQUIRE(part.output_bytes.has_value());
      CHECK(*part.output_bytes - row_bytes < max_bytes);
      next = part.output_end;
    }
    CHECK(next == copies);
  };
  constexpr auto all_rows = std::numeric_limits<cudf::size_type>::max();

  SECTION("a larger cap is lowered to the GPU's share")
  {
    fanout op({duckdb::LogicalType::VARCHAR}, {all_rows, std::size_t{1} << 30});
    require_cut_at(plan(op), static_cast<std::int64_t>(gpu_cap));
    CHECK(op.plan_sink.params_to_string() ==
          " (max_rows=" + std::to_string(all_rows) + ", max_bytes=1073741824)");
  }
  SECTION("a smaller cap is kept")
  {
    fanout op({duckdb::LogicalType::VARCHAR}, {all_rows, std::size_t{1} << 20});
    require_cut_at(plan(op), std::int64_t{1} << 20);
  }
  SECTION("caps without byte accounting are not capped")
  {
    fanout op({duckdb::LogicalType::VARCHAR}, {all_rows, std::numeric_limits<std::size_t>::max()});
    auto const slices = plan(op);
    REQUIRE(slices.size() == 1);
    CHECK(slices.front().output_end == copies);
    CHECK_FALSE(slices.front().output_bytes.has_value());
  }
}

TEST_CASE(
  "sirius_physical_replicate_plan and sirius_physical_replicate reject a batch of the wrong width",
  "[operator][replicate]")
{
  fanout op({duckdb::LogicalType::BIGINT}, {4, unbounded_bytes});
  auto three_columns = [] {
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(int64_column({1, 2}));
    columns.push_back(int64_column({3, 4}));
    columns.push_back(int64_column({1, 1}));
    return batch_of(std::move(columns));
  };
  CHECK_THROWS_AS(op.run({three_columns()}), sirius::internal_exception);
  CHECK_THROWS_AS(
    op.source.execute(replicate_work(three_columns(), copy_slice(0)), default_stream()),
    sirius::internal_exception);
  // REPLICATE only runs on the work items it hands out.
  CHECK_THROWS_AS(
    op.source.execute(pipelineable_operator_data(std::vector<batch_ptr>{one_row_input(1, 1)}),
                      default_stream()),
    sirius::internal_exception);
}

TEST_CASE(
  "gpu_replicate_impl - each slice materialized alone matches its rows of the whole expansion",
  "[operator][replicate]")
{
  auto const caps = GENERATE(replicate::limits{3, unbounded_bytes},
                             replicate::limits{1000, 40},
                             replicate::limits{5, std::numeric_limits<std::size_t>::max()},
                             replicate::limits{std::numeric_limits<cudf::size_type>::max(), 1});
  // One input row takes the planner's one-row path; the other input splits runs across slices.
  auto const one_row = GENERATE(true, false);
  std::vector<std::int64_t> counts{11};
  if (!one_row) {
    std::mt19937 rng(11);
    std::uniform_int_distribution<std::int64_t> count_of(0, 4);
    counts.assign(40, 0);
    for (auto& count : counts) {
      count = count_of(rng);
    }
    counts[7] = 17;
  }
  std::vector<std::int64_t> values(counts.size());
  std::vector<std::int64_t> expected;
  for (std::size_t i = 0; i < counts.size(); ++i) {
    values[i] = static_cast<std::int64_t>(i) * 3 + 1;
    expected.insert(expected.end(), counts[i], values[i]);
  }
  auto value_column  = int64_column(values);
  auto counts_column = int64_column(counts);
  cudf::table_view const data{{value_column->view()}};

  auto const slices = plan_of(data, counts_column->view(), caps);
  require_exact_tiling(slices, counts, row_bytes_of(data), caps);
  for (auto const& part : slices) {
    auto const output = materialize_one(data, counts_column->view(), part);
    CHECK(copy_column_to_host<std::int64_t>(output->get_column(0).view()) ==
          std::vector<std::int64_t>(expected.begin() + part.output_begin,
                                    expected.begin() + part.output_end));
  }
}

TEST_CASE(
  "sirius_physical_replicate hands out each batch's slices in order and keeps the batch until its "
  "last claim",
  "[operator][replicate]")
{
  fanout op({duckdb::LogicalType::BIGINT}, {4, unbounded_bytes});
  auto const b0 = one_row_input(10, 3);
  auto const b1 = one_row_input(20, 1);
  auto const b2 = one_row_input(30, 0);
  replicate_access::enqueue(op.source, b0, {copy_slice(0), copy_slice(1), copy_slice(2)});
  replicate_access::enqueue(op.source, b1, {copy_slice(0)});
  replicate_access::enqueue(op.source, b2, {});
  REQUIRE(op.source.get_next_task_hint().has_value());
  CHECK(op.source.get_next_task_hint()->hint == sirius::op::TaskCreationHint::READY);

  std::vector<std::pair<std::uint64_t, std::optional<std::int64_t>>> claims;
  std::vector<std::size_t> queued;
  while (auto work = op.source.get_next_task_input_data()) {
    auto const& item = dynamic_cast<replicate_work const&>(*work);
    REQUIRE(item.get_data_batches().size() == 1);
    claims.emplace_back(item.get_data_batches().front()->get_batch_id(),
                        item.part() ? std::optional{item.part()->output_begin} : std::nullopt);
    queued.push_back(op.repo.total_size());
  }
  using claim = std::pair<std::uint64_t, std::optional<std::int64_t>>;
  CHECK(claims == std::vector<claim>{{b0->get_batch_id(), 0},
                                     {b0->get_batch_id(), 1},
                                     {b0->get_batch_id(), 2},
                                     {b1->get_batch_id(), 0},
                                     {b2->get_batch_id(), std::nullopt}});
  CHECK(queued == std::vector<std::size_t>{3, 3, 2, 1, 0});
  CHECK(op.source.all_ports_empty());
  CHECK_FALSE(op.source.get_next_task_hint().has_value());

  // A batch that bypassed enqueue has no slices; claiming it fails instead of stalling the port.
  op.repo.add_data_batch(one_row_input(40, 1));
  CHECK_THROWS_AS(op.source.get_next_task_input_data(), sirius::internal_exception);
}

TEST_CASE("sirius_physical_replicate concurrent claims hand out each slice once",
          "[operator][replicate]")
{
  constexpr std::size_t batch_count      = 10;
  constexpr std::size_t slices_per_batch = 100;
  fanout op({duckdb::LogicalType::BIGINT}, {4, unbounded_bytes});
  std::map<std::uint64_t, std::size_t> slice_counts;
  for (std::size_t b = 0; b < batch_count; ++b) {
    std::vector<replicate::slice> slices;
    for (std::size_t i = 0; i < slices_per_batch; ++i) {
      slices.push_back(copy_slice(static_cast<std::int64_t>(i)));
    }
    auto batch = one_row_input(static_cast<std::int64_t>(b), std::int64_t{slices_per_batch});
    slice_counts[batch->get_batch_id()] = 0;
    replicate_access::enqueue(op.source, std::move(batch), std::move(slices));
  }

  std::mutex claimed_mutex;
  std::map<std::pair<std::uint64_t, std::int64_t>, int> claimed;
  std::vector<std::thread> threads;
  for (int t = 0; t < 8; ++t) {
    threads.emplace_back([&] {
      while (auto work = op.source.get_next_task_input_data()) {
        auto const& item = dynamic_cast<replicate_work const&>(*work);
        std::lock_guard<std::mutex> guard(claimed_mutex);
        ++claimed[{item.get_data_batches().front()->get_batch_id(), item.part()->output_begin}];
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  CHECK(claimed.size() == batch_count * slices_per_batch);
  CHECK(std::ranges::all_of(claimed, [](auto const& entry) { return entry.second == 1; }));
  for (auto const& [key, _] : claimed) {
    ++slice_counts[key.first];
  }
  CHECK(std::ranges::all_of(slice_counts,
                            [](auto const& entry) { return entry.second == slices_per_batch; }));
  CHECK(op.repo.total_size() == 0);
}

TEST_CASE("sirius_physical_replicate reruns the same slice after a retry", "[operator][replicate]")
{
  fanout op({duckdb::LogicalType::BIGINT}, {4, unbounded_bytes});
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(int64_column({1, 2}));
  columns.push_back(int64_column({6, 3}));
  op.plan_and_queue({batch_of(std::move(columns))});

  auto first = op.source.get_next_task_input_data();
  REQUIRE(first);
  auto rows_of = [&](sirius::op::operator_data const& work) {
    auto const output = op.source.execute(work, default_stream());
    auto const& batch =
      dynamic_cast<pipelineable_operator_data const&>(*output).get_data_batches().front();
    return copy_column_to_host<std::int64_t>(sirius::get_cudf_table_view(*batch).column(0));
  };
  auto const once = rows_of(*first);
  // The executor retries a task with the same input after dropping its read locks.
  dynamic_cast<pipelineable_operator_data&>(*first).remove_read_only_lock();
  CHECK(rows_of(*first) == once);
  CHECK(once == std::vector<std::int64_t>{1, 1, 1, 1});

  // The retry did not move the cursor: the remaining slices follow in order.
  std::vector<std::int64_t> rest;
  for (auto const& batch : op.drain()) {
    auto const host =
      copy_column_to_host<std::int64_t>(sirius::get_cudf_table_view(*batch).column(0));
    rest.insert(rest.end(), host.begin(), host.end());
  }
  CHECK(rest == std::vector<std::int64_t>{1, 1, 2, 2, 2});
}

TEST_CASE("sirius_physical_replicate claims slices while batches are still being queued",
          "[operator][replicate]")
{
  constexpr std::size_t batch_count      = 50;
  constexpr std::size_t slices_per_batch = 20;
  fanout op({duckdb::LogicalType::BIGINT}, {4, unbounded_bytes});
  std::vector<batch_ptr> inputs;
  for (std::size_t b = 0; b < batch_count; ++b) {
    inputs.push_back(one_row_input(static_cast<std::int64_t>(b), std::int64_t{slices_per_batch}));
  }

  std::atomic<bool> producer_done{false};
  std::mutex mutex;
  std::vector<std::exception_ptr> errors;
  std::map<std::pair<std::uint64_t, std::int64_t>, int> claimed;
  auto record_error = [&] {
    std::lock_guard<std::mutex> guard(mutex);
    errors.push_back(std::current_exception());
  };
  std::vector<std::thread> threads;
  threads.emplace_back([&] {
    try {
      for (auto const& batch : inputs) {
        std::vector<replicate::slice> slices;
        for (std::size_t i = 0; i < slices_per_batch; ++i) {
          slices.push_back(copy_slice(static_cast<std::int64_t>(i)));
        }
        replicate_access::enqueue(op.source, batch, std::move(slices));
      }
    } catch (...) {
      record_error();
    }
    producer_done.store(true, std::memory_order_release);
  });
  for (int t = 0; t < 8; ++t) {
    threads.emplace_back([&] {
      try {
        for (;;) {
          // Read the flag first: a null claim after the producer finished means the queue is
          // drained.
          bool const done = producer_done.load(std::memory_order_acquire);
          if (auto work = op.source.get_next_task_input_data()) {
            auto const& item = dynamic_cast<replicate_work const&>(*work);
            std::lock_guard<std::mutex> guard(mutex);
            ++claimed[{item.get_data_batches().front()->get_batch_id(), item.part()->output_begin}];
          } else if (done) {
            return;
          } else {
            std::this_thread::yield();
          }
        }
      } catch (...) {
        record_error();
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  for (auto const& error : errors) {
    CHECK_NOTHROW(std::rethrow_exception(error));
  }
  CHECK(claimed.size() == batch_count * slices_per_batch);
  CHECK(std::ranges::all_of(claimed, [](auto const& entry) { return entry.second == 1; }));
  for (auto const& batch : inputs) {
    for (std::size_t i = 0; i < slices_per_batch; ++i) {
      CHECK(claimed.contains({batch->get_batch_id(), static_cast<std::int64_t>(i)}));
    }
  }
  CHECK(op.repo.total_size() == 0);
}

TEST_CASE("sirius_physical_replicate_plan sink refuses a next port that is not one REPLICATE",
          "[operator][replicate]")
{
  auto const caps = replicate::limits{4, unbounded_bytes};
  sirius_physical_replicate_plan plan_sink(with_count({duckdb::LogicalType::BIGINT}), caps, 0);
  sirius::op::replicate_plan_data const planned({one_row_input(1, 1)}, {{copy_slice(0)}});

  SECTION("no next port")
  {
    CHECK_THROWS_AS(plan_sink.sink(planned, default_stream()), sirius::internal_exception);
  }
  SECTION("a next port on another operator type")
  {
    sirius_physical_replicate_plan other(with_count({duckdb::LogicalType::BIGINT}), caps, 0);
    plan_sink.add_next_port_after_sink({&other, "default", {}});
    CHECK_THROWS_AS(plan_sink.sink(planned, default_stream()), sirius::internal_exception);
  }
  SECTION("two REPLICATE next ports")
  {
    fanout first({duckdb::LogicalType::BIGINT}, caps);
    fanout second({duckdb::LogicalType::BIGINT}, caps);
    plan_sink.add_next_port_after_sink({&first.source, "default", {}});
    plan_sink.add_next_port_after_sink({&second.source, "default", {}});
    CHECK_THROWS_AS(plan_sink.sink(planned, default_stream()), sirius::internal_exception);
    CHECK(first.repo.total_size() == 0);
    CHECK(second.repo.total_size() == 0);
  }
  SECTION("output that is not a replicate_plan_data")
  {
    fanout op({duckdb::LogicalType::BIGINT}, caps);
    CHECK_THROWS_AS(
      op.plan_sink.sink(pipelineable_operator_data(std::vector<batch_ptr>{one_row_input(1, 1)}),
                        default_stream()),
      sirius::internal_exception);
    CHECK(op.repo.total_size() == 0);
  }
}

TEST_CASE("sirius_physical_replicate enqueue leaves no queued entry when the push fails",
          "[operator][replicate]")
{
  fanout op({duckdb::LogicalType::BIGINT}, {4, unbounded_bytes});
  // A positioned batch makes the port ORDERED, which refuses the plain push inside enqueue.
  auto const positioned = one_row_input(1, 1);
  op.repo.add_data_batch_at_position(positioned, 0);
  CHECK_THROWS_AS(replicate_access::enqueue(op.source, one_row_input(2, 1), {copy_slice(0)}),
                  cucascade::repository_ordering_error);
  REQUIRE(op.repo.pop_data_batch_by_id(positioned->get_batch_id()) != nullptr);

  // A leftover entry would name a batch the port does not hold, and the claim would throw.
  CHECK(op.source.get_next_task_input_data() == nullptr);
  CHECK(op.source.all_ports_empty());
}

TEST_CASE(
  "replicate_work keeps its slice through late materialization and sizes the reservation from the "
  "slice",
  "[operator][replicate]")
{
  // Ten copies of each of 50 rows; output rows [100, 200) copy input rows [10, 20).
  auto ten_copies = [] {
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(int64_column(std::vector<std::int64_t>(50, 5)));
    columns.push_back(int64_column(std::vector<std::int64_t>(50, 10)));
    return batch_of(std::move(columns));
  };
  auto const input = ten_copies();
  replicate::slice part{.output_begin  = 100,
                        .output_end    = 200,
                        .input_begin   = 10,
                        .input_end     = 20,
                        .prefix_before = 100,
                        .output_bytes  = 800};
  replicate_work const work(input, part);
  // 800 output bytes, a 4-byte gather map entry for each of 100 output rows, and an 8-byte prefix
  // entry for each of 10 input rows.
  CHECK(work.get_estimated_size_in_bytes() == 1280);

  auto const replacement = work.with_batches_preserving_rows({ten_copies()});
  auto const* kept       = dynamic_cast<replicate_work const*>(replacement.get());
  REQUIRE(kept != nullptr);
  REQUIRE(kept->part().has_value());
  CHECK(kept->part()->output_begin == 100);
  CHECK(kept->part()->output_end == 200);
  CHECK(kept->original_batch_ids() == work.original_batch_ids());

  // Without a byte estimate the input batch stands in for the output bytes.
  part.output_bytes = std::nullopt;
  replicate_work const unsized(input, part);
  CHECK(unsized.get_estimated_size_in_bytes() ==
        pipelineable_operator_data(std::vector<batch_ptr>{input}).get_estimated_size_in_bytes() +
          480);
}
