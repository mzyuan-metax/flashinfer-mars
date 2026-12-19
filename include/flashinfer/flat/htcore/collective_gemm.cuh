/*
 * Copyright (c) 2026 by Mars Integrated Circuits (Shanghai) Co., Ltd.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 */
#pragma once

#include <cute/algorithm/clear.hpp>
#include <cute/algorithm/copy.hpp>
#include <cute/algorithm/gemm.hpp>
#include <cute/tensor.hpp>
#include <type_traits>

#include "flashinfer/flat/htcore/gdn_prefill_kernel_traits.cuh"
#include "flashinfer/vec_dtypes.cuh"

namespace flat::htcore {

using flashinfer::fma_f32x2;
using flashinfer::vec_cast;

/*
 * CuTe-composed GEMM used by the prepare stage.
 *
 * Eight wave64 groups form a 4x2 tiled MMA covering 64x32 output panels. The
 * K=32 atom consumes one 128-bit A/B fragment per thread and lowers to two
 * native 16x16x16 MMA instructions. Row-major right operands use the HTCore
 * 4x16 transpose-load atom to form the MMA B fragment.
 */
template <typename KernelTraits, typename Barrier = BarrierPolicy>
struct CollectiveCuteGemm {
  using Element = typename KernelTraits::Element;
  using MmaPolicyType = typename KernelTraits::MmaPolicyType;
  using TiledMma = typename KernelTraits::TiledMma;
  using CopyAtom64 = typename KernelTraits::SmemCopyAtom64;
  using CopyAtom128 = typename KernelTraits::SmemCopyAtom128;
  using LdsTransAtom = typename KernelTraits::LdsTransAtom;

  struct IdentityEpilogue {
    CUTE_DEVICE float operator()(int, int, float value) const { return value; }
  };

  template <typename TensorA, typename TensorB, typename TensorC>
  CUTE_DEVICE void compute(TensorA&& matrix_a, TensorB&& matrix_b, TensorC&& matrix_c) const {
    using LayoutB = typename std::remove_reference_t<TensorB>::layout_type;
    auto matrix_b_operand = cute::make_tensor(
        matrix_b.data(),
        cute::make_layout(
            cute::make_shape(cute::shape<1>(LayoutB{}), cute::shape<0>(LayoutB{})),
            cute::make_stride(cute::stride<1>(LayoutB{}), cute::stride<0>(LayoutB{}))));
    compute_impl<false, true, false, false, false, false, LdsTransAtom>(
        matrix_a, matrix_b_operand, matrix_c, IdentityEpilogue{}, 0, -1);
  }

  template <typename TensorA, typename TensorB>
  CUTE_DEVICE void compute_and_store_global(TensorA&& matrix_a, TensorB&& matrix_b, Element* output,
                                            int64_t output_row_stride, int valid_rows) const {
    using LayoutB = typename std::remove_reference_t<TensorB>::layout_type;
    auto matrix_b_operand = cute::make_tensor(
        matrix_b.data(),
        cute::make_layout(
            cute::make_shape(cute::shape<1>(LayoutB{}), cute::shape<0>(LayoutB{})),
            cute::make_stride(cute::stride<1>(LayoutB{}), cute::stride<0>(LayoutB{}))));
    compute_impl<false, true, false, false, false, true, LdsTransAtom>(
        matrix_a, matrix_b_operand, output, IdentityEpilogue{}, output_row_stride, valid_rows);
  }

  template <typename TensorA, typename TensorBOperand, typename TensorC>
  CUTE_DEVICE void compute_with_transposed_rhs(TensorA&& matrix_a,
                                               TensorBOperand&& matrix_b_operand,
                                               TensorC&& matrix_c) const {
    compute_impl<false, true, false, true, true, false, LdsTransAtom>(
        matrix_a, matrix_b_operand, matrix_c, IdentityEpilogue{}, 0, -1);
  }

  template <typename TensorA, typename TensorBOperand>
  CUTE_DEVICE void compute_with_transposed_rhs_and_store_global(TensorA&& matrix_a,
                                                                TensorBOperand&& matrix_b_operand,
                                                                Element* output,
                                                                int64_t output_row_stride) const {
    compute_impl<false, true, false, true, true, true, LdsTransAtom>(
        matrix_a, matrix_b_operand, output, IdentityEpilogue{}, output_row_stride, -1);
  }

  template <typename TensorA, typename TensorC, typename Epilogue>
  CUTE_DEVICE void compute_gram_lower_triangular(TensorA&& matrix_a, TensorC&& matrix_c,
                                                 Epilogue epilogue) const {
    compute_impl<true, false, true, true, false, false, CopyAtom128>(matrix_a, matrix_a, matrix_c,
                                                                     epilogue, 0, -1);
  }

 private:
  CUTE_DEVICE static int key_pair_exchange_offset(int row, int column) {
    return row % 8 >= 4 ? ((column & 8) != 0 ? -8 : 8) : 0;
  }

  template <typename Tensor>
  CUTE_DEVICE static auto flatten_copy_tensor(Tensor tensor) {
    auto flattened = cute::flatten(tensor);
    return cute::group_modes<1, cute::rank(flattened)>(flattened);
  }

  template <bool transposed, typename TiledCopy, typename SourceTensor, typename DestinationTensor,
            typename CoordinateTensor>
  CUTE_DEVICE static void copy_pair_exchanged(TiledCopy tiled_copy, SourceTensor source,
                                              DestinationTensor destination,
                                              CoordinateTensor coordinates) {
    // An LDS_TRANS slice contains two 64-bit copy atoms covering different
    // four-row groups, so each atom needs its own physical-address correction.
    auto source_group = flatten_copy_tensor(source);
    auto destination_group = flatten_copy_tensor(destination);
    auto coordinate_group = flatten_copy_tensor(coordinates);
    CUTE_STATIC_ASSERT_V(cute::size(source_group) == cute::size(destination_group));
    CUTE_STATIC_ASSERT_V(cute::size(source_group) == cute::size(coordinate_group));
#pragma unroll
    for (int copy_idx = 0; copy_idx < cute::size<1>(source_group); ++copy_idx) {
      const auto coordinate = coordinate_group(cute::_0{}, copy_idx);
      const int row = int(cute::get<transposed ? 1 : 0>(coordinate));
      const int column = int(cute::get<transposed ? 0 : 1>(coordinate));
      const int offset = key_pair_exchange_offset(row, column);
      auto source_atom = source_group(cute::_, copy_idx);
      auto corrected_source = cute::make_tensor(source_atom.data() + offset, source_atom.layout());
      cute::copy(tiled_copy, corrected_source, destination_group(cute::_, copy_idx));
    }
  }

  template <bool lower_triangular, bool lhs_lower_triangular, bool pair_exchange_a,
            bool pair_exchange_b, bool transposed_b, bool store_global, typename CopyAtomB,
            typename TensorA, typename TensorBOperand, typename TensorC, typename Epilogue>
  CUTE_DEVICE void compute_impl(TensorA&& matrix_a, TensorBOperand&& matrix_b_operand,
                                TensorC&& matrix_c, Epilogue epilogue, int64_t output_row_stride,
                                int valid_rows) const {
    using LayoutA = typename std::remove_reference_t<TensorA>::layout_type;
    using LayoutB = typename std::remove_reference_t<TensorBOperand>::layout_type;
    constexpr int kM = cute::size<0>(LayoutA{});
    constexpr int kN = cute::size<0>(LayoutB{});
    constexpr int kK = cute::size<1>(LayoutA{});
    static_assert(kM == 64 && kN % 32 == 0 && kK % 32 == 0);
    static_assert(cute::size<1>(LayoutB{}) == kK);
    static_assert(MmaPolicyType::kThreads == 64);
    if constexpr (!store_global) {
      using LayoutC = typename std::remove_reference_t<TensorC>::layout_type;
      static_assert(cute::size<0>(LayoutC{}) == kM);
      static_assert(cute::size<1>(LayoutC{}) == kN);
    }

    TiledMma tiled_mma;
    const int thread_idx = int(threadIdx.x);
    const int wave = thread_idx / MmaPolicyType::kThreads;
    const int lane = thread_idx % MmaPolicyType::kThreads;
    auto thread_mma = tiled_mma.get_thread_slice(thread_idx);
    auto tiled_copy_a = cute::make_tiled_copy_A(CopyAtom128{}, tiled_mma);
    auto tiled_copy_b = cute::make_tiled_copy_B(CopyAtomB{}, tiled_mma);
    auto tiled_copy_c = cute::make_tiled_copy_C(CopyAtom64{}, tiled_mma);
    auto thread_copy_a = tiled_copy_a.get_thread_slice(thread_idx);
    auto thread_copy_b = tiled_copy_b.get_thread_slice(thread_idx);
    auto thread_copy_c = tiled_copy_c.get_thread_slice(thread_idx);

    auto fragment_a = thread_mma.partition_fragment_A(matrix_a);
    auto source_a = thread_copy_a.partition_S(matrix_a);
    auto destination_a = thread_copy_a.retile_D(fragment_a);
    auto identity_a = cute::make_identity_tensor(cute::Shape<cute::Int<kM>, cute::Int<kK>>{});
    auto coordinates_a = thread_copy_a.partition_S(identity_a);
    CUTE_STATIC_ASSERT_V(cute::size<1>(fragment_a) == cute::Int<1>{});
    CUTE_STATIC_ASSERT_V(cute::size<2>(fragment_a) == cute::Int<kK / 32>{});
    const int row_tile = wave % 4;
#pragma unroll
    for (int inner_tile = 0; inner_tile < kK / 32; ++inner_tile) {
      if (!lhs_lower_triangular || inner_tile <= row_tile / 2) {
        auto source_a_tile = source_a(cute::_, cute::_, inner_tile);
        if constexpr (pair_exchange_a) {
          copy_pair_exchanged<false>(tiled_copy_a, source_a_tile,
                                     destination_a(cute::_, cute::_, inner_tile),
                                     coordinates_a(cute::_, cute::_, inner_tile));
        } else {
          cute::copy(tiled_copy_a, source_a_tile, destination_a(cute::_, cute::_, inner_tile));
        }
      }
    }

#pragma unroll
    for (int column_panel = 0; column_panel < kN / 32; ++column_panel) {
      auto matrix_b_panel =
          cute::local_tile(matrix_b_operand, cute::make_tile(cute::_32{}, cute::Int<kK>{}),
                           cute::make_coord(column_panel, cute::_0{}));
      auto fragment_b = thread_mma.partition_fragment_B(matrix_b_panel);
      auto source_b = thread_copy_b.partition_S(matrix_b_panel);
      auto destination_b = thread_copy_b.retile_D(fragment_b);
      auto identity_b = cute::make_identity_tensor(cute::Shape<cute::_32, cute::Int<kK>>{});
      auto coordinates_b = thread_copy_b.partition_S(identity_b);
      CUTE_STATIC_ASSERT_V(cute::size<1>(fragment_b) == cute::Int<1>{});
      CUTE_STATIC_ASSERT_V(cute::size<2>(fragment_b) == cute::Int<kK / 32>{});
      auto accumulator = cute::partition_fragment_C(tiled_mma, cute::Shape<cute::_64, cute::_32>{});
      cute::clear(accumulator);
      const int column_tile = column_panel * 2 + wave / 4;
      const bool active_tile = !lower_triangular || row_tile >= column_tile;
      if (active_tile) {
#pragma unroll
        for (int inner_tile = 0; inner_tile < kK / 32; ++inner_tile) {
          if (!lhs_lower_triangular || inner_tile <= row_tile / 2) {
            auto source_b_tile = source_b(cute::_, cute::_, inner_tile);
            if constexpr (pair_exchange_b) {
              copy_pair_exchanged<transposed_b>(tiled_copy_b, source_b_tile,
                                                destination_b(cute::_, cute::_, inner_tile),
                                                coordinates_b(cute::_, cute::_, inner_tile));
            } else {
              cute::copy(tiled_copy_b, source_b_tile, destination_b(cute::_, cute::_, inner_tile));
            }
            cute::gemm(tiled_mma, fragment_a(cute::_, cute::_, inner_tile),
                       fragment_b(cute::_, cute::_, inner_tile), accumulator);
          }
        }
      }

      CUTE_STATIC_ASSERT_V(cute::size(accumulator) == cute::Int<4>{});
      auto output_fragment = cute::make_tensor_like<Element>(accumulator);
#pragma unroll
      for (int value = 0; value < 4; ++value) {
        const int row = row_tile * 16 + lane % 16;
        const int column = column_tile * 16 + lane / 16 * 4 + value;
        auto result = epilogue(row, column, accumulator(value));
        vec_cast<Element, decltype(result)>::template cast<1>(&output_fragment(value), &result);
      }
      if constexpr (store_global) {
        const int row = row_tile * 16 + lane % 16;
        const int column = column_tile * 16 + lane / 16 * 4;
        if (valid_rows < 0 || row < valid_rows) {
          auto source_c = cute::make_tensor<Element>(cute::Shape<cute::_4>{});
#pragma unroll
          for (int value = 0; value < 4; ++value) {
            source_c(value) = output_fragment(value);
          }
          auto destination_c = cute::make_tensor(
              cute::make_gmem_ptr(matrix_c + int64_t(row) * output_row_stride + column),
              cute::Layout<cute::Shape<cute::_4>>{});
          cute::copy(CopyAtom64{}, source_c, destination_c);
        }
      } else {
        auto block_c = cute::local_tile(matrix_c, cute::make_tile(cute::_64{}, cute::_32{}),
                                        cute::make_coord(cute::_0{}, column_panel));
        auto source_c = thread_copy_c.retile_S(output_fragment);
        auto destination_c = thread_copy_c.partition_D(block_c);
        cute::copy(tiled_copy_c, source_c, destination_c);
      }
    }
    if constexpr (!store_global) {
      Barrier::sync();
    }
  }
};

/*
 * CuTe GEMMs used by the cross-chunk state recurrence.
 *
 * The increment MMA owns the persistent fp32 state fragment. BV32 bridges
 * its different C/B wave ownership through BSM. BV64 aligns the two wave
 * layouts and converts one K16 C slice directly into a projection B operand.
 */
template <typename KernelTraits>
struct CollectiveStateGemm {
  using Element = typename KernelTraits::Element;
  using MmaElement = typename KernelTraits::MmaElement;
  using ProjectionTiledMma = typename KernelTraits::ProjectionTiledMma;
  using IncrementTiledMma = typename KernelTraits::IncrementTiledMma;
  using CopyAtom64 = typename KernelTraits::SmemCopyAtom64;
  using CopyAtom128 = typename KernelTraits::SmemCopyAtom128;
  using StateCopyAtom128 = typename KernelTraits::StateCopyAtom128;
  using LdsTransAtom = typename KernelTraits::LdsTransAtom;

  template <typename StateFragmentSlice>
  CUTE_DEVICE void restore_state_fragment_order(StateFragmentSlice&& state_fragment_slice) const {
    CUTE_STATIC_ASSERT_V(cute::size(state_fragment_slice) == cute::Int<8>{});
    const int lane = int(threadIdx.x) % KernelTraits::kThreadsPerWave;
    if (lane & 8) {
#pragma unroll
      for (int element = 0; element < 4; ++element) {
        MmaElement temporary = state_fragment_slice(element);
        state_fragment_slice(element) = state_fragment_slice(element + 4);
        state_fragment_slice(element + 4) = temporary;
      }
    }
  }

  CUTE_DEVICE auto make_state_fragment() const {
    IncrementTiledMma tiled_mma;
    return cute::partition_fragment_C(
        tiled_mma,
        cute::Shape<cute::Int<KernelTraits::kValueTile>, cute::Int<KernelTraits::kHeadSize>>{});
  }

  template <typename StateFragment, typename TensorState>
  CUTE_DEVICE void load_state(StateFragment& state_fragment, TensorState&& state_tensor) const {
    constexpr int kMmaTilesM = KernelTraits::kValueTile / 16;
    constexpr int kMmaTilesN = KernelTraits::kNumWaves / kMmaTilesM;
    const int wave = int(threadIdx.x) / KernelTraits::kThreadsPerWave;
    const int lane = int(threadIdx.x) % KernelTraits::kThreadsPerWave;
    const int row = (wave % kMmaTilesM) * 16 + lane % 16;
    const int column_tile = wave / kMmaTilesM;
#pragma unroll
    for (int column_panel = 0; column_panel < cute::size(state_fragment) / 4; ++column_panel) {
      const int column = (column_panel * kMmaTilesN + column_tile) * 16 + lane / 16 * 4;
      auto source = cute::make_tensor(cute::make_gmem_ptr(&state_tensor(row, column)),
                                      cute::Layout<cute::Shape<cute::_4>>{});
      auto destination = cute::make_tensor<float>(cute::Shape<cute::_4>{});
      cute::copy(StateCopyAtom128{}, source, destination);
#pragma unroll
      for (int value = 0; value < 4; ++value) {
        state_fragment(column_panel * 4 + value) = destination(value);
      }
    }
  }

  template <typename StateFragment, typename TensorState>
  CUTE_DEVICE void store_state(const StateFragment& state_fragment,
                               TensorState&& state_tensor) const {
    constexpr int kMmaTilesM = KernelTraits::kValueTile / 16;
    constexpr int kMmaTilesN = KernelTraits::kNumWaves / kMmaTilesM;
    const int wave = int(threadIdx.x) / KernelTraits::kThreadsPerWave;
    const int lane = int(threadIdx.x) % KernelTraits::kThreadsPerWave;
    const int row = (wave % kMmaTilesM) * 16 + lane % 16;
    const int column_tile = wave / kMmaTilesM;
#pragma unroll
    for (int column_panel = 0; column_panel < cute::size(state_fragment) / 4; ++column_panel) {
      const int column = (column_panel * kMmaTilesN + column_tile) * 16 + lane / 16 * 4;
      auto source = cute::make_tensor<float>(cute::Shape<cute::_4>{});
#pragma unroll
      for (int value = 0; value < 4; ++value) {
        source(value) = state_fragment(column_panel * 4 + value);
      }
      auto destination = cute::make_tensor(cute::make_gmem_ptr(&state_tensor(row, column)),
                                           cute::Layout<cute::Shape<cute::_4>>{});
      cute::copy(StateCopyAtom128{}, source, destination);
    }
  }

  template <typename StateFragment, typename TensorState, typename TensorHistory>
  CUTE_DEVICE void stage_state(const StateFragment& state_fragment, TensorState&& state_tensor,
                               TensorHistory&& history_tensor) const {
    constexpr int kMmaTilesM = KernelTraits::kValueTile / 16;
    constexpr int kMmaTilesN = KernelTraits::kNumWaves / kMmaTilesM;
    const int wave = int(threadIdx.x) / KernelTraits::kThreadsPerWave;
    const int lane = int(threadIdx.x) % KernelTraits::kThreadsPerWave;
    const int row = (wave % kMmaTilesM) * 16 + lane % 16;
    const int column_tile = wave / kMmaTilesM;
#pragma unroll
    for (int column_panel = 0; column_panel < cute::size(state_fragment) / 4; ++column_panel) {
      const int column = (column_panel * kMmaTilesN + column_tile) * 16 + lane / 16 * 4;
      int state_column = column;
      if (lane & 8) {
        // A pair of sts_b64 lanes forms one 128-bit 333 unit. The second eight
        // lanes in every 16-lane group exchange the two 64-bit destinations.
        state_column ^= 4;
      }
      auto source = cute::make_tensor<Element>(cute::Shape<cute::_4>{});
      alignas(8) float values[4];
#pragma unroll
      for (int value = 0; value < 4; ++value) {
        values[value] = state_fragment(column_panel * 4 + value);
      }
      vec_cast<Element, float>::template cast<4>(&source(0), values);
      auto state_destination =
          cute::make_tensor(cute::make_smem_ptr(&state_tensor(row, state_column)),
                            cute::Layout<cute::Shape<cute::_4>>{});
      auto history_destination = cute::make_tensor(
          cute::make_gmem_ptr(&history_tensor(row, column)), cute::Layout<cute::Shape<cute::_4>>{});
      cute::copy(CopyAtom64{}, source, state_destination);
      cute::copy(CopyAtom64{}, source, history_destination);
    }
  }

  template <typename TensorW, typename TensorState>
  CUTE_DEVICE auto compute_projection(TensorW&& matrix_w, TensorState&& matrix_state) const {
    ProjectionTiledMma tiled_mma;
    auto thread_mma = tiled_mma.get_thread_slice(int(threadIdx.x));
    auto tiled_copy_a = cute::make_tiled_copy_A(CopyAtom128{}, tiled_mma);
    auto tiled_copy_b = cute::make_tiled_copy_B(CopyAtom128{}, tiled_mma);
    auto thread_copy_a = tiled_copy_a.get_thread_slice(int(threadIdx.x));
    auto thread_copy_b = tiled_copy_b.get_thread_slice(int(threadIdx.x));

    // Derive register ownership from logical no-swizzle matrices while source
    // partitions retain W's and state's physical 333 BSM addresses.
    auto matrix_w_no_swizzle =
        cute::make_tensor(matrix_w.data(), typename KernelTraits::WNoSwizzleSmemLayout{});
    auto matrix_state_no_swizzle =
        cute::make_tensor(matrix_state.data(), typename KernelTraits::StateNoSwizzleSmemLayout{});
    auto fragment_a = thread_mma.partition_fragment_A(matrix_w_no_swizzle);
    auto fragment_b = thread_mma.partition_fragment_B(matrix_state_no_swizzle);
    auto source_a = thread_copy_a.partition_S(matrix_w);
    auto source_b = thread_copy_b.partition_S(matrix_state);
    auto destination_a = thread_copy_a.retile_D(fragment_a);
    auto destination_b = thread_copy_b.retile_D(fragment_b);
    auto accumulator = cute::partition_fragment_C(
        tiled_mma,
        cute::Shape<cute::Int<KernelTraits::kChunkSize>, cute::Int<KernelTraits::kValueTile>>{});
    cute::clear(accumulator);

    CUTE_STATIC_ASSERT_V(cute::size<1>(fragment_a) == cute::size<1>(accumulator));
    CUTE_STATIC_ASSERT_V(cute::size<1>(fragment_b) == cute::size<2>(accumulator));
    CUTE_STATIC_ASSERT_V(cute::size<2>(fragment_a) == cute::size<2>(fragment_b));
    // One lds_b128 supplies exactly eight fp16/bf16 values. The half exchange
    // below must be revisited if the MMA or copy shape changes this slice.
    CUTE_STATIC_ASSERT_V(cute::size<0>(fragment_b) == cute::Int<8>{});
    CUTE_STATIC_ASSERT_V(cute::size<1>(source_a) == cute::size<1>(destination_a));
    CUTE_STATIC_ASSERT_V(cute::size<1>(source_b) == cute::size<1>(destination_b));
    // projection[64, value_tile] = W[64, 128] * state^T[128, value_tile].
#pragma unroll
    for (int inner_tile = 0; inner_tile < cute::size<2>(fragment_a); ++inner_tile) {
      cute::copy(tiled_copy_a, source_a(cute::_, cute::_, inner_tile),
                 destination_a(cute::_, cute::_, inner_tile));
      cute::copy(tiled_copy_b, source_b(cute::_, cute::_, inner_tile),
                 destination_b(cute::_, cute::_, inner_tile));
#pragma unroll
      for (int column_panel = 0; column_panel < cute::size<1>(fragment_b); ++column_panel) {
        auto state_fragment_slice = fragment_b(cute::_, column_panel, inner_tile);
        restore_state_fragment_order(state_fragment_slice);
      }
      cute::gemm(tiled_mma, fragment_a(cute::_, cute::_, inner_tile),
                 fragment_b(cute::_, cute::_, inner_tile), accumulator);
    }
    return accumulator;
  }

  template <typename TensorW, typename StateFragment, typename TensorHistory>
  CUTE_DEVICE auto project_state(TensorW&& matrix_w, const StateFragment& state_fragment,
                                 TensorHistory&& history_tensor) const {
    static_assert(KernelTraits::kDirectStateProjection);
    ProjectionTiledMma tiled_mma;
    auto thread_mma = tiled_mma.get_thread_slice(int(threadIdx.x));
    auto tiled_copy_a = cute::make_tiled_copy_A(CopyAtom64{}, tiled_mma);
    auto thread_copy_a = tiled_copy_a.get_thread_slice(int(threadIdx.x));
    auto matrix_w_no_swizzle =
        cute::make_tensor(matrix_w.data(), typename KernelTraits::WNoSwizzleSmemLayout{});
    auto fragment_a = thread_mma.partition_fragment_A(matrix_w_no_swizzle);
    auto source_a = thread_copy_a.partition_S(matrix_w);
    auto destination_a = thread_copy_a.retile_D(fragment_a);
    // Keep just one K16 slice live. C[V,K] and B[V,K] share lane ownership;
    // the low-precision state never needs a shared-memory round trip.
    auto fragment_b = cute::make_tensor<MmaElement>(cute::Shape<cute::_4, cute::_1>{});
    auto accumulator = cute::partition_fragment_C(
        tiled_mma,
        cute::Shape<cute::Int<KernelTraits::kChunkSize>, cute::Int<KernelTraits::kValueTile>>{});
    cute::clear(accumulator);
    CUTE_STATIC_ASSERT_V(cute::size<0>(fragment_a) == cute::Int<4>{});
    CUTE_STATIC_ASSERT_V(cute::size<2>(fragment_a) * cute::Int<4>{} == cute::size(state_fragment));
    CUTE_STATIC_ASSERT_V(cute::size<2>(accumulator) == cute::Int<1>{});
    const int wave = int(threadIdx.x) / KernelTraits::kThreadsPerWave;
    const int lane = int(threadIdx.x) % KernelTraits::kThreadsPerWave;
    const int row = wave * 16 + lane % 16;
#pragma unroll
    for (int inner_tile = 0; inner_tile < cute::size<2>(fragment_a); ++inner_tile) {
      alignas(8) float values[4];
#pragma unroll
      for (int value = 0; value < 4; ++value) {
        values[value] = state_fragment(inner_tile * 4 + value);
      }
      vec_cast<Element, float>::template cast<4>(reinterpret_cast<Element*>(&fragment_b(0)),
                                                 values);
      const int column = inner_tile * 16 + lane / 16 * 4;
      auto history_destination = cute::make_tensor(
          cute::make_gmem_ptr(&history_tensor(row, column)), cute::Layout<cute::Shape<cute::_4>>{});
      auto history_source =
          cute::make_tensor(cute::make_rmem_ptr(reinterpret_cast<Element*>(&fragment_b(0))),
                            cute::Layout<cute::Shape<cute::_4>>{});
      cute::copy(CopyAtom64{}, history_source, history_destination);
      cute::copy(tiled_copy_a, source_a(cute::_, cute::_, inner_tile),
                 destination_a(cute::_, cute::_, inner_tile));
      cute::gemm(tiled_mma, fragment_a(cute::_, cute::_, inner_tile), fragment_b, accumulator);
    }
    return accumulator;
  }

  template <typename ProjectionFragment, typename TensorValue>
  CUTE_DEVICE void store_value(const ProjectionFragment& value_fragment,
                               TensorValue&& value_tensor) const {
    ProjectionTiledMma tiled_mma;
    auto tiled_copy_c = cute::make_tiled_copy_C(CopyAtom64{}, tiled_mma);
    auto thread_copy_c = tiled_copy_c.get_thread_slice(int(threadIdx.x));
    auto source_c = thread_copy_c.retile_S(value_fragment);
    auto destination_c = thread_copy_c.partition_D(value_tensor);
    CUTE_STATIC_ASSERT_V(cute::size(source_c) == cute::size(destination_c));
    cute::copy(tiled_copy_c, source_c, destination_c);
  }

  template <typename TensorValue, typename TensorKey, typename StateFragment>
  CUTE_DEVICE void accumulate_state(TensorValue&& matrix_value, TensorKey&& matrix_key,
                                    StateFragment& state_fragment) const {
    IncrementTiledMma tiled_mma;
    auto thread_mma = tiled_mma.get_thread_slice(int(threadIdx.x));
    auto tiled_copy_a = cute::make_tiled_copy_A(LdsTransAtom{}, tiled_mma);
    auto tiled_copy_b = cute::make_tiled_copy_B(LdsTransAtom{}, tiled_mma);
    auto thread_copy_a = tiled_copy_a.get_thread_slice(int(threadIdx.x));
    auto thread_copy_b = tiled_copy_b.get_thread_slice(int(threadIdx.x));
    auto fragment_a = thread_mma.partition_fragment_A(matrix_value);
    // The no-swizzle view defines the K32 B-fragment shape only. LDS_TRANS
    // reads through matrix_key's physical 242 layout.
    auto matrix_key_no_swizzle = cute::make_tensor(
        matrix_key.data(), typename KernelTraits::KeyTransposedNoSwizzleSmemLayout{});
    auto fragment_b = thread_mma.partition_fragment_B(matrix_key_no_swizzle);
    auto source_a = thread_copy_a.partition_S(matrix_value);
    auto source_b = thread_copy_b.partition_S(matrix_key);
    auto destination_a = thread_copy_a.retile_D(fragment_a);
    auto destination_b = thread_copy_b.retile_D(fragment_b);

    CUTE_STATIC_ASSERT_V(cute::size<1>(fragment_a) == cute::size<1>(state_fragment));
    CUTE_STATIC_ASSERT_V(cute::size<1>(fragment_b) == cute::size<2>(state_fragment));
    CUTE_STATIC_ASSERT_V(cute::size<2>(fragment_a) == cute::size<2>(fragment_b));
    CUTE_STATIC_ASSERT_V(cute::size<0>(fragment_a) == cute::Int<8>{});
    CUTE_STATIC_ASSERT_V(cute::size<0>(fragment_b) == cute::Int<8>{});
    CUTE_STATIC_ASSERT_V(cute::size(source_a) == cute::size(destination_a));
    CUTE_STATIC_ASSERT_V(cute::size(source_b) == cute::size(destination_b));
    CUTE_STATIC_ASSERT_V(cute::size<1>(fragment_b) ==
                         cute::Int<KernelTraits::kIncrementColumnPanels>{});
    // Add value[value_tile, 64] * key[64, 128] directly into the persistent
    // fp32 state accumulator.
#pragma unroll
    for (int inner_tile = 0; inner_tile < cute::size<2>(fragment_a); ++inner_tile) {
      cute::copy(tiled_copy_a, source_a(cute::_, cute::_, inner_tile),
                 destination_a(cute::_, cute::_, inner_tile));
      cute::copy(tiled_copy_b, source_b(cute::_, cute::_, inner_tile),
                 destination_b(cute::_, cute::_, inner_tile));
      cute::gemm(tiled_mma, fragment_a(cute::_, cute::_, inner_tile),
                 fragment_b(cute::_, cute::_, inner_tile), state_fragment);
    }
  }
};

/*
 * CuTe GEMMs used by the long-sequence output stage.
 *
 * QK produces a 64x64 score fragment. The score is transformed and bridged
 * through BSM before the output GEMM accumulates Q * state^T and score * value
 * in one fp32 fragment. State and value are consumed in 64-column panels.
 */
template <typename KernelTraits>
struct CollectiveOutputGemm {
  using Element = typename KernelTraits::Element;
  using OutputTiledMma = typename KernelTraits::OutputTiledMma;
  using CopyAtom64 = typename KernelTraits::SmemCopyAtom64;
  using CopyAtom128 = typename KernelTraits::SmemCopyAtom128;
  using LdsTransAtom = typename KernelTraits::LdsTransAtom;

  template <typename TensorQuery, typename TensorKey>
  CUTE_DEVICE auto compute_score(TensorQuery&& matrix_query, TensorKey&& matrix_key) const {
    OutputTiledMma tiled_mma;
    auto thread_mma = tiled_mma.get_thread_slice(int(threadIdx.x));
    auto tiled_copy_a = cute::make_tiled_copy_A(CopyAtom128{}, tiled_mma);
    auto tiled_copy_b = cute::make_tiled_copy_B(CopyAtom128{}, tiled_mma);
    auto thread_copy_a = tiled_copy_a.get_thread_slice(int(threadIdx.x));
    auto thread_copy_b = tiled_copy_b.get_thread_slice(int(threadIdx.x));

    auto query_no_swizzle =
        cute::make_tensor(matrix_query.data(), typename KernelTraits::OperandLoadSmemLayout{});
    auto key_no_swizzle =
        cute::make_tensor(matrix_key.data(), typename KernelTraits::OperandLoadSmemLayout{});
    auto fragment_a = thread_mma.partition_fragment_A(query_no_swizzle);
    auto fragment_b = thread_mma.partition_fragment_B(key_no_swizzle);
    auto source_a = thread_copy_a.partition_S(matrix_query);
    auto source_b = thread_copy_b.partition_S(matrix_key);
    auto destination_a = thread_copy_a.retile_D(fragment_a);
    auto destination_b = thread_copy_b.retile_D(fragment_b);
    auto accumulator = cute::partition_fragment_C(
        tiled_mma,
        cute::Shape<cute::Int<KernelTraits::kChunkSize>, cute::Int<KernelTraits::kChunkSize>>{});
    cute::clear(accumulator);

    CUTE_STATIC_ASSERT_V(cute::size<1>(fragment_a) == cute::size<1>(accumulator));
    CUTE_STATIC_ASSERT_V(cute::size<1>(fragment_b) == cute::size<2>(accumulator));
    CUTE_STATIC_ASSERT_V(cute::size<2>(fragment_a) == cute::size<2>(fragment_b));
    CUTE_STATIC_ASSERT_V(cute::size(source_a) == cute::size(destination_a));
    CUTE_STATIC_ASSERT_V(cute::size(source_b) == cute::size(destination_b));
#pragma unroll
    for (int inner_tile = 0; inner_tile < cute::size<2>(fragment_a); ++inner_tile) {
      cute::copy(tiled_copy_a, source_a(cute::_, cute::_, inner_tile),
                 destination_a(cute::_, cute::_, inner_tile));
      cute::copy(tiled_copy_b, source_b(cute::_, cute::_, inner_tile),
                 destination_b(cute::_, cute::_, inner_tile));
      cute::gemm(tiled_mma, fragment_a(cute::_, cute::_, inner_tile),
                 fragment_b(cute::_, cute::_, inner_tile), accumulator);
    }
    return accumulator;
  }

  template <typename ScoreFragment, typename TensorScore>
  CUTE_DEVICE void store_score(const ScoreFragment& score_fragment,
                               TensorScore&& score_tensor) const {
    OutputTiledMma tiled_mma;
    auto tiled_copy_c = cute::make_tiled_copy_C(CopyAtom64{}, tiled_mma);
    auto thread_copy_c = tiled_copy_c.get_thread_slice(int(threadIdx.x));
    auto source_c = thread_copy_c.retile_S(score_fragment);
    auto destination_c = thread_copy_c.partition_D(score_tensor);
    CUTE_STATIC_ASSERT_V(cute::size(source_c) == cute::size(destination_c));
    cute::copy(tiled_copy_c, source_c, destination_c);
  }

  template <typename TensorQuery, typename TensorState, typename TensorScore, typename TensorValue>
  CUTE_DEVICE auto compute_output(TensorQuery&& matrix_query, TensorState&& matrix_state,
                                  TensorScore&& matrix_score, TensorValue&& matrix_value) const {
    OutputTiledMma tiled_mma;
    auto thread_mma = tiled_mma.get_thread_slice(int(threadIdx.x));
    auto tiled_copy_query = cute::make_tiled_copy_A(CopyAtom128{}, tiled_mma);
    auto tiled_copy_state = cute::make_tiled_copy_B(CopyAtom128{}, tiled_mma);
    auto tiled_copy_score = cute::make_tiled_copy_A(CopyAtom128{}, tiled_mma);
    auto tiled_copy_value = cute::make_tiled_copy_B(LdsTransAtom{}, tiled_mma);
    auto thread_copy_query = tiled_copy_query.get_thread_slice(int(threadIdx.x));
    auto thread_copy_state = tiled_copy_state.get_thread_slice(int(threadIdx.x));
    auto thread_copy_score = tiled_copy_score.get_thread_slice(int(threadIdx.x));
    auto thread_copy_value = tiled_copy_value.get_thread_slice(int(threadIdx.x));

    auto query_no_swizzle =
        cute::make_tensor(matrix_query.data(), typename KernelTraits::OperandLoadSmemLayout{});
    auto state_no_swizzle =
        cute::make_tensor(matrix_state.data(), typename KernelTraits::StateLoadSmemLayout{});
    auto fragment_query = thread_mma.partition_fragment_A(query_no_swizzle);
    auto fragment_state = thread_mma.partition_fragment_B(state_no_swizzle);
    auto fragment_score = thread_mma.partition_fragment_A(matrix_score);
    auto fragment_value = thread_mma.partition_fragment_B(matrix_value);
    auto source_query = thread_copy_query.partition_S(matrix_query);
    auto source_state = thread_copy_state.partition_S(matrix_state);
    auto source_score = thread_copy_score.partition_S(matrix_score);
    auto source_value = thread_copy_value.partition_S(matrix_value);
    auto destination_query = thread_copy_query.retile_D(fragment_query);
    auto destination_state = thread_copy_state.retile_D(fragment_state);
    auto destination_score = thread_copy_score.retile_D(fragment_score);
    auto destination_value = thread_copy_value.retile_D(fragment_value);
    auto accumulator = cute::partition_fragment_C(
        tiled_mma,
        cute::Shape<cute::Int<KernelTraits::kChunkSize>, cute::Int<KernelTraits::kValueTile>>{});
    cute::clear(accumulator);

    CUTE_STATIC_ASSERT_V(cute::size<1>(fragment_query) == cute::size<1>(accumulator));
    CUTE_STATIC_ASSERT_V(cute::size<1>(fragment_state) == cute::size<2>(accumulator));
    CUTE_STATIC_ASSERT_V(cute::size<2>(fragment_query) == cute::size<2>(fragment_state));
    CUTE_STATIC_ASSERT_V(cute::size<1>(fragment_score) == cute::size<1>(accumulator));
    CUTE_STATIC_ASSERT_V(cute::size<1>(fragment_value) == cute::size<2>(accumulator));
    CUTE_STATIC_ASSERT_V(cute::size<2>(fragment_score) == cute::size<2>(fragment_value));
    CUTE_STATIC_ASSERT_V(cute::size(source_query) == cute::size(destination_query));
    CUTE_STATIC_ASSERT_V(cute::size(source_state) == cute::size(destination_state));
    CUTE_STATIC_ASSERT_V(cute::size(source_score) == cute::size(destination_score));
    CUTE_STATIC_ASSERT_V(cute::size(source_value) == cute::size(destination_value));
    // First output term: query_scaled[64, 128] * state_panel^T[128, 64].
#pragma unroll
    for (int inner_tile = 0; inner_tile < cute::size<2>(fragment_query); ++inner_tile) {
      cute::copy(tiled_copy_query, source_query(cute::_, cute::_, inner_tile),
                 destination_query(cute::_, cute::_, inner_tile));
      cute::copy(tiled_copy_state, source_state(cute::_, cute::_, inner_tile),
                 destination_state(cute::_, cute::_, inner_tile));
      cute::gemm(tiled_mma, fragment_query(cute::_, cute::_, inner_tile),
                 fragment_state(cute::_, cute::_, inner_tile), accumulator);
    }
    // Second output term: score[64, 64] * value_panel[64, 64]. Both terms
    // accumulate in the same fp32 C fragment and are rounded only at store.
#pragma unroll
    for (int inner_tile = 0; inner_tile < cute::size<2>(fragment_score); ++inner_tile) {
      cute::copy(tiled_copy_score, source_score(cute::_, cute::_, inner_tile),
                 destination_score(cute::_, cute::_, inner_tile));
      cute::copy(tiled_copy_value, source_value(cute::_, cute::_, inner_tile),
                 destination_value(cute::_, cute::_, inner_tile));
      cute::gemm(tiled_mma, fragment_score(cute::_, cute::_, inner_tile),
                 fragment_value(cute::_, cute::_, inner_tile), accumulator);
    }
    return accumulator;
  }

  template <typename OutputFragment, typename TensorOutput>
  CUTE_DEVICE void store_output(const OutputFragment& output_fragment, TensorOutput&& output_tensor,
                                int valid_rows, float output_scale) const {
    OutputTiledMma tiled_mma;
    auto tiled_copy_c = cute::make_tiled_copy_C(CopyAtom64{}, tiled_mma);
    auto thread_copy_c = tiled_copy_c.get_thread_slice(int(threadIdx.x));
    auto converted_fragment = cute::make_tensor_like<Element>(output_fragment);
    CUTE_STATIC_ASSERT_V(cute::size(output_fragment) % cute::Int<2>{} == cute::Int<0>{});
#pragma unroll
    for (int value = 0; value < cute::size(output_fragment); value += 2) {
      alignas(8) float scaled[2] = {output_fragment(value), output_fragment(value + 1)};
      alignas(4) Element converted[2];
      fma_f32x2(scaled, scaled, output_scale);
      vec_cast<Element, float>::template cast<2>(converted, scaled);
      converted_fragment(value) = converted[0];
      converted_fragment(value + 1) = converted[1];
    }
    auto source_c = thread_copy_c.retile_S(converted_fragment);
    auto destination_c = thread_copy_c.partition_D(output_tensor);
    auto identity_tensor = cute::make_identity_tensor(
        cute::Shape<cute::Int<KernelTraits::kChunkSize>, cute::Int<KernelTraits::kValueTile>>{});
    auto coordinates_c = thread_copy_c.partition_D(identity_tensor);
    CUTE_STATIC_ASSERT_V(cute::size(source_c) == cute::size(destination_c));
    CUTE_STATIC_ASSERT_V(cute::size(source_c) == cute::size(coordinates_c));
    if (valid_rows == KernelTraits::kChunkSize) {
      cute::copy(tiled_copy_c, source_c, destination_c);
      return;
    }

    auto source_group = flatten_copy_tensor(source_c);
    auto destination_group = flatten_copy_tensor(destination_c);
    auto coordinate_group = flatten_copy_tensor(coordinates_c);
    auto predicate = [&](auto coordinates) {
      const auto coordinate = coordinate_group(cute::_0{}, coordinates);
      return int(cute::get<0>(coordinate)) < valid_rows;
    };
    cute::copy_if(tiled_copy_c, predicate, source_group, destination_group);
  }

 private:
  template <typename Tensor>
  CUTE_DEVICE static auto flatten_copy_tensor(Tensor tensor) {
    auto flattened = cute::flatten(tensor);
    return cute::group_modes<1, cute::rank(flattened)>(flattened);
  }
};

/*
 * Block-cooperative GEMM for statically shaped, 16-aligned matrices.
 *
 * Eight wave64 groups distribute independent 16x16 output tiles. Operand
 * fragments follow the native HTCore layout directly: lane % 16 selects the
 * matrix row/column and lane / 16 selects a contiguous group of four K
 * values. The native MMA atom owns four adjacent row-major C values per lane.
 */
template <typename Element, int num_waves = 8, typename Barrier = BarrierPolicy>
struct CollectiveGemm {
  using MmaPolicyType = MmaPolicy<Element>;
  using MmaOp = typename MmaPolicyType::MmaOp;

  struct IdentityEpilogue {
    CUTE_DEVICE float operator()(int, int, float value) const { return value; }
  };

  template <typename TensorA, typename TensorB, typename TensorC>
  CUTE_DEVICE void compute(TensorA&& matrix_a, TensorB&& matrix_b, TensorC&& matrix_c,
                           int valid_rows = -1) const {
    compute_impl<false>(matrix_a, matrix_b, matrix_c, IdentityEpilogue{}, valid_rows);
  }

  template <typename TensorA, typename TensorB, typename TensorC, typename Epilogue>
  CUTE_DEVICE void compute_lower_triangular(TensorA&& matrix_a, TensorB&& matrix_b,
                                            TensorC&& matrix_c, Epilogue epilogue) const {
    compute_impl<true>(matrix_a, matrix_b, matrix_c, epilogue, -1);
  }

  template <int inner, typename TensorC, typename Epilogue>
  CUTE_DEVICE void compute_gram_lower_triangular_128b(const Element* matrix_a, TensorC&& matrix_c,
                                                      Epilogue epilogue) const {
    using LayoutC = typename std::remove_reference_t<TensorC>::layout_type;
    using Output = std::remove_cv_t<
        std::remove_reference_t<decltype(matrix_c(cute::Int<0>{}, cute::Int<0>{}))>>;
    constexpr int kRows = cute::size<0>(LayoutC{});
    constexpr int kColumns = cute::size<1>(LayoutC{});
    static_assert(sizeof(Element) == 2);
    static_assert(kRows == kColumns && kRows % 16 == 0);
    static_assert(inner % 32 == 0);

    constexpr int kMTiles = kRows / 16;
    constexpr int kNTiles = kColumns / 16;
    constexpr int kInnerPairs = inner / 32;
    constexpr int kOutputTiles = kMTiles * kNTiles;
    constexpr int kOutputsPerWave = (kOutputTiles + num_waves - 1) / num_waves;
    static_assert(kNTiles <= num_waves && num_waves % kNTiles == 0);
    const int wave = int(threadIdx.x) / MmaPolicyType::kThreads;
    const int lane = int(threadIdx.x) % MmaPolicyType::kThreads;
    const int lane_coordinate = lane % 16;
    const int lane_group = lane / 16;

    if (wave < kOutputTiles) {
      const int col_tile = wave % kNTiles;
      float accumulator[kOutputsPerWave][4] = {};

#pragma unroll
      for (int inner_pair = 0; inner_pair < kInnerPairs; ++inner_pair) {
        alignas(16) uint32_t fragment_b[4];
        load_swizzled_128b<inner>(matrix_a, col_tile * 16 + lane_coordinate, inner_pair, lane_group,
                                  fragment_b);
#pragma unroll
        for (int output = 0; output < kOutputsPerWave; ++output) {
          const int output_tile = wave + output * num_waves;
          if (output_tile < kOutputTiles) {
            const int row_tile = output_tile / kNTiles;
            if (row_tile < col_tile) {
              continue;
            }
            alignas(16) uint32_t fragment_a[4];
            load_swizzled_128b<inner>(matrix_a, row_tile * 16 + lane_coordinate, inner_pair,
                                      lane_group, fragment_a);
            MmaOp::fma(accumulator[output][0], accumulator[output][1], accumulator[output][2],
                       accumulator[output][3], fragment_a[0], fragment_a[1], fragment_b[0],
                       fragment_b[1], accumulator[output][0], accumulator[output][1],
                       accumulator[output][2], accumulator[output][3]);
            MmaOp::fma(accumulator[output][0], accumulator[output][1], accumulator[output][2],
                       accumulator[output][3], fragment_a[2], fragment_a[3], fragment_b[2],
                       fragment_b[3], accumulator[output][0], accumulator[output][1],
                       accumulator[output][2], accumulator[output][3]);
          }
        }
      }

#pragma unroll
      for (int output = 0; output < kOutputsPerWave; ++output) {
        const int output_tile = wave + output * num_waves;
        if (output_tile < kOutputTiles) {
          const int row_tile = output_tile / kNTiles;
          const int row = row_tile * 16 + lane_coordinate;
          const int col = col_tile * 16 + lane_group * 4;
#pragma unroll
          for (int value = 0; value < 4; ++value) {
            auto result = epilogue(row, col + value, accumulator[output][value]);
            vec_cast<Output, decltype(result)>::template cast<1>(&matrix_c(row, col + value),
                                                                 &result);
          }
        }
      }
    }
    Barrier::sync();
  }

 private:
  template <int inner>
  CUTE_DEVICE static void load_swizzled_128b(const Element* matrix, int row, int inner_pair,
                                             int lane_group, uint32_t* fragment) {
    using Swizzle = Hdim64Swizzle<Element, inner>;
    const int vector_in_row = inner_pair * 4 + lane_group;
    const int vector_offset = Swizzle::vector_offset(row, vector_in_row);
    using NativeVector128 = __NATIVE_VECTOR__(4, uint32_t);
    *reinterpret_cast<NativeVector128*>(fragment) = *reinterpret_cast<const NativeVector128*>(
        matrix + vector_offset * Swizzle::kElementsPerVector);
  }

  template <bool lower_triangular, typename TensorA, typename TensorB, typename TensorC,
            typename Epilogue>
  CUTE_DEVICE void compute_impl(TensorA&& matrix_a, TensorB&& matrix_b, TensorC&& matrix_c,
                                Epilogue epilogue, int valid_rows) const {
    using LayoutA = typename std::remove_reference_t<TensorA>::layout_type;
    using LayoutB = typename std::remove_reference_t<TensorB>::layout_type;
    using LayoutC = typename std::remove_reference_t<TensorC>::layout_type;
    using Output = std::remove_cv_t<
        std::remove_reference_t<decltype(matrix_c(cute::Int<0>{}, cute::Int<0>{}))>>;
    static_assert(cute::rank(LayoutA{}) == 2);
    static_assert(cute::rank(LayoutB{}) == 2);
    static_assert(cute::rank(LayoutC{}) == 2);
    static_assert(cute::size<1>(LayoutA{}) == cute::size<0>(LayoutB{}));
    static_assert(cute::size<0>(LayoutA{}) == cute::size<0>(LayoutC{}));
    static_assert(cute::size<1>(LayoutB{}) == cute::size<1>(LayoutC{}));

    constexpr int kM = cute::size<0>(LayoutC{});
    constexpr int kN = cute::size<1>(LayoutC{});
    constexpr int kK = cute::size<1>(LayoutA{});
    static_assert(kM % 16 == 0 && kN % 16 == 0 && kK % 16 == 0);
    static_assert(num_waves > 0);
    static_assert(!lower_triangular || kM == kN);

    constexpr int kMTiles = kM / 16;
    constexpr int kNTiles = kN / 16;
    constexpr int kKTiles = kK / 16;
    constexpr int kOutputTiles = kMTiles * kNTiles;
    constexpr int kOutputsPerWave = (kOutputTiles + num_waves - 1) / num_waves;
    static_assert(kNTiles <= num_waves && num_waves % kNTiles == 0);
    const int wave = int(threadIdx.x) / MmaPolicyType::kThreads;
    const int lane = int(threadIdx.x) % MmaPolicyType::kThreads;
    const int lane_coordinate = lane % 16;
    const int lane_group = lane / 16;

    if (wave < kOutputTiles) {
      const int col_tile = wave % kNTiles;
      float accumulator[kOutputsPerWave][4] = {};

#pragma unroll
      for (int inner_tile = 0; inner_tile < kKTiles; ++inner_tile) {
        uint32_t fragment_b[2];
        const int inner = inner_tile * 16 + lane_group * 4;
        load_b(matrix_b, inner, col_tile * 16 + lane_coordinate, fragment_b);
#pragma unroll
        for (int output = 0; output < kOutputsPerWave; ++output) {
          const int output_tile = wave + output * num_waves;
          if (output_tile < kOutputTiles) {
            const int row_tile = output_tile / kNTiles;
            if constexpr (lower_triangular) {
              if (row_tile < col_tile) {
                continue;
              }
            }
            const int row = row_tile * 16 + lane_coordinate;
            uint32_t fragment_a[2];
            load_a(matrix_a, row, inner, fragment_a);
            MmaOp::fma(accumulator[output][0], accumulator[output][1], accumulator[output][2],
                       accumulator[output][3], fragment_a[0], fragment_a[1], fragment_b[0],
                       fragment_b[1], accumulator[output][0], accumulator[output][1],
                       accumulator[output][2], accumulator[output][3]);
          }
        }
      }

#pragma unroll
      for (int output = 0; output < kOutputsPerWave; ++output) {
        const int output_tile = wave + output * num_waves;
        if (output_tile < kOutputTiles) {
          const int row_tile = output_tile / kNTiles;
          const int row = row_tile * 16 + lane_coordinate;
          const int col = col_tile * 16 + lane_group * 4;
#pragma unroll
          for (int value = 0; value < 4; ++value) {
            if (valid_rows < 0 || row < valid_rows) {
              auto result = epilogue(row, col + value, accumulator[output][value]);
              vec_cast<Output, decltype(result)>::template cast<1>(&matrix_c(row, col + value),
                                                                   &result);
            }
          }
        }
      }
    }
    Barrier::sync();
  }

 public:
  template <typename TensorA0, typename TensorB0, typename TensorA1, typename TensorB1,
            typename TensorC>
  CUTE_DEVICE void compute_sum(TensorA0&& matrix_a0, TensorB0&& matrix_b0, TensorA1&& matrix_a1,
                               TensorB1&& matrix_b1, TensorC&& matrix_c, int valid_rows = -1,
                               float output_scale = 1.f) const {
    using LayoutA0 = typename std::remove_reference_t<TensorA0>::layout_type;
    using LayoutB0 = typename std::remove_reference_t<TensorB0>::layout_type;
    using LayoutA1 = typename std::remove_reference_t<TensorA1>::layout_type;
    using LayoutB1 = typename std::remove_reference_t<TensorB1>::layout_type;
    using LayoutC = typename std::remove_reference_t<TensorC>::layout_type;
    using Output = std::remove_cv_t<
        std::remove_reference_t<decltype(matrix_c(cute::Int<0>{}, cute::Int<0>{}))>>;
    static_assert(cute::rank(LayoutA0{}) == 2 && cute::rank(LayoutB0{}) == 2);
    static_assert(cute::rank(LayoutA1{}) == 2 && cute::rank(LayoutB1{}) == 2);
    static_assert(cute::rank(LayoutC{}) == 2);
    static_assert(cute::size<1>(LayoutA0{}) == cute::size<0>(LayoutB0{}));
    static_assert(cute::size<1>(LayoutA1{}) == cute::size<0>(LayoutB1{}));
    static_assert(cute::size<0>(LayoutA0{}) == cute::size<0>(LayoutC{}));
    static_assert(cute::size<0>(LayoutA1{}) == cute::size<0>(LayoutC{}));
    static_assert(cute::size<1>(LayoutB0{}) == cute::size<1>(LayoutC{}));
    static_assert(cute::size<1>(LayoutB1{}) == cute::size<1>(LayoutC{}));

    constexpr int kM = cute::size<0>(LayoutC{});
    constexpr int kN = cute::size<1>(LayoutC{});
    constexpr int kK0 = cute::size<1>(LayoutA0{});
    constexpr int kK1 = cute::size<1>(LayoutA1{});
    static_assert(kM % 16 == 0 && kN % 16 == 0);
    static_assert(kK0 % 16 == 0 && kK1 % 16 == 0);

    constexpr int kMTiles = kM / 16;
    constexpr int kNTiles = kN / 16;
    constexpr int kK0Tiles = kK0 / 16;
    constexpr int kK1Tiles = kK1 / 16;
    constexpr int kOutputTiles = kMTiles * kNTiles;
    constexpr int kOutputsPerWave = (kOutputTiles + num_waves - 1) / num_waves;
    static_assert(kNTiles <= num_waves && num_waves % kNTiles == 0);
    const int wave = int(threadIdx.x) / MmaPolicyType::kThreads;
    const int lane = int(threadIdx.x) % MmaPolicyType::kThreads;
    const int lane_coordinate = lane % 16;
    const int lane_group = lane / 16;

    if (wave < kOutputTiles) {
      const int col_tile = wave % kNTiles;
      float accumulator[kOutputsPerWave][4] = {};

#pragma unroll
      for (int inner_tile = 0; inner_tile < kK0Tiles; ++inner_tile) {
        uint32_t fragment_b[2];
        const int inner = inner_tile * 16 + lane_group * 4;
        load_b(matrix_b0, inner, col_tile * 16 + lane_coordinate, fragment_b);
#pragma unroll
        for (int output = 0; output < kOutputsPerWave; ++output) {
          const int output_tile = wave + output * num_waves;
          if (output_tile < kOutputTiles) {
            const int row_tile = output_tile / kNTiles;
            const int row = row_tile * 16 + lane_coordinate;
            uint32_t fragment_a[2];
            load_a(matrix_a0, row, inner, fragment_a);
            MmaOp::fma(accumulator[output][0], accumulator[output][1], accumulator[output][2],
                       accumulator[output][3], fragment_a[0], fragment_a[1], fragment_b[0],
                       fragment_b[1], accumulator[output][0], accumulator[output][1],
                       accumulator[output][2], accumulator[output][3]);
          }
        }
      }
#pragma unroll
      for (int inner_tile = 0; inner_tile < kK1Tiles; ++inner_tile) {
        uint32_t fragment_b[2];
        const int inner = inner_tile * 16 + lane_group * 4;
        load_b(matrix_b1, inner, col_tile * 16 + lane_coordinate, fragment_b);
#pragma unroll
        for (int output = 0; output < kOutputsPerWave; ++output) {
          const int output_tile = wave + output * num_waves;
          if (output_tile < kOutputTiles) {
            const int row_tile = output_tile / kNTiles;
            const int row = row_tile * 16 + lane_coordinate;
            uint32_t fragment_a[2];
            load_a(matrix_a1, row, inner, fragment_a);
            MmaOp::fma(accumulator[output][0], accumulator[output][1], accumulator[output][2],
                       accumulator[output][3], fragment_a[0], fragment_a[1], fragment_b[0],
                       fragment_b[1], accumulator[output][0], accumulator[output][1],
                       accumulator[output][2], accumulator[output][3]);
          }
        }
      }

#pragma unroll
      for (int output = 0; output < kOutputsPerWave; ++output) {
        const int output_tile = wave + output * num_waves;
        if (output_tile < kOutputTiles) {
          const int row_tile = output_tile / kNTiles;
          const int row = row_tile * 16 + lane_coordinate;
          const int col = col_tile * 16 + lane_group * 4;
#pragma unroll
          for (int value = 0; value < 4; ++value) {
            if (valid_rows < 0 || row < valid_rows) {
              const float result = output_scale * accumulator[output][value];
              vec_cast<Output, float>::template cast<1>(&matrix_c(row, col + value), &result);
            }
          }
        }
      }
    }
    Barrier::sync();
  }

 private:
  template <typename Tensor>
  CUTE_DEVICE static void load_a(Tensor&& matrix, int row, int inner, uint32_t* fragment) {
    using Layout = typename std::remove_reference_t<Tensor>::layout_type;
    if constexpr (cute::stride<1>(Layout{}) == 1) {
      const Element* source = &matrix(row, inner);
      *reinterpret_cast<uint64_t*>(fragment) = *reinterpret_cast<const uint64_t*>(source);
    } else if constexpr (cute::stride<0>(Layout{}) == 1) {
#if defined(__HPCC_ARCH__) && (__HPCC_ARCH__ >= 1500)
      const int lane = int(threadIdx.x) % 16;
      const int row_base = row - lane;
      Element* source = &matrix(row_base + (lane % 4) * 4, inner + lane / 4);
      *reinterpret_cast<int64_t*>(fragment) =
          __builtin_htc_load_shared_trans_4x16_i64(reinterpret_cast<int64_t*>(source));
#else
      Element* elements = reinterpret_cast<Element*>(fragment);
#pragma unroll
      for (int value = 0; value < 4; ++value) {
        elements[value] = matrix(row, inner + value);
      }
#endif
    } else {
      Element* elements = reinterpret_cast<Element*>(fragment);
#pragma unroll
      for (int value = 0; value < 4; ++value) {
        elements[value] = matrix(row, inner + value);
      }
    }
  }

  template <typename Tensor>
  CUTE_DEVICE static void load_b(Tensor&& matrix, int inner, int col, uint32_t* fragment) {
    using Layout = typename std::remove_reference_t<Tensor>::layout_type;
    if constexpr (cute::stride<0>(Layout{}) == 1) {
      const Element* source = &matrix(inner, col);
      *reinterpret_cast<uint64_t*>(fragment) = *reinterpret_cast<const uint64_t*>(source);
    } else if constexpr (cute::stride<1>(Layout{}) == 1) {
#if defined(__HPCC_ARCH__) && (__HPCC_ARCH__ >= 1500)
      const int lane = int(threadIdx.x) % 16;
      const int col_base = col - lane;
      Element* source = &matrix(inner + lane / 4, col_base + (lane % 4) * 4);
      *reinterpret_cast<int64_t*>(fragment) =
          __builtin_htc_load_shared_trans_4x16_i64(reinterpret_cast<int64_t*>(source));
#else
      Element* elements = reinterpret_cast<Element*>(fragment);
#pragma unroll
      for (int value = 0; value < 4; ++value) {
        elements[value] = matrix(inner + value, col);
      }
#endif
    } else {
      Element* elements = reinterpret_cast<Element*>(fragment);
#pragma unroll
      for (int value = 0; value < 4; ++value) {
        elements[value] = matrix(inner + value, col);
      }
    }
  }
};

}  // namespace flat::htcore
