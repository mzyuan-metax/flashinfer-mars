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

#include <cstdint>
#include <cute/tensor.hpp>
#include <type_traits>

#include "flashinfer/flat/cute_ext.hpp"
#include "flashinfer/flat/htcore/policy.cuh"
#include "flashinfer/vec_dtypes.cuh"

namespace flat::htcore {

using flashinfer::vec_cast;

// Invert a 64x64 lower-triangular matrix in place.
// Each 8x8 diagonal block uses wave64 shuffles and fp32 register columns.
// Larger blockwise updates use the native 64-lane HPCC 16x16x16 CuTe MMA atom.
// Matrix storage remains fp16/bf16 while MMA accumulation is fp32.
template <typename Element, typename Barrier = BarrierPolicy, int num_threads = 0>
struct CollectiveInverse {
  using MmaPolicyType = MmaPolicy<Element>;
  using MmaOp = typename MmaPolicyType::MmaOp;
  using CopyAtom = typename CopyPolicy::template CopyAtom<Element>;

  static constexpr int kSize = 64;
  static constexpr bool kParallel = num_threads >= 4 * MmaPolicyType::kThreads;
  static constexpr int kScratchElements = kParallel ? 4 * 4 * 16 * 16 : 32 * 32;

  template <typename TensorT>
  CUTE_DEVICE void compute(TensorT&& matrix, float*, Element* mma_scratch) const {
    using Layout = typename std::remove_reference_t<TensorT>::layout_type;
    static_assert(cute::rank(Layout{}) == 2);
    static_assert(cute::size<0>(Layout{}) == kSize);
    static_assert(cute::size<1>(Layout{}) == kSize);
    static_assert(MmaPolicyType::kThreads == 64);

    compute_diagonal_8x8(matrix);

    if constexpr (kParallel) {
      // Four independent 16x16 blocks, then two 32x32 blocks. Every thread
      // reaches the block barriers; each active wave owns disjoint scratch.
      const int wave = int(threadIdx.x) / MmaPolicyType::kThreads;
      auto matrix_16x16 = flat::flat_divide(matrix, cute::Shape<cute::_16, cute::_16>{});
      const int block_16 = wave % 4;
      combine_8x8_to_16x16<true>(matrix_16x16(cute::_, cute::_, block_16, block_16),
                                 mma_scratch + block_16 * 4 * 16 * 16);
      auto matrix_32x32 = flat::flat_divide(matrix, cute::Shape<cute::_32, cute::_32>{});
      const int block_32 = wave % 2;
      combine_diagonal_blocks<16, 2, true>(matrix_32x32(cute::_, cute::_, block_32, block_32),
                                           mma_scratch + block_32 * 16 * 16);
      // The final 32x32 products assign their four output tiles to four waves.
      combine_diagonal_blocks<32, 1, true>(matrix, mma_scratch);
    } else {
      auto matrix_16x16 = flat::flat_divide(matrix, cute::Shape<cute::_16, cute::_16>{});
      for (int block = 0; block < 4; ++block) {
        combine_8x8_to_16x16(matrix_16x16(cute::_, cute::_, block, block), mma_scratch);
      }

      auto matrix_32x32 = flat::flat_divide(matrix, cute::Shape<cute::_32, cute::_32>{});
      for (int block = 0; block < 2; ++block) {
        combine_diagonal_blocks<16>(matrix_32x32(cute::_, cute::_, block, block), mma_scratch);
      }

      combine_diagonal_blocks<32>(matrix, mma_scratch);
    }
  }

 private:
  template <typename TensorT>
  CUTE_DEVICE void compute_diagonal_8x8(TensorT&& matrix) const {
    const int lane = int(threadIdx.x);
    if (lane < kSize) {
      const int block = lane / 8;
      const int col = lane % 8;
      const int group_base = block * 8;
      float inverse_column[8] = {};
#pragma unroll
      for (int row = 0; row < 8; ++row) {
        float row_value;
        vec_cast<float, Element>::template cast<1>(&row_value,
                                                   &matrix(block * 8 + row, block * 8 + col));
        float sum = 0.f;
#pragma unroll
        for (int inner = 0; inner < row; ++inner) {
          const float coefficient = __shfl_sync(uint64_t(-1), row_value, group_base + inner);
          if (inner >= col) {
            sum += coefficient * inverse_column[inner];
          }
        }
        if (col <= row) {
          inverse_column[row] = col == row ? 1.f : -sum;
        }
      }
#pragma unroll
      for (int row = 0; row < 8; ++row) {
        if (col <= row) {
          vec_cast<Element, float>::template cast<1>(&matrix(block * 8 + row, block * 8 + col),
                                                     &inverse_column[row]);
        }
      }
    }
    Barrier::sync();
  }

  template <int n, int groups = 1, bool parallel = false, typename TensorA, typename TensorB,
            typename TensorO>
  CUTE_DEVICE void matrix_multiply(TensorA&& matrix_a, TensorB&& matrix_b, TensorO&& matrix_o,
                                   bool negate) const {
    static_assert(n == 16 || n == 32);
    constexpr int kTiles = n / 16;
    const int wave = int(threadIdx.x) / MmaPolicyType::kThreads;
    const int lane = int(threadIdx.x) % MmaPolicyType::kThreads;
    const int active_waves = parallel ? groups * kTiles * kTiles : 1;

    if (wave < active_waves) {
      using TiledMma = decltype(cute::make_tiled_mma(MmaOp{}));
      auto tiled_mma = TiledMma{};
      auto thread_mma = tiled_mma.get_thread_slice(lane);
      auto tiled_copy_a = cute::make_tiled_copy_A(CopyAtom{}, tiled_mma);
      auto tiled_copy_b = cute::make_tiled_copy_B(CopyAtom{}, tiled_mma);
      auto tiled_copy_o = cute::make_tiled_copy_C(CopyAtom{}, tiled_mma);
      auto thread_copy_a = tiled_copy_a.get_thread_slice(lane);
      auto thread_copy_b = tiled_copy_b.get_thread_slice(lane);
      auto thread_copy_o = tiled_copy_o.get_thread_slice(lane);

      auto blocks_a = flat::flat_divide(matrix_a, cute::Shape<cute::_16, cute::_16>{});
      auto blocks_b = flat::flat_divide(matrix_b, cute::Shape<cute::_16, cute::_16>{});
      auto blocks_o = flat::flat_divide(matrix_o, cute::Shape<cute::_16, cute::_16>{});

      const int first_row = parallel ? (wave % (kTiles * kTiles)) / kTiles : 0;
      const int first_col = parallel ? wave % kTiles : 0;
      const int row_end = parallel ? first_row + 1 : kTiles;
      const int col_end = parallel ? first_col + 1 : kTiles;
      for (int row_tile = first_row; row_tile < row_end; ++row_tile) {
        for (int col_tile = first_col; col_tile < col_end; ++col_tile) {
          auto accumulator =
              cute::partition_fragment_C(tiled_mma, cute::Shape<cute::_16, cute::_16>{});
          cute::clear(accumulator);
          for (int inner_tile = 0; inner_tile < kTiles; ++inner_tile) {
            auto block_a = blocks_a(cute::_, cute::_, row_tile, inner_tile);
            auto block_b = blocks_b(cute::_, cute::_, inner_tile, col_tile);
            auto block_b_transposed = cute::make_tensor(
                block_b.data(),
                cute::make_layout(
                    cute::make_shape(cute::shape<1>(block_b), cute::shape<0>(block_b)),
                    cute::make_stride(cute::stride<1>(block_b), cute::stride<0>(block_b))));
            auto fragment_a = thread_mma.partition_fragment_A(block_a);
            auto fragment_b = thread_mma.partition_fragment_B(block_b_transposed);
            auto source_a = thread_copy_a.partition_S(block_a);
            auto source_b = thread_copy_b.partition_S(block_b_transposed);
            auto destination_a = thread_copy_a.retile_D(fragment_a);
            auto destination_b = thread_copy_b.retile_D(fragment_b);
            cute::copy(tiled_copy_a, source_a, destination_a);
            cute::copy(tiled_copy_b, source_b, destination_b);
            cute::gemm(tiled_mma, fragment_a, fragment_b, accumulator);
          }
          if (negate) {
            cute::transform(accumulator, [](auto value) { return -value; });
          }

          auto block_o = blocks_o(cute::_, cute::_, row_tile, col_tile);
          auto destination_o = thread_copy_o.partition_D(block_o);
          auto accumulator_element = cute::make_tensor_like<Element>(accumulator);
          cute::transform(accumulator, accumulator_element, [](float value) {
            Element result;
            vec_cast<Element, float>::template cast<1>(&result, &value);
            return result;
          });
          auto source_o = thread_copy_o.retile_S(accumulator_element);
          cute::copy(tiled_copy_o, source_o, destination_o);
        }
      }
    }
    Barrier::sync();
  }

  template <bool parallel = false, typename TensorT>
  CUTE_DEVICE void combine_8x8_to_16x16(TensorT&& matrix, Element* scratch) const {
    auto layout_16 =
        cute::make_layout(cute::Shape<cute::_16, cute::_16>{}, cute::Stride<cute::_16, cute::_1>{});
    auto matrix_a = cute::make_tensor(cute::make_smem_ptr(scratch), layout_16);
    auto matrix_c = cute::make_tensor(cute::make_smem_ptr(scratch + 16 * 16), layout_16);
    auto matrix_d = cute::make_tensor(cute::make_smem_ptr(scratch + 2 * 16 * 16), layout_16);
    auto matrix_o = cute::make_tensor(cute::make_smem_ptr(scratch + 3 * 16 * 16), layout_16);
    auto blocks = flat::flat_divide(matrix, cute::Shape<cute::_8, cute::_8>{});
    auto source_a = blocks(cute::_, cute::_, 0, 0);
    auto source_c = blocks(cute::_, cute::_, 1, 0);
    auto source_d = blocks(cute::_, cute::_, 1, 1);

    const int first_offset =
        parallel ? int(threadIdx.x) % MmaPolicyType::kThreads : int(threadIdx.x);
    const int stride = parallel ? MmaPolicyType::kThreads : int(blockDim.x);
    const bool active = !parallel || int(threadIdx.x) < 4 * MmaPolicyType::kThreads;
    // Every caller provides 16-byte-aligned scratch. Clear it with full-width
    // shared stores instead of one 16-bit store per element.
    constexpr int kElementsPerVector = sizeof(CopyPolicy::Vector128) / sizeof(Element);
    const CopyPolicy::Vector128 zero{};
    for (int vector = first_offset; active && vector < 4 * 16 * 16 / kElementsPerVector;
         vector += stride) {
      CopyPolicy::store_128(zero, scratch + vector * kElementsPerVector);
    }
    Barrier::sync();
    for (int offset = first_offset; active && offset < 8 * 8; offset += stride) {
      const int row = offset / 8;
      const int col = offset % 8;
      matrix_a(row, col) = source_a(row, col);
      matrix_c(row, col) = source_c(row, col);
      matrix_d(row, col) = source_d(row, col);
    }
    Barrier::sync();

    matrix_multiply<16, parallel ? 4 : 1, parallel>(matrix_d, matrix_c, matrix_o, true);
    matrix_multiply<16, parallel ? 4 : 1, parallel>(matrix_o, matrix_a, matrix_c, false);

    for (int offset = first_offset; active && offset < 8 * 8; offset += stride) {
      const int row = offset / 8;
      const int col = offset % 8;
      source_c(row, col) = matrix_c(row, col);
    }
    Barrier::sync();
  }

  template <int n, int groups = 1, bool parallel = false, typename TensorT>
  CUTE_DEVICE void combine_diagonal_blocks(TensorT&& matrix, Element* scratch) const {
    static_assert(n == 16 || n == 32);
    auto blocks = flat::flat_divide(matrix, cute::Shape<cute::Int<n>, cute::Int<n>>{});
    auto matrix_a = blocks(cute::_, cute::_, 0, 0);
    auto matrix_c = blocks(cute::_, cute::_, 1, 0);
    auto matrix_d = blocks(cute::_, cute::_, 1, 1);
    auto scratch_tensor = cute::make_tensor(
        cute::make_smem_ptr(scratch), cute::make_layout(cute::Shape<cute::Int<n>, cute::Int<n>>{},
                                                        cute::Stride<cute::Int<n>, cute::_1>{}));

    matrix_multiply<n, groups, parallel>(matrix_d, matrix_c, scratch_tensor, true);
    matrix_multiply<n, groups, parallel>(scratch_tensor, matrix_a, matrix_c, false);
  }
};

}  // namespace flat::htcore
