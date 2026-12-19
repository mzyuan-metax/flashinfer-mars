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

#include <cute/tensor.hpp>
#include <type_traits>

#include "flashinfer/flat/cute_ext.hpp"
#include "flashinfer/flat/htcore/policy.cuh"

namespace flat::htcore::htcore1000 {

struct BarrierPolicy {
  CUTE_DEVICE static void sync() { __syncthreads(); }
};

/*
 * Invert a 64x64 lower-triangular matrix in place. Eight 8x8 diagonal
 * inverses use fp32 elimination. The 8->16, 16->32, and 32->64 blockwise
 * updates use the native 64-lane HPCC 16x16x16 CuTe MMA atom. Matrix storage
 * remains fp16/bf16 while MMA accumulation is fp32.
 */
template <typename Element, typename Barrier = BarrierPolicy>
struct CollectiveInverse {
  using MmaPolicyType = MmaPolicy<Element>;
  using MmaOp = typename MmaPolicyType::MmaOp;
  using CopyAtom = typename CopyPolicy::template CopyAtom<Element>;

  static constexpr int kSize = 64;
  static constexpr int kScratchElements = 32 * 32;

  template <typename TensorT>
  CUTE_DEVICE void compute(TensorT&& matrix, float* diagonal_rows, Element* mma_scratch) const {
    using Layout = typename std::remove_reference_t<TensorT>::layout_type;
    static_assert(cute::rank(Layout{}) == 2);
    static_assert(cute::size<0>(Layout{}) == kSize);
    static_assert(cute::size<1>(Layout{}) == kSize);
    static_assert(MmaPolicyType::kThreads == 64);

    compute_diagonal_8x8(matrix, diagonal_rows);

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

 private:
  template <typename TensorT>
  CUTE_DEVICE void compute_diagonal_8x8(TensorT&& matrix, float* rows) const {
    const int lane = int(threadIdx.x);
    const int block = lane / 8;
    const int col = lane % 8;
    for (int row = 0; row < 8; ++row) {
      if (lane < kSize) {
        rows[lane] = static_cast<float>(matrix(block * 8 + row, block * 8 + col));
      }
      Barrier::sync();
      if (lane < kSize) {
        float value = 0.f;
        if (col <= row) {
          if (col == row) {
            value = 1.f / rows[block * 8 + row];
          } else {
            float sum = 0.f;
#pragma unroll
            for (int inner = col; inner < row; ++inner) {
              sum += rows[block * 8 + inner] *
                     static_cast<float>(matrix(block * 8 + inner, block * 8 + col));
            }
            value = -sum / rows[block * 8 + row];
          }
          matrix(block * 8 + row, block * 8 + col) = Element(value);
        }
      }
      Barrier::sync();
    }
  }

  template <int N, typename TensorA, typename TensorB, typename TensorO>
  CUTE_DEVICE void matrix_multiply(TensorA&& matrix_a, TensorB&& matrix_b, TensorO&& matrix_o,
                                   bool negate) const {
    static_assert(N == 16 || N == 32);
    constexpr int kTiles = N / 16;
    const int lane = int(threadIdx.x);

    if (lane < MmaPolicyType::kThreads) {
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

      for (int row_tile = 0; row_tile < kTiles; ++row_tile) {
        for (int col_tile = 0; col_tile < kTiles; ++col_tile) {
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
          cute::transform(accumulator, accumulator_element,
                          [](auto value) { return Element(value); });
          auto source_o = thread_copy_o.retile_S(accumulator_element);
          cute::copy(tiled_copy_o, source_o, destination_o);
        }
      }
    }
    Barrier::sync();
  }

  template <typename TensorT>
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

    for (int offset = int(threadIdx.x); offset < 4 * 16 * 16; offset += int(blockDim.x)) {
      scratch[offset] = Element(0.f);
    }
    Barrier::sync();
    for (int offset = int(threadIdx.x); offset < 8 * 8; offset += int(blockDim.x)) {
      const int row = offset / 8;
      const int col = offset % 8;
      matrix_a(row, col) = source_a(row, col);
      matrix_c(row, col) = source_c(row, col);
      matrix_d(row, col) = source_d(row, col);
    }
    Barrier::sync();

    matrix_multiply<16>(matrix_d, matrix_c, matrix_o, true);
    matrix_multiply<16>(matrix_o, matrix_a, matrix_c, false);

    for (int offset = int(threadIdx.x); offset < 8 * 8; offset += int(blockDim.x)) {
      const int row = offset / 8;
      const int col = offset % 8;
      source_c(row, col) = matrix_c(row, col);
    }
    Barrier::sync();
  }

  template <int N, typename TensorT>
  CUTE_DEVICE void combine_diagonal_blocks(TensorT&& matrix, Element* scratch) const {
    static_assert(N == 16 || N == 32);
    auto blocks = flat::flat_divide(matrix, cute::Shape<cute::Int<N>, cute::Int<N>>{});
    auto matrix_a = blocks(cute::_, cute::_, 0, 0);
    auto matrix_c = blocks(cute::_, cute::_, 1, 0);
    auto matrix_d = blocks(cute::_, cute::_, 1, 1);
    auto scratch_tensor = cute::make_tensor(
        cute::make_smem_ptr(scratch), cute::make_layout(cute::Shape<cute::Int<N>, cute::Int<N>>{},
                                                        cute::Stride<cute::Int<N>, cute::_1>{}));

    matrix_multiply<N>(matrix_d, matrix_c, scratch_tensor, true);
    matrix_multiply<N>(scratch_tensor, matrix_a, matrix_c, false);
  }
};

}  // namespace flat::htcore::htcore1000
