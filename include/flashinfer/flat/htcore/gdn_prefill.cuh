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

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

#include "flashinfer/flat/htcore/collective_gemm.cuh"
#include "flashinfer/flat/htcore/collective_inverse.cuh"
#include "flashinfer/flat/htcore/htcore1000/gdn_prefill.cuh"
#include "flashinfer/utils.cuh"
#include "flashinfer/vec_dtypes.cuh"

namespace flat::htcore {

using flashinfer::fma_f32x2;
using flashinfer::sync_threads;
using flashinfer::vec_cast;

constexpr int kGdnHeadSize = 128;
constexpr int kGdnChunkSize = 64;
constexpr int kGdnThreads = 512;

template <typename Element>
struct GdnConvert {
  __device__ static float to_float(Element value) {
    float result;
    vec_cast<float, Element>::template cast<1>(&result, &value);
    return result;
  }
  __device__ static Element from_float(float value) {
    Element result;
    vec_cast<Element, float>::template cast<1>(&result, &value);
    return result;
  }
};

template <typename Element>
struct GdnGramToMatrixEpilogue {
  const float* gate;
  const float* beta;

  CUTE_DEVICE Element operator()(int row, int col, float value) const {
    if (row == col) {
      return GdnConvert<Element>::from_float(1.f);
    }
    if (col < row) {
      const float rounded_value =
          GdnConvert<Element>::to_float(GdnConvert<Element>::from_float(value));
      return GdnConvert<Element>::from_float(beta[row] * exp2f(gate[row] - gate[col]) *
                                             rounded_value);
    }
    return GdnConvert<Element>::from_float(0.f);
  }
};

template <typename Element, bool is_gva, bool needs_beta, bool needs_alpha,
          bool init_state_from_input, bool enable_checkpointing>
struct GdnPrefillParams {
  Element* output;
  float* output_state;
  const Element* q;
  const Element* k;
  const Element* v;
  const float* input_state;
  const float* alpha;
  const float* beta;
  const int64_t* cu_seqlens;
  float* state_checkpoints;
  const int64_t* checkpoint_cu_starts;
  int* work_counter;
  Element* w_scratch;
  Element* h_scratch;
  float* chunk_metadata_scratch;
  int32_t num_seqs;
  int32_t num_q_heads;
  int32_t num_k_heads;
  int32_t num_v_heads;
  int32_t num_o_heads;
  int32_t num_sab_heads;
  float scale;
  int32_t checkpoint_every_n_tokens;
  int32_t num_chunk_slots;
  bool use_qk_l2norm_in_kernel;
  bool use_persistent;
};

constexpr int kGdnStateValueTileSmall = 32;
constexpr int kGdnStateValueTileLarge = 64;

template <typename Params>
__device__ bool gdn_resolve_chunk(const Params& params, int slot, int& seq_idx, int& chunk_idx,
                                  int64_t& chunk_begin, int& valid_tokens) {
  int remaining = slot;
  for (int seq = 0; seq < params.num_seqs; ++seq) {
    const int64_t begin = params.cu_seqlens[seq];
    const int64_t end = params.cu_seqlens[seq + 1];
    const int chunks = int((end - begin + kGdnChunkSize - 1) / kGdnChunkSize);
    if (remaining < chunks) {
      seq_idx = seq;
      chunk_idx = remaining;
      chunk_begin = begin + int64_t(chunk_idx) * kGdnChunkSize;
      const int64_t remaining_tokens = end - chunk_begin;
      valid_tokens = int(remaining_tokens < kGdnChunkSize ? remaining_tokens : kGdnChunkSize);
      return true;
    }
    remaining -= chunks;
  }
  return false;
}

template <typename Params>
__device__ int gdn_sequence_chunk_base(const Params& params, int seq_idx) {
  int base = 0;
  for (int seq = 0; seq < seq_idx; ++seq) {
    const int64_t length = params.cu_seqlens[seq + 1] - params.cu_seqlens[seq];
    base += int((length + kGdnChunkSize - 1) / kGdnChunkSize);
  }
  return base;
}

template <bool is_gva, typename Params>
__device__ int gdn_q_head(const Params& params, int state_head_idx) {
  if constexpr (is_gva) {
    return state_head_idx / (params.num_v_heads / params.num_q_heads);
  } else {
    return state_head_idx;
  }
}

template <bool is_gva, typename Params>
__device__ int gdn_k_head(const Params& params, int state_head_idx) {
  if constexpr (is_gva) {
    return state_head_idx / (params.num_v_heads / params.num_k_heads);
  } else {
    return state_head_idx / (params.num_q_heads / params.num_k_heads);
  }
}

template <bool is_gva, typename Params>
__device__ int gdn_v_head(const Params& params, int state_head_idx) {
  if constexpr (is_gva) {
    return state_head_idx;
  } else {
    return state_head_idx / (params.num_q_heads / params.num_v_heads);
  }
}

namespace flash {

template <typename SourceTensor, typename DestinationTensor, typename IdentityTensor>
__device__ __forceinline__ void copy_b128_bsm_async(const SourceTensor& source,
                                                    DestinationTensor&& destination,
                                                    const IdentityTensor& identity,
                                                    int valid_rows) {
  CUTE_STATIC_ASSERT_V(cute::rank(source) == cute::Int<3>{});
  CUTE_STATIC_ASSERT_V(cute::rank(destination) == cute::Int<3>{});
  CUTE_STATIC_ASSERT_V(cute::rank(identity) == cute::Int<3>{});
  CUTE_STATIC_ASSERT_V(cute::size<0>(source) == cute::size<0>(destination));
  CUTE_STATIC_ASSERT_V(cute::size<1>(source) == cute::size<1>(destination));
  CUTE_STATIC_ASSERT_V(cute::size<2>(source) == cute::size<2>(destination));
  CUTE_STATIC_ASSERT_V(cute::size<0>(source) == cute::size<0>(identity));
  CUTE_STATIC_ASSERT_V(cute::size<1>(source) == cute::size<1>(identity));
  CUTE_STATIC_ASSERT_V(cute::size<2>(source) == cute::size<2>(identity));
  using NativeVector128 = __NATIVE_VECTOR__(4, int);
#pragma unroll
  for (int row_tile = 0; row_tile < cute::size<1>(source); ++row_tile) {
#pragma unroll
    for (int hdim_block = 0; hdim_block < cute::size<2>(source); ++hdim_block) {
      auto* source_ptr =
          reinterpret_cast<NativeVector128*>(const_cast<typename SourceTensor::value_type*>(
              source(cute::_, row_tile, hdim_block).data().get()));
      auto* destination_ptr = reinterpret_cast<NativeVector128*>(
          destination(cute::_, row_tile, hdim_block).data().get());
      const bool row_predicate = cute::get<0>(identity(0, row_tile, hdim_block)) < valid_rows;
      __builtin_htc_ldg_b128_bsm_predicator(destination_ptr, source_ptr, 0, true, true, false, true,
                                            row_predicate, 1, HPCC_ICMP_EQ);
    }
  }
}

template <typename Element>
__device__ __forceinline__ void copy_b128_bsm_async(const Element* source, Element* destination,
                                                    bool predicate) {
  static_assert(sizeof(Element) == 2);
  using NativeVector128 = __NATIVE_VECTOR__(4, int);
  auto* source_ptr = reinterpret_cast<NativeVector128*>(const_cast<Element*>(source));
  auto* destination_ptr = reinterpret_cast<NativeVector128*>(destination);
  __builtin_htc_ldg_b128_bsm_predicator(destination_ptr, source_ptr, 0, true, true, false, true,
                                        predicate, 1, HPCC_ICMP_EQ);
}

}  // namespace flash

template <typename KernelTraits, int vectors_per_thread>
__device__ __forceinline__ void gdn_load_value_global_to_register(
    const typename KernelTraits::Element* value, int num_v_heads, int v_head_idx,
    int64_t chunk_begin, int valid_tokens,
    CopyPolicy::Vector128 (&value_registers)[vectors_per_thread]) {
  static_assert(vectors_per_thread * KernelTraits::kNumThreads == KernelTraits::kChunkVectors);
  const typename KernelTraits::Element* source =
      value + (chunk_begin * num_v_heads + v_head_idx) * KernelTraits::kHeadSize;
  const int64_t source_row_stride = int64_t(num_v_heads) * KernelTraits::kHeadSize;
#pragma unroll
  for (int vector_in_thread = 0; vector_in_thread < vectors_per_thread; ++vector_in_thread) {
    const int vector_idx = int(threadIdx.x) + vector_in_thread * KernelTraits::kNumThreads;
    const int token_idx = vector_idx / KernelTraits::kVectorsPerRow;
    const int vector_in_token = vector_idx % KernelTraits::kVectorsPerRow;
    value_registers[vector_in_thread] = {};
    if (token_idx < valid_tokens) {
      value_registers[vector_in_thread] =
          CopyPolicy::load_128(source + int64_t(token_idx) * source_row_stride +
                               vector_in_token * KernelTraits::kElementsPerVector);
    }
  }
}

template <typename KernelTraits, int vectors_per_thread>
__device__ __forceinline__ void gdn_store_value_register_to_shared(
    typename KernelTraits::Element* value_smem,
    const CopyPolicy::Vector128 (&value_registers)[vectors_per_thread]) {
  static_assert(vectors_per_thread * KernelTraits::kNumThreads == KernelTraits::kChunkVectors);
#pragma unroll
  for (int vector_in_thread = 0; vector_in_thread < vectors_per_thread; ++vector_in_thread) {
    const int vector_idx = int(threadIdx.x) + vector_in_thread * KernelTraits::kNumThreads;
    CopyPolicy::store_128(value_registers[vector_in_thread],
                          value_smem + vector_idx * KernelTraits::kElementsPerVector);
  }
}

template <typename KernelTraits, bool needs_beta, bool needs_alpha, typename Params>
__device__ __forceinline__ void gdn_load_gate_and_beta(const Params& params, float* gate,
                                                       float* beta_smem, int64_t chunk_begin,
                                                       int valid_tokens, int state_head_idx) {
  const int tx = int(threadIdx.x);
  const int wave = tx / KernelTraits::kThreadsPerWave;
  const int lane = tx % KernelTraits::kThreadsPerWave;
  if (wave == 0) {
    const bool valid = lane < valid_tokens;
    const int64_t token = chunk_begin + lane;
    const float alpha =
        valid && needs_alpha ? params.alpha[token * params.num_sab_heads + state_head_idx] : 1.f;
    float gate_value = log2f(alpha + 1e-10f);
#pragma unroll
    for (int offset = 1; offset < KernelTraits::kThreadsPerWave; offset *= 2) {
      const float prefix = __shfl_up_sync(uint64_t(-1), gate_value, offset);
      if (lane >= offset) {
        gate_value += prefix;
      }
    }
    gate[lane] = gate_value;
    beta_smem[lane] =
        valid ? (needs_beta ? params.beta[token * params.num_sab_heads + state_head_idx] : 1.f)
              : 0.f;
  }
}

template <typename KernelTraits, typename Params>
__device__ __forceinline__ void gdn_store_chunk_metadata(const Params& params, const float* k_norm,
                                                         const float* gate, float* terminal_weight,
                                                         float* gate_scale, int slot,
                                                         int state_head_idx, int valid_tokens) {
  const int tx = int(threadIdx.x);
  if (tx < KernelTraits::kChunkSize) {
    terminal_weight[tx] = exp2f(gate[valid_tokens - 1] - gate[tx]);
    gate_scale[tx] = exp2f(gate[tx]);
    float* chunk_metadata =
        params.chunk_metadata_scratch +
        int64_t(slot * params.num_sab_heads + state_head_idx) * 4 * KernelTraits::kChunkSize;
    chunk_metadata[tx] = k_norm[tx];
    chunk_metadata[KernelTraits::kChunkSize + tx] = gate[tx];
    chunk_metadata[2 * KernelTraits::kChunkSize + tx] = terminal_weight[tx];
    chunk_metadata[3 * KernelTraits::kChunkSize + tx] = gate_scale[tx];
  }
}

template <typename KernelTraits>
__device__ __forceinline__ void gdn_load_normalize_and_store_key(
    typename KernelTraits::Element* key_smem, const typename KernelTraits::Element* key,
    int num_k_heads, int k_head_idx, int64_t chunk_begin, float* k_norm, int valid_tokens,
    bool use_l2norm) {
  using Element = typename KernelTraits::Element;
  using KeySwizzle = GdnPrepareKeySwizzle<Element, KernelTraits::kHeadSize>;
  constexpr int kHdimBlocks = KernelTraits::kHeadSize / KernelTraits::kHdimBlockSize;
  constexpr int kSubgroupSize = KeySwizzle::kVectorsPerHdimBlock;
  static_assert(KeySwizzle::kVectorsPerRow == kHdimBlocks * kSubgroupSize);
  const int tx = int(threadIdx.x);
  const int wave = tx / KernelTraits::kThreadsPerWave;
  const int lane = tx % KernelTraits::kThreadsPerWave;
  const int row_in_block = lane / kSubgroupSize;
  const int vector_in_block = lane % kSubgroupSize;
  const int token_idx = wave * KeySwizzle::kRowsPerWave + row_in_block;
  const int64_t source_row_stride = int64_t(num_k_heads) * KernelTraits::kHeadSize;
  const Element* source = key + (chunk_begin * num_k_heads + k_head_idx) * KernelTraits::kHeadSize;
  typename CopyPolicy::Vector128 values[kHdimBlocks];
  alignas(8) float square_sums[2] = {};
  static_assert(KernelTraits::kElementsPerVector % 2 == 0);
#pragma unroll
  for (int hdim_block = 0; hdim_block < kHdimBlocks; ++hdim_block) {
    const int logical_vector = hdim_block * kSubgroupSize + vector_in_block;
    values[hdim_block] = {};
    if (token_idx < valid_tokens) {
      values[hdim_block] = CopyPolicy::load_128(source + int64_t(token_idx) * source_row_stride +
                                                logical_vector * KeySwizzle::kElementsPerVector);
    }
    const Element* elements = reinterpret_cast<const Element*>(&values[hdim_block]);
    if (use_l2norm && token_idx < valid_tokens) {
      alignas(8) float converted[KernelTraits::kElementsPerVector];
      vec_cast<float, Element>::template cast<KernelTraits::kElementsPerVector>(converted,
                                                                                elements);
#pragma unroll
      for (int element = 0; element < KernelTraits::kElementsPerVector; element += 2) {
        fma_f32x2(square_sums, converted + element, converted + element, square_sums);
      }
    }
  }
  float square_sum = square_sums[0] + square_sums[1];
  if (use_l2norm) {
#pragma unroll
    for (int offset = kSubgroupSize / 2; offset > 0; offset /= 2) {
      square_sum += __shfl_xor_sync(uint64_t(-1), square_sum, offset);
    }
  }
  const float norm = use_l2norm ? rsqrtf(square_sum > 1e-12f ? square_sum : 1e-12f) : 1.f;
  if (vector_in_block == 0) {
    k_norm[token_idx] = norm;
  }
#pragma unroll
  for (int hdim_block = 0; hdim_block < kHdimBlocks; ++hdim_block) {
    const int store_vector_in_block = vector_in_block ^ (lane >= 32 ? 1 : 0);
    const int store_vector = hdim_block * kSubgroupSize + store_vector_in_block;
    const int vector_offset = KeySwizzle::store_vector_offset(token_idx, store_vector);
    Element* elements = reinterpret_cast<Element*>(&values[hdim_block]);
    alignas(8) float converted[KernelTraits::kElementsPerVector];
    vec_cast<float, Element>::template cast<KernelTraits::kElementsPerVector>(converted, elements);
#pragma unroll
    for (int element = 0; element < KernelTraits::kElementsPerVector; element += 2) {
      fma_f32x2(converted + element, converted + element, norm);
    }
    vec_cast<Element, float>::template cast<KernelTraits::kElementsPerVector>(elements, converted);
    CopyPolicy::store_128(values[hdim_block],
                          key_smem + vector_offset * KeySwizzle::kElementsPerVector);
  }
}

template <typename KernelTraits, typename MatrixTensor>
__device__ __forceinline__ void gdn_build_transform_matrix(
    typename KernelTraits::Element* key_smem, typename KernelTraits::Element* matrix_smem,
    MatrixTensor matrix_tensor, const float* gate, const float* beta_smem, float* inverse_rows,
    typename KernelTraits::Element* inverse_scratch,
    typename KernelTraits::Element* prepared_output) {
  using Element = typename KernelTraits::Element;
  using KeyLayout = typename KernelTraits::KeySmemLayout;
  auto key_tensor = cute::make_tensor(cute::make_smem_ptr(key_smem), KeyLayout{});
  CollectiveCuteGemm<KernelTraits>{}.compute_gram_lower_triangular(
      key_tensor, matrix_tensor, GdnGramToMatrixEpilogue<Element>{.gate = gate, .beta = beta_smem});
  // Wave 0 solves the diagonal; the final wave can establish output writes
  // concurrently. All input operands are already in shared memory here.
  if (int(threadIdx.x) >= KernelTraits::kNumThreads - KernelTraits::kThreadsPerWave) {
    __builtin_htc_stg_b64_predicator(
        prepared_output, 0, uint64_t(0), true, false, true,
        int(threadIdx.x) == KernelTraits::kNumThreads - KernelTraits::kThreadsPerWave, 1,
        HPCC_ICMP_EQ);
  }
  CollectiveInverse<Element, BarrierPolicy, KernelTraits::kNumThreads>{}.compute(
      matrix_tensor, inverse_rows, inverse_scratch);
  if (int(threadIdx.x) >= KernelTraits::kNumThreads - KernelTraits::kThreadsPerWave) {
    // A/K publication in prepare follows this wait before the prefix is overwritten.
    __builtin_htc_arrive_gvmcnt(0);
  }
  for (int offset = int(threadIdx.x); offset < KernelTraits::kChunkSize * KernelTraits::kChunkSize;
       offset += KernelTraits::kNumThreads) {
    const int row = offset / KernelTraits::kChunkSize;
    const int col = offset % KernelTraits::kChunkSize;
    if (col <= row) {
      matrix_smem[offset] = GdnConvert<Element>::from_float(
          GdnConvert<Element>::to_float(matrix_smem[offset]) * beta_smem[col]);
    }
  }
}

template <typename KernelTraits, typename Params, typename MatrixTensor, typename ValueTensor>
__device__ __forceinline__ void gdn_compute_and_store_chunk_output(
    const Params& params, MatrixTensor matrix_tensor, ValueTensor value_tensor, int64_t chunk_begin,
    int valid_tokens, int state_head_idx) {
  typename KernelTraits::Element* output =
      params.output + (chunk_begin * params.num_o_heads + state_head_idx) * KernelTraits::kHeadSize;
  CollectiveCuteGemm<KernelTraits>{}.compute_and_store_global(
      matrix_tensor, value_tensor, output, int64_t(params.num_o_heads) * KernelTraits::kHeadSize,
      valid_tokens);
}

template <typename KernelTraits, int vectors_per_thread>
__device__ __forceinline__ void gdn_load_key_shared_to_register_for_state(
    const typename KernelTraits::Element* key_smem,
    CopyPolicy::Vector128 (&key_registers)[vectors_per_thread]) {
  using Element = typename KernelTraits::Element;
#pragma unroll
  for (int vector_in_thread = 0; vector_in_thread < vectors_per_thread; ++vector_in_thread) {
    const int vector_idx = int(threadIdx.x) + vector_in_thread * KernelTraits::kNumThreads;
    const int token_idx = vector_idx / KernelTraits::kVectorsPerRow;
    const int vector_in_token = vector_idx % KernelTraits::kVectorsPerRow;
    const int physical_vector = vector_in_token ^ (token_idx % 8 >= 4 ? 1 : 0);
    const int vector_offset =
        GdnPrepareKeySwizzle<Element, KernelTraits::kHeadSize>::store_vector_offset(
            token_idx, physical_vector);
    key_registers[vector_in_thread] =
        CopyPolicy::load_128(key_smem + vector_offset * KernelTraits::kElementsPerVector);
  }
}

template <typename KernelTraits, int vectors_per_thread>
__device__ __forceinline__ void gdn_scale_and_store_key_register_to_shared_for_state(
    typename KernelTraits::Element* key_smem, const float* gate_scale,
    CopyPolicy::Vector128 (&key_registers)[vectors_per_thread]) {
  using Element = typename KernelTraits::Element;
#pragma unroll
  for (int vector_in_thread = 0; vector_in_thread < vectors_per_thread; ++vector_in_thread) {
    const int vector_idx = int(threadIdx.x) + vector_in_thread * KernelTraits::kNumThreads;
    const int token_idx = vector_idx / KernelTraits::kVectorsPerRow;
    const int vector_in_token = vector_idx % KernelTraits::kVectorsPerRow;
    const int physical_vector = vector_in_token ^ (token_idx % 8 >= 4 ? 1 : 0);
    const int vector_offset =
        GdnPrepareKeySwizzle<Element, KernelTraits::kHeadSize>::store_vector_offset(
            token_idx, physical_vector);
    Element* elements = reinterpret_cast<Element*>(&key_registers[vector_in_thread]);
    static_assert(KernelTraits::kElementsPerVector % 2 == 0);
    alignas(8) float converted[KernelTraits::kElementsPerVector];
    vec_cast<float, Element>::template cast<KernelTraits::kElementsPerVector>(converted, elements);
#pragma unroll
    for (int element = 0; element < KernelTraits::kElementsPerVector; element += 2) {
      fma_f32x2(converted + element, converted + element, gate_scale[token_idx]);
    }
    vec_cast<Element, float>::template cast<KernelTraits::kElementsPerVector>(elements, converted);
    CopyPolicy::store_128(key_registers[vector_in_thread],
                          key_smem + vector_offset * KernelTraits::kElementsPerVector);
  }
}

template <typename KernelTraits, typename Params, typename MatrixTensor, typename KeyTensor>
__device__ __forceinline__ void gdn_compute_and_store_chunk_state_update(const Params& params,
                                                                         MatrixTensor matrix_tensor,
                                                                         KeyTensor key_tensor,
                                                                         int slot,
                                                                         int state_head_idx) {
  typename KernelTraits::Element* w =
      params.w_scratch +
      int64_t(slot * params.num_sab_heads + state_head_idx) * KernelTraits::kChunkElements;
  CollectiveCuteGemm<KernelTraits>{}.compute_with_transposed_rhs_and_store_global(
      matrix_tensor, key_tensor, w, KernelTraits::kHeadSize);
}

template <typename Element, bool is_gva, bool needs_beta, bool needs_alpha,
          bool init_state_from_input, bool enable_checkpointing>
__global__ void gdn_prefill_prepare_kernel(
    GdnPrefillParams<Element, is_gva, needs_beta, needs_alpha, init_state_from_input,
                     enable_checkpointing>
        params) {
  using KernelTraits = GdnPrefillKernelTraits<Element>;
  constexpr int kVectorsPerThread = KernelTraits::kChunkVectors / KernelTraits::kNumThreads;
  __shared__ __align__(16) Element k_smem[KernelTraits::kChunkElements];
  __shared__ __align__(16) Element v_smem[KernelTraits::kChunkElements];
  __shared__ __align__(16) Element matrix_smem[KernelTraits::kChunkSize * KernelTraits::kChunkSize];
  __shared__ __align__(16)
      Element inverse_scratch[CollectiveInverse<Element, BarrierPolicy,
                                                KernelTraits::kNumThreads>::kScratchElements];
  __shared__ float inverse_rows[KernelTraits::kChunkSize];
  __shared__ float k_norm[KernelTraits::kChunkSize];
  __shared__ float gate[KernelTraits::kChunkSize];
  __shared__ float terminal_weight[KernelTraits::kChunkSize];
  __shared__ float gate_scale[KernelTraits::kChunkSize];
  __shared__ float beta_smem[KernelTraits::kChunkSize];

  const int state_head_idx = int(blockIdx.x) % params.num_sab_heads;
  const int slot = int(blockIdx.x) / params.num_sab_heads;
  int seq_idx = 0;
  int chunk_idx = 0;
  int64_t chunk_begin = 0;
  int valid_tokens = 0;
  if (!gdn_resolve_chunk(params, slot, seq_idx, chunk_idx, chunk_begin, valid_tokens)) {
    return;
  }
  const int k_head_idx = gdn_k_head<is_gva>(params, state_head_idx);
  const int v_head_idx = gdn_v_head<is_gva>(params, state_head_idx);

  // Step 1: Load V and form the per-token recurrence coefficients.
  // decay_alpha[i] = input alpha[i] when enabled, otherwise 1
  // gate[t] = sum(log2(decay_alpha[i] + 1e-10), i = 0 through t)
  // beta_smem[t] = input beta[t] when enabled, otherwise 1; invalid rows use zero
  CopyPolicy::Vector128 value_registers[kVectorsPerThread];
  gdn_load_value_global_to_register<KernelTraits>(params.v, params.num_v_heads, v_head_idx,
                                                  chunk_begin, valid_tokens, value_registers);
  gdn_load_gate_and_beta<KernelTraits, needs_beta, needs_alpha>(
      params, gate, beta_smem, chunk_begin, valid_tokens, state_head_idx);
  gdn_store_value_register_to_shared<KernelTraits>(v_smem, value_registers);
  // Step 2: Load each K vector once, optionally L2-normalize each row, and store
  // normalized_k in one 242-swizzled shared-memory copy.
  // k_norm[t] = 1 / sqrt(max(sum(K[t, d] * K[t, d] over d), 1e-12)) when enabled,
  // otherwise k_norm[t] = 1
  // normalized_k[t, d] = K[t, d] * k_norm[t]
  // Each lane in an eight-lane row group keeps its two vectors in registers through
  // normalization.
  // Lanes 32-63 exchange adjacent 128-bit store destinations.
  gdn_load_normalize_and_store_key<KernelTraits>(k_smem, params.k, params.num_k_heads, k_head_idx,
                                                 chunk_begin, k_norm, valid_tokens,
                                                 params.use_qk_l2norm_in_kernel);
  sync_threads();
  // Step 3: Derive and save the prefix and suffix decay factors used by later stages.
  // terminal_weight[t] = exp2(gate[last] - gate[t])
  //                    = product(decay_alpha[i] + 1e-10, i = t + 1 through last)
  // gate_scale[t] = exp2(gate[t])
  //               = product(decay_alpha[i] + 1e-10, i = 0 through t)
  gdn_store_chunk_metadata<KernelTraits>(params, k_norm, gate, terminal_weight, gate_scale, slot,
                                         state_head_idx, valid_tokens);
  sync_threads();

  auto k_transposed_tensor = cute::make_tensor(cute::make_smem_ptr(k_smem),
                                               typename KernelTraits::KeyTransposedSmemLayout{});
  auto v_tensor =
      cute::make_tensor(cute::make_smem_ptr(v_smem), typename KernelTraits::ChunkSmemLayout{});
  auto matrix_tensor = cute::make_tensor(cute::make_smem_ptr(matrix_smem),
                                         typename KernelTraits::SquareSmemLayout{});
  // Step 4: Build the causal delta-rule transform A from the normalized-key Gram matrix.
  // gram[i, j] = sum(normalized_k[i, d] * normalized_k[j, d] over d)
  // M[i, j] = 1                                                        when i == j
  // M[i, j] = beta_smem[i] * exp2(gate[i] - gate[j]) * gram[i, j]     when j < i
  // M[i, j] = 0                                                        when j > i
  // exp2(gate[i] - gate[j]) = product(decay_alpha[t] + 1e-10, t = j + 1 through i)
  // inverse_m[i, j] = inverse(M)[i, j]
  // A[i, j] = inverse_m[i, j] * beta_smem[j]
  // The Gram MMA epilogue creates M directly, avoiding a separate Gram store and reload.
  gdn_build_transform_matrix<KernelTraits>(
      k_smem, matrix_smem, matrix_tensor, gate, beta_smem, inverse_rows, inverse_scratch,
      params.output +
          (chunk_begin * params.num_o_heads + state_head_idx) * KernelTraits::kHeadSize);

  // Scale the normalized key for the cross-chunk state update.
  // Gram readers have finished; K scaling is independent of the final A column scaling.
  // state_key[t, d] = normalized_k[t, d] * gate_scale[t]
  CopyPolicy::Vector128 key_registers[kVectorsPerThread];
  gdn_load_key_shared_to_register_for_state<KernelTraits>(k_smem, key_registers);
  gdn_scale_and_store_key_register_to_shared_for_state<KernelTraits>(k_smem, gate_scale,
                                                                     key_registers);

  // Publish A and the scaled K together. The two following GEMMs read these
  // operands and write disjoint global outputs, so they need no intervening barrier.
  sync_threads();

  // Step 5: Compute and store the chunk-local prepared value.
  // prepared_value[i, d] = sum(A[i, j] * V[j, d], j = 0 through i)
  // Each MMA accumulator owner stores its four adjacent values directly to global memory.
  gdn_compute_and_store_chunk_output<KernelTraits>(params, matrix_tensor, v_tensor, chunk_begin,
                                                   valid_tokens, state_head_idx);

  // Step 6: Compute the prepared state-update weights for the state kernel.
  // W[i, d] = sum(A[i, j] * state_key[j, d], j = 0 through i)
  // Each MMA accumulator owner stores its four adjacent values directly to W scratch.
  gdn_compute_and_store_chunk_state_update<KernelTraits>(params, matrix_tensor, k_transposed_tensor,
                                                         slot, state_head_idx);
}

template <typename KernelTraits, typename LoadSmemLayout, int thread_group = 0>
__device__ __forceinline__ void gdn_state_load_operand_global_to_shared(
    typename KernelTraits::Element* operand_smem, const typename KernelTraits::Element* source,
    int64_t source_row_stride, int valid_rows, int source_swizzle_offset) {
  const int thread_idx = int(threadIdx.x) + thread_group * KernelTraits::kNumThreads;
  const int row = thread_idx / KernelTraits::kVectorsPerHdimBlock;
  const int vector_in_block = thread_idx % KernelTraits::kVectorsPerHdimBlock;
  // Keep ldg_bsm destinations lane-contiguous. Each operand applies its
  // matching physical-layout permutation to the global source address.
#pragma unroll
  for (int hdim_block = 0; hdim_block < KernelTraits::kHeadSize / KernelTraits::kHdimBlockSize;
       ++hdim_block) {
    const int column = hdim_block * KernelTraits::kHdimBlockSize +
                       vector_in_block * KernelTraits::kElementsPerVector;
    const auto* source_vector =
        source + int64_t(row) * source_row_stride + column + source_swizzle_offset;
    auto* destination_vector = operand_smem + LoadSmemLayout{}(row, column);
    flash::copy_b128_bsm_async(source_vector, destination_vector, row < valid_rows);
  }
}

template <typename KernelTraits, typename Params>
__device__ __forceinline__ void gdn_state_load_w_global_to_shared(
    const Params& params, typename KernelTraits::Element* operand_smem, int slot,
    int state_head_idx) {
  const typename KernelTraits::Element* source =
      params.w_scratch +
      int64_t(slot * params.num_sab_heads + state_head_idx) * KernelTraits::kChunkElements;
  gdn_state_load_operand_global_to_shared<KernelTraits, typename KernelTraits::WLoadSmemLayout>(
      operand_smem, source, KernelTraits::kHeadSize, KernelTraits::kChunkSize,
      KernelTraits::w_source_swizzle_offset(int(threadIdx.x)));
  if constexpr (KernelTraits::kDirectStateProjection) {
    gdn_state_load_operand_global_to_shared<KernelTraits, typename KernelTraits::WLoadSmemLayout,
                                            1>(
        operand_smem, source, KernelTraits::kHeadSize, KernelTraits::kChunkSize,
        KernelTraits::w_source_swizzle_offset(int(threadIdx.x) + KernelTraits::kNumThreads));
  }
}

template <typename KernelTraits, typename Params>
__device__ __forceinline__ void gdn_state_load_key_global_to_shared(
    const Params& params, typename KernelTraits::Element* operand_smem, int64_t chunk_begin,
    int valid_tokens, int k_head_idx) {
  const typename KernelTraits::Element* source =
      params.k + (chunk_begin * params.num_k_heads + k_head_idx) * KernelTraits::kHeadSize;
  gdn_state_load_operand_global_to_shared<KernelTraits, typename KernelTraits::KeyLoadSmemLayout>(
      operand_smem, source, int64_t(params.num_k_heads) * KernelTraits::kHeadSize, valid_tokens,
      KernelTraits::key_source_swizzle_offset(int(threadIdx.x)));
  if constexpr (KernelTraits::kDirectStateProjection) {
    gdn_state_load_operand_global_to_shared<KernelTraits, typename KernelTraits::KeyLoadSmemLayout,
                                            1>(
        operand_smem, source, int64_t(params.num_k_heads) * KernelTraits::kHeadSize, valid_tokens,
        KernelTraits::key_source_swizzle_offset(int(threadIdx.x) + KernelTraits::kNumThreads));
  }
}

template <typename KernelTraits, bool init_state_from_input, typename Params,
          typename StateFragment>
__device__ __forceinline__ void gdn_state_initialize_fragment(const Params& params,
                                                              StateFragment& state_fragment,
                                                              int64_t state_base, int value_base) {
  if constexpr (init_state_from_input) {
    auto input_state_tensor =
        cute::make_tensor(cute::make_gmem_ptr(params.input_state + state_base +
                                              int64_t(value_base) * KernelTraits::kHeadSize),
                          cute::make_shape(cute::Int<KernelTraits::kValueTile>{},
                                           cute::Int<KernelTraits::kHeadSize>{}),
                          cute::make_stride(cute::Int<KernelTraits::kHeadSize>{}, cute::Int<1>{}));
    CollectiveStateGemm<KernelTraits>{}.load_state(state_fragment, input_state_tensor);
  } else {
    cute::clear(state_fragment);
  }
}

template <typename KernelTraits, typename Params, typename StateFragment>
__device__ __forceinline__ void gdn_state_stage_fragment(
    const Params& params, const StateFragment& state_fragment,
    typename KernelTraits::Element* state_value_smem, int slot, int state_head_idx,
    int value_base) {
  auto state_tensor = cute::make_tensor(cute::make_smem_ptr(state_value_smem),
                                        typename KernelTraits::StateSmemLayout{});
  typename KernelTraits::Element* history = params.h_scratch +
                                            int64_t(slot * params.num_sab_heads + state_head_idx) *
                                                KernelTraits::kHeadSize * KernelTraits::kHeadSize +
                                            int64_t(value_base) * KernelTraits::kHeadSize;
  auto history_tensor = cute::make_tensor(
      cute::make_gmem_ptr(history),
      cute::make_shape(cute::Int<KernelTraits::kValueTile>{}, cute::Int<KernelTraits::kHeadSize>{}),
      cute::make_stride(cute::Int<KernelTraits::kHeadSize>{}, cute::Int<1>{}));
  // Materialize an Element view of the persistent fp32 C fragment in BSM for
  // the projection MMA, and save the same pre-update view for the output kernel.
  CollectiveStateGemm<KernelTraits>{}.stage_state(state_fragment, state_tensor, history_tensor);
}

template <typename KernelTraits, typename TensorW, typename TensorState>
__device__ __forceinline__ auto gdn_state_compute_projection(TensorW matrix_w,
                                                             TensorState matrix_state) {
  return CollectiveStateGemm<KernelTraits>{}.compute_projection(matrix_w, matrix_state);
}

template <typename KernelTraits, typename Params>
__device__ __forceinline__ auto gdn_state_load_prepared_value(const Params& params,
                                                              int64_t chunk_begin, int valid_tokens,
                                                              int state_head_idx, int value_base) {
  using Element = typename KernelTraits::Element;
  typename KernelTraits::ProjectionTiledMma tiled_mma;
  auto value_fragment = cute::make_tensor_like<Element>(cute::partition_fragment_C(
      tiled_mma,
      cute::Shape<cute::Int<KernelTraits::kChunkSize>, cute::Int<KernelTraits::kValueTile>>{}));
  auto thread_mma = tiled_mma.get_thread_slice(int(threadIdx.x));
  auto identity_tensor = cute::make_identity_tensor(
      cute::Shape<cute::Int<KernelTraits::kChunkSize>, cute::Int<KernelTraits::kValueTile>>{});
  auto coordinates = thread_mma.partition_C(identity_tensor);
  CUTE_STATIC_ASSERT_V(cute::size(coordinates) == cute::size(value_fragment));
  CUTE_STATIC_ASSERT_V(cute::size<0>(value_fragment) == cute::Int<4>{});
#pragma unroll
  for (int fragment_idx = 0; fragment_idx < cute::size(value_fragment); fragment_idx += 4) {
    const auto coordinate = coordinates(fragment_idx);
    const int token_idx = int(cute::get<0>(coordinate));
    const int value_idx = int(cute::get<1>(coordinate));
    auto values = cute::make_tensor<Element>(cute::Shape<cute::_4>{});
    cute::clear(values);
    if (token_idx < valid_tokens) {
      const int64_t output_offset =
          ((chunk_begin + token_idx) * params.num_o_heads + state_head_idx) *
              KernelTraits::kHeadSize +
          value_base + value_idx;
      auto source = cute::make_tensor(cute::make_gmem_ptr(params.output + output_offset),
                                      cute::Layout<cute::Shape<cute::_4>>{});
      cute::copy(typename KernelTraits::SmemCopyAtom64{}, source, values);
    }
#pragma unroll
    for (int value = 0; value < 4; ++value) {
      value_fragment(fragment_idx + value) = values(value);
    }
  }
  return value_fragment;
}

template <typename KernelTraits, typename Params, typename ProjectionFragment,
          typename ValueFragment>
__device__ __forceinline__ void gdn_state_store_projection_and_value(
    const Params& params, const ProjectionFragment& projection_fragment,
    ValueFragment& value_fragment, typename KernelTraits::Element* state_value_smem,
    int64_t chunk_begin, int valid_tokens, int state_head_idx, int value_base) {
  using Element = typename KernelTraits::Element;
  typename KernelTraits::ProjectionTiledMma tiled_mma;
  auto thread_mma = tiled_mma.get_thread_slice(int(threadIdx.x));
  auto identity_tensor = cute::make_identity_tensor(
      cute::Shape<cute::Int<KernelTraits::kChunkSize>, cute::Int<KernelTraits::kValueTile>>{});
  auto coordinates = thread_mma.partition_C(identity_tensor);
  CUTE_STATIC_ASSERT_V(cute::size(coordinates) == cute::size(projection_fragment));
  CUTE_STATIC_ASSERT_V(cute::size(value_fragment) == cute::size(projection_fragment));
  CUTE_STATIC_ASSERT_V(cute::size<0>(projection_fragment) == cute::Int<4>{});
  // Form the per-token update value: prepared_value - W * state^T. Keep the
  // corrected value in output and stage it for the recurrent state MMA. Each
  // C-fragment atom owns four adjacent values in one token row. Reuse the
  // prefetched U fragment and convert R only once for its global/shared copies.
#pragma unroll
  for (int fragment_idx = 0; fragment_idx < cute::size(projection_fragment); fragment_idx += 4) {
    const auto coordinate = coordinates(fragment_idx);
    const int token_idx = int(cute::get<0>(coordinate));
    const int value_idx = int(cute::get<1>(coordinate));
    auto corrected_values = cute::make_tensor<Element>(cute::Shape<cute::_4>{});
    cute::clear(corrected_values);
    if (token_idx < valid_tokens) {
      const int64_t output_offset =
          ((chunk_begin + token_idx) * params.num_o_heads + state_head_idx) *
              KernelTraits::kHeadSize +
          value_base + value_idx;
      auto output_vector = cute::make_tensor(cute::make_gmem_ptr(params.output + output_offset),
                                             cute::Layout<cute::Shape<cute::_4>>{});
#pragma unroll
      for (int value = 0; value < 4; ++value) {
        corrected_values(value) = value_fragment(fragment_idx + value);
      }
      alignas(8) float values[4];
      vec_cast<float, Element>::template cast<4>(values, &corrected_values(0));
#pragma unroll
      for (int value = 0; value < 4; ++value) {
        values[value] -= projection_fragment(fragment_idx + value);
      }
      vec_cast<Element, float>::template cast<4>(&corrected_values(0), values);
      cute::copy(typename KernelTraits::SmemCopyAtom64{}, corrected_values, output_vector);
    }
#pragma unroll
    for (int value = 0; value < 4; ++value) {
      value_fragment(fragment_idx + value) = corrected_values(value);
    }
  }
  auto value_tensor = cute::make_tensor(cute::make_smem_ptr(state_value_smem),
                                        typename KernelTraits::ValueSmemLayout{});
  CollectiveStateGemm<KernelTraits>{}.store_value(value_fragment, value_tensor);
}

template <typename KernelTraits, typename Params>
__device__ __forceinline__ void gdn_state_load_metadata(const Params& params, float* key_scale,
                                                        float* gate_scale, int slot,
                                                        int state_head_idx) {
  const int tx = int(threadIdx.x);
  if (tx < KernelTraits::kChunkSize) {
    const float* chunk_metadata =
        params.chunk_metadata_scratch +
        int64_t(slot * params.num_sab_heads + state_head_idx) * 4 * KernelTraits::kChunkSize;
    key_scale[tx] = chunk_metadata[tx] * chunk_metadata[2 * KernelTraits::kChunkSize + tx];
    gate_scale[tx] = chunk_metadata[3 * KernelTraits::kChunkSize + tx];
  }
}

template <typename KernelTraits, int thread_group = 0>
__device__ __forceinline__ void gdn_state_scale_key(typename KernelTraits::Element* operand_smem,
                                                    const float* key_scale, int valid_tokens) {
  using Element = typename KernelTraits::Element;
  const int tx = int(threadIdx.x) + thread_group * KernelTraits::kNumThreads;
  const int token_idx = tx / KernelTraits::kVectorsPerHdimBlock;
  const int vector_in_block = tx % KernelTraits::kVectorsPerHdimBlock;
#pragma unroll
  for (int hdim_block = 0; hdim_block < KernelTraits::kHeadSize / KernelTraits::kHdimBlockSize;
       ++hdim_block) {
    const int column = hdim_block * KernelTraits::kHdimBlockSize +
                       vector_in_block * KernelTraits::kElementsPerVector;
    const int element_offset = typename KernelTraits::KeyLoadSmemLayout{}(token_idx, column);
    typename CopyPolicy::Vector128 values{};
    if (token_idx < valid_tokens) {
      values = CopyPolicy::load_128(operand_smem + element_offset);
      Element* elements = reinterpret_cast<Element*>(&values);
      static_assert(KernelTraits::kElementsPerVector % 2 == 0);
      alignas(8) float converted[KernelTraits::kElementsPerVector];
      vec_cast<float, Element>::template cast<KernelTraits::kElementsPerVector>(converted,
                                                                                elements);
#pragma unroll
      for (int element = 0; element < KernelTraits::kElementsPerVector; element += 2) {
        fma_f32x2(converted + element, converted + element, key_scale[token_idx]);
      }
      vec_cast<Element, float>::template cast<KernelTraits::kElementsPerVector>(elements,
                                                                                converted);
    }
    CopyPolicy::store_128(values, operand_smem + element_offset);
  }
}

template <typename KernelTraits, typename TensorValue, typename TensorKey, typename StateFragment>
__device__ __forceinline__ void gdn_state_accumulate_increment(TensorValue matrix_value,
                                                               TensorKey matrix_key,
                                                               StateFragment& state_fragment,
                                                               float block_decay) {
  // Reuse the increment MMA's fp32 C fragment as the recurrent state:
  // state = block_decay * state + value[value_tile, 64] * key[64, 128].
  CUTE_STATIC_ASSERT_V(cute::size(state_fragment) % cute::Int<2>{} == cute::Int<0>{});
#pragma unroll
  for (int value = 0; value < cute::size(state_fragment); value += 2) {
    alignas(8) float values[2] = {state_fragment(value), state_fragment(value + 1)};
    fma_f32x2(values, values, block_decay);
    state_fragment(value) = values[0];
    state_fragment(value + 1) = values[1];
  }
  CollectiveStateGemm<KernelTraits>{}.accumulate_state(matrix_value, matrix_key, state_fragment);
}

template <typename KernelTraits, typename Params, typename StateFragment>
__device__ __forceinline__ void gdn_state_store_checkpoint(const Params& params,
                                                           const StateFragment& state_fragment,
                                                           int seq_idx, int checkpoint_idx,
                                                           int state_head_idx, int value_base) {
  const int64_t checkpoint_base =
      (params.checkpoint_cu_starts[seq_idx] + checkpoint_idx) * params.num_sab_heads *
          KernelTraits::kHeadSize * KernelTraits::kHeadSize +
      int64_t(state_head_idx) * KernelTraits::kHeadSize * KernelTraits::kHeadSize +
      int64_t(value_base) * KernelTraits::kHeadSize;
  auto checkpoint_tensor = cute::make_tensor(
      cute::make_gmem_ptr(params.state_checkpoints + checkpoint_base),
      cute::make_shape(cute::Int<KernelTraits::kValueTile>{}, cute::Int<KernelTraits::kHeadSize>{}),
      cute::make_stride(cute::Int<KernelTraits::kHeadSize>{}, cute::Int<1>{}));
  CollectiveStateGemm<KernelTraits>{}.store_state(state_fragment, checkpoint_tensor);
}

template <typename KernelTraits, typename Params, typename StateFragment>
__device__ __forceinline__ void gdn_state_store_final(const Params& params,
                                                      const StateFragment& state_fragment,
                                                      int64_t state_base, int value_base) {
  auto output_state_tensor = cute::make_tensor(
      cute::make_gmem_ptr(params.output_state + state_base +
                          int64_t(value_base) * KernelTraits::kHeadSize),
      cute::make_shape(cute::Int<KernelTraits::kValueTile>{}, cute::Int<KernelTraits::kHeadSize>{}),
      cute::make_stride(cute::Int<KernelTraits::kHeadSize>{}, cute::Int<1>{}));
  CollectiveStateGemm<KernelTraits>{}.store_state(state_fragment, output_state_tensor);
}

template <int value_tile, typename Element, bool is_gva, bool needs_beta, bool needs_alpha,
          bool init_state_from_input, bool enable_checkpointing>
__global__ void gdn_prefill_state_kernel(
    GdnPrefillParams<Element, is_gva, needs_beta, needs_alpha, init_state_from_input,
                     enable_checkpointing>
        params) {
  using KernelTraits = GdnPrefillStateKernelTraits<Element, value_tile>;
  __shared__ __align__(16) Element operand_smem[KernelTraits::kChunkElements];
  __shared__ __align__(16) Element state_value_smem[KernelTraits::kStateValueSmemElements];
  __shared__ float key_scale[KernelTraits::kChunkSize];
  __shared__ float gate_scale[KernelTraits::kChunkSize];

  const int value_tile_idx = int(blockIdx.x) % (KernelTraits::kHeadSize / value_tile);
  const int work = int(blockIdx.x) / (KernelTraits::kHeadSize / value_tile);
  const int state_head_idx = work % params.num_sab_heads;
  const int seq_idx = work / params.num_sab_heads;
  const int value_base = value_tile_idx * value_tile;
  const int k_head_idx = gdn_k_head<is_gva>(params, state_head_idx);
  const int64_t seq_begin = params.cu_seqlens[seq_idx];
  const int64_t seq_end = params.cu_seqlens[seq_idx + 1];
  if (seq_begin == seq_end) {
    return;
  }

  const int64_t state_base = int64_t(seq_idx * params.num_sab_heads + state_head_idx) *
                             KernelTraits::kHeadSize * KernelTraits::kHeadSize;
  // Each CTA owns one (sequence, state head, value tile). The recurrent state
  // remains in this fp32 MMA accumulator fragment across all chunks:
  // S_0 = input_state[value_tile, K] when enabled, otherwise S_0 = 0.
  auto state_fragment = CollectiveStateGemm<KernelTraits>{}.make_state_fragment();
  gdn_state_initialize_fragment<KernelTraits, init_state_from_input>(params, state_fragment,
                                                                     state_base, value_base);

  const int num_chunks =
      int((seq_end - seq_begin + KernelTraits::kChunkSize - 1) / KernelTraits::kChunkSize);
  const int slot_base = gdn_sequence_chunk_base(params, seq_idx);

  for (int chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
    const int slot = slot_base + chunk_idx;
    const int64_t chunk_begin = seq_begin + int64_t(chunk_idx) * KernelTraits::kChunkSize;
    const int64_t remaining_tokens = seq_end - chunk_begin;
    const int valid_tokens = int(
        remaining_tokens < KernelTraits::kChunkSize ? remaining_tokens : KernelTraits::kChunkSize);
    // In the formulas below, c = chunk_idx, T = valid_tokens, and K = head size.

    // 1. Load the prepared chunk transform and prepare the incoming state:
    // H_c = S_c,
    // W_c = A_c * (K_tilde_c .* prefix_decay_c[:, None]),
    // where prefix_decay_c[t] = product_{j=0}^{t} alpha_c[j]. H_c is also
    // published to h_scratch for the output stage. BV32 stages S/H while W's
    // asynchronous copy runs; BV64 streams H while projecting S below.
    gdn_state_load_w_global_to_shared<KernelTraits>(params, operand_smem, slot, state_head_idx);
    if constexpr (!KernelTraits::kDirectStateProjection) {
      gdn_state_stage_fragment<KernelTraits>(params, state_fragment, state_value_smem, slot,
                                             state_head_idx, value_base);
    }
    CopyPolicy::wait_global_to_shared();

    // 2. Project the incoming state into this chunk's token/value space:
    // P_c[T, value_tile] = W_c[T, K] * S_c^T[K, value_tile].
    // U is independent of P; fetch it before the projection consumes W/S.
    auto value_fragment = gdn_state_load_prepared_value<KernelTraits>(
        params, chunk_begin, valid_tokens, state_head_idx, value_base);
    auto w_tensor =
        cute::make_tensor(cute::make_smem_ptr(operand_smem), typename KernelTraits::WSmemLayout{});
    auto projection_fragment = [&]() {
      if constexpr (KernelTraits::kDirectStateProjection) {
        Element* history = params.h_scratch +
                           int64_t(slot * params.num_sab_heads + state_head_idx) *
                               KernelTraits::kHeadSize * KernelTraits::kHeadSize +
                           int64_t(value_base) * KernelTraits::kHeadSize;
        auto history_tensor = cute::make_tensor(
            cute::make_gmem_ptr(history),
            cute::make_shape(cute::Int<KernelTraits::kValueTile>{},
                             cute::Int<KernelTraits::kHeadSize>{}),
            cute::make_stride(cute::Int<KernelTraits::kHeadSize>{}, cute::Int<1>{}));
        return CollectiveStateGemm<KernelTraits>{}.project_state(w_tensor, state_fragment,
                                                                 history_tensor);
      } else {
        auto state_tensor = cute::make_tensor(cute::make_smem_ptr(state_value_smem),
                                              typename KernelTraits::StateSmemLayout{});
        return gdn_state_compute_projection<KernelTraits>(w_tensor, state_tensor);
      }
    }();
    // Projection has finished reading W and, for BV32, the staged state.
    // Reuse the BSM allocations for scaled K and the corrected value tile.
    sync_threads();

    // 3. Form the corrected chunk value and load its recurrence scales:
    // U_c = A_c * V_c,
    // R_c = U_c - P_c,
    // key_scale_c[t] = k_norm_c[t] * product_{j=t+1}^{T-1} alpha_c[j],
    // gate_scale_c[t] = product_{j=0}^{t} alpha_c[j].
    gdn_state_load_metadata<KernelTraits>(params, key_scale, gate_scale, slot, state_head_idx);
    gdn_state_load_key_global_to_shared<KernelTraits>(params, operand_smem, chunk_begin,
                                                      valid_tokens, k_head_idx);
    gdn_state_store_projection_and_value<KernelTraits>(params, projection_fragment, value_fragment,
                                                       state_value_smem, chunk_begin, valid_tokens,
                                                       state_head_idx, value_base);
    CopyPolicy::wait_global_to_shared();

    // 4. Apply the per-token key scale before the increment MMA consumes K:
    // K_bar_c[t, :] = key_scale_c[t] * K_c[t, :]
    //                 = K_tilde_c[t, :] * product_{j=t+1}^{T-1} alpha_c[j].
    gdn_state_scale_key<KernelTraits>(operand_smem, key_scale, valid_tokens);
    if constexpr (KernelTraits::kDirectStateProjection) {
      gdn_state_scale_key<KernelTraits, 1>(operand_smem, key_scale, valid_tokens);
    }
    sync_threads();

    // 5. Decay the persistent state and add this chunk's outer-product sum:
    // decay_c = gate_scale_c[T - 1] = product_{j=0}^{T-1} alpha_c[j],
    // S_{c+1} = decay_c * S_c + R_c^T[value_tile, T] * K_bar_c[T, K].
    // The second term is accumulated with lds_trans-fed MMA operands.
    auto value_transposed_tensor = cute::make_tensor(
        cute::make_smem_ptr(reinterpret_cast<typename KernelTraits::MmaElement*>(state_value_smem)),
        typename KernelTraits::ValueTransposedSmemLayout{});
    auto key_transposed_tensor = cute::make_tensor(
        cute::make_smem_ptr(reinterpret_cast<typename KernelTraits::MmaElement*>(operand_smem)),
        typename KernelTraits::KeyTransposedSmemLayout{});
    gdn_state_accumulate_increment<KernelTraits>(value_transposed_tensor, key_transposed_tensor,
                                                 state_fragment, gate_scale[valid_tokens - 1]);

    if constexpr (enable_checkpointing) {
      // Checkpoints materialize the register-resident state only at requested
      // chunk boundaries: checkpoint[checkpoint_idx] = S_{c+1}. They are not
      // part of the hot recurrence otherwise.
      const int tokens_processed = (chunk_idx + 1) * KernelTraits::kChunkSize;
      if (tokens_processed <= seq_end - seq_begin &&
          tokens_processed % params.checkpoint_every_n_tokens == 0) {
        const int checkpoint_idx = tokens_processed / params.checkpoint_every_n_tokens - 1;
        gdn_state_store_checkpoint<KernelTraits>(params, state_fragment, seq_idx, checkpoint_idx,
                                                 state_head_idx, value_base);
      }
    }
    sync_threads();
  }

  // Materialize the final register-resident state: output_state = S_num_chunks.
  gdn_state_store_final<KernelTraits>(params, state_fragment, state_base, value_base);
}

template <typename KernelTraits, typename DestinationLayout, bool apply_swizzle>
__device__ __forceinline__ void gdn_output_load_operand_global_to_shared(
    typename KernelTraits::Element* destination, const typename KernelTraits::Element* source,
    int64_t source_row_stride, int valid_rows) {
  const int thread_idx = int(threadIdx.x);
  const int row = thread_idx / KernelTraits::kVectorsPerHdimBlock;
  const int vector_in_block = thread_idx % KernelTraits::kVectorsPerHdimBlock;
  constexpr int kColumns = cute::size<1>(DestinationLayout{});
  // Q/K/state use a source-side 242 permutation so direct ldg_bsm can retain
  // lane-contiguous destinations. Value panels remain row-major for lds_trans.
#pragma unroll
  for (int hdim_block = 0; hdim_block < kColumns / KernelTraits::kHdimBlockSize; ++hdim_block) {
    const int column = hdim_block * KernelTraits::kHdimBlockSize +
                       vector_in_block * KernelTraits::kElementsPerVector;
    const int source_offset = apply_swizzle ? KernelTraits::source_swizzle_offset(thread_idx) : 0;
    const auto* source_vector = source + int64_t(row) * source_row_stride + column + source_offset;
    auto* destination_vector = destination + DestinationLayout{}(row, column);
    flash::copy_b128_bsm_async(source_vector, destination_vector, row < valid_rows);
  }
}

template <typename KernelTraits, bool is_gva, typename Params>
__device__ __forceinline__ void gdn_output_load_query_global_to_shared(
    const Params& params, typename KernelTraits::Element* query_smem, int64_t chunk_begin,
    int valid_tokens, int state_head_idx) {
  const int q_head_idx = gdn_q_head<is_gva>(params, state_head_idx);
  const typename KernelTraits::Element* source =
      params.q + (chunk_begin * params.num_q_heads + q_head_idx) * KernelTraits::kHeadSize;
  gdn_output_load_operand_global_to_shared<KernelTraits,
                                           typename KernelTraits::OperandLoadSmemLayout, true>(
      query_smem, source, int64_t(params.num_q_heads) * KernelTraits::kHeadSize, valid_tokens);
}

template <typename KernelTraits, bool is_gva, typename Params>
__device__ __forceinline__ void gdn_output_load_key_global_to_shared(
    const Params& params, typename KernelTraits::Element* operand_smem, int64_t chunk_begin,
    int valid_tokens, int state_head_idx) {
  const int k_head_idx = gdn_k_head<is_gva>(params, state_head_idx);
  const typename KernelTraits::Element* source =
      params.k + (chunk_begin * params.num_k_heads + k_head_idx) * KernelTraits::kHeadSize;
  gdn_output_load_operand_global_to_shared<KernelTraits,
                                           typename KernelTraits::OperandLoadSmemLayout, true>(
      operand_smem, source, int64_t(params.num_k_heads) * KernelTraits::kHeadSize, valid_tokens);
}

template <typename KernelTraits, typename Params>
__device__ __forceinline__ void gdn_output_load_metadata(const Params& params, float* key_scale,
                                                         float* gate, float* gate_scale, int slot,
                                                         int state_head_idx) {
  const int thread_idx = int(threadIdx.x);
  if (thread_idx < KernelTraits::kChunkSize) {
    const float* chunk_metadata =
        params.chunk_metadata_scratch +
        int64_t(slot * params.num_sab_heads + state_head_idx) * 4 * KernelTraits::kChunkSize;
    key_scale[thread_idx] = chunk_metadata[thread_idx];
    gate[thread_idx] = chunk_metadata[KernelTraits::kChunkSize + thread_idx];
    gate_scale[thread_idx] = chunk_metadata[3 * KernelTraits::kChunkSize + thread_idx];
  }
}

template <typename KernelTraits, typename TensorQuery, typename TensorKey>
__device__ __forceinline__ auto gdn_output_compute_score(TensorQuery matrix_query,
                                                         TensorKey matrix_key) {
  return CollectiveOutputGemm<KernelTraits>{}.compute_score(matrix_query, matrix_key);
}

template <typename KernelTraits, typename ScoreFragment, typename TensorScore>
__device__ __forceinline__ void gdn_output_transform_score_and_scale_query(
    const ScoreFragment& score_fragment, TensorScore matrix_score,
    typename KernelTraits::Element* query_smem, const float* gate, const float* gate_scale,
    const float* key_scale, int valid_tokens) {
  using Element = typename KernelTraits::Element;
  typename KernelTraits::OutputTiledMma tiled_mma;
  auto thread_mma = tiled_mma.get_thread_slice(int(threadIdx.x));
  auto identity_tensor = cute::make_identity_tensor(
      cute::Shape<cute::Int<KernelTraits::kChunkSize>, cute::Int<KernelTraits::kChunkSize>>{});
  auto coordinates = thread_mma.partition_C(identity_tensor);
  auto transformed_fragment = cute::make_tensor_like<Element>(score_fragment);
  CUTE_STATIC_ASSERT_V(cute::size(coordinates) == cute::size(score_fragment));
  // Apply K normalization to the fp32 dot product to avoid rounding each
  // normalized K element before MMA. Then gate and round the score for BSM.
#pragma unroll
  for (int value = 0; value < cute::size(score_fragment); ++value) {
    const auto coordinate = coordinates(value);
    const int row = int(cute::get<0>(coordinate));
    const int column = int(cute::get<1>(coordinate));
    const float score =
        row < valid_tokens && column <= row
            ? score_fragment(value) * key_scale[column] * exp2f(gate[row] - gate[column])
            : 0.f;
    transformed_fragment(value) = GdnConvert<Element>::from_float(score);
  }
  CollectiveOutputGemm<KernelTraits>{}.store_score(transformed_fragment, matrix_score);

  // Scale each query row for the state-history contribution.
  const int thread_idx = int(threadIdx.x);
  const int token_idx = thread_idx / KernelTraits::kVectorsPerHdimBlock;
  const int vector_in_block = thread_idx % KernelTraits::kVectorsPerHdimBlock;
#pragma unroll
  for (int hdim_block = 0; hdim_block < KernelTraits::kHeadSize / KernelTraits::kHdimBlockSize;
       ++hdim_block) {
    const int query_column = hdim_block * KernelTraits::kHdimBlockSize +
                             vector_in_block * KernelTraits::kElementsPerVector;
    const int element_offset =
        typename KernelTraits::OperandLoadSmemLayout{}(token_idx, query_column);
    typename CopyPolicy::Vector128 values{};
    if (token_idx < valid_tokens) {
      values = CopyPolicy::load_128(query_smem + element_offset);
      Element* elements = reinterpret_cast<Element*>(&values);
      static_assert(KernelTraits::kElementsPerVector % 2 == 0);
      alignas(8) float converted[KernelTraits::kElementsPerVector];
      vec_cast<float, Element>::template cast<KernelTraits::kElementsPerVector>(converted,
                                                                                elements);
#pragma unroll
      for (int element = 0; element < KernelTraits::kElementsPerVector; element += 2) {
        fma_f32x2(converted + element, converted + element, gate_scale[token_idx]);
      }
      vec_cast<Element, float>::template cast<KernelTraits::kElementsPerVector>(elements,
                                                                                converted);
    }
    CopyPolicy::store_128(values, query_smem + element_offset);
  }
}

template <typename KernelTraits, typename Params>
__device__ __forceinline__ void gdn_output_load_state_global_to_shared(
    const Params& params, typename KernelTraits::Element* state_smem, int slot, int state_head_idx,
    int value_base) {
  const typename KernelTraits::Element* source =
      params.h_scratch +
      int64_t(slot * params.num_sab_heads + state_head_idx) * KernelTraits::kHeadSize *
          KernelTraits::kHeadSize +
      int64_t(value_base) * KernelTraits::kHeadSize;
  gdn_output_load_operand_global_to_shared<KernelTraits, typename KernelTraits::StateLoadSmemLayout,
                                           true>(state_smem, source, KernelTraits::kHeadSize,
                                                 KernelTraits::kValueTile);
}

template <typename KernelTraits, typename Params>
__device__ __forceinline__ void gdn_output_load_value_global_to_shared(
    const Params& params, typename KernelTraits::Element* value_smem, int64_t chunk_begin,
    int valid_tokens, int state_head_idx, int value_base) {
  const typename KernelTraits::Element* source =
      params.output +
      (chunk_begin * params.num_o_heads + state_head_idx) * KernelTraits::kHeadSize + value_base;
  gdn_output_load_operand_global_to_shared<KernelTraits, typename KernelTraits::ValueSmemLayout,
                                           false>(
      value_smem, source, int64_t(params.num_o_heads) * KernelTraits::kHeadSize, valid_tokens);
}

template <typename KernelTraits, typename Params, typename TensorQuery, typename TensorState,
          typename TensorScore, typename TensorValue>
__device__ __forceinline__ void gdn_output_compute_and_store(
    const Params& params, TensorQuery matrix_query, TensorState matrix_state,
    TensorScore matrix_score, TensorValue matrix_value, int64_t chunk_begin, int valid_tokens,
    int state_head_idx, int value_base) {
  // Accumulate both terms in one fp32 C fragment before the final rounding:
  // output_panel = query_scaled * state_panel^T + score * value_panel.
  auto output_fragment = CollectiveOutputGemm<KernelTraits>{}.compute_output(
      matrix_query, matrix_state, matrix_score, matrix_value);
  typename KernelTraits::Element* output =
      params.output +
      (chunk_begin * params.num_o_heads + state_head_idx) * KernelTraits::kHeadSize + value_base;
  auto output_tensor = cute::make_tensor(
      cute::make_gmem_ptr(output),
      cute::make_shape(cute::Int<KernelTraits::kChunkSize>{},
                       cute::Int<KernelTraits::kValueTile>{}),
      cute::make_stride(int64_t(params.num_o_heads) * KernelTraits::kHeadSize, cute::Int<1>{}));
  // Apply the common output scale and partial-chunk row predicate only once
  // when the combined fp32 accumulator is stored.
  CollectiveOutputGemm<KernelTraits>{}.store_output(output_fragment, output_tensor, valid_tokens,
                                                    params.scale);
}

template <typename Element, bool is_gva, bool needs_beta, bool needs_alpha,
          bool init_state_from_input, bool enable_checkpointing>
__global__ void gdn_prefill_output_kernel(
    GdnPrefillParams<Element, is_gva, needs_beta, needs_alpha, init_state_from_input,
                     enable_checkpointing>
        params) {
  using KernelTraits = GdnPrefillOutputKernelTraits<Element>;
  __shared__ __align__(16) Element query_smem[KernelTraits::kChunkElements];
  // K is consumed before each 64-row state panel, so both operands share one
  // hdim64-tiled allocation.
  __shared__ __align__(16) Element operand_smem[KernelTraits::kChunkElements];
  __shared__ __align__(16) Element score_smem[KernelTraits::kScoreElements];
  __shared__ __align__(16) Element value_smem[KernelTraits::kValueElements];
  __shared__ float key_scale[KernelTraits::kChunkSize];
  __shared__ float gate[KernelTraits::kChunkSize];
  __shared__ float gate_scale[KernelTraits::kChunkSize];

  const int state_head_idx = int(blockIdx.x) % params.num_sab_heads;
  const int slot = int(blockIdx.x) / params.num_sab_heads;
  int seq_idx = 0;
  int chunk_idx = 0;
  int64_t chunk_begin = 0;
  int valid_tokens = 0;
  if (!gdn_resolve_chunk(params, slot, seq_idx, chunk_idx, chunk_begin, valid_tokens)) {
    return;
  }

  // 1. Stage Q/K with direct 128-bit global-to-BSM copies and load the chunk
  // metadata used to scale K, Q, and the causal score.
  gdn_output_load_query_global_to_shared<KernelTraits, is_gva>(params, query_smem, chunk_begin,
                                                               valid_tokens, state_head_idx);
  gdn_output_load_key_global_to_shared<KernelTraits, is_gva>(params, operand_smem, chunk_begin,
                                                             valid_tokens, state_head_idx);
  gdn_output_load_metadata<KernelTraits>(params, key_scale, gate, gate_scale, slot, state_head_idx);
  CopyPolicy::wait_global_to_shared();
  sync_threads();

  // 2. Compute the unmasked score matrix Q[64, 128] * K^T[128, 64].
  auto query_tensor = cute::make_tensor(cute::make_smem_ptr(query_smem),
                                        typename KernelTraits::OperandSmemLayout{});
  auto key_tensor = cute::make_tensor(cute::make_smem_ptr(operand_smem),
                                      typename KernelTraits::OperandSmemLayout{});
  auto score_fragment = gdn_output_compute_score<KernelTraits>(query_tensor, key_tensor);
  // K is dead after QK, allowing operand_smem to hold one state panel.
  sync_threads();

  // 3. Apply the lower-triangular gate to score, bridge score through BSM,
  // and scale Q for the state-history term.
  auto score_tensor =
      cute::make_tensor(cute::make_smem_ptr(score_smem), typename KernelTraits::ScoreSmemLayout{});
  gdn_output_transform_score_and_scale_query<KernelTraits>(
      score_fragment, score_tensor, query_smem, gate, gate_scale, key_scale, valid_tokens);

#pragma unroll
  for (int value_tile = 0; value_tile < KernelTraits::kNumValueTiles; ++value_tile) {
    const int value_base = value_tile * KernelTraits::kValueTile;
    // 4. Process one 64-column panel at a time to keep BSM residency low. The
    // state panel reuses the former K allocation; corrected value is separate.
    gdn_output_load_state_global_to_shared<KernelTraits>(params, operand_smem, slot, state_head_idx,
                                                         value_base);
    gdn_output_load_value_global_to_shared<KernelTraits>(params, value_smem, chunk_begin,
                                                         valid_tokens, state_head_idx, value_base);
    CopyPolicy::wait_global_to_shared();

    auto state_tensor = cute::make_tensor(cute::make_smem_ptr(operand_smem),
                                          typename KernelTraits::StateSmemLayout{});
    auto value_tensor = cute::make_tensor(cute::make_smem_ptr(value_smem),
                                          typename KernelTraits::ValueTransposedSmemLayout{});
    // 5. Accumulate Q_scaled * state^T + score * value and store valid rows.
    gdn_output_compute_and_store<KernelTraits>(params, query_tensor, state_tensor, score_tensor,
                                               value_tensor, chunk_begin, valid_tokens,
                                               state_head_idx, value_base);
    // Finish consuming the current state/value panels before the next loads
    // overwrite their BSM allocations.
    sync_threads();
  }
}

template <typename Element, bool is_gva, bool needs_beta, bool needs_alpha,
          bool init_state_from_input, bool enable_checkpointing>
__global__ void gdn_prefill_chunked_kernel(
    GdnPrefillParams<Element, is_gva, needs_beta, needs_alpha, init_state_from_input,
                     enable_checkpointing>
        params) {
#if defined(__HPCC_ARCH__) && (__HPCC_ARCH__ >= 1500)
  constexpr int kChunkElements = kGdnChunkSize * kGdnHeadSize;
  constexpr int kStateElements = kGdnHeadSize * kGdnHeadSize;

  __shared__ int work_idx;
  union GdnQOrScoreStorage {
    Element q[kChunkElements];
    float score[kGdnChunkSize * kGdnChunkSize];
  };
  __shared__ __align__(16) GdnQOrScoreStorage q_or_score_smem;
  __shared__ __align__(16) Element k_smem[kChunkElements];
  __shared__ __align__(16) Element v_smem[kChunkElements];
  __shared__ __align__(16) Element matrix_smem[kGdnChunkSize * kGdnChunkSize];
  union GdnStateStorage {
    Element input[kStateElements];
    float output[kStateElements];
  };
  __shared__ __align__(16) GdnStateStorage state_storage;
  __shared__ __align__(16)
      Element inverse_mma_scratch[CollectiveInverse<Element>::kScratchElements];
  __shared__ float inverse_original_row[kGdnChunkSize];
  __shared__ float k_norm[kGdnChunkSize];
  __shared__ float alpha_cumsum_log2[kGdnChunkSize];
  __shared__ float beta_smem[kGdnChunkSize];

  Element* q_smem = q_or_score_smem.q;
  Element* state_smem = state_storage.input;
  float* state_output_smem = state_storage.output;
  const int tx = int(threadIdx.x);
  const int num_work_items = params.num_seqs * params.num_sab_heads;

  while (true) {
    if (tx == 0) {
      work_idx = params.use_persistent ? atomicAdd(params.work_counter, 1) : int(blockIdx.x);
    }
    sync_threads();
    const int work = work_idx;
    if (work >= num_work_items) {
      return;
    }

    const int seq_idx = work / params.num_sab_heads;
    const int state_head_idx = work % params.num_sab_heads;
    const int q_head_idx = [&] {
      if constexpr (is_gva) {
        return state_head_idx / (params.num_v_heads / params.num_q_heads);
      } else {
        return state_head_idx;
      }
    }();
    const int k_head_idx = [&] {
      if constexpr (is_gva) {
        return state_head_idx / (params.num_v_heads / params.num_k_heads);
      } else {
        return state_head_idx / (params.num_q_heads / params.num_k_heads);
      }
    }();
    const int v_head_idx = [&] {
      if constexpr (is_gva) {
        return state_head_idx;
      } else {
        return state_head_idx / (params.num_q_heads / params.num_v_heads);
      }
    }();

    const int64_t seq_begin = params.cu_seqlens[seq_idx];
    const int64_t seq_end = params.cu_seqlens[seq_idx + 1];
    if (seq_begin == seq_end) {
      if (!params.use_persistent) {
        return;
      }
      continue;
    }

    const int64_t state_base =
        int64_t(seq_idx * params.num_sab_heads + state_head_idx) * kStateElements;
    for (int offset = tx; offset < kStateElements; offset += blockDim.x) {
      params.output_state[state_base + offset] =
          init_state_from_input ? params.input_state[state_base + offset] : 0.f;
    }
    sync_threads();

    int chunk_idx = 0;
    for (int64_t chunk_begin = seq_begin; chunk_begin < seq_end;
         chunk_begin += kGdnChunkSize, ++chunk_idx) {
      const int64_t remaining = seq_end - chunk_begin;
      const int valid_tokens = int(remaining < kGdnChunkSize ? remaining : kGdnChunkSize);

      constexpr int kElementsPerVector = 16 / sizeof(Element);
      constexpr int kVectorsPerChunk = kChunkElements / kElementsPerVector;
      for (int offset = tx; offset < 3 * kVectorsPerChunk; offset += blockDim.x) {
        const int kind = offset / kVectorsPerChunk;
        const int vector_idx = offset % kVectorsPerChunk;
        const int token_idx = vector_idx / (kGdnHeadSize / kElementsPerVector);
        const int vector_in_token = vector_idx % (kGdnHeadSize / kElementsPerVector);
        typename CopyPolicy::Vector128 value{};
        if (token_idx < valid_tokens) {
          const int64_t token = chunk_begin + token_idx;
          const Element* source = nullptr;
          if (kind == 0) {
            source = params.q + (token * params.num_q_heads + q_head_idx) * kGdnHeadSize;
          } else if (kind == 1) {
            source = params.k + (token * params.num_k_heads + k_head_idx) * kGdnHeadSize;
          } else {
            source = params.v + (token * params.num_v_heads + v_head_idx) * kGdnHeadSize;
          }
          value = CopyPolicy::load_128(source + vector_in_token * kElementsPerVector);
        }
        Element* destination = nullptr;
        if (kind == 0) {
          destination = q_smem;
        } else if (kind == 1) {
          destination = k_smem;
        } else {
          destination = v_smem;
        }
        CopyPolicy::store_128(
            value, destination + token_idx * kGdnHeadSize + vector_in_token * kElementsPerVector);
      }
      sync_threads();

      if (tx < kGdnChunkSize) {
        float k_square_sum = 0.f;
        if (params.use_qk_l2norm_in_kernel && tx < valid_tokens) {
#pragma unroll
          for (int dim = 0; dim < kGdnHeadSize; ++dim) {
            const float k_value = GdnConvert<Element>::to_float(k_smem[tx * kGdnHeadSize + dim]);
            k_square_sum += k_value * k_value;
          }
        }
        // Match the established FLA API behavior: this compatibility flag
        // normalizes K in-kernel while Q is consumed unchanged.
        k_norm[tx] = params.use_qk_l2norm_in_kernel
                         ? rsqrtf(k_square_sum > 1e-12f ? k_square_sum : 1e-12f)
                         : 1.f;
      }
      if (tx == 0) {
        float cumsum = 0.f;
        for (int token_idx = 0; token_idx < kGdnChunkSize; ++token_idx) {
          const bool is_valid = token_idx < valid_tokens;
          const int64_t token = chunk_begin + token_idx;
          const float alpha = is_valid && needs_alpha
                                  ? params.alpha[token * params.num_sab_heads + state_head_idx]
                                  : 1.f;
          const float beta =
              is_valid
                  ? (needs_beta ? params.beta[token * params.num_sab_heads + state_head_idx] : 1.f)
                  : 0.f;
          cumsum += log2f(alpha + 1e-10f);
          alpha_cumsum_log2[token_idx] = cumsum;
          beta_smem[token_idx] = beta;
        }
      }
      sync_threads();

      for (int offset = tx; offset < kChunkElements; offset += blockDim.x) {
        const int token_idx = offset / kGdnHeadSize;
        const float value = GdnConvert<Element>::to_float(k_smem[offset]);
        k_smem[offset] = GdnConvert<Element>::from_float(value * k_norm[token_idx]);
      }
      for (int offset = tx; offset < kStateElements; offset += blockDim.x) {
        state_smem[offset] =
            GdnConvert<Element>::from_float(params.output_state[state_base + offset]);
      }
      sync_threads();

      auto chunk_layout =
          cute::make_layout(cute::make_shape(cute::Int<kGdnChunkSize>{}, cute::Int<kGdnHeadSize>{}),
                            cute::make_stride(cute::Int<kGdnHeadSize>{}, cute::Int<1>{}));
      auto square_chunk_layout = cute::make_layout(
          cute::make_shape(cute::Int<kGdnChunkSize>{}, cute::Int<kGdnChunkSize>{}),
          cute::make_stride(cute::Int<kGdnChunkSize>{}, cute::Int<1>{}));
      auto state_layout =
          cute::make_layout(cute::make_shape(cute::Int<kGdnHeadSize>{}, cute::Int<kGdnHeadSize>{}),
                            cute::make_stride(cute::Int<kGdnHeadSize>{}, cute::Int<1>{}));
      auto transposed_chunk_layout =
          cute::make_layout(cute::make_shape(cute::Int<kGdnHeadSize>{}, cute::Int<kGdnChunkSize>{}),
                            cute::make_stride(cute::Int<1>{}, cute::Int<kGdnHeadSize>{}));
      auto transposed_state_layout =
          cute::make_layout(cute::make_shape(cute::Int<kGdnHeadSize>{}, cute::Int<kGdnHeadSize>{}),
                            cute::make_stride(cute::Int<1>{}, cute::Int<kGdnHeadSize>{}));

      auto q_tensor = cute::make_tensor(cute::make_smem_ptr(q_smem), chunk_layout);
      auto k_tensor = cute::make_tensor(cute::make_smem_ptr(k_smem), chunk_layout);
      auto v_tensor = cute::make_tensor(cute::make_smem_ptr(v_smem), chunk_layout);
      auto matrix_tensor = cute::make_tensor(cute::make_smem_ptr(matrix_smem), square_chunk_layout);
      auto state_tensor = cute::make_tensor(cute::make_smem_ptr(state_smem), state_layout);
      auto state_output_tensor =
          cute::make_tensor(cute::make_smem_ptr(state_output_smem), state_layout);
      auto k_transposed = cute::make_tensor(k_tensor.data(), transposed_chunk_layout);
      auto state_transposed = cute::make_tensor(state_tensor.data(), transposed_state_layout);

      // K @ K^T. The epilogue below adds the identity and applies the
      // lower-triangular gate/beta mask expected by the WY inverse.
      CollectiveGemm<Element>{}.compute(k_tensor, k_transposed, matrix_tensor);
      for (int offset = tx; offset < kGdnChunkSize * kGdnChunkSize; offset += blockDim.x) {
        const int row = offset / kGdnChunkSize;
        const int col = offset % kGdnChunkSize;
        float value = 0.f;
        if (row == col) {
          value = 1.f;
        } else if (col < row) {
          const float decay = exp2f(alpha_cumsum_log2[row] - alpha_cumsum_log2[col]);
          value = beta_smem[row] * decay * GdnConvert<Element>::to_float(matrix_smem[offset]);
        }
        matrix_smem[offset] = GdnConvert<Element>::from_float(value);
      }
      sync_threads();

      CollectiveInverse<Element>{}.compute(matrix_tensor, inverse_original_row,
                                           inverse_mma_scratch);

      for (int offset = tx; offset < kGdnChunkSize * kGdnChunkSize; offset += blockDim.x) {
        const int col = offset % kGdnChunkSize;
        const float value = GdnConvert<Element>::to_float(matrix_smem[offset]) * beta_smem[col];
        matrix_smem[offset] = GdnConvert<Element>::from_float(value);
      }
      sync_threads();

      // K @ state^T, followed by the gated residual epilogue.
      CollectiveGemm<Element>{}.compute(k_tensor, state_transposed, q_tensor);
      for (int offset = tx; offset < kChunkElements; offset += blockDim.x) {
        const int token_idx = offset / kGdnHeadSize;
        const float value = GdnConvert<Element>::to_float(v_smem[offset]);
        const float old_value = GdnConvert<Element>::to_float(q_smem[offset]);
        const float residual = token_idx < valid_tokens
                                   ? value - exp2f(alpha_cumsum_log2[token_idx]) * old_value
                                   : 0.f;
        q_smem[offset] = GdnConvert<Element>::from_float(residual);
      }
      sync_threads();

      // A^{-1} diag(beta) @ residual.
      CollectiveGemm<Element>{}.compute(matrix_tensor, q_tensor, v_tensor);

      // Reload Q after the residual scratch lifetime and compute Q @ K^T.
      constexpr int kReloadElementsPerVector = 16 / sizeof(Element);
      constexpr int kReloadVectorsPerChunk = kChunkElements / kReloadElementsPerVector;
      for (int vector_idx = tx; vector_idx < kReloadVectorsPerChunk; vector_idx += blockDim.x) {
        const int token_idx = vector_idx / (kGdnHeadSize / kReloadElementsPerVector);
        const int vector_in_token = vector_idx % (kGdnHeadSize / kReloadElementsPerVector);
        typename CopyPolicy::Vector128 value{};
        if (token_idx < valid_tokens) {
          const Element* source =
              params.q +
              ((chunk_begin + token_idx) * params.num_q_heads + q_head_idx) * kGdnHeadSize +
              vector_in_token * kReloadElementsPerVector;
          value = CopyPolicy::load_128(source);
        }
        CopyPolicy::store_128(
            value, q_smem + token_idx * kGdnHeadSize + vector_in_token * kReloadElementsPerVector);
      }
      sync_threads();

      CollectiveGemm<Element>{}.compute(q_tensor, k_transposed, matrix_tensor);
      for (int offset = tx; offset < kGdnChunkSize * kGdnChunkSize; offset += blockDim.x) {
        const int row = offset / kGdnChunkSize;
        const int col = offset % kGdnChunkSize;
        const float score = row < valid_tokens && col <= row
                                ? GdnConvert<Element>::to_float(matrix_smem[offset]) *
                                      exp2f(alpha_cumsum_log2[row] - alpha_cumsum_log2[col])
                                : 0.f;
        matrix_smem[offset] = GdnConvert<Element>::from_float(score);
      }
      sync_threads();

      // Fold the per-row recurrent decay into Q after QK has consumed the
      // unscaled values. Accumulate Q @ state^T and score @ new_value in the
      // same fp32 MMA fragment so the final output is rounded only once.
      for (int offset = tx; offset < kChunkElements; offset += blockDim.x) {
        const int token_idx = offset / kGdnHeadSize;
        const float query = GdnConvert<Element>::to_float(q_smem[offset]);
        q_smem[offset] =
            GdnConvert<Element>::from_float(query * exp2f(alpha_cumsum_log2[token_idx]));
      }
      sync_threads();
      CollectiveGemm<Element>{}.compute_sum(q_tensor, state_transposed, matrix_tensor, v_tensor,
                                            k_tensor);
      for (int offset = tx; offset < valid_tokens * kGdnHeadSize; offset += blockDim.x) {
        const int token_idx = offset / kGdnHeadSize;
        const int value_dim = offset % kGdnHeadSize;
        const float output = GdnConvert<Element>::to_float(k_smem[offset]);
        const int64_t output_offset =
            ((chunk_begin + token_idx) * params.num_o_heads + state_head_idx) * kGdnHeadSize +
            value_dim;
        params.output[output_offset] = GdnConvert<Element>::from_float(params.scale * output);
      }
      sync_threads();

      const float block_decay = exp2f(alpha_cumsum_log2[valid_tokens - 1]);
      // Reload the weighted normalized K after k_smem's output-scratch
      // lifetime, then update state with new_value^T @ weighted_K.
      for (int offset = tx; offset < kChunkElements; offset += blockDim.x) {
        const int token_idx = offset / kGdnHeadSize;
        const int key_dim = offset % kGdnHeadSize;
        float weighted_key = 0.f;
        if (token_idx < valid_tokens) {
          const int64_t key_offset =
              ((chunk_begin + token_idx) * params.num_k_heads + k_head_idx) * kGdnHeadSize +
              key_dim;
          const float weight =
              exp2f(alpha_cumsum_log2[valid_tokens - 1] - alpha_cumsum_log2[token_idx]);
          weighted_key =
              GdnConvert<Element>::to_float(params.k[key_offset]) * k_norm[token_idx] * weight;
        }
        k_smem[offset] = GdnConvert<Element>::from_float(weighted_key);
      }
      sync_threads();

      auto v_transposed = cute::make_tensor(v_tensor.data(), transposed_chunk_layout);
      CollectiveGemm<Element>{}.compute(v_transposed, k_tensor, state_output_tensor);
      for (int offset = tx; offset < kStateElements; offset += blockDim.x) {
        const float increment = state_output_smem[offset];
        params.output_state[state_base + offset] =
            block_decay * params.output_state[state_base + offset] + increment;
      }
      sync_threads();

      if constexpr (enable_checkpointing) {
        const int tokens_processed = int(chunk_begin - seq_begin) + valid_tokens;
        if (tokens_processed % params.checkpoint_every_n_tokens == 0) {
          const int checkpoint_idx = tokens_processed / params.checkpoint_every_n_tokens - 1;
          const int64_t checkpoint_base = (params.checkpoint_cu_starts[seq_idx] + checkpoint_idx) *
                                              params.num_sab_heads * kStateElements +
                                          int64_t(state_head_idx) * kStateElements;
          for (int offset = tx; offset < kStateElements; offset += blockDim.x) {
            params.state_checkpoints[checkpoint_base + offset] =
                params.output_state[state_base + offset];
          }
          sync_threads();
        }
      }
    }

    if (!params.use_persistent) {
      return;
    }
    sync_threads();
  }
#else
  (void)params;
#endif
}

template <typename Element, bool is_gva, bool needs_beta, bool needs_alpha,
          bool init_state_from_input, bool enable_checkpointing>
cudaError_t launch_gdn_prefill(cudaStream_t stream, Element* output, float* output_state,
                               const Element* q, const Element* k, const Element* v,
                               const float* input_state, const float* alpha, const float* beta,
                               const int64_t* cu_seqlens, uint8_t* workspace, int32_t num_seqs,
                               int32_t total_tokens, int32_t num_q_heads, int32_t num_k_heads,
                               int32_t num_v_heads, int32_t num_o_heads, int32_t head_size,
                               float scale, int32_t sm_count, int32_t hpcc_arch,
                               float* state_checkpoints, const int64_t* checkpoint_cu_starts,
                               int32_t checkpoint_every_n_tokens, bool use_qk_l2norm_in_kernel,
                               bool use_persistent) {
  if (hpcc_arch == 1000) {
    return htcore1000::LaunchGdnPrefill<Element, is_gva, needs_beta, needs_alpha,
                                       init_state_from_input, enable_checkpointing>(
        stream, output, output_state, q, k, v, input_state, alpha, beta, cu_seqlens, workspace,
        num_seqs, num_q_heads, num_k_heads, num_v_heads, num_o_heads, head_size, scale, sm_count,
        state_checkpoints, checkpoint_cu_starts, checkpoint_every_n_tokens, use_qk_l2norm_in_kernel,
        use_persistent);
  }
  using PrepareKernelTraits = GdnPrefillKernelTraits<Element>;
  using OutputKernelTraits = GdnPrefillOutputKernelTraits<Element>;
  if (head_size != kGdnHeadSize) {
    return cudaErrorInvalidValue;
  }
  int* work_counter = reinterpret_cast<int*>(workspace);
  if (use_persistent) {
    cudaError_t status = cudaMemsetAsync(work_counter, 0, sizeof(int), stream);
    if (status != cudaSuccess) {
      return status;
    }
  }

  const int32_t num_sab_heads = std::max(num_q_heads, num_v_heads);
  const int32_t num_chunk_slots = (total_tokens + kGdnChunkSize - 1) / kGdnChunkSize + num_seqs;
  constexpr int64_t kWorkspaceAlignment = 256;
  uint8_t* scratch_base = workspace + kWorkspaceAlignment;
  Element* w_scratch = reinterpret_cast<Element*>(scratch_base);
  const int64_t w_elements =
      int64_t(num_chunk_slots) * num_sab_heads * kGdnChunkSize * kGdnHeadSize;
  Element* h_scratch = w_scratch + w_elements;
  const int64_t h_elements = int64_t(num_chunk_slots) * num_sab_heads * kGdnHeadSize * kGdnHeadSize;
  float* chunk_metadata_scratch = reinterpret_cast<float*>(h_scratch + h_elements);
  const int32_t num_work_items = num_seqs * num_sab_heads;
  const int32_t num_blocks =
      use_persistent ? std::min(num_work_items, std::max(sm_count, 1)) : num_work_items;
  if (num_blocks == 0) {
    return cudaSuccess;
  }

  GdnPrefillParams<Element, is_gva, needs_beta, needs_alpha, init_state_from_input,
                   enable_checkpointing>
      params{.output = output,
             .output_state = output_state,
             .q = q,
             .k = k,
             .v = v,
             .input_state = input_state,
             .alpha = alpha,
             .beta = beta,
             .cu_seqlens = cu_seqlens,
             .state_checkpoints = state_checkpoints,
             .checkpoint_cu_starts = checkpoint_cu_starts,
             .work_counter = work_counter,
             .w_scratch = w_scratch,
             .h_scratch = h_scratch,
             .chunk_metadata_scratch = chunk_metadata_scratch,
             .num_seqs = num_seqs,
             .num_q_heads = num_q_heads,
             .num_k_heads = num_k_heads,
             .num_v_heads = num_v_heads,
             .num_o_heads = num_o_heads,
             .num_sab_heads = num_sab_heads,
             .scale = scale,
             .checkpoint_every_n_tokens = checkpoint_every_n_tokens,
             .num_chunk_slots = num_chunk_slots,
             .use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel,
             .use_persistent = use_persistent};

  if (total_tokens > kGdnChunkSize) {
    auto prepare_kernel = gdn_prefill_prepare_kernel<Element, is_gva, needs_beta, needs_alpha,
                                                     init_state_from_input, enable_checkpointing>;
    auto output_kernel = gdn_prefill_output_kernel<Element, is_gva, needs_beta, needs_alpha,
                                                   init_state_from_input, enable_checkpointing>;
    void* args[] = {&params};
    cudaError_t status = cudaLaunchKernel(reinterpret_cast<void*>(prepare_kernel),
                                          dim3(num_chunk_slots * num_sab_heads),
                                          dim3(PrepareKernelTraits::kNumThreads), args, 0, stream);
    if (status != cudaSuccess) {
      return status;
    }
    const bool use_large_state_tile =
        hpcc_arch >= 1500 &&
        int64_t(num_seqs) * num_sab_heads * (kGdnHeadSize / kGdnStateValueTileLarge) >=
            std::max(sm_count, 1);
    if (use_large_state_tile) {
      auto state_kernel =
          gdn_prefill_state_kernel<kGdnStateValueTileLarge, Element, is_gva, needs_beta,
                                   needs_alpha, init_state_from_input, enable_checkpointing>;
      status = cudaLaunchKernel(
          reinterpret_cast<void*>(state_kernel),
          dim3(num_seqs * num_sab_heads * (kGdnHeadSize / kGdnStateValueTileLarge)),
          dim3(GdnPrefillStateKernelTraits<Element, kGdnStateValueTileLarge>::kNumThreads), args, 0,
          stream);
    } else {
      auto state_kernel =
          gdn_prefill_state_kernel<kGdnStateValueTileSmall, Element, is_gva, needs_beta,
                                   needs_alpha, init_state_from_input, enable_checkpointing>;
      status = cudaLaunchKernel(
          reinterpret_cast<void*>(state_kernel),
          dim3(num_seqs * num_sab_heads * (kGdnHeadSize / kGdnStateValueTileSmall)),
          dim3(GdnPrefillStateKernelTraits<Element, kGdnStateValueTileSmall>::kNumThreads), args, 0,
          stream);
    }
    if (status != cudaSuccess) {
      return status;
    }
    return cudaLaunchKernel(reinterpret_cast<void*>(output_kernel),
                            dim3(num_chunk_slots * num_sab_heads),
                            dim3(OutputKernelTraits::kNumThreads), args, 0, stream);
  }

  auto kernel = gdn_prefill_chunked_kernel<Element, is_gva, needs_beta, needs_alpha,
                                           init_state_from_input, enable_checkpointing>;
  void* args[] = {&params};
  return cudaLaunchKernel(reinterpret_cast<void*>(kernel), dim3(num_blocks), dim3(kGdnThreads),
                          args, 0, stream);
}

}  // namespace flat::htcore
