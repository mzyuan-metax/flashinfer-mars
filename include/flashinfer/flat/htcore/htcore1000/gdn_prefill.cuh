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

#include "flashinfer/flat/htcore/htcore1000/collective_inverse.cuh"

namespace flat::htcore::htcore1000 {

constexpr int kGdnHeadSize = 128;
constexpr int kGdnChunkSize = 64;
constexpr int kGdnThreads = 256;

template <typename Element>
struct GdnConvert;

template <>
struct GdnConvert<half> {
  __device__ static float to_float(half value) { return __half2float(value); }
  __device__ static half from_float(float value) { return __float2half_rn(value); }
};

template <>
struct GdnConvert<__nv_bfloat16> {
  __device__ static float to_float(__nv_bfloat16 value) { return __bfloat162float(value); }
  __device__ static __nv_bfloat16 from_float(float value) { return __float2bfloat16_rn(value); }
};

template <typename Element, bool IsGVA, bool NeedsBeta, bool NeedsAlpha, bool InitStateFromInput,
          bool EnableCheckpointing>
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
  int32_t num_seqs;
  int32_t num_q_heads;
  int32_t num_k_heads;
  int32_t num_v_heads;
  int32_t num_o_heads;
  int32_t num_sab_heads;
  float scale;
  int32_t checkpoint_every_n_tokens;
  bool use_qk_l2norm_in_kernel;
  bool use_persistent;
};

template <typename Element, bool IsGVA, bool NeedsBeta, bool NeedsAlpha, bool InitStateFromInput,
          bool EnableCheckpointing>
__global__ void GdnPrefillChunkedKernel(
    GdnPrefillParams<Element, IsGVA, NeedsBeta, NeedsAlpha, InitStateFromInput, EnableCheckpointing>
        params) {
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
  __shared__ __align__(16)
      Element inverse_mma_scratch[CollectiveInverse<Element>::kScratchElements];
  __shared__ float inverse_original_row[kGdnChunkSize];
  __shared__ float k_norm[kGdnChunkSize];
  __shared__ float alpha_cumsum_log2[kGdnChunkSize];
  __shared__ float beta_smem[kGdnChunkSize];

  Element* q_smem = q_or_score_smem.q;
  float* score_smem = q_or_score_smem.score;
  const int tx = int(threadIdx.x);
  const int num_work_items = params.num_seqs * params.num_sab_heads;

  while (true) {
    if (tx == 0) {
      work_idx = params.use_persistent ? atomicAdd(params.work_counter, 1) : int(blockIdx.x);
    }
    __syncthreads();
    const int work = work_idx;
    if (work >= num_work_items) {
      return;
    }

    const int seq_idx = work / params.num_sab_heads;
    const int state_head_idx = work % params.num_sab_heads;
    const int q_head_idx = [&] {
      if constexpr (IsGVA) {
        return state_head_idx / (params.num_v_heads / params.num_q_heads);
      } else {
        return state_head_idx;
      }
    }();
    const int k_head_idx = [&] {
      if constexpr (IsGVA) {
        return state_head_idx / (params.num_v_heads / params.num_k_heads);
      } else {
        return state_head_idx / (params.num_q_heads / params.num_k_heads);
      }
    }();
    const int v_head_idx = [&] {
      if constexpr (IsGVA) {
        return state_head_idx;
      } else {
        return state_head_idx / (params.num_q_heads / params.num_v_heads);
      }
    }();

    const int64_t state_base =
        int64_t(seq_idx * params.num_sab_heads + state_head_idx) * kStateElements;
    for (int offset = tx; offset < kStateElements; offset += blockDim.x) {
      params.output_state[state_base + offset] =
          InitStateFromInput ? params.input_state[state_base + offset] : 0.f;
    }
    __syncthreads();

    const int64_t seq_begin = params.cu_seqlens[seq_idx];
    const int64_t seq_end = params.cu_seqlens[seq_idx + 1];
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
      __syncthreads();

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
          const float alpha = is_valid && NeedsAlpha
                                  ? params.alpha[token * params.num_sab_heads + state_head_idx]
                                  : 1.f;
          const float beta =
              is_valid
                  ? (NeedsBeta ? params.beta[token * params.num_sab_heads + state_head_idx] : 1.f)
                  : 0.f;
          cumsum += log2f(alpha + 1e-10f);
          alpha_cumsum_log2[token_idx] = cumsum;
          beta_smem[token_idx] = beta;
        }
      }
      __syncthreads();

      for (int offset = tx; offset < kGdnChunkSize * kGdnChunkSize; offset += blockDim.x) {
        const int row = offset / kGdnChunkSize;
        const int col = offset % kGdnChunkSize;
        float value = 0.f;
        if (row == col) {
          value = 1.f;
        } else if (col < row) {
          float dot = 0.f;
#pragma unroll
          for (int dim = 0; dim < kGdnHeadSize; ++dim) {
            const float lhs =
                GdnConvert<Element>::to_float(k_smem[row * kGdnHeadSize + dim]) * k_norm[row];
            const float rhs =
                GdnConvert<Element>::to_float(k_smem[col * kGdnHeadSize + dim]) * k_norm[col];
            dot += lhs * rhs;
          }
          const float decay = exp2f(alpha_cumsum_log2[row] - alpha_cumsum_log2[col]);
          value = beta_smem[row] * decay * dot;
        }
        matrix_smem[offset] = GdnConvert<Element>::from_float(value);
      }
      __syncthreads();

      auto inverse_tensor = cute::make_tensor(
          cute::make_smem_ptr(matrix_smem),
          cute::make_layout(
              cute::make_shape(cute::Int<kGdnChunkSize>{}, cute::Int<kGdnChunkSize>{}),
              cute::make_stride(cute::Int<kGdnChunkSize>{}, cute::Int<1>{})));
      CollectiveInverse<Element>{}.compute(inverse_tensor, inverse_original_row,
                                           inverse_mma_scratch);

      for (int offset = tx; offset < kGdnChunkSize * kGdnChunkSize; offset += blockDim.x) {
        const int col = offset % kGdnChunkSize;
        const float value = GdnConvert<Element>::to_float(matrix_smem[offset]) * beta_smem[col];
        matrix_smem[offset] = GdnConvert<Element>::from_float(value);
      }
      __syncthreads();

      // Use output as temporary storage for V - (cumprod(alpha) * K) @ state.
      for (int offset = tx; offset < valid_tokens * kGdnHeadSize; offset += blockDim.x) {
        const int token_idx = offset / kGdnHeadSize;
        const int value_dim = offset % kGdnHeadSize;
        float old_v = 0.f;
#pragma unroll
        for (int key_dim = 0; key_dim < kGdnHeadSize; ++key_dim) {
          const float key =
              GdnConvert<Element>::to_float(k_smem[token_idx * kGdnHeadSize + key_dim]) *
              k_norm[token_idx];
          old_v += params.output_state[state_base + value_dim * kGdnHeadSize + key_dim] * key;
        }
        const float value =
            GdnConvert<Element>::to_float(v_smem[token_idx * kGdnHeadSize + value_dim]);
        const float residual = value - exp2f(alpha_cumsum_log2[token_idx]) * old_v;
        const int64_t output_offset =
            ((chunk_begin + token_idx) * params.num_o_heads + state_head_idx) * kGdnHeadSize +
            value_dim;
        params.output[output_offset] = GdnConvert<Element>::from_float(residual);
      }
      __syncthreads();

      for (int offset = tx; offset < kChunkElements; offset += blockDim.x) {
        const int token_idx = offset / kGdnHeadSize;
        const int value_dim = offset % kGdnHeadSize;
        float value = 0.f;
        if (token_idx < valid_tokens) {
          for (int col = 0; col <= token_idx; ++col) {
            const int64_t residual_offset =
                ((chunk_begin + col) * params.num_o_heads + state_head_idx) * kGdnHeadSize +
                value_dim;
            value += GdnConvert<Element>::to_float(matrix_smem[token_idx * kGdnChunkSize + col]) *
                     GdnConvert<Element>::to_float(params.output[residual_offset]);
          }
        }
        v_smem[offset] = GdnConvert<Element>::from_float(value);
      }
      __syncthreads();

      // Reuse the Q buffer for FP32 causal QK scores. Four rows are computed
      // before their Q storage is overwritten, matching the 256-thread block.
      for (int row_base = 0; row_base < valid_tokens; row_base += 4) {
        float scores[4] = {0.f, 0.f, 0.f, 0.f};
        if (tx < kGdnChunkSize) {
#pragma unroll
          for (int row_offset = 0; row_offset < 4; ++row_offset) {
            const int row = row_base + row_offset;
            if (row < valid_tokens && tx <= row) {
#pragma unroll
              for (int dim = 0; dim < kGdnHeadSize; ++dim) {
                const float query = GdnConvert<Element>::to_float(q_smem[row * kGdnHeadSize + dim]);
                const float key =
                    GdnConvert<Element>::to_float(k_smem[tx * kGdnHeadSize + dim]) * k_norm[tx];
                scores[row_offset] += query * key;
              }
              scores[row_offset] *= exp2f(alpha_cumsum_log2[row] - alpha_cumsum_log2[tx]);
            }
          }
        }
        __syncthreads();
        if (tx < kGdnChunkSize) {
#pragma unroll
          for (int row_offset = 0; row_offset < 4; ++row_offset) {
            const int row = row_base + row_offset;
            if (row < valid_tokens) {
              score_smem[row * kGdnChunkSize + tx] = scores[row_offset];
            }
          }
        }
        __syncthreads();
      }

      for (int offset = tx; offset < valid_tokens * kGdnHeadSize; offset += blockDim.x) {
        const int token_idx = offset / kGdnHeadSize;
        const int value_dim = offset % kGdnHeadSize;
        float output = 0.f;
#pragma unroll
        for (int key_dim = 0; key_dim < kGdnHeadSize; ++key_dim) {
          const int64_t query_offset =
              ((chunk_begin + token_idx) * params.num_q_heads + q_head_idx) * kGdnHeadSize +
              key_dim;
          const float query = GdnConvert<Element>::to_float(params.q[query_offset]);
          output += exp2f(alpha_cumsum_log2[token_idx]) * query *
                    params.output_state[state_base + value_dim * kGdnHeadSize + key_dim];
        }
        for (int col = 0; col <= token_idx; ++col) {
          output += score_smem[token_idx * kGdnChunkSize + col] *
                    GdnConvert<Element>::to_float(v_smem[col * kGdnHeadSize + value_dim]);
        }
        const int64_t output_offset =
            ((chunk_begin + token_idx) * params.num_o_heads + state_head_idx) * kGdnHeadSize +
            value_dim;
        params.output[output_offset] = GdnConvert<Element>::from_float(params.scale * output);
      }
      __syncthreads();

      const float block_decay = exp2f(alpha_cumsum_log2[valid_tokens - 1]);
      for (int offset = tx; offset < kStateElements; offset += blockDim.x) {
        const int value_dim = offset / kGdnHeadSize;
        const int key_dim = offset % kGdnHeadSize;
        float increment = 0.f;
        for (int token_idx = 0; token_idx < valid_tokens; ++token_idx) {
          const float weight =
              exp2f(alpha_cumsum_log2[valid_tokens - 1] - alpha_cumsum_log2[token_idx]);
          const float key =
              GdnConvert<Element>::to_float(k_smem[token_idx * kGdnHeadSize + key_dim]) *
              k_norm[token_idx];
          const float new_v =
              GdnConvert<Element>::to_float(v_smem[token_idx * kGdnHeadSize + value_dim]);
          increment += weight * new_v * key;
        }
        params.output_state[state_base + offset] =
            block_decay * params.output_state[state_base + offset] + increment;
      }
      __syncthreads();

      if constexpr (EnableCheckpointing) {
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
          __syncthreads();
        }
      }
    }

    if (!params.use_persistent) {
      return;
    }
    __syncthreads();
  }
}

template <typename Element, bool IsGVA, bool NeedsBeta, bool NeedsAlpha, bool InitStateFromInput,
          bool EnableCheckpointing>
cudaError_t LaunchGdnPrefill(cudaStream_t stream, Element* output, float* output_state,
                             const Element* q, const Element* k, const Element* v,
                             const float* input_state, const float* alpha, const float* beta,
                             const int64_t* cu_seqlens, uint8_t* workspace, int32_t num_seqs,
                             int32_t num_q_heads, int32_t num_k_heads, int32_t num_v_heads,
                             int32_t num_o_heads, int32_t head_size, float scale, int32_t sm_count,
                             float* state_checkpoints, const int64_t* checkpoint_cu_starts,
                             int32_t checkpoint_every_n_tokens, bool use_qk_l2norm_in_kernel,
                             bool use_persistent) {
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
  const int32_t num_work_items = num_seqs * num_sab_heads;
  const int32_t num_blocks =
      use_persistent ? std::min(num_work_items, std::max(sm_count, 1)) : num_work_items;
  if (num_blocks == 0) {
    return cudaSuccess;
  }

  GdnPrefillParams<Element, IsGVA, NeedsBeta, NeedsAlpha, InitStateFromInput, EnableCheckpointing>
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
             .num_seqs = num_seqs,
             .num_q_heads = num_q_heads,
             .num_k_heads = num_k_heads,
             .num_v_heads = num_v_heads,
             .num_o_heads = num_o_heads,
             .num_sab_heads = num_sab_heads,
             .scale = scale,
             .checkpoint_every_n_tokens = checkpoint_every_n_tokens,
             .use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel,
             .use_persistent = use_persistent};

  auto kernel = GdnPrefillChunkedKernel<Element, IsGVA, NeedsBeta, NeedsAlpha, InitStateFromInput,
                                        EnableCheckpointing>;
  void* args[] = {&params};
  return cudaLaunchKernel(reinterpret_cast<void*>(kernel), dim3(num_blocks), dim3(kGdnThreads),
                          args, 0, stream);
}

}  // namespace flat::htcore::htcore1000
