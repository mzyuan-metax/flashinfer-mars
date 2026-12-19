/*
 * Copyright (c) 2026 by Mars Integrated Circuits (Shanghai) Co., Ltd.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 */
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <type_traits>

#include "flashinfer/utils.cuh"
#include "flashinfer/vec_dtypes.cuh"

namespace flat::htcore {

constexpr int kGdnDecodeHeadSize = 128;
constexpr int kGdnDecodeThreads = 256;
constexpr int kGdnDecodeRowsPerBlock = 4;
constexpr int kGdnDecodeWaveSize = 64;
constexpr int kGdnDecodeActiveLanes = 32;
constexpr int kGdnDecodeElementsPerLane = 4;
constexpr int kGdnDecodeInputElementsPerVector = 8;
constexpr int kGdnDecodeDirectThreads = kGdnDecodeWaveSize;
constexpr int kGdnDecodeDirectRowsPerWave = 16;
constexpr int kGdnDecodeKLastKeyLanes = 16;
constexpr int kGdnDecodeDirectElementsPerLane = 2;
constexpr int kGdnDecodeDirectKMajorRowsPerWave = 16;
constexpr int kGdnDecodeDirectKMajorValuesPerLane = 2;

template <typename Element>
struct GdnDecodeConvert;

template <>
struct GdnDecodeConvert<half> {
  __device__ static float to_float(half value) { return __half2float(value); }
  __device__ static half from_float(float value) { return __float2half_rn(value); }
};

template <>
struct GdnDecodeConvert<__nv_bfloat16> {
  __device__ static float to_float(__nv_bfloat16 value) { return __bfloat162float(value); }
  __device__ static __nv_bfloat16 from_float(float value) { return __float2bfloat16_rn(value); }
};

struct GdnDecodeParams {
  void* output;
  float* state;
  const void* q;
  const void* k;
  const void* v;
  const float* a_log;
  const void* a;
  const void* dt_bias;
  const void* beta_input;
  const void* input_state_indices;
  const void* output_state_indices;
  float* intermediate_states;
  const int32_t* ssm_state_indices;

  int64_t output_strides[4];
  int64_t state_strides[4];
  int64_t q_strides[4];
  int64_t k_strides[4];
  int64_t v_strides[4];
  int64_t a_strides[3];
  int64_t beta_strides[3];
  int64_t intermediate_strides[5];

  int32_t batch_size;
  int32_t num_tokens;
  int32_t num_q_heads;
  int32_t num_v_heads;
  float scale;
  bool use_qk_l2norm;
  bool disable_state_update;
  bool dt_bias_is_float32;
  bool dt_bias_is_bfloat16;
  bool input_indices_are_int64;
  bool output_indices_are_int64;
  bool use_input_indices;
  bool use_output_indices;
  bool cache_intermediate_states;
  bool scatter_intermediate_states;
  bool state_is_k_major;
};

// The common indexed pool path needs only pointers, outer strides, and scale.
struct GdnDecodePoolParams {
  void* output;
  float* state;
  const void* q;
  const void* k;
  const void* v;
  const float* a_log;
  const void* a;
  const void* dt_bias;
  const void* beta_input;
  const int32_t* input_state_indices;
  int64_t state_batch_stride;
  int64_t q_batch_stride;
  int64_t k_batch_stride;
  int64_t v_batch_stride;
  float scale;
};

__device__ __forceinline__ GdnDecodeParams ExpandGdnDecodeParams(GdnDecodeParams params) {
  return params;
}

__device__ __forceinline__ GdnDecodeParams ExpandGdnDecodeParams(GdnDecodePoolParams pool) {
  GdnDecodeParams params{};
  params.output = pool.output;
  params.state = pool.state;
  params.q = pool.q;
  params.k = pool.k;
  params.v = pool.v;
  params.a_log = pool.a_log;
  params.a = pool.a;
  params.dt_bias = pool.dt_bias;
  params.beta_input = pool.beta_input;
  params.input_state_indices = pool.input_state_indices;
  params.state_strides[0] = pool.state_batch_stride;
  params.q_strides[0] = pool.q_batch_stride;
  params.k_strides[0] = pool.k_batch_stride;
  params.v_strides[0] = pool.v_batch_stride;
  params.scale = pool.scale;
  params.use_qk_l2norm = true;
  params.dt_bias_is_bfloat16 = true;
  params.use_input_indices = true;
  return params;
}

__device__ __forceinline__ int64_t LoadGdnStateIndex(const void* indices, bool is_int64,
                                                     int32_t offset) {
  return is_int64 ? static_cast<const int64_t*>(indices)[offset]
                  : static_cast<int64_t>(static_cast<const int32_t*>(indices)[offset]);
}

__device__ __forceinline__ float GdnWaveReduce(float value) {
#pragma unroll
  for (int offset = 32; offset > 0; offset >>= 1) {
    value += __shfl_xor_sync(uint64_t(-1), value, offset);
  }
  return value;
}

__device__ __forceinline__ void LoadGdnStateFragment(const float* source, float (&fragment)[4]) {
  if ((reinterpret_cast<uintptr_t>(source) & (alignof(float4) - 1)) == 0) {
    const float4 value = *reinterpret_cast<const float4*>(source);
    fragment[0] = value.x;
    fragment[1] = value.y;
    fragment[2] = value.z;
    fragment[3] = value.w;
  } else {
#pragma unroll
    for (int element = 0; element < 4; ++element) {
      fragment[element] = source[element];
    }
  }
}

__device__ __forceinline__ void StoreGdnStateFragment(float* destination,
                                                      const float (&fragment)[4]) {
  if ((reinterpret_cast<uintptr_t>(destination) & (alignof(float4) - 1)) == 0) {
    *reinterpret_cast<float4*>(destination) =
        make_float4(fragment[0], fragment[1], fragment[2], fragment[3]);
  } else {
#pragma unroll
    for (int element = 0; element < 4; ++element) {
      destination[element] = fragment[element];
    }
  }
}

__device__ __forceinline__ void LoadGdnStatePair(const float* source, float (&fragment)[2]) {
  if ((reinterpret_cast<uintptr_t>(source) & (alignof(float2) - 1)) == 0) {
    const float2 value = *reinterpret_cast<const float2*>(source);
    fragment[0] = value.x;
    fragment[1] = value.y;
  } else {
    fragment[0] = source[0];
    fragment[1] = source[1];
  }
}

__device__ __forceinline__ void StoreGdnStatePair(float* destination, const float (&fragment)[2]) {
  if ((reinterpret_cast<uintptr_t>(destination) & (alignof(float2) - 1)) == 0) {
    *reinterpret_cast<float2*>(destination) = make_float2(fragment[0], fragment[1]);
  } else {
    destination[0] = fragment[0];
    destination[1] = fragment[1];
  }
}

template <typename Element>
__device__ __forceinline__ void LoadGdnInputPair(const Element* source, float (&fragment)[2]) {
  if ((reinterpret_cast<uintptr_t>(source) & (alignof(uint32_t) - 1)) == 0) {
    flashinfer::vec_cast<float, Element>::template cast<2>(fragment, source);
  } else {
    fragment[0] = GdnDecodeConvert<Element>::to_float(source[0]);
    fragment[1] = GdnDecodeConvert<Element>::to_float(source[1]);
  }
}

template <int KeyLanes>
__device__ __forceinline__ float GdnKLastGroupReduce(float value) {
#pragma unroll
  for (int offset = KeyLanes / 2; offset > 0; offset >>= 1) {
    value += __shfl_xor_sync(uint64_t(-1), value, offset);
  }
  return value;
}

template <bool Aligned, typename Element>
__device__ __forceinline__ void LoadGdnKLastInputPair(const Element* source, float (&fragment)[2]) {
  if constexpr (Aligned) {
    flashinfer::vec_cast<float, Element>::template cast<2>(fragment, source);
  } else {
    LoadGdnInputPair(source, fragment);
  }
}

template <bool Aligned>
__device__ __forceinline__ void LoadGdnKLastStateFragment(const float* source,
                                                          float (&fragment)[4]) {
  if constexpr (Aligned) {
    const float4 value = *reinterpret_cast<const float4*>(source);
    fragment[0] = value.x;
    fragment[1] = value.y;
    fragment[2] = value.z;
    fragment[3] = value.w;
  } else {
    LoadGdnStateFragment(source, fragment);
  }
}

template <bool Aligned>
__device__ __forceinline__ void StoreGdnKLastStateFragment(float* destination,
                                                           const float (&fragment)[4]) {
  if constexpr (Aligned) {
    *reinterpret_cast<float4*>(destination) =
        make_float4(fragment[0], fragment[1], fragment[2], fragment[3]);
  } else {
    StoreGdnStateFragment(destination, fragment);
  }
}

template <int KeyLanes, int Rows>
__device__ __forceinline__ void GdnKLastReduceRows(float (&values)[Rows]) {
#pragma unroll
  for (int offset = KeyLanes / 2; offset > 0; offset >>= 1) {
    float shuffled[Rows];
#pragma unroll
    for (int row = 0; row < Rows; ++row)
      shuffled[row] = __shfl_xor_sync(uint64_t(-1), values[row], offset);
#pragma unroll
    for (int row = 0; row < Rows; ++row) values[row] += shuffled[row];
  }
}

template <int Elements>
__device__ __forceinline__ float GdnKLastDot(const float (&left)[Elements],
                                             const float (&right)[Elements]) {
  float products[Elements];
#pragma unroll
  for (int element = 0; element < Elements; element += 2)
    flashinfer::fma_f32x2(products + element, left + element, right + element);
#pragma unroll
  for (int offset = Elements / 2; offset > 0; offset >>= 1) {
#pragma unroll
    for (int element = 0; element < offset; ++element)
      products[element] += products[element + offset];
  }
  return products[0];
}

template <bool Dense, int RowGroups, int Rows, int Elements>
__device__ __forceinline__ void StoreGdnKLastTile(const GdnDecodeParams& params,
                                                  int64_t state_head_base, int32_t first_value_dim,
                                                  int32_t key_dim,
                                                  const float (&state_fragment)[Rows][Elements]) {
#pragma unroll
  for (int row = 0; row < Rows; ++row) {
    if (!params.disable_state_update) {
      const int64_t base =
          state_head_base +
          (first_value_dim + row * RowGroups) * (Dense ? 128 : params.state_strides[2]) + key_dim;
#pragma unroll
      for (int element = 0; element < Elements; element += 4)
        StoreGdnKLastStateFragment<Dense>(
            params.state + base + element,
            *reinterpret_cast<const float(*)[4]>(state_fragment[row] + element));
    }
  }
}

template <typename Element, int RowsPerWave, int KeyLanes = kGdnDecodeKLastKeyLanes,
          bool Dense = false, int TilesPerBlock = 1, typename Params = GdnDecodeParams,
          int NumQHeads = 16, int NumVHeads = 32>
__global__ void GdnDecodeKLastKernel(Params kernel_params) {
  static_assert(Dense || std::is_same_v<Params, GdnDecodeParams>);
  static_assert(NumQHeads > 0 && NumVHeads % NumQHeads == 0);
  const GdnDecodeParams params = ExpandGdnDecodeParams(kernel_params);
  constexpr int kRowGroups = kGdnDecodeWaveSize / KeyLanes;
  constexpr int kElements = kGdnDecodeHeadSize / KeyLanes;
  constexpr int kRows = RowsPerWave / kRowGroups;
  // One wave owns a V tile; each lane holds adjacent K elements. Large
  // batches reuse normalized Q/K and gates across all V tiles of a head.
  static_assert(kGdnDecodeHeadSize % (RowsPerWave * TilesPerBlock) == 0);
  static_assert(RowsPerWave % kRowGroups == 0);
  static_assert(kElements % 4 == 0);
  if (warpSize != kGdnDecodeWaveSize) return;
  const int32_t v_tile = blockIdx.x;
  const int32_t v_head = blockIdx.y;
  const int32_t batch_idx = blockIdx.z;
  const int32_t lane = threadIdx.x;
  const int32_t key_lane = lane % KeyLanes;
  const int32_t row_group = lane / KeyLanes;
  const int32_t key_dim = key_lane * kElements;
  const int32_t first_value_dim = v_tile * RowsPerWave * TilesPerBlock + row_group;
  const int32_t q_head =
      Dense ? v_head / (NumVHeads / NumQHeads) : v_head / (params.num_v_heads / params.num_q_heads);
  auto* output = static_cast<Element*>(params.output);
  const int64_t state_idx =
      params.use_input_indices
          ? LoadGdnStateIndex(params.input_state_indices, params.input_indices_are_int64, batch_idx)
          : static_cast<int64_t>(batch_idx);
  if (state_idx < 0) {
    if (key_lane == 0) {
#pragma unroll
      for (int row = 0; row < kRows * TilesPerBlock; ++row) {
        const int64_t offset =
            batch_idx * (Dense ? NumVHeads * kGdnDecodeHeadSize : params.output_strides[0]) +
            v_head * (Dense ? 128 : params.output_strides[2]) +
            (first_value_dim + row * kRowGroups) * (Dense ? 1 : params.output_strides[3]);
        output[offset] = GdnDecodeConvert<Element>::from_float(0.f);
      }
    }
    return;
  }
  const auto* k = static_cast<const Element*>(params.k);
  const int64_t k_base =
      batch_idx * params.k_strides[0] + q_head * (Dense ? 128 : params.k_strides[2]);
  float key_fragment[kElements];

#pragma unroll
  for (int element = 0; element < kElements; element += 2) {
    LoadGdnKLastInputPair<Dense>(k + k_base + key_dim + element,
                                 *reinterpret_cast<float(*)[2]>(key_fragment + element));
  }
  const float key_sum = GdnKLastGroupReduce<KeyLanes>(GdnKLastDot(key_fragment, key_fragment));
  const float key_norm = params.use_qk_l2norm ? rsqrtf(key_sum + 1e-6f) : 1.f;
#pragma unroll
  for (int element = 0; element < kElements; element += 2)
    flashinfer::fma_f32x2(key_fragment + element, key_fragment + element, key_norm);

  const int64_t gate_offset = batch_idx * (Dense ? NumVHeads : params.a_strides[0]) +
                              v_head * (Dense ? 1 : params.a_strides[2]);
  const int64_t beta_offset = batch_idx * (Dense ? NumVHeads : params.beta_strides[0]) +
                              v_head * (Dense ? 1 : params.beta_strides[2]);
  const float a_value =
      GdnDecodeConvert<Element>::to_float(static_cast<const Element*>(params.a)[gate_offset]);
  const float dt_bias =
      params.dt_bias_is_float32
          ? static_cast<const float*>(params.dt_bias)[v_head]
          : (params.dt_bias_is_bfloat16
                 ? __bfloat162float(static_cast<const __nv_bfloat16*>(params.dt_bias)[v_head])
                 : __half2float(static_cast<const half*>(params.dt_bias)[v_head]));
  const float x = a_value + dt_bias;
  const float softplus = x <= 20.f ? log1pf(expf(x)) : x;
  const float decay = expf(-expf(params.a_log[v_head]) * softplus);
  const float b_value = GdnDecodeConvert<Element>::to_float(
      static_cast<const Element*>(params.beta_input)[beta_offset]);
  const float beta = 1.f / (1.f + expf(-b_value));

  const auto* q = static_cast<const Element*>(params.q);
  const int64_t q_base =
      batch_idx * params.q_strides[0] + q_head * (Dense ? 128 : params.q_strides[2]);
  float query_fragment[kElements];

#pragma unroll
  for (int element = 0; element < kElements; element += 2) {
    LoadGdnKLastInputPair<Dense>(q + q_base + key_dim + element,
                                 *reinterpret_cast<float(*)[2]>(query_fragment + element));
  }
  const float query_sum =
      GdnKLastGroupReduce<KeyLanes>(GdnKLastDot(query_fragment, query_fragment));
  const float query_norm = params.use_qk_l2norm ? rsqrtf(query_sum + 1e-6f) : 1.f;
#pragma unroll
  for (int element = 0; element < kElements; element += 2)
    flashinfer::fma_f32x2(query_fragment + element, query_fragment + element, query_norm);
  const int64_t state_head_base =
      state_idx * params.state_strides[0] + v_head * (Dense ? 16384 : params.state_strides[1]);
  const int32_t first_tile_value = first_value_dim;
#pragma unroll 1
  for (int tile = 0; tile < TilesPerBlock; ++tile) {
    const int32_t first_value_dim = first_tile_value + tile * RowsPerWave;
    float state_fragment[kRows][kElements];
#pragma unroll
    for (int row = 0; row < kRows; ++row) {
      const int64_t base =
          state_head_base +
          (first_value_dim + row * kRowGroups) * (Dense ? 128 : params.state_strides[2]) + key_dim;
#pragma unroll
      for (int element = 0; element < kElements; element += 4)
        LoadGdnKLastStateFragment<Dense>(
            params.state + base + element,
            *reinterpret_cast<float(*)[4]>(state_fragment[row] + element));
    }
    float predictions[kRows];
#pragma unroll
    for (int row = 0; row < kRows; ++row) {
#pragma unroll
      for (int element = 0; element < kElements; element += 2)
        flashinfer::fma_f32x2(state_fragment[row] + element, state_fragment[row] + element, decay);
      predictions[row] = GdnKLastDot(state_fragment[row], key_fragment);
    }
    GdnKLastReduceRows<KeyLanes>(predictions);
#pragma unroll
    for (int row = 0; row < kRows; ++row) {
      const int64_t v_offset =
          batch_idx * params.v_strides[0] + v_head * (Dense ? 128 : params.v_strides[2]) +
          (first_value_dim + row * kRowGroups) * (Dense ? 1 : params.v_strides[3]);
      const float residual =
          beta *
          (GdnDecodeConvert<Element>::to_float(static_cast<const Element*>(params.v)[v_offset]) -
           predictions[row]);
      float residual_pair[2] = {residual, residual};
#pragma unroll
      for (int element = 0; element < kElements; element += 2)
        flashinfer::fma_f32x2(state_fragment[row] + element, key_fragment + element, residual_pair,
                              state_fragment[row] + element);
    }

    float outputs[kRows];
#pragma unroll
    for (int row = 0; row < kRows; ++row)
      outputs[row] = GdnKLastDot(state_fragment[row], query_fragment);
    // A reused tile can retire its state before the output reduction, keeping
    // stores in flight while the wave finishes its shuffles.
    if constexpr (TilesPerBlock > 1) {
      StoreGdnKLastTile<Dense, kRowGroups>(params, state_head_base, first_value_dim, key_dim,
                                           state_fragment);
    }
    GdnKLastReduceRows<KeyLanes>(outputs);
#pragma unroll
    for (int row = 0; row < kRows; ++row) {
      if (key_lane == 0) {
        const int64_t offset =
            batch_idx * (Dense ? NumVHeads * kGdnDecodeHeadSize : params.output_strides[0]) +
            v_head * (Dense ? 128 : params.output_strides[2]) +
            (first_value_dim + row * kRowGroups) * (Dense ? 1 : params.output_strides[3]);
        output[offset] = GdnDecodeConvert<Element>::from_float(params.scale * outputs[row]);
      }
    }
    if constexpr (TilesPerBlock == 1) {
      StoreGdnKLastTile<Dense, kRowGroups>(params, state_head_base, first_value_dim, key_dim,
                                           state_fragment);
    }
  }
}

inline bool UseGdnDecodeKLast(const GdnDecodeParams& params) {
  return params.num_tokens == 1 && params.batch_size <= 65535 && params.num_v_heads <= 65535 &&
         !params.state_is_k_major && !params.use_output_indices &&
         !params.cache_intermediate_states && !params.scatter_intermediate_states;
}

inline bool UseGdnDecodeDenseKLast(const GdnDecodeParams& params) {
  // Inner strides and vector alignment are fixed; outer slot and QKV batch
  // strides remain dynamic to support padded pools and packed QKV views.

  const bool supported_heads = (params.num_q_heads == 16 && params.num_v_heads == 32) ||
                               (params.num_q_heads == 8 && params.num_v_heads == 24);
  return UseGdnDecodeKLast(params) && supported_heads && params.state_strides[1] == 16384 &&
         params.state_strides[2] == 128 && params.q_strides[2] == 128 &&
         params.k_strides[2] == 128 && params.v_strides[2] == 128 &&
         (reinterpret_cast<uintptr_t>(params.state) & 15) == 0 &&
         params.state_strides[0] % 4 == 0 && (reinterpret_cast<uintptr_t>(params.q) & 3) == 0 &&
         params.q_strides[0] % 2 == 0 && (reinterpret_cast<uintptr_t>(params.k) & 3) == 0 &&
         params.k_strides[0] % 2 == 0;
}

template <int ValueGroups>
__device__ __forceinline__ float GdnKMajorGroupReduce(float value) {
#pragma unroll
  for (int offset = ValueGroups; offset <= 32; offset <<= 1) {
    value += __shfl_xor_sync(uint64_t(-1), value, offset);
  }
  return value;
}

template <typename Element, int RowsPerWave>
__global__ void GdnDecodeDirectKMajorKernel(GdnDecodeParams params) {
  // Each lane owns an adjacent V pair. Lanes with the same value_group reduce across K while
  // global state loads and stores remain contiguous along the K-major layout's V dimension.
  static_assert(RowsPerWave % kGdnDecodeDirectKMajorValuesPerLane == 0);
  constexpr int kValueGroups = RowsPerWave / kGdnDecodeDirectKMajorValuesPerLane;
  constexpr int kKeysPerIteration = kGdnDecodeWaveSize / kValueGroups;
  constexpr int kIterations = kGdnDecodeHeadSize / kKeysPerIteration;
  static_assert(kValueGroups == 8);
  static_assert(kIterations == 16);
  if (warpSize != kGdnDecodeWaveSize) {
    return;
  }

  const int32_t work = static_cast<int32_t>(blockIdx.x);
  const int32_t v_tiles_per_head = kGdnDecodeHeadSize / RowsPerWave;
  const int32_t v_tile = work % v_tiles_per_head;
  const int32_t head_work = work / v_tiles_per_head;
  const int32_t v_head = head_work % params.num_v_heads;
  const int32_t batch_idx = head_work / params.num_v_heads;
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  const int32_t value_group = lane % kValueGroups;
  const int32_t key_lane = lane / kValueGroups;
  const int32_t first_value_dim = v_tile * RowsPerWave;
  const int32_t value_dim = first_value_dim + value_group * kGdnDecodeDirectKMajorValuesPerLane;
  const int32_t q_head = v_head / (params.num_v_heads / params.num_q_heads);

  const auto* q = static_cast<const Element*>(params.q);
  const auto* k = static_cast<const Element*>(params.k);
  const auto* v = static_cast<const Element*>(params.v);
  const auto* a = static_cast<const Element*>(params.a);
  const auto* beta_input = static_cast<const Element*>(params.beta_input);
  auto* output = static_cast<Element*>(params.output);
  const int64_t q_base = batch_idx * params.q_strides[0] + q_head * params.q_strides[2];
  const int64_t k_base = batch_idx * params.k_strides[0] + q_head * params.k_strides[2];

  float query_norm_fragment[kGdnDecodeDirectElementsPerLane];
  float key_norm_fragment[kGdnDecodeDirectElementsPerLane];
  const int32_t norm_key_dim = lane * kGdnDecodeDirectElementsPerLane;
  LoadGdnInputPair(q + q_base + norm_key_dim, query_norm_fragment);
  LoadGdnInputPair(k + k_base + norm_key_dim, key_norm_fragment);
  float query_squares[kGdnDecodeDirectElementsPerLane];
  float key_squares[kGdnDecodeDirectElementsPerLane];
  flashinfer::fma_f32x2(query_squares, query_norm_fragment, query_norm_fragment);
  flashinfer::fma_f32x2(key_squares, key_norm_fragment, key_norm_fragment);
  float query_square_sum = GdnWaveReduce(query_squares[0] + query_squares[1]);
  float key_square_sum = GdnWaveReduce(key_squares[0] + key_squares[1]);
  float query_norm = 1.f;
  float key_norm = 1.f;
  if (lane == 0 && params.use_qk_l2norm) {
    query_norm = rsqrtf(query_square_sum + 1e-6f);
    key_norm = rsqrtf(key_square_sum + 1e-6f);
  }
  query_norm = __shfl_sync(uint64_t(-1), query_norm, 0);
  key_norm = __shfl_sync(uint64_t(-1), key_norm, 0);

  float decay = 0.f;
  float beta = 0.f;
  if (lane == 0) {
    const int64_t gate_offset = batch_idx * params.a_strides[0] + v_head * params.a_strides[2];
    const int64_t beta_offset =
        batch_idx * params.beta_strides[0] + v_head * params.beta_strides[2];
    const float a_value = GdnDecodeConvert<Element>::to_float(a[gate_offset]);
    const float dt_bias =
        params.dt_bias_is_float32
            ? static_cast<const float*>(params.dt_bias)[v_head]
            : (params.dt_bias_is_bfloat16
                   ? __bfloat162float(static_cast<const __nv_bfloat16*>(params.dt_bias)[v_head])
                   : __half2float(static_cast<const half*>(params.dt_bias)[v_head]));
    const float softplus_input = a_value + dt_bias;
    const float softplus = softplus_input <= 20.f ? log1pf(expf(softplus_input)) : softplus_input;
    decay = expf(-expf(params.a_log[v_head]) * softplus);
    const float beta_value = GdnDecodeConvert<Element>::to_float(beta_input[beta_offset]);
    beta = 1.f / (1.f + expf(-beta_value));
  }
  decay = __shfl_sync(uint64_t(-1), decay, 0);
  beta = __shfl_sync(uint64_t(-1), beta, 0);

  const int64_t state_head_base =
      batch_idx * params.state_strides[0] + v_head * params.state_strides[1];
  float state_fragment[kIterations][kGdnDecodeDirectKMajorValuesPerLane];
  float predicted_value[kGdnDecodeDirectKMajorValuesPerLane] = {};
#pragma unroll
  for (int iteration = 0; iteration < kIterations; ++iteration) {
    const int32_t key_dim = iteration * kKeysPerIteration + key_lane;
    float key_value = 0.f;
    if (value_group == 0) {
      key_value = GdnDecodeConvert<Element>::to_float(k[k_base + key_dim]) * key_norm;
    }
    key_value = __shfl_sync(uint64_t(-1), key_value, key_lane * kValueGroups);
    const int64_t state_offset =
        state_head_base + key_dim * params.state_strides[2] + value_dim * params.state_strides[3];
    LoadGdnStatePair(params.state + state_offset, state_fragment[iteration]);
    flashinfer::fma_f32x2(state_fragment[iteration], state_fragment[iteration], decay);
    float key_fragment[kGdnDecodeDirectKMajorValuesPerLane] = {key_value, key_value};
    flashinfer::fma_f32x2(predicted_value, state_fragment[iteration], key_fragment,
                          predicted_value);
  }
#pragma unroll
  for (int element = 0; element < kGdnDecodeDirectKMajorValuesPerLane; ++element) {
    predicted_value[element] = GdnKMajorGroupReduce<kValueGroups>(predicted_value[element]);
  }

  float residual[kGdnDecodeDirectKMajorValuesPerLane] = {};
  if (key_lane == 0) {
    const int64_t v_offset = batch_idx * params.v_strides[0] + v_head * params.v_strides[2] +
                             value_dim * params.v_strides[3];
    residual[0] = beta * (GdnDecodeConvert<Element>::to_float(v[v_offset]) - predicted_value[0]);
    residual[1] = beta * (GdnDecodeConvert<Element>::to_float(v[v_offset + params.v_strides[3]]) -
                          predicted_value[1]);
  }
#pragma unroll
  for (int element = 0; element < kGdnDecodeDirectKMajorValuesPerLane; ++element) {
    residual[element] = __shfl_sync(uint64_t(-1), residual[element], value_group);
  }

  float output_value[kGdnDecodeDirectKMajorValuesPerLane] = {};
#pragma unroll
  for (int iteration = 0; iteration < kIterations; ++iteration) {
    const int32_t key_dim = iteration * kKeysPerIteration + key_lane;
    float key_value = 0.f;
    float query_value = 0.f;
    if (value_group == 0) {
      key_value = GdnDecodeConvert<Element>::to_float(k[k_base + key_dim]) * key_norm;
      query_value = GdnDecodeConvert<Element>::to_float(q[q_base + key_dim]) * query_norm;
    }
    const int32_t source_lane = key_lane * kValueGroups;
    key_value = __shfl_sync(uint64_t(-1), key_value, source_lane);
    query_value = __shfl_sync(uint64_t(-1), query_value, source_lane);
    float key_fragment[kGdnDecodeDirectKMajorValuesPerLane] = {key_value, key_value};
    float query_fragment[kGdnDecodeDirectKMajorValuesPerLane] = {query_value, query_value};
    flashinfer::fma_f32x2(state_fragment[iteration], key_fragment, residual,
                          state_fragment[iteration]);
    flashinfer::fma_f32x2(output_value, state_fragment[iteration], query_fragment, output_value);
    if (!params.disable_state_update) {
      const int64_t state_offset =
          state_head_base + key_dim * params.state_strides[2] + value_dim * params.state_strides[3];
      StoreGdnStatePair(params.state + state_offset, state_fragment[iteration]);
    }
  }
#pragma unroll
  for (int element = 0; element < kGdnDecodeDirectKMajorValuesPerLane; ++element) {
    output_value[element] = GdnKMajorGroupReduce<kValueGroups>(output_value[element]);
  }
  if (key_lane == 0) {
    const int64_t output_offset = batch_idx * params.output_strides[0] +
                                  v_head * params.output_strides[2] +
                                  value_dim * params.output_strides[3];
    output[output_offset] = GdnDecodeConvert<Element>::from_float(params.scale * output_value[0]);
    output[output_offset + params.output_strides[3]] =
        GdnDecodeConvert<Element>::from_float(params.scale * output_value[1]);
  }
}

inline bool UseGdnDecodeDirectKMajor(const GdnDecodeParams& params) {
  return params.num_tokens == 1 && params.state_is_k_major && !params.use_input_indices &&
         !params.use_output_indices && !params.cache_intermediate_states &&
         !params.scatter_intermediate_states;
}

template <typename Element>
__global__ void GdnDecodeKernel(GdnDecodeParams params) {
  if (warpSize != kGdnDecodeWaveSize) {
    return;
  }
  const int32_t work = static_cast<int32_t>(blockIdx.x);
  const int32_t v_tiles_per_head = kGdnDecodeHeadSize / kGdnDecodeRowsPerBlock;
  const int32_t v_tile = work % v_tiles_per_head;
  const int32_t head_work = work / v_tiles_per_head;
  const int32_t v_head = head_work % params.num_v_heads;
  const int32_t batch_idx = head_work / params.num_v_heads;
  const int32_t wave = static_cast<int32_t>(threadIdx.x) / warpSize;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) % warpSize;
  const int32_t value_dim = v_tile * kGdnDecodeRowsPerBlock + wave;
  const int32_t q_head = v_head / (params.num_v_heads / params.num_q_heads);

  __shared__ float query_shared[kGdnDecodeHeadSize];
  __shared__ float key_shared[kGdnDecodeHeadSize];
  __shared__ float query_norm_shared;
  __shared__ float key_norm_shared;
  __shared__ float decay_shared;
  __shared__ float beta_shared;

  int64_t read_state_idx = batch_idx;
  if (params.use_input_indices) {
    read_state_idx =
        LoadGdnStateIndex(params.input_state_indices, params.input_indices_are_int64, batch_idx);
  }
  if (read_state_idx < 0) {
    if (lane == 0) {
      auto* output = static_cast<Element*>(params.output);
      for (int32_t token = 0; token < params.num_tokens; ++token) {
        const int64_t output_offset =
            batch_idx * params.output_strides[0] + token * params.output_strides[1] +
            v_head * params.output_strides[2] + value_dim * params.output_strides[3];
        output[output_offset] = GdnDecodeConvert<Element>::from_float(0.f);
      }
    }
    return;
  }

  float state_fragment[kGdnDecodeElementsPerLane] = {};
  if (lane < kGdnDecodeActiveLanes) {
    const int32_t key_dim = lane * kGdnDecodeElementsPerLane;
    const int64_t state_head_base =
        read_state_idx * params.state_strides[0] + v_head * params.state_strides[1];
    if (params.state_is_k_major) {
#pragma unroll
      for (int element = 0; element < kGdnDecodeElementsPerLane; ++element) {
        const int64_t state_offset = state_head_base +
                                     (key_dim + element) * params.state_strides[2] +
                                     value_dim * params.state_strides[3];
        state_fragment[element] = params.state[state_offset];
      }
    } else {
      const int64_t state_base =
          state_head_base + value_dim * params.state_strides[2] + key_dim * params.state_strides[3];
      LoadGdnStateFragment(params.state + state_base, state_fragment);
    }
  }

  const auto* q = static_cast<const Element*>(params.q);
  const auto* k = static_cast<const Element*>(params.k);
  const auto* v = static_cast<const Element*>(params.v);
  const auto* a = static_cast<const Element*>(params.a);
  const auto* beta_input = static_cast<const Element*>(params.beta_input);
  auto* output = static_cast<Element*>(params.output);

  for (int32_t token = 0; token < params.num_tokens; ++token) {
    if (threadIdx.x < kGdnDecodeHeadSize / kGdnDecodeInputElementsPerVector) {
      const int64_t q_base = batch_idx * params.q_strides[0] + token * params.q_strides[1] +
                             q_head * params.q_strides[2];
      const int64_t k_base = batch_idx * params.k_strides[0] + token * params.k_strides[1] +
                             q_head * params.k_strides[2];
      const Element* query_source = q + q_base + threadIdx.x * kGdnDecodeInputElementsPerVector;
      const Element* key_source = k + k_base + threadIdx.x * kGdnDecodeInputElementsPerVector;
      const bool is_aligned =
          ((reinterpret_cast<uintptr_t>(query_source) | reinterpret_cast<uintptr_t>(key_source)) &
           (alignof(int4) - 1)) == 0;
      int4 packed_query;
      int4 packed_key;
      if (is_aligned) {
        packed_query = *reinterpret_cast<const int4*>(query_source);
        packed_key = *reinterpret_cast<const int4*>(key_source);
      }
      const auto* query_values = reinterpret_cast<const Element*>(&packed_query);
      const auto* key_values = reinterpret_cast<const Element*>(&packed_key);
#pragma unroll
      for (int element = 0; element < kGdnDecodeInputElementsPerVector; ++element) {
        const int32_t column = threadIdx.x * kGdnDecodeInputElementsPerVector + element;
        query_shared[column] = GdnDecodeConvert<Element>::to_float(
            is_aligned ? query_values[element] : query_source[element]);
        key_shared[column] = GdnDecodeConvert<Element>::to_float(is_aligned ? key_values[element]
                                                                            : key_source[element]);
      }
    }
    if (threadIdx.x == 0) {
      const int64_t gate_offset = batch_idx * params.a_strides[0] + token * params.a_strides[1] +
                                  v_head * params.a_strides[2];
      const int64_t beta_offset = batch_idx * params.beta_strides[0] +
                                  token * params.beta_strides[1] + v_head * params.beta_strides[2];
      const float a_value = GdnDecodeConvert<Element>::to_float(a[gate_offset]);
      const float dt_bias =
          params.dt_bias_is_float32
              ? static_cast<const float*>(params.dt_bias)[v_head]
              : (params.dt_bias_is_bfloat16
                     ? __bfloat162float(static_cast<const __nv_bfloat16*>(params.dt_bias)[v_head])
                     : __half2float(static_cast<const half*>(params.dt_bias)[v_head]));
      const float softplus_input = a_value + dt_bias;
      const float softplus = softplus_input <= 20.f ? log1pf(expf(softplus_input)) : softplus_input;
      decay_shared = expf(-expf(params.a_log[v_head]) * softplus);
      const float beta_value = GdnDecodeConvert<Element>::to_float(beta_input[beta_offset]);
      beta_shared = 1.f / (1.f + expf(-beta_value));
    }
    __syncthreads();

    float query_fragment[kGdnDecodeElementsPerLane] = {};
    float key_fragment[kGdnDecodeElementsPerLane] = {};
    float query_square_sum = 0.f;
    float key_square_sum = 0.f;
    if (lane < kGdnDecodeActiveLanes) {
#pragma unroll
      for (int element = 0; element < kGdnDecodeElementsPerLane; ++element) {
        const int32_t column = lane * kGdnDecodeElementsPerLane + element;
        const float query_value = query_shared[column];
        const float key_value = key_shared[column];
        query_fragment[element] = query_value;
        key_fragment[element] = key_value;
        if (wave == 0) {
          query_square_sum += query_value * query_value;
          key_square_sum += key_value * key_value;
        }
      }
    }
    if (wave == 0) {
      query_square_sum = GdnWaveReduce(query_square_sum);
      key_square_sum = GdnWaveReduce(key_square_sum);
      if (lane == 0) {
        query_norm_shared = params.use_qk_l2norm ? rsqrtf(query_square_sum + 1e-6f) : 1.f;
        key_norm_shared = params.use_qk_l2norm ? rsqrtf(key_square_sum + 1e-6f) : 1.f;
      }
    }
    __syncthreads();

    const float query_norm = query_norm_shared;
    const float key_norm = key_norm_shared;
    const float decay = decay_shared;
    const float beta = beta_shared;

    float predicted_value = 0.f;
    if (lane < kGdnDecodeActiveLanes) {
#pragma unroll
      for (int element = 0; element < kGdnDecodeElementsPerLane; ++element) {
        state_fragment[element] *= decay;
        predicted_value += state_fragment[element] * key_fragment[element] * key_norm;
      }
    }
    predicted_value = GdnWaveReduce(predicted_value);

    float residual = 0.f;
    if (lane == 0) {
      const int64_t v_offset = batch_idx * params.v_strides[0] + token * params.v_strides[1] +
                               v_head * params.v_strides[2] + value_dim * params.v_strides[3];
      residual = beta * (GdnDecodeConvert<Element>::to_float(v[v_offset]) - predicted_value);
    }
    residual = __shfl_sync(uint64_t(-1), residual, 0);

    float output_value = 0.f;
    if (lane < kGdnDecodeActiveLanes) {
#pragma unroll
      for (int element = 0; element < kGdnDecodeElementsPerLane; ++element) {
        state_fragment[element] += residual * key_fragment[element] * key_norm;
        output_value += state_fragment[element] * query_fragment[element] * query_norm;
      }
    }
    output_value = GdnWaveReduce(output_value);
    if (lane == 0) {
      const int64_t output_offset =
          batch_idx * params.output_strides[0] + token * params.output_strides[1] +
          v_head * params.output_strides[2] + value_dim * params.output_strides[3];
      output[output_offset] = GdnDecodeConvert<Element>::from_float(params.scale * output_value);
    }

    if (lane < kGdnDecodeActiveLanes && params.cache_intermediate_states) {
      const int64_t intermediate_base =
          batch_idx * params.intermediate_strides[0] + token * params.intermediate_strides[1] +
          v_head * params.intermediate_strides[2] + value_dim * params.intermediate_strides[3] +
          lane * kGdnDecodeElementsPerLane * params.intermediate_strides[4];
      StoreGdnStateFragment(params.intermediate_states + intermediate_base, state_fragment);
    }

    if (lane < kGdnDecodeActiveLanes && params.scatter_intermediate_states) {
      const int64_t scatter_idx = params.ssm_state_indices[batch_idx * params.num_tokens + token];
      if (scatter_idx >= 0) {
        const int64_t scatter_base = scatter_idx * params.state_strides[0] +
                                     v_head * params.state_strides[1] +
                                     value_dim * params.state_strides[2] +
                                     lane * kGdnDecodeElementsPerLane * params.state_strides[3];
        StoreGdnStateFragment(params.state + scatter_base, state_fragment);
      }
    }
    __syncthreads();
  }

  if (!params.disable_state_update && !params.scatter_intermediate_states &&
      lane < kGdnDecodeActiveLanes) {
    int64_t write_state_idx = read_state_idx;
    if (params.use_output_indices) {
      write_state_idx = LoadGdnStateIndex(params.output_state_indices,
                                          params.output_indices_are_int64, batch_idx);
    }
    if (write_state_idx >= 0) {
      const int32_t key_dim = lane * kGdnDecodeElementsPerLane;
      const int64_t state_head_base =
          write_state_idx * params.state_strides[0] + v_head * params.state_strides[1];
      if (params.state_is_k_major) {
#pragma unroll
        for (int element = 0; element < kGdnDecodeElementsPerLane; ++element) {
          const int64_t state_offset = state_head_base +
                                       (key_dim + element) * params.state_strides[2] +
                                       value_dim * params.state_strides[3];
          params.state[state_offset] = state_fragment[element];
        }
      } else {
        const int64_t state_base = state_head_base + value_dim * params.state_strides[2] +
                                   key_dim * params.state_strides[3];
        StoreGdnStateFragment(params.state + state_base, state_fragment);
      }
    }
  }
}

template <typename Element, int NumQHeads, int NumVHeads>
cudaError_t LaunchGdnDecodeDenseKLast(cudaStream_t stream, GdnDecodeParams params) {
  if (params.batch_size == 1 && params.use_input_indices && !params.input_indices_are_int64 &&
      params.use_qk_l2norm && params.dt_bias_is_bfloat16 && !params.disable_state_update) {
    // A single sequence is sensitive to parameter fetch and uniform branches.
    // Other pool configurations retain the general parameter contract.
    GdnDecodePoolParams pool{params.output,
                             params.state,
                             params.q,
                             params.k,
                             params.v,
                             params.a_log,
                             params.a,
                             params.dt_bias,
                             params.beta_input,
                             static_cast<const int32_t*>(params.input_state_indices),
                             params.state_strides[0],
                             params.q_strides[0],
                             params.k_strides[0],
                             params.v_strides[0],
                             params.scale};
    void* pool_args[] = {&pool};
    auto kernel =
        GdnDecodeKLastKernel<Element, 8, 32, true, 1, GdnDecodePoolParams, NumQHeads, NumVHeads>;
    return cudaLaunchKernel(reinterpret_cast<void*>(kernel),
                            dim3(16, params.num_v_heads, params.batch_size),
                            dim3(kGdnDecodeDirectThreads), pool_args, 0, stream);
  }
  void* args[] = {&params};
  constexpr int kReuseBatchSize = NumVHeads == 24 ? 20 : 24;
  constexpr int kTilesPerBlock = NumVHeads == 24 ? 4 : 8;
  if (params.use_input_indices && params.batch_size >= kReuseBatchSize) {
    // Reuse Q/K and gates while retaining enough independent waves. With fewer
    // heads, two CTAs per head outperform a single CTA at medium batch sizes.
    auto kernel = GdnDecodeKLastKernel<Element, 16, 32, true, kTilesPerBlock, GdnDecodeParams,
                                       NumQHeads, NumVHeads>;
    return cudaLaunchKernel(reinterpret_cast<void*>(kernel),
                            dim3(8 / kTilesPerBlock, params.num_v_heads, params.batch_size),
                            dim3(kGdnDecodeDirectThreads), args, 0, stream);
  }
  if (params.batch_size == 1 ||
      (NumVHeads == 24 && params.use_input_indices && params.batch_size == 2)) {
    // More V tiles expose memory parallelism for small batches.
    auto kernel =
        GdnDecodeKLastKernel<Element, 8, 32, true, 1, GdnDecodeParams, NumQHeads, NumVHeads>;
    return cudaLaunchKernel(reinterpret_cast<void*>(kernel),
                            dim3(16, params.num_v_heads, params.batch_size),
                            dim3(kGdnDecodeDirectThreads), args, 0, stream);
  }
  auto kernel =
      GdnDecodeKLastKernel<Element, 16, 32, true, 1, GdnDecodeParams, NumQHeads, NumVHeads>;
  return cudaLaunchKernel(reinterpret_cast<void*>(kernel),
                          dim3(8, params.num_v_heads, params.batch_size),
                          dim3(kGdnDecodeDirectThreads), args, 0, stream);
}

template <typename Element>
cudaError_t LaunchGdnDecode(cudaStream_t stream, GdnDecodeParams params) {
  if (UseGdnDecodeDirectKMajor(params)) {
    constexpr int kRowsPerWave = kGdnDecodeDirectKMajorRowsPerWave;
    const int32_t blocks =
        params.batch_size * params.num_v_heads * (kGdnDecodeHeadSize / kRowsPerWave);
    auto kernel = GdnDecodeDirectKMajorKernel<Element, kRowsPerWave>;
    void* args[] = {&params};
    return cudaLaunchKernel(reinterpret_cast<void*>(kernel), dim3(blocks),
                            dim3(kGdnDecodeDirectThreads), args, 0, stream);
  }
  if (UseGdnDecodeDenseKLast(params)) {
    if (params.num_q_heads == 8) {
      return LaunchGdnDecodeDenseKLast<Element, 8, 24>(stream, params);
    }
    return LaunchGdnDecodeDenseKLast<Element, 16, 32>(stream, params);
  }
  if (UseGdnDecodeKLast(params)) {
    constexpr int kRowsPerWave = kGdnDecodeDirectRowsPerWave;
    auto kernel = GdnDecodeKLastKernel<Element, kRowsPerWave>;
    void* args[] = {&params};
    return cudaLaunchKernel(
        reinterpret_cast<void*>(kernel),
        dim3(kGdnDecodeHeadSize / kRowsPerWave, params.num_v_heads, params.batch_size),
        dim3(kGdnDecodeDirectThreads), args, 0, stream);
  }
  const int32_t blocks =
      params.batch_size * params.num_v_heads * (kGdnDecodeHeadSize / kGdnDecodeRowsPerBlock);
  if (blocks == 0) {
    return cudaSuccess;
  }
  auto kernel = GdnDecodeKernel<Element>;
  void* args[] = {&params};
  return cudaLaunchKernel(reinterpret_cast<void*>(kernel), dim3(blocks), dim3(kGdnDecodeThreads),
                          args, 0, stream);
}

}  // namespace flat::htcore
