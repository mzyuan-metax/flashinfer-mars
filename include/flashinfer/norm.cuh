/*
 * Copyright (c) 2024 by FlashInfer team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef FLASHINFER_NORM_CUH_
#define FLASHINFER_NORM_CUH_

#include <numeric>

#include "flashinfer/utils.cuh"
#include "math.cuh"
#include "utils.cuh"
#include "vec_dtypes.cuh"

namespace flashinfer {

namespace norm {

template <uint32_t BLOCK_THREADS>
__forceinline__ __device__ float RMSNormBlockReduce(float value, float* smem) {
  constexpr uint32_t kWarpSize = 64;
  constexpr uint32_t kNumWarps = BLOCK_THREADS / kWarpSize;
  static_assert(BLOCK_THREADS % kWarpSize == 0);

#pragma unroll
  for (uint32_t offset = kWarpSize / 2; offset > 0; offset /= 2) {
    value += math::shfl_xor_sync(value, offset);
  }
  if constexpr (kNumWarps == 1) {
    return value;
  }

  const uint32_t lane_idx = threadIdx.x % kWarpSize;
  const uint32_t warp_idx = threadIdx.x / kWarpSize;
  if (lane_idx == 0) {
    smem[warp_idx] = value;
  }
  __syncthreads();

  if constexpr (kNumWarps == 2) {
    return smem[0] + smem[1];
  } else {
    value = warp_idx == 0 && lane_idx < kNumWarps ? smem[lane_idx] : 0.f;
#pragma unroll
    for (uint32_t offset = kWarpSize / 2; offset > 0; offset /= 2) {
      value += math::shfl_xor_sync(value, offset);
    }
    if (threadIdx.x == 0) {
      smem[0] = value;
    }
    __syncthreads();
    return smem[0];
  }
}

template <bool ADD_WEIGHT_BIAS>
__forceinline__ __device__ void ComputeRMSNormOutput(float* output, const float* input,
                                                     const float* weight, float rms_rcp) {
  alignas(8) float normalized[2];
  fma_f32x2(normalized, input, rms_rcp);
  if constexpr (ADD_WEIGHT_BIAS) {
    fma_f32x2(output, normalized, weight, normalized);
  } else {
    fma_f32x2(output, normalized, weight);
  }
}

__forceinline__ __device__ void ComputeFusedAdd(float* output, const float* input,
                                                const float* residual) {
  const float one[2] = {1.f, 1.f};
  fma_f32x2(output, input, one, residual);
}

template <bool ADD_WEIGHT_BIAS, uint32_t D, uint32_t BLOCK_THREADS, typename T>
__global__ void RMSNormKernelOptimized(T* __restrict__ input, T* __restrict__ weight,
                                       T* __restrict__ output, const uint32_t stride_input,
                                       const uint32_t stride_output, float eps) {
  constexpr uint32_t kVecSize = 16 / sizeof(T);
  constexpr uint32_t kNumWarps = BLOCK_THREADS / 64;
  constexpr uint32_t kRounds = D / (kVecSize * BLOCK_THREADS);
  constexpr bool kPrefetchWeight = D >= 3584;
  static_assert(D % (kVecSize * BLOCK_THREADS) == 0);
  static_assert(kVecSize % 2 == 0);
  static_assert(BLOCK_THREADS % 64 == 0 && BLOCK_THREADS <= 256);

  const uint32_t row_idx = blockIdx.x;
  alignas(8) float sum_sq_vec[2] = {0.f, 0.f};
  vec_t<T, kVecSize> input_vecs[kRounds];
  vec_t<T, kVecSize> weight_vecs[kRounds];

  if constexpr (kPrefetchWeight) {
#pragma unroll
    for (uint32_t i = 0; i < kRounds; ++i) {
      const uint32_t offset = (i * BLOCK_THREADS + threadIdx.x) * kVecSize;
      weight_vecs[i].load(weight + offset);
    }
  }

#pragma unroll
  for (uint32_t i = 0; i < kRounds; ++i) {
    const uint32_t offset = (i * BLOCK_THREADS + threadIdx.x) * kVecSize;
    input_vecs[i].load(input + row_idx * stride_input + offset);
    vec_t<float, kVecSize> input_float_vec;
    vec_cast<float, T>::template cast<kVecSize>(input_float_vec.ptr(), input_vecs[i].ptr());
#pragma unroll
    for (uint32_t j = 0; j < kVecSize; j += 2) {
      fma_f32x2(sum_sq_vec, input_float_vec.ptr() + j, input_float_vec.ptr() + j, sum_sq_vec);
    }
  }

  float sum_sq = sum_sq_vec[0] + sum_sq_vec[1];
  __shared__ float smem[kNumWarps];
  sum_sq = RMSNormBlockReduce<BLOCK_THREADS>(sum_sq, smem);
  const float rms_rcp = math::rsqrt(sum_sq / float(D) + eps);

#pragma unroll
  for (uint32_t i = 0; i < kRounds; ++i) {
    const uint32_t offset = (i * BLOCK_THREADS + threadIdx.x) * kVecSize;
    vec_t<T, kVecSize> weight_vec;
    vec_t<T, kVecSize> output_vec;
    vec_t<float, kVecSize> input_float_vec;
    vec_t<float, kVecSize> weight_float_vec;
    vec_t<float, kVecSize> output_float_vec;
    if constexpr (kPrefetchWeight) {
      weight_vec = weight_vecs[i];
    } else {
      weight_vec.load(weight + offset);
    }
    vec_cast<float, T>::template cast<kVecSize>(input_float_vec.ptr(), input_vecs[i].ptr());
    vec_cast<float, T>::template cast<kVecSize>(weight_float_vec.ptr(), weight_vec.ptr());
#pragma unroll
    for (uint32_t j = 0; j < kVecSize; j += 2) {
      ComputeRMSNormOutput<ADD_WEIGHT_BIAS>(output_float_vec.ptr() + j, input_float_vec.ptr() + j,
                                            weight_float_vec.ptr() + j, rms_rcp);
    }
    vec_cast<T, float>::template cast<kVecSize>(output_vec.ptr(), output_float_vec.ptr());
    output_vec.store(output + row_idx * stride_output + offset);
  }
}

template <bool ADD_WEIGHT_BIAS, uint32_t VEC_SIZE, uint32_t BLOCK_THREADS, typename T>
__global__ void RMSNormKernelOptimizedDynamic(T* __restrict__ input, T* __restrict__ weight,
                                              T* __restrict__ output, const uint32_t d,
                                              const uint32_t stride_input,
                                              const uint32_t stride_output, float eps) {
  constexpr uint32_t kNumWarps = BLOCK_THREADS / 64;
  static_assert(BLOCK_THREADS % 64 == 0 && BLOCK_THREADS <= 256);

  const uint32_t row_idx = blockIdx.x;
  const uint32_t rounds = ceil_div(d, VEC_SIZE * BLOCK_THREADS);
  alignas(8) float sum_sq_vec[2] = {0.f, 0.f};
  float sum_sq_scalar = 0.f;

  for (uint32_t i = 0; i < rounds; ++i) {
    const uint32_t offset = (i * BLOCK_THREADS + threadIdx.x) * VEC_SIZE;
    vec_t<float, VEC_SIZE> input_float_vec;
    input_float_vec.fill(0.f);
    if (offset < d) {
      vec_t<T, VEC_SIZE> input_vec;
      input_vec.load(input + row_idx * stride_input + offset);
      vec_cast<float, T>::template cast<VEC_SIZE>(input_float_vec.ptr(), input_vec.ptr());
    }
    if constexpr (VEC_SIZE % 2 == 0) {
#pragma unroll
      for (uint32_t j = 0; j < VEC_SIZE; j += 2) {
        fma_f32x2(sum_sq_vec, input_float_vec.ptr() + j, input_float_vec.ptr() + j, sum_sq_vec);
      }
    } else {
#pragma unroll
      for (uint32_t j = 0; j < VEC_SIZE; ++j) {
        const float value = input_float_vec[j];
        sum_sq_scalar += value * value;
      }
    }
  }

  float sum_sq;
  if constexpr (VEC_SIZE % 2 == 0) {
    sum_sq = sum_sq_vec[0] + sum_sq_vec[1];
  } else {
    sum_sq = sum_sq_scalar;
  }
  __shared__ float smem[kNumWarps];
  sum_sq = RMSNormBlockReduce<BLOCK_THREADS>(sum_sq, smem);
  const float rms_rcp = math::rsqrt(sum_sq / float(d) + eps);

  for (uint32_t i = 0; i < rounds; ++i) {
    const uint32_t offset = (i * BLOCK_THREADS + threadIdx.x) * VEC_SIZE;
    if (offset < d) {
      vec_t<T, VEC_SIZE> input_vec;
      vec_t<T, VEC_SIZE> weight_vec;
      vec_t<T, VEC_SIZE> output_vec;
      vec_t<float, VEC_SIZE> input_float_vec;
      vec_t<float, VEC_SIZE> weight_float_vec;
      vec_t<float, VEC_SIZE> output_float_vec;
      input_vec.load(input + row_idx * stride_input + offset);
      weight_vec.load(weight + offset);
      vec_cast<float, T>::template cast<VEC_SIZE>(input_float_vec.ptr(), input_vec.ptr());
      vec_cast<float, T>::template cast<VEC_SIZE>(weight_float_vec.ptr(), weight_vec.ptr());
#pragma unroll
      for (uint32_t j = 0; j + 1 < VEC_SIZE; j += 2) {
        ComputeRMSNormOutput<ADD_WEIGHT_BIAS>(output_float_vec.ptr() + j, input_float_vec.ptr() + j,
                                              weight_float_vec.ptr() + j, rms_rcp);
      }
      if constexpr (VEC_SIZE % 2 != 0) {
        constexpr uint32_t j = VEC_SIZE - 1;
        const float input_pair[2] = {input_float_vec[j], 0.f};
        const float weight_pair[2] = {weight_float_vec[j], 0.f};
        alignas(8) float output_pair[2];
        ComputeRMSNormOutput<ADD_WEIGHT_BIAS>(output_pair, input_pair, weight_pair, rms_rcp);
        output_float_vec[j] = output_pair[0];
      }
      vec_cast<T, float>::template cast<VEC_SIZE>(output_vec.ptr(), output_float_vec.ptr());
      output_vec.store(output + row_idx * stride_output + offset);
    }
  }
}

template <bool ADD_WEIGHT_BIAS, uint32_t D, uint32_t BLOCK_THREADS, typename T>
cudaError_t LaunchRMSNormOptimized(T* input, T* weight, T* output, uint32_t batch_size,
                                   uint32_t stride_input, uint32_t stride_output, float eps,
                                   cudaStream_t stream) {
  auto kernel = RMSNormKernelOptimized<ADD_WEIGHT_BIAS, D, BLOCK_THREADS, T>;
  void* args[] = {&input, &weight, &output, &stride_input, &stride_output, &eps};
  FLASHINFER_CUDA_CALL(
      cudaLaunchKernel((void*)kernel, dim3(batch_size), dim3(BLOCK_THREADS), args, 0, stream));
  return cudaSuccess;
}

template <bool ADD_WEIGHT_BIAS, uint32_t VEC_SIZE, uint32_t BLOCK_THREADS, typename T>
cudaError_t LaunchRMSNormOptimizedDynamic(T* input, T* weight, T* output, uint32_t batch_size,
                                          uint32_t d, uint32_t stride_input, uint32_t stride_output,
                                          float eps, cudaStream_t stream) {
  auto kernel = RMSNormKernelOptimizedDynamic<ADD_WEIGHT_BIAS, VEC_SIZE, BLOCK_THREADS, T>;
  void* args[] = {&input, &weight, &output, &d, &stride_input, &stride_output, &eps};
  FLASHINFER_CUDA_CALL(
      cudaLaunchKernel((void*)kernel, dim3(batch_size), dim3(BLOCK_THREADS), args, 0, stream));
  return cudaSuccess;
}

template <bool ADD_WEIGHT_BIAS, typename T>
cudaError_t RMSNormOptimized(T* input, T* weight, T* output, uint32_t batch_size, uint32_t d,
                             uint32_t stride_input, uint32_t stride_output, float eps,
                             cudaStream_t stream) {
  if (batch_size == 0 || d == 0) {
    return cudaSuccess;
  }

  switch (d) {
    case 512:
      return LaunchRMSNormOptimized<ADD_WEIGHT_BIAS, 512, 64>(
          input, weight, output, batch_size, stride_input, stride_output, eps, stream);
    case 1536:
      return LaunchRMSNormOptimized<ADD_WEIGHT_BIAS, 1536, 64>(
          input, weight, output, batch_size, stride_input, stride_output, eps, stream);
    case 3584:
      return LaunchRMSNormOptimized<ADD_WEIGHT_BIAS, 3584, 64>(
          input, weight, output, batch_size, stride_input, stride_output, eps, stream);
    case 7168:
      return LaunchRMSNormOptimized<ADD_WEIGHT_BIAS, 7168, 128>(
          input, weight, output, batch_size, stride_input, stride_output, eps, stream);
  }

  constexpr uint32_t kVecSize = 16 / sizeof(T);
  const uint32_t vec_size = std::gcd(kVecSize, d);
  const uint32_t vector_count = d / vec_size;
  const uint32_t block_threads = vector_count <= 512 ? 64 : vector_count <= 1024 ? 128 : 256;
  DISPATCH_ALIGNED_VEC_SIZE(vec_size, VEC_SIZE, {
    if (block_threads == 64) {
      return LaunchRMSNormOptimizedDynamic<ADD_WEIGHT_BIAS, VEC_SIZE, 64>(
          input, weight, output, batch_size, d, stride_input, stride_output, eps, stream);
    }
    if (block_threads == 128) {
      return LaunchRMSNormOptimizedDynamic<ADD_WEIGHT_BIAS, VEC_SIZE, 128>(
          input, weight, output, batch_size, d, stride_input, stride_output, eps, stream);
    }
    return LaunchRMSNormOptimizedDynamic<ADD_WEIGHT_BIAS, VEC_SIZE, 256>(
        input, weight, output, batch_size, d, stride_input, stride_output, eps, stream);
  });
  return cudaSuccess;
}

template <uint32_t VEC_SIZE, typename T, uint32_t WARP_SIZE = 32>
__global__ void RMSNormKernel(T* __restrict__ input, T* __restrict__ weight, T* __restrict__ output,
                              const uint32_t d, const uint32_t stride_input,
                              const uint32_t stride_output, float weight_bias, float eps) {
  const uint32_t bx = blockIdx.x;
  const uint32_t tx = threadIdx.x, ty = threadIdx.y;
  constexpr uint32_t warp_size = WARP_SIZE;
  const uint32_t num_warps = blockDim.y;
  // NOTE(Zihao): it's guaranteed that num_warps should be smaller than 32
  const uint32_t thread_id = tx + ty * warp_size;
  const uint32_t num_threads = num_warps * warp_size;
  const uint32_t rounds = ceil_div(d, VEC_SIZE * num_threads);
  extern __shared__ float smem[];

  float sum_sq = 0.f;

  for (uint32_t i = 0; i < rounds; i++) {
    vec_t<T, VEC_SIZE> input_vec;
    input_vec.fill(0.f);
    if ((i * num_threads + thread_id) * VEC_SIZE < d) {
      input_vec.load(input + bx * stride_input + i * num_threads * VEC_SIZE + thread_id * VEC_SIZE);
    }
#pragma unroll
    for (uint32_t j = 0; j < VEC_SIZE; j++) {
      sum_sq += float(input_vec[j]) * float(input_vec[j]);
    }
  }

  // first, warp reduce sum
#pragma unroll
  for (uint32_t offset = warp_size / 2; offset > 0; offset /= 2) {
    sum_sq += math::shfl_xor_sync(sum_sq, offset);
  }

  smem[ty] = sum_sq;
  __syncthreads();
  // then, cross warp reduce sum using only the first warp
  if (ty == 0) {
    sum_sq = (tx < num_warps) ? smem[tx] : 0.f;
#pragma unroll
    for (uint32_t offset = warp_size / 2; offset > 0; offset /= 2) {
      sum_sq += math::shfl_xor_sync(sum_sq, offset);
    }
    smem[0] = sum_sq;
  }
  __syncthreads();

  float rms_rcp = math::rsqrt(smem[0] / float(d) + eps);

  for (uint32_t i = 0; i < rounds; i++) {
    vec_t<T, VEC_SIZE> input_vec;
    vec_t<T, VEC_SIZE> weight_vec;
    vec_t<T, VEC_SIZE> output_vec;
    input_vec.fill(0.f);
    weight_vec.fill(0.f);
    if ((i * num_threads + thread_id) * VEC_SIZE < d) {
      input_vec.load(input + bx * stride_input + i * num_threads * VEC_SIZE + thread_id * VEC_SIZE);
      weight_vec.load(weight + i * num_threads * VEC_SIZE + thread_id * VEC_SIZE);
    }
#pragma unroll
    for (uint32_t j = 0; j < VEC_SIZE; j++) {
      output_vec[j] = float(input_vec[j]) * rms_rcp * (weight_bias + float(weight_vec[j]));
    }
    if ((i * num_threads + thread_id) * VEC_SIZE < d) {
      output_vec.store(output + bx * stride_output + i * num_threads * VEC_SIZE +
                       thread_id * VEC_SIZE);
    }
  }
}

template <typename T>
cudaError_t RMSNorm(T* input, T* weight, T* output, uint32_t batch_size, uint32_t d,
                    uint32_t stride_input, uint32_t stride_output, float eps = 1e-5,
                    bool enable_pdl = false, cudaStream_t stream = 0) {
  return RMSNormOptimized<false>(input, weight, output, batch_size, d, stride_input, stride_output,
                                 eps, stream);
}

template <uint32_t VEC_SIZE, typename T>
__global__ void FusedAddRMSNormKernel(T* __restrict__ input, T* __restrict__ residual,
                                      T* __restrict__ weight, const uint32_t d,
                                      const uint32_t stride_input, const uint32_t stride_residual,
                                      float weight_bias, float eps) {
  const uint32_t bx = blockIdx.x;
  const uint32_t tx = threadIdx.x, ty = threadIdx.y;
  constexpr uint32_t warp_size = 32;
  const uint32_t num_warps = blockDim.y;
  const uint32_t thread_id = tx + ty * warp_size;
  const uint32_t num_threads = num_warps * warp_size;
  const uint32_t rounds = ceil_div(d, VEC_SIZE * num_threads);
  extern __shared__ float smem[];
  float* smem_x = smem + ceil_div(num_warps, 4) * 4;

  float sum_sq = 0.f;

  for (uint32_t i = 0; i < rounds; i++) {
    vec_t<T, VEC_SIZE> input_vec;
    input_vec.fill(0.f);
    vec_t<T, VEC_SIZE> residual_vec;
    residual_vec.fill(0.f);
    vec_t<float, VEC_SIZE> x_vec;
    x_vec.fill(0.f);
    if ((i * num_threads + thread_id) * VEC_SIZE < d) {
      input_vec.load(input + bx * stride_input + i * num_threads * VEC_SIZE + thread_id * VEC_SIZE);
      residual_vec.load(residual + bx * stride_residual + i * num_threads * VEC_SIZE +
                        thread_id * VEC_SIZE);
    }
#pragma unroll
    for (uint32_t j = 0; j < VEC_SIZE; j++) {
      float x = float(input_vec[j]);
      x += float(residual_vec[j]);
      sum_sq += x * x;
      residual_vec[j] = (T)x;
      x_vec[j] = x;
    }
    if ((i * num_threads + thread_id) * VEC_SIZE < d) {
      residual_vec.store(residual + bx * stride_residual + i * num_threads * VEC_SIZE +
                         thread_id * VEC_SIZE);
      x_vec.store(smem_x + i * num_threads * VEC_SIZE + thread_id * VEC_SIZE);
    }
  }

  // first, warp reduce sum
#pragma unroll
  for (uint32_t offset = warp_size / 2; offset > 0; offset /= 2) {
    sum_sq += math::shfl_xor_sync(sum_sq, offset);
  }

  smem[ty] = sum_sq;
  __syncthreads();
  // then, cross warp reduce sum using only the first warp
  if (ty == 0) {
    sum_sq = (tx < num_warps) ? smem[tx] : 0.f;
#pragma unroll
    for (uint32_t offset = warp_size / 2; offset > 0; offset /= 2) {
      sum_sq += math::shfl_xor_sync(sum_sq, offset);
    }
    smem[0] = sum_sq;
  }
  __syncthreads();

  float rms_rcp = math::rsqrt(smem[0] / float(d) + eps);

  for (uint32_t i = 0; i < rounds; i++) {
    vec_t<T, VEC_SIZE> input_vec;
    vec_t<T, VEC_SIZE> weight_vec;
    vec_t<float, VEC_SIZE> x_vec;
    input_vec.fill(0.f);
    weight_vec.fill(0.f);
    x_vec.fill(0.f);
    if ((i * num_threads + thread_id) * VEC_SIZE < d) {
      weight_vec.load(weight + i * num_threads * VEC_SIZE + thread_id * VEC_SIZE);
      x_vec.load(smem_x + i * num_threads * VEC_SIZE + thread_id * VEC_SIZE);
    }
#pragma unroll
    for (uint32_t j = 0; j < VEC_SIZE; j++) {
      input_vec[j] = x_vec[j] * rms_rcp * (weight_bias + float(weight_vec[j]));
    }
    if ((i * num_threads + thread_id) * VEC_SIZE < d) {
      input_vec.store(input + bx * stride_input + i * num_threads * VEC_SIZE +
                      thread_id * VEC_SIZE);
    }
  }
}

template <bool ADD_WEIGHT_BIAS, uint32_t D, uint32_t BLOCK_THREADS, typename T>
__global__ void FusedAddRMSNormKernelOptimized(T* __restrict__ input, T* __restrict__ residual,
                                               T* __restrict__ weight, const uint32_t stride_input,
                                               const uint32_t stride_residual, float eps) {
  constexpr uint32_t kVecSize = 16 / sizeof(T);
  constexpr uint32_t kNumWarps = BLOCK_THREADS / 64;
  constexpr uint32_t kRounds = D / (kVecSize * BLOCK_THREADS);
  static_assert(D % (kVecSize * BLOCK_THREADS) == 0);
  static_assert(kVecSize % 2 == 0);
  static_assert(BLOCK_THREADS % 64 == 0 && BLOCK_THREADS <= 256);

  const uint32_t row_idx = blockIdx.x;
  alignas(8) float sum_sq_vec[2] = {0.f, 0.f};
  vec_t<float, kVecSize> fused_vecs[kRounds];

#pragma unroll
  for (uint32_t i = 0; i < kRounds; ++i) {
    const uint32_t offset = (i * BLOCK_THREADS + threadIdx.x) * kVecSize;
    vec_t<T, kVecSize> input_vec;
    vec_t<T, kVecSize> residual_vec;
    input_vec.load(input + row_idx * stride_input + offset);
    residual_vec.load(residual + row_idx * stride_residual + offset);
    vec_t<float, kVecSize> input_float_vec;
    vec_t<float, kVecSize> residual_float_vec;
    vec_cast<float, T>::template cast<kVecSize>(input_float_vec.ptr(), input_vec.ptr());
    vec_cast<float, T>::template cast<kVecSize>(residual_float_vec.ptr(), residual_vec.ptr());
#pragma unroll
    for (uint32_t j = 0; j < kVecSize; j += 2) {
      ComputeFusedAdd(fused_vecs[i].ptr() + j, input_float_vec.ptr() + j,
                      residual_float_vec.ptr() + j);
      fma_f32x2(sum_sq_vec, fused_vecs[i].ptr() + j, fused_vecs[i].ptr() + j, sum_sq_vec);
    }
    vec_cast<T, float>::template cast<kVecSize>(residual_vec.ptr(), fused_vecs[i].ptr());
    residual_vec.store(residual + row_idx * stride_residual + offset);
  }

  float sum_sq = sum_sq_vec[0] + sum_sq_vec[1];
  __shared__ float smem[kNumWarps];
  sum_sq = RMSNormBlockReduce<BLOCK_THREADS>(sum_sq, smem);
  const float rms_rcp = math::rsqrt(sum_sq / float(D) + eps);

#pragma unroll
  for (uint32_t i = 0; i < kRounds; ++i) {
    const uint32_t offset = (i * BLOCK_THREADS + threadIdx.x) * kVecSize;
    vec_t<T, kVecSize> weight_vec;
    vec_t<T, kVecSize> output_vec;
    vec_t<float, kVecSize> weight_float_vec;
    vec_t<float, kVecSize> output_float_vec;
    weight_vec.load(weight + offset);
    vec_cast<float, T>::template cast<kVecSize>(weight_float_vec.ptr(), weight_vec.ptr());
#pragma unroll
    for (uint32_t j = 0; j < kVecSize; j += 2) {
      ComputeRMSNormOutput<ADD_WEIGHT_BIAS>(output_float_vec.ptr() + j, fused_vecs[i].ptr() + j,
                                            weight_float_vec.ptr() + j, rms_rcp);
    }
    vec_cast<T, float>::template cast<kVecSize>(output_vec.ptr(), output_float_vec.ptr());
    output_vec.store(input + row_idx * stride_input + offset);
  }
}

template <bool ADD_WEIGHT_BIAS, uint32_t VEC_SIZE, uint32_t BLOCK_THREADS, typename T>
__global__ void FusedAddRMSNormKernelOptimizedDynamic(T* __restrict__ input,
                                                      T* __restrict__ residual,
                                                      T* __restrict__ weight, const uint32_t d,
                                                      const uint32_t stride_input,
                                                      const uint32_t stride_residual, float eps) {
  constexpr uint32_t kNumWarps = BLOCK_THREADS / 64;
  constexpr uint32_t kReductionSlots = ((kNumWarps + 3) / 4) * 4;
  static_assert(BLOCK_THREADS % 64 == 0 && BLOCK_THREADS <= 256);

  const uint32_t row_idx = blockIdx.x;
  const uint32_t rounds = ceil_div(d, VEC_SIZE * BLOCK_THREADS);
  extern __shared__ float smem[];
  float* fused_smem = smem + kReductionSlots;
  alignas(8) float sum_sq_vec[2] = {0.f, 0.f};
  float sum_sq_scalar = 0.f;

  for (uint32_t i = 0; i < rounds; ++i) {
    const uint32_t offset = (i * BLOCK_THREADS + threadIdx.x) * VEC_SIZE;
    if (offset < d) {
      vec_t<T, VEC_SIZE> input_vec;
      vec_t<T, VEC_SIZE> residual_vec;
      vec_t<float, VEC_SIZE> fused_vec;
      vec_t<float, VEC_SIZE> input_float_vec;
      vec_t<float, VEC_SIZE> residual_float_vec;
      input_vec.load(input + row_idx * stride_input + offset);
      residual_vec.load(residual + row_idx * stride_residual + offset);
      vec_cast<float, T>::template cast<VEC_SIZE>(input_float_vec.ptr(), input_vec.ptr());
      vec_cast<float, T>::template cast<VEC_SIZE>(residual_float_vec.ptr(), residual_vec.ptr());
      if constexpr (VEC_SIZE % 2 == 0) {
#pragma unroll
        for (uint32_t j = 0; j < VEC_SIZE; j += 2) {
          ComputeFusedAdd(fused_vec.ptr() + j, input_float_vec.ptr() + j,
                          residual_float_vec.ptr() + j);
          fma_f32x2(sum_sq_vec, fused_vec.ptr() + j, fused_vec.ptr() + j, sum_sq_vec);
        }
      } else {
        const float input_pair[2] = {input_float_vec[0], 0.f};
        const float residual_pair[2] = {residual_float_vec[0], 0.f};
        alignas(8) float fused_pair[2];
        ComputeFusedAdd(fused_pair, input_pair, residual_pair);
        fused_vec[0] = fused_pair[0];
        sum_sq_scalar += fused_pair[0] * fused_pair[0];
      }
      vec_cast<T, float>::template cast<VEC_SIZE>(residual_vec.ptr(), fused_vec.ptr());
      residual_vec.store(residual + row_idx * stride_residual + offset);
      fused_vec.store(fused_smem + offset);
    }
  }

  float sum_sq;
  if constexpr (VEC_SIZE % 2 == 0) {
    sum_sq = sum_sq_vec[0] + sum_sq_vec[1];
  } else {
    sum_sq = sum_sq_scalar;
  }
  sum_sq = RMSNormBlockReduce<BLOCK_THREADS>(sum_sq, smem);
  const float rms_rcp = math::rsqrt(sum_sq / float(d) + eps);

  for (uint32_t i = 0; i < rounds; ++i) {
    const uint32_t offset = (i * BLOCK_THREADS + threadIdx.x) * VEC_SIZE;
    if (offset < d) {
      vec_t<T, VEC_SIZE> weight_vec;
      vec_t<T, VEC_SIZE> output_vec;
      vec_t<float, VEC_SIZE> fused_vec;
      vec_t<float, VEC_SIZE> weight_float_vec;
      vec_t<float, VEC_SIZE> output_float_vec;
      weight_vec.load(weight + offset);
      fused_vec.load(fused_smem + offset);
      vec_cast<float, T>::template cast<VEC_SIZE>(weight_float_vec.ptr(), weight_vec.ptr());
#pragma unroll
      for (uint32_t j = 0; j + 1 < VEC_SIZE; j += 2) {
        ComputeRMSNormOutput<ADD_WEIGHT_BIAS>(output_float_vec.ptr() + j, fused_vec.ptr() + j,
                                              weight_float_vec.ptr() + j, rms_rcp);
      }
      if constexpr (VEC_SIZE % 2 != 0) {
        const float fused_pair[2] = {fused_vec[0], 0.f};
        const float weight_pair[2] = {weight_float_vec[0], 0.f};
        alignas(8) float output_pair[2];
        ComputeRMSNormOutput<ADD_WEIGHT_BIAS>(output_pair, fused_pair, weight_pair, rms_rcp);
        output_float_vec[0] = output_pair[0];
      }
      vec_cast<T, float>::template cast<VEC_SIZE>(output_vec.ptr(), output_float_vec.ptr());
      output_vec.store(input + row_idx * stride_input + offset);
    }
  }
}

template <bool ADD_WEIGHT_BIAS, uint32_t D, uint32_t BLOCK_THREADS, typename T>
cudaError_t LaunchFusedAddRMSNormOptimized(T* input, T* residual, T* weight, uint32_t batch_size,
                                           uint32_t stride_input, uint32_t stride_residual,
                                           float eps, cudaStream_t stream) {
  auto kernel = FusedAddRMSNormKernelOptimized<ADD_WEIGHT_BIAS, D, BLOCK_THREADS, T>;
  void* args[] = {&input, &residual, &weight, &stride_input, &stride_residual, &eps};
  FLASHINFER_CUDA_CALL(
      cudaLaunchKernel((void*)kernel, dim3(batch_size), dim3(BLOCK_THREADS), args, 0, stream));
  return cudaSuccess;
}

template <bool ADD_WEIGHT_BIAS, uint32_t VEC_SIZE, uint32_t BLOCK_THREADS, typename T>
cudaError_t LaunchFusedAddRMSNormOptimizedDynamic(T* input, T* residual, T* weight,
                                                  uint32_t batch_size, uint32_t d,
                                                  uint32_t stride_input, uint32_t stride_residual,
                                                  float eps, cudaStream_t stream) {
  constexpr uint32_t kNumWarps = BLOCK_THREADS / 64;
  constexpr uint32_t kReductionSlots = ((kNumWarps + 3) / 4) * 4;
  const uint32_t smem_size = (kReductionSlots + d) * sizeof(float);
  auto kernel = FusedAddRMSNormKernelOptimizedDynamic<ADD_WEIGHT_BIAS, VEC_SIZE, BLOCK_THREADS, T>;
  void* args[] = {&input, &residual, &weight, &d, &stride_input, &stride_residual, &eps};
  FLASHINFER_CUDA_CALL(
      cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
  FLASHINFER_CUDA_CALL(cudaLaunchKernel((void*)kernel, dim3(batch_size), dim3(BLOCK_THREADS), args,
                                        smem_size, stream));
  return cudaSuccess;
}

template <bool ADD_WEIGHT_BIAS, typename T>
cudaError_t FusedAddRMSNormOptimized(T* input, T* residual, T* weight, uint32_t batch_size,
                                     uint32_t d, uint32_t stride_input, uint32_t stride_residual,
                                     float eps, cudaStream_t stream) {
  if (batch_size == 0 || d == 0) {
    return cudaSuccess;
  }

  switch (d) {
    case 512:
      return LaunchFusedAddRMSNormOptimized<ADD_WEIGHT_BIAS, 512, 64>(
          input, residual, weight, batch_size, stride_input, stride_residual, eps, stream);
    case 1536:
      return LaunchFusedAddRMSNormOptimized<ADD_WEIGHT_BIAS, 1536, 64>(
          input, residual, weight, batch_size, stride_input, stride_residual, eps, stream);
    case 3584:
      return LaunchFusedAddRMSNormOptimized<ADD_WEIGHT_BIAS, 3584, 64>(
          input, residual, weight, batch_size, stride_input, stride_residual, eps, stream);
    case 6144:
      return LaunchFusedAddRMSNormOptimized<ADD_WEIGHT_BIAS, 6144, 128>(
          input, residual, weight, batch_size, stride_input, stride_residual, eps, stream);
    case 7168:
      return LaunchFusedAddRMSNormOptimized<ADD_WEIGHT_BIAS, 7168, 128>(
          input, residual, weight, batch_size, stride_input, stride_residual, eps, stream);
  }

  constexpr uint32_t kVecSize = 16 / sizeof(T);
  const uint32_t vec_size = std::gcd(kVecSize, d);
  const uint32_t vector_count = d / vec_size;
  const uint32_t block_threads = vector_count <= 512 ? 64 : vector_count <= 1024 ? 128 : 256;
  DISPATCH_ALIGNED_VEC_SIZE(vec_size, VEC_SIZE, {
    if (block_threads == 64) {
      return LaunchFusedAddRMSNormOptimizedDynamic<ADD_WEIGHT_BIAS, VEC_SIZE, 64>(
          input, residual, weight, batch_size, d, stride_input, stride_residual, eps, stream);
    }
    if (block_threads == 128) {
      return LaunchFusedAddRMSNormOptimizedDynamic<ADD_WEIGHT_BIAS, VEC_SIZE, 128>(
          input, residual, weight, batch_size, d, stride_input, stride_residual, eps, stream);
    }
    return LaunchFusedAddRMSNormOptimizedDynamic<ADD_WEIGHT_BIAS, VEC_SIZE, 256>(
        input, residual, weight, batch_size, d, stride_input, stride_residual, eps, stream);
  });
  return cudaSuccess;
}

template <typename T>
cudaError_t FusedAddRMSNorm(T* input, T* residual, T* weight, uint32_t batch_size, uint32_t d,
                            uint32_t stride_input, uint32_t stride_residual, float eps = 1e-5,
                            bool enable_pdl = false, cudaStream_t stream = 0) {
  return FusedAddRMSNormOptimized<false>(input, residual, weight, batch_size, d, stride_input,
                                         stride_residual, eps, stream);
}

template <typename T>
cudaError_t GemmaRMSNorm(T* input, T* weight, T* output, uint32_t batch_size, uint32_t d,
                         uint32_t stride_input, uint32_t stride_output, float eps = 1e-5,
                         bool enable_pdl = false, cudaStream_t stream = 0) {
  return RMSNormOptimized<true>(input, weight, output, batch_size, d, stride_input, stride_output,
                                eps, stream);
}

template <typename T>
cudaError_t GemmaFusedAddRMSNorm(T* input, T* residual, T* weight, uint32_t batch_size, uint32_t d,
                                 uint32_t stride_input, uint32_t stride_residual, float eps = 1e-5,
                                 bool enable_pdl = false, cudaStream_t stream = 0) {
  return FusedAddRMSNormOptimized<true>(input, residual, weight, batch_size, d, stride_input,
                                        stride_residual, eps, stream);
}

}  // namespace norm

}  // namespace flashinfer

#endif  // FLASHINFER_NORM_CUH_
