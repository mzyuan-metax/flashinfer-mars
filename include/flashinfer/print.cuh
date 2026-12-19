/*
 * Copyright (c) 2025 Mars Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
 */
#ifndef FLASHINFER_PRINT_CUH_
#define FLASHINFER_PRINT_CUH_

#include <hpcc_bfloat16.h>
#include <hpcc_fp16.h>
#include <hpcc_fp8.h>

#include <cstdio>

#define FI_HOST_DEVICE __forceinline__ __host__ __device__
#define FI_DEVICE __forceinline__ __device__

namespace flashinfer {

FI_DEVICE
bool block(int bid) {
  return blockIdx.x + blockIdx.y * gridDim.x + blockIdx.z * gridDim.x * gridDim.y == bid;
}

FI_DEVICE
bool thread(int tid, int bid) {
  return (threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.x * blockDim.y == tid) &&
         block(bid);
}

FI_DEVICE
int thread_id() {
  return threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.x * blockDim.y;
}

FI_DEVICE
int block_id() { return blockIdx.x + blockIdx.y * gridDim.x + blockIdx.z * gridDim.x * gridDim.y; }

FI_HOST_DEVICE
bool thread(int tid) { return thread(tid, 0); }

FI_HOST_DEVICE
bool thread0() { return thread(0, 0); }

template <int N>
FI_HOST_DEVICE void print_frag_fp16(uint32_t* frag) {
  half* tmp = reinterpret_cast<half*>(frag);
  for (int i = 0; i < N; ++i) {
    printf("%.2f ", (float)tmp[i]);
  }
  printf("\n");
}

template <int N>
FI_HOST_DEVICE void print_frag_bf16(uint32_t* frag) {
  auto* tmp = reinterpret_cast<hpcc_bfloat16*>(frag);
  for (int i = 0; i < N; ++i) {
    printf("%.2f ", (float)tmp[i]);
  }
  printf("\n");
}

template <int N>
FI_HOST_DEVICE void print_frag_fp32(float* frag) {
  for (int i = 0; i < N; ++i) {
    printf("%.2f ", frag[i]);
  }
  printf("\n");
}

FI_HOST_DEVICE void print_smem(void* smem, int rows = 1) {
  half* tmp = reinterpret_cast<half*>(smem);
  for (int i = 0; i < rows; ++i) {
    for (int j = 0; j < 64; ++j) {
      printf("%5.2f ", (float)tmp[i * 64 + j]);
    }
    printf("\n");
  }
}

FI_HOST_DEVICE void print_smem(void* smem, int offset, int num = 4) {
  half* tmp = reinterpret_cast<half*>(smem);
  for (int i = 0; i < num; ++i) {
    printf("%.2f ", (float)tmp[offset + i]);
  }
  printf("\n");
}

FI_HOST_DEVICE void print_tensor(void* ptr, int rows = 1, int cols = 64, int row_stride = 64) {
  half* tmp = reinterpret_cast<half*>(ptr);
  for (int i = 0; i < rows; ++i) {
    for (int j = 0; j < cols; ++j) {
      printf("%5.2f ", (float)tmp[i * row_stride + j]);
    }
    printf("\n");
  }
}

FI_HOST_DEVICE void print_frag_c(float (*arr)[4], int m, int n) {
  for (int i = 0; i < m; ++i) {
    printf("MMA_M %d:\n", i);
    for (int j = 0; j < n; ++j) {
      printf("MMA_N %d: ", j);
      print_frag_fp32<4>(arr[i * n + j]);
    }
    printf("\n");
  }
}

__device__ float fp8_e4m3_to_float_simple(uint8_t x) {
  uint32_t sign = (x >> 7) & 1;
  uint32_t exp = (x >> 3) & 0xF;
  uint32_t mant = x & 0x7;

  if (exp == 0 && mant == 0) return sign ? -0.0f : 0.0f;
  if (exp == 15) return sign ? -INFINITY : INFINITY;

  uint32_t fp32 = (sign << 31) | ((exp - 7 + 127) << 23) | (mant << 20);
  return __int_as_float(fp32);
}

template <int N>
FI_HOST_DEVICE void print_frag_fp8(uint32_t* frag) {
  auto tmp = reinterpret_cast<uint8_t*>(frag);
  for (int i = 0; i < N; ++i) {
    printf("%.4f ", fp8_e4m3_to_float_simple(tmp[i]));
  }
  printf("\n");
}

template <int N>
FI_HOST_DEVICE void print_smem_fp8(void* smem, int offset) {
  auto* tmp = reinterpret_cast<uint8_t*>(smem);
  for (int i = 0; i < N; ++i) {
    printf("%.4f ", fp8_e4m3_to_float_simple(tmp[offset + i]));
  }
  printf("\n");
}

}  // namespace flashinfer

#endif  // FLASHINFER_UTILS_CUH_