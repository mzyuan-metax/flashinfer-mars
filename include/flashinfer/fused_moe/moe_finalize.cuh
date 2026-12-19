/*
 * Copyright (c) 2025 Mars Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
 */

#include <flashinfer/vec_dtypes.cuh>
namespace flashinfer {
namespace fused_moe {

// Top-K Reduction Kernel
template <typename T, int TOP_K, int VEC_SIZE>
__global__ void topk_reduction_kernel(T* output,       // [num_tokens, hidden_size]
                                      const T* input,  // [num_tokens, top_k, hidden_size]
                                      int num_tokens, const int hidden_size) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= num_tokens * hidden_size / VEC_SIZE) return;

  int vec_base_idx = tid * VEC_SIZE;  // address : [vec_base_idx, vec_base_idx + VEC_SIZE - 1]
  int token_id = (tid * VEC_SIZE) / hidden_size;
  int hidden_id = (tid * VEC_SIZE) % hidden_size;

  vec_t<T, VEC_SIZE> sum_vec;

#pragma unroll
  for (int k = 0; k < TOP_K; k++) {
    int expert_id_per_token = token_id * TOP_K + k;
    int offset = expert_id_per_token * hidden_size + hidden_id;

    vec_t<T, VEC_SIZE> val_vec;
    val_vec.cast_load(input + offset);
#pragma unroll
    for (int i = 0; i < VEC_SIZE; i++) {
      sum_vec[i] += val_vec[i];
    }
  }
  sum_vec.cast_store(output + vec_base_idx);
}

}  // namespace fused_moe
}  // namespace flashinfer
