/*
 * Copyright (c) 2025 Mars Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
 */
#pragma once
#include <hctlassEx.h>

#include <cstdio>
#include <memory>
#include <type_traits>
#include <vector>

#include "moe_finalize.cuh"
#include "moe_gemm.cuh"
#include "moe_swiglu.cuh"

__device__ __forceinline__ float silu(const float& val) { return val / (1.0f + __expf(-val)); }

namespace flashinfer {
namespace fused_moe {
class MoERunner {
 public:
  MoERunner(int num_experts, int hidden_size, int inter_size, int top_k, ActivationType activation)
      : num_valid_tokens_(0),
        num_experts_(num_experts),
        hidden_size_(hidden_size),
        inter_size_(inter_size),
        top_k_(top_k),
        activation_(activation) {}

  template <typename AType, typename BType, typename CType>
  void run(void* final_output, void const* input, void const* fc1_weights, void const* fc2_weights,
           void const* fc1_biases, void const* fc2_biases, void const* scale_a_gemm1,
           void const* scale_a_gemm2, void const* scale_b_fc1, void const* scale_b_fc2,
           int32_t const* token_selected_experts, float const* token_final_scales,
           int32_t num_tokens, bool mul_weight_gemm1, bool mul_weight_gemm2, cudaStream_t stream) {
    // Step 1: Initialize GEMM Configuration
    init_gemm_config(num_tokens, token_selected_experts, stream);

    // Step 2: Allocate Intermediate Buffers on Device
    allocate_device_buffers<CType>();

    // Step 3: Build shared configuration
    SharedConfig shared_config(handle_, num_experts_, num_valid_tokens_, token_selected_experts,
                               compute_type_, epilogue_type_, algo_, stream);

    // Step 4: Execute GEMM1 (FC1: hidden -> 2*inter)
    MoEGemmInstance<AType, BType, CType> gemm1;
    gemm1.execute(shared_config,
                  num_tokens,       // M
                  hidden_size_,     // K
                  2 * inter_size_,  // N (gate + up projections)
                  static_cast<const AType*>(input), static_cast<const BType*>(fc1_weights),
                  static_cast<CType*>(gemm1_output), top_k_,
                  static_cast<const float*>(scale_a_gemm1), static_cast<const float*>(scale_b_fc1),
                  d_ones, mul_weight_gemm1);

    // Step 5: Apply SwiGLU Activation
    if (activation_ == ActivationType::SWIGLU) {
      // Launch SwiGLU kernel
      SwiGLU_Launch<CType>(swiglu_output, gemm1_output, inter_size_, num_valid_tokens_, stream);

      hcStreamSynchronize(stream);
    } else {
      throw std::runtime_error("Only SwiGLU activation is currently supported");
    }

    // Step 6 : Execute GEMM2(FC2 : inter->hidden)
    MoEGemmInstance<AType, BType, CType> gemm2;
    gemm2.execute(shared_config,
                  num_valid_tokens_,  // M
                  inter_size_,        // K
                  hidden_size_,       // N
                  static_cast<const CType*>(swiglu_output), static_cast<const BType*>(fc2_weights),
                  static_cast<CType*>(gemm2_output), 1, static_cast<const float*>(scale_a_gemm2),
                  static_cast<const float*>(scale_b_fc2), token_final_scales, mul_weight_gemm2);

    // Step 7: Finalize Output with Routing Weights
    Finalize_Launch<CType>(static_cast<CType*>(final_output), gemm2_output, num_tokens, top_k_,
                           hidden_size_, stream);
    hcStreamSynchronize(stream);

    // Step 8: Cleanup
    hcFree(d_ones);
    hcFree(gemm1_output);
    hcFree(swiglu_output);
    hcFree(gemm2_output);
    hctlassExHandleDestroy(handle_);
  }

 private:
  int num_valid_tokens_;
  int num_experts_;
  int hidden_size_;
  int inter_size_;
  int top_k_;
  ActivationType activation_;
  hctlassExHandle_t handle_;
  hctlassExDataType compute_type_;
  hctlassExEpilogueType epilogue_type_;
  hctlassExFuseMoeGemmAlgo_t algo_;
  void* gemm1_output = nullptr;
  void* swiglu_output = nullptr;
  void* gemm2_output = nullptr;
  float* d_ones = nullptr;

  // Initialize GEMM Configuration
  void init_gemm_config(int num_tokens, const int32_t* token_selected_experts,
                        cudaStream_t stream) {
    num_valid_tokens_ = num_tokens * top_k_;

    hctlassExHandleCreate(&handle_);
    compute_type_ = hctlassExDataType::HCTLASS_EX_DATATYPE_FP32;
    epilogue_type_ = hctlassExEpilogueType::HCTLASS_EX_EPILOGUE_TYPE_AvBv;
    algo_ = hctlassExFuseMoeGemmAlgo_t::HCTLASS_EX_FUSE_MOE_ALGO_DEFAULT;
  }

  // Allocate Intermediate Buffers on Device
  template <typename CType>
  void allocate_device_buffers() {
    // GEMM1 output: [num_valid_tokens, 2 * inter_size_]
    hcMalloc(&gemm1_output, num_valid_tokens_ * 2 * inter_size_ * sizeof(CType));
    // SwiGLU output: [num_valid_tokens, inter_size_]
    hcMalloc(&swiglu_output, num_valid_tokens_ * inter_size_ * sizeof(CType));
    // GEMM2 output: [num_valid_tokens, hidden_size_]
    hcMalloc(&gemm2_output, num_valid_tokens_ * hidden_size_ * sizeof(CType));
    // construct GEMM router weights (when mul_weight can only be true)
    hcMalloc(&d_ones, num_valid_tokens_ * sizeof(float));
    std::vector<float> h_ones(num_valid_tokens_, 1.0f);
    cudaMemcpy(d_ones, h_ones.data(), num_valid_tokens_ * sizeof(float), hcMemcpyHostToDevice);
  }

  // SwiGLU
  template <typename CType>
  void SwiGLU_Launch(void const* out, void const* input, int inter_size, int num_valid_tokens,
                     cudaStream_t stream) {
    uint32_t vec_size = 16 / sizeof(CType);
    const uint32_t smem_size = 0;
    dim3 nblks(num_valid_tokens);
    dim3 nthrs(std::min(inter_size / vec_size, 1024U));
    void* args[] = {&out, &input, &inter_size};

    auto kernel = flashinfer::fused_moe::act_and_mul_kernel<CType, silu>;
    cudaLaunchKernel((void*)kernel, nblks, nthrs, args, smem_size, stream);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
      throw std::runtime_error(std::string("Failed to launch kernel: act_and_mul_kernel ") +
                               cudaGetErrorString(err));
    }
  }

  // Finalize
  // Top-K Reduction Kernel Dispatcher
  template <typename CType, int TOP_K, int VEC_SIZE>
  void top_k_reduction_kernel_dispatch(void* final_output, const void* gemm2_output, int num_tokens,
                                       int hidden_size, cudaStream_t stream) {
    dim3 nthrs(256);
    dim3 nblks(((num_tokens * hidden_size + (VEC_SIZE * nthrs.x) - 1) / (VEC_SIZE * nthrs.x)));
    void* args[] = {&final_output, &gemm2_output, &num_tokens, &hidden_size};

    auto kernel = flashinfer::fused_moe::topk_reduction_kernel<CType, TOP_K, VEC_SIZE>;
    cudaLaunchKernel((void*)kernel, nblks, nthrs, args, 0, stream);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
      throw std::runtime_error(std::string("Failed to launch kernel: topk_reduction_kernel ") +
                               cudaGetErrorString(err));
    }
  }

  // Finalize MoE Output Launcher
  template <typename CType>
  void Finalize_Launch(void* final_output, const void* gemm2_output, int num_tokens, int top_k,
                       int hidden_size, cudaStream_t stream) {
    constexpr int VEC_SIZE = 16 / sizeof(CType);
    if (hidden_size % VEC_SIZE != 0) {
      std::string err_msg = "Alignment Error: [topk_reduction_kernel] hidden_size (" +
                            std::to_string(hidden_size) + ") must be a multiple of VEC_SIZE (" +
                            std::to_string(VEC_SIZE) + ") for CType size " +
                            std::to_string(sizeof(CType)) + " bytes.";
      throw std::invalid_argument(err_msg);
    }
#define DISPATCH_TOP_K(K)                                                                       \
  case K:                                                                                       \
    top_k_reduction_kernel_dispatch<CType, K, VEC_SIZE>(final_output, gemm2_output, num_tokens, \
                                                        hidden_size, stream);                   \
    break;
    switch (top_k) {
      DISPATCH_TOP_K(1)
      DISPATCH_TOP_K(2)
      DISPATCH_TOP_K(4)
      DISPATCH_TOP_K(8)
      DISPATCH_TOP_K(16)
      DISPATCH_TOP_K(32)
      default:
        throw std::runtime_error("Unsupported top_k: " + std::to_string(top_k));
    }

#undef DISPATCH_TOP_K
  }
};

}  // namespace fused_moe
}  // namespace flashinfer
