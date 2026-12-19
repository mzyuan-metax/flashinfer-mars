/*
 * Copyright (c) 2025 Mars Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
 */
#include <hctlassEx.h>

#include "flashinfer/fused_moe/moe_runner.cuh"
#include "tvm_ffi_utils.h"

namespace flashinfer {
namespace fused_moe {

/// MoE execution function
void run_moe(TensorView output, TensorView input, TensorView fc1_batch_weights,
             TensorView fc2_batch_weights,
             tvm::ffi::Optional<TensorView> fc1_biases,  // optional
             tvm::ffi::Optional<TensorView> fc2_biases,  // optional
             TensorView scale_a_gemm1,                   // optional
             TensorView scale_a_gemm2,                   // optional
             TensorView scale_b_fc1,                     // optional
             TensorView scale_b_fc2,                     // optional
             TensorView token_selected_experts,          // [num_tokens, top_k], CPU
             TensorView token_final_scales,              // [num_tokens, top_k]
             int64_t top_k, bool mul_weight_gemm1, bool mul_weight_gemm2) {
  // Validate supported data types
  const auto x_dtype = encode_dlpack_dtype(input.dtype());
  TVM_FFI_ICHECK(x_dtype == float16_code || x_dtype == bfloat16_code ||
                 x_dtype == encode_dlpack_dtype(dl_int8))
      << "SM80 simplified MoE only supports FP16, BF16, and INT8 input types";

  CHECK_CUDA(input);
  CHECK_CUDA(output);
  CHECK_CPU(token_selected_experts);
  CHECK_CONTIGUOUS(token_selected_experts);
  ffi::CUDADeviceGuard device_guard(input.device().device_id);
  cudaStream_t stream = get_stream(input.device());

  CHECK_DIM(2, input);
  CHECK_DIM(2, fc1_batch_weights);
  CHECK_DIM(2, fc2_batch_weights);
  CHECK_DIM(2, token_selected_experts);
  CHECK_DIM(2, token_final_scales);
  TVM_FFI_ICHECK_EQ(token_selected_experts.size(1), top_k)
      << "token_selected_experts top_k mismatch";
  TVM_FFI_ICHECK_EQ(token_final_scales.size(1), top_k) << "token_final_scales top_k mismatch";

  int64_t num_tokens = input.size(0);
  int64_t hidden_size = input.size(1);
  int64_t inter_size = fc2_batch_weights.size(1);
  int64_t num_experts = fc2_batch_weights.size(0) / hidden_size;
  TVM_FFI_ICHECK_GT(top_k, 0) << "top_k must be > 0";
  TVM_FFI_ICHECK_GT(num_experts, 0) << "num_experts must be > 0";
  TVM_FFI_ICHECK_EQ(token_selected_experts.size(0), num_tokens)
      << "token_selected_experts num_tokens mismatch";

  // Prepare optional pointers
  void const* scale_a1_ptr = nullptr;
  void const* scale_a2_ptr = nullptr;
  void const* scale_b1_ptr = nullptr;
  void const* scale_b2_ptr = nullptr;
  if (scale_a_gemm1.numel() > 0) scale_a1_ptr = scale_a_gemm1.data_ptr();
  if (scale_a_gemm2.numel() > 0) scale_a2_ptr = scale_a_gemm2.data_ptr();
  if (scale_b_fc1.numel() > 0) scale_b1_ptr = scale_b_fc1.data_ptr();
  if (scale_b_fc2.numel() > 0) scale_b2_ptr = scale_b_fc2.data_ptr();

  ActivationType activation = ActivationType::SWIGLU;

  const int32_t* topk_ids_host_ptr = static_cast<const int32_t*>(token_selected_experts.data_ptr());

  if (x_dtype == bfloat16_code) {
    hpcc_bfloat16* input_ptr = static_cast<hpcc_bfloat16*>(input.data_ptr());
    hpcc_bfloat16* out_ptr =
        static_cast<hpcc_bfloat16*>(output.data_ptr());  // point to same memory as output

    MoERunner runner((int)num_experts, (int)hidden_size, (int)inter_size, (int)top_k, activation);
    runner.run<hpcc_bfloat16, hpcc_bfloat16, hpcc_bfloat16>(
        out_ptr, input_ptr, static_cast<const hpcc_bfloat16*>(fc1_batch_weights.data_ptr()),
        static_cast<const hpcc_bfloat16*>(fc2_batch_weights.data_ptr()),
        fc1_biases.has_value() ? fc1_biases.value().data_ptr() : nullptr,
        fc2_biases.has_value() ? fc2_biases.value().data_ptr() : nullptr, scale_a1_ptr,
        scale_a2_ptr, scale_b1_ptr, scale_b2_ptr, topk_ids_host_ptr,
        static_cast<float*>(token_final_scales.data_ptr()), num_tokens, mul_weight_gemm1,
        mul_weight_gemm2, stream);
  }
}

}  // namespace fused_moe
}  // namespace flashinfer

TVM_FFI_DLL_EXPORT_TYPED_FUNC(run_moe, flashinfer::fused_moe::run_moe);
