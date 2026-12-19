#include <hpcc_bfloat16.h>
#include <hpcc_fp16.h>

#include <cstdint>
#include <string>

#include "flashinfer/comm/trtllm_allreduce_fusion.cuh"
#include "tvm_ffi_utils.h"

using namespace flashinfer::trtllm_allreduce_fusion;
using tvm::ffi::Optional;

#define DISPATCH_TRTLLM_ALLREDUCE_DTYPE(dtype, c_type, ...)               \
  [&] {                                                                   \
    switch (encode_dlpack_dtype(dtype)) {                                 \
      case float16_code: {                                                \
        using c_type = half;                                              \
        return __VA_ARGS__();                                             \
      }                                                                   \
      case bfloat16_code: {                                               \
        using c_type = hpcc_bfloat16;                                     \
        return __VA_ARGS__();                                             \
      }                                                                   \
      default:                                                            \
        TVM_FFI_LOG_AND_THROW(NotImplementedError)                        \
            << "TRT-LLM all-reduce fusion supports float16 and bfloat16"; \
    }                                                                     \
  }()

void trtllm_lamport_initialize(int64_t buffer_ptr, int64_t size) {
  TVM_FFI_ICHECK_GT(buffer_ptr, 0);
  TVM_FFI_ICHECK_GT(size, 0);
  int device_id = 0;
  TVM_FFI_ICHECK(cudaGetDevice(&device_id) == cudaSuccess);
  auto status =
      lamport_initialize<half>(reinterpret_cast<void*>(buffer_ptr), static_cast<size_t>(size),
                               get_stream(DLDevice{kDLCUDA, device_id}));
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "lamport initialization failed: " << cudaGetErrorString(status);
}

void trtllm_allreduce_fusion(TensorView allreduce_in, int64_t world_size, int64_t world_rank,
                             int64_t token_num, int64_t hidden_size, TensorView workspace_ptrs,
                             bool launch_with_pdl, bool use_oneshot, bool trigger_completion_at_end,
                             bool fp32_acc, int64_t pattern_code,
                             Optional<TensorView> allreduce_out, Optional<TensorView> residual_in,
                             Optional<TensorView> residual_out, Optional<TensorView> norm_out,
                             Optional<TensorView> rms_gamma, Optional<double> rms_eps) {
  ffi::CUDADeviceGuard device_guard(allreduce_in.device().device_id);
  TVM_FFI_ICHECK(world_size == 2 || world_size == 4) << "world_size must be 2 or 4";
  TVM_FFI_ICHECK_GE(world_rank, 0);
  TVM_FFI_ICHECK_LT(world_rank, world_size);
  TVM_FFI_ICHECK_GT(token_num, 0);
  TVM_FFI_ICHECK_GT(hidden_size, 0);
  TVM_FFI_ICHECK_EQ(allreduce_in.numel(), token_num * hidden_size);
  TVM_FFI_ICHECK_EQ(workspace_ptrs.numel(), world_size * 3 + 1);
  TVM_FFI_ICHECK_EQ(encode_dlpack_dtype(workspace_ptrs.dtype()), int64_code);
  TVM_FFI_ICHECK(!launch_with_pdl) << "programmatic dependent launch is not supported on HPCC";
  static_cast<void>(trigger_completion_at_end);

  auto pattern = static_cast<AllReduceFusionPattern>(pattern_code);
  if (pattern == AllReduceFusionPattern::kAllReduce) {
    TVM_FFI_ICHECK(allreduce_out.has_value()) << "allreduce_out is required for kAllReduce";
  } else if (pattern == AllReduceFusionPattern::kARResidualRMSNorm) {
    TVM_FFI_ICHECK(residual_in.has_value());
    TVM_FFI_ICHECK(residual_out.has_value());
    TVM_FFI_ICHECK(norm_out.has_value());
    TVM_FFI_ICHECK(rms_gamma.has_value());
    TVM_FFI_ICHECK(rms_eps.has_value());
  } else {
    TVM_FFI_LOG_AND_THROW(ValueError) << "unsupported all-reduce fusion pattern";
  }

  DISPATCH_TRTLLM_ALLREDUCE_DTYPE(allreduce_in.dtype(), c_type, [&] {
    AllReduceFusionParams<c_type> params;
    params.nranks = static_cast<int>(world_size);
    params.rank = static_cast<int>(world_rank);
    params.size = static_cast<int>(token_num * hidden_size);
    params.hidden_dim = static_cast<int>(hidden_size);
    params.workspace = reinterpret_cast<void**>(workspace_ptrs.data_ptr());
    params.allreduce_in = allreduce_in.data_ptr();
    params.allreduce_out = allreduce_out.has_value() ? allreduce_out.value().data_ptr() : nullptr;
    params.residual_in = residual_in.has_value() ? residual_in.value().data_ptr() : nullptr;
    params.residual_out = residual_out.has_value() ? residual_out.value().data_ptr() : nullptr;
    params.norm_out = norm_out.has_value() ? norm_out.value().data_ptr() : nullptr;
    params.rms_gamma = rms_gamma.has_value() ? rms_gamma.value().data_ptr() : nullptr;
    params.rms_eps = rms_eps.has_value() ? static_cast<float>(rms_eps.value()) : 0.0f;
    params.use_oneshot = use_oneshot;
    params.stream = get_stream(allreduce_in.device());
    params.pattern = pattern;

    auto status = allreduce_fusion_op(params, fp32_acc);
    TVM_FFI_ICHECK(status == cudaSuccess)
        << "TRT-LLM all-reduce fusion failed: " << cudaGetErrorString(status);
  });
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(trtllm_lamport_initialize, trtllm_lamport_initialize);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(trtllm_allreduce_fusion, trtllm_allreduce_fusion);
