/*
 * Copyright (c) 2026 by Mars Integrated Circuits (Shanghai) Co., Ltd.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 */
#include <cmath>

#include "flashinfer/flat/htcore/gdn_decode.cuh"
#include "flashinfer/utils.cuh"
#include "gdn_decode_extern.inc"
#include "tvm_ffi_utils.h"

using tvm::ffi::Optional;

namespace flashinfer {

namespace {

template <size_t N>
void CopyStrides(int64_t (&destination)[N], const TensorView& tensor) {
  for (size_t i = 0; i < N; ++i) {
    destination[i] = tensor.stride(i);
  }
}

void CheckIndexTensor(const TensorView& indices, int64_t expected_size) {
  CHECK_INPUT(indices);
  CHECK_DIM(1, indices);
  TVM_FFI_ICHECK(indices.dtype() == dl_int32 || indices.dtype() == dl_int64);
  TVM_FFI_ICHECK_EQ(indices.size(0), expected_size);
}

}  // namespace

void gdn_decode(TensorView output, TensorView state, TensorView q, TensorView k, TensorView v,
                TensorView a_log, TensorView a, TensorView dt_bias, TensorView beta_input,
                Optional<TensorView> input_state_indices, Optional<TensorView> output_state_indices,
                Optional<TensorView> intermediate_states, Optional<TensorView> ssm_state_indices,
                double scale, bool use_qk_l2norm, bool disable_state_update,
                bool state_is_k_major) {
  CHECK_INPUT(output);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(state);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(q);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(k);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(v);
  CHECK_INPUT(a_log);
  CHECK_INPUT(a);
  CHECK_INPUT(dt_bias);
  CHECK_INPUT(beta_input);
  for (const TensorView& tensor : {output, state, k, v, a_log, a, dt_bias, beta_input}) {
    CHECK_DEVICE(q, tensor);
  }
  for (const auto& tensor :
       {input_state_indices, output_state_indices, intermediate_states, ssm_state_indices}) {
    if (tensor.has_value()) {
      CHECK_DEVICE(q, tensor.value());
    }
  }
  CHECK_DIM(4, output);
  CHECK_DIM(4, state);
  CHECK_DIM(4, q);
  CHECK_DIM(4, k);
  CHECK_DIM(4, v);
  CHECK_DIM(1, a_log);
  CHECK_DIM(3, a);
  CHECK_DIM(1, dt_bias);
  CHECK_DIM(3, beta_input);

  TVM_FFI_ICHECK(q.dtype() == dl_float16 || q.dtype() == dl_bfloat16);
  TVM_FFI_ICHECK_EQ(q.dtype(), k.dtype());
  TVM_FFI_ICHECK_EQ(q.dtype(), v.dtype());
  TVM_FFI_ICHECK_EQ(q.dtype(), a.dtype());
  TVM_FFI_ICHECK_EQ(q.dtype(), beta_input.dtype());
  TVM_FFI_ICHECK_EQ(q.dtype(), output.dtype());
  TVM_FFI_ICHECK_EQ(state.dtype(), dl_float32);
  TVM_FFI_ICHECK_EQ(a_log.dtype(), dl_float32);
  TVM_FFI_ICHECK(dt_bias.dtype() == dl_float32 || dt_bias.dtype() == dl_float16 ||
                 dt_bias.dtype() == dl_bfloat16);

  const int64_t batch_size = q.size(0);
  const int64_t num_tokens = q.size(1);
  const int64_t num_q_heads = q.size(2);
  const int64_t num_v_heads = v.size(2);
  TVM_FFI_ICHECK_GT(batch_size, 0);
  TVM_FFI_ICHECK_GT(num_tokens, 0);
  TVM_FFI_ICHECK_GT(num_q_heads, 0);
  TVM_FFI_ICHECK_GT(num_v_heads, 0);
  TVM_FFI_ICHECK_EQ(num_v_heads % num_q_heads, 0);
  TVM_FFI_ICHECK_EQ(q.size(3), flat::htcore::kGdnDecodeHeadSize);
  TVM_FFI_ICHECK_EQ(k.size(3), flat::htcore::kGdnDecodeHeadSize);
  TVM_FFI_ICHECK_EQ(v.size(3), flat::htcore::kGdnDecodeHeadSize);
  TVM_FFI_ICHECK_EQ(k.size(0), batch_size);
  TVM_FFI_ICHECK_EQ(k.size(1), num_tokens);
  TVM_FFI_ICHECK_EQ(k.size(2), num_q_heads);
  TVM_FFI_ICHECK_EQ(v.size(0), batch_size);
  TVM_FFI_ICHECK_EQ(v.size(1), num_tokens);
  TVM_FFI_ICHECK_EQ(output.size(0), batch_size);
  TVM_FFI_ICHECK_EQ(output.size(1), num_tokens);
  TVM_FFI_ICHECK_EQ(output.size(2), num_v_heads);
  TVM_FFI_ICHECK_EQ(output.size(3), flat::htcore::kGdnDecodeHeadSize);
  TVM_FFI_ICHECK_EQ(state.size(1), num_v_heads);
  TVM_FFI_ICHECK_EQ(state.size(2), flat::htcore::kGdnDecodeHeadSize);
  TVM_FFI_ICHECK_EQ(state.size(3), flat::htcore::kGdnDecodeHeadSize);
  TVM_FFI_ICHECK_EQ(state.stride(3), 1);
  TVM_FFI_ICHECK_EQ(a_log.size(0), num_v_heads);
  TVM_FFI_ICHECK_EQ(dt_bias.size(0), num_v_heads);
  TVM_FFI_ICHECK_EQ(a.size(0), batch_size);
  TVM_FFI_ICHECK_EQ(a.size(1), num_tokens);
  TVM_FFI_ICHECK_EQ(a.size(2), num_v_heads);
  TVM_FFI_ICHECK_EQ(beta_input.size(0), batch_size);
  TVM_FFI_ICHECK_EQ(beta_input.size(1), num_tokens);
  TVM_FFI_ICHECK_EQ(beta_input.size(2), num_v_heads);
  TVM_FFI_ICHECK(std::isfinite(scale));

  if (input_state_indices.has_value()) {
    CheckIndexTensor(input_state_indices.value(), batch_size);
  } else {
    TVM_FFI_ICHECK_EQ(state.size(0), batch_size);
  }
  if (output_state_indices.has_value()) {
    CheckIndexTensor(output_state_indices.value(), batch_size);
  }
  if (intermediate_states.has_value()) {
    CHECK_INPUT(intermediate_states.value());
    CHECK_DIM(5, intermediate_states.value());
    TVM_FFI_ICHECK_EQ(intermediate_states.value().dtype(), dl_float32);
    TVM_FFI_ICHECK_EQ(intermediate_states.value().size(0), batch_size);
    TVM_FFI_ICHECK_GE(intermediate_states.value().size(1), num_tokens);
    TVM_FFI_ICHECK_EQ(intermediate_states.value().size(2), num_v_heads);
    TVM_FFI_ICHECK_EQ(intermediate_states.value().size(3), flat::htcore::kGdnDecodeHeadSize);
    TVM_FFI_ICHECK_EQ(intermediate_states.value().size(4), flat::htcore::kGdnDecodeHeadSize);
  }
  if (ssm_state_indices.has_value()) {
    CHECK_INPUT(ssm_state_indices.value());
    CHECK_DIM(2, ssm_state_indices.value());
    TVM_FFI_ICHECK_EQ(ssm_state_indices.value().dtype(), dl_int32);
    TVM_FFI_ICHECK_EQ(ssm_state_indices.value().size(0), batch_size);
    TVM_FFI_ICHECK_EQ(ssm_state_indices.value().size(1), num_tokens);
  }
  TVM_FFI_ICHECK(!(intermediate_states.has_value() && ssm_state_indices.has_value()));
  TVM_FFI_ICHECK(!ssm_state_indices.has_value() || !disable_state_update);
  TVM_FFI_ICHECK(!state_is_k_major || num_tokens == 1);
  TVM_FFI_ICHECK(!state_is_k_major || !input_state_indices.has_value());
  TVM_FFI_ICHECK(!state_is_k_major || !output_state_indices.has_value());
  TVM_FFI_ICHECK(!state_is_k_major || !intermediate_states.has_value());
  TVM_FFI_ICHECK(!state_is_k_major || !ssm_state_indices.has_value());

  flat::htcore::GdnDecodeParams params{};
  params.output = output.data_ptr();
  params.state = static_cast<float*>(state.data_ptr());
  params.q = q.data_ptr();
  params.k = k.data_ptr();
  params.v = v.data_ptr();
  params.a_log = static_cast<const float*>(a_log.data_ptr());
  params.a = a.data_ptr();
  params.dt_bias = dt_bias.data_ptr();
  params.beta_input = beta_input.data_ptr();
  params.input_state_indices =
      input_state_indices.has_value() ? input_state_indices.value().data_ptr() : nullptr;
  params.output_state_indices =
      output_state_indices.has_value() ? output_state_indices.value().data_ptr() : nullptr;
  params.intermediate_states = intermediate_states.has_value()
                                   ? static_cast<float*>(intermediate_states.value().data_ptr())
                                   : nullptr;
  params.ssm_state_indices = ssm_state_indices.has_value()
                                 ? static_cast<const int32_t*>(ssm_state_indices.value().data_ptr())
                                 : nullptr;
  CopyStrides(params.output_strides, output);
  CopyStrides(params.state_strides, state);
  CopyStrides(params.q_strides, q);
  CopyStrides(params.k_strides, k);
  CopyStrides(params.v_strides, v);
  CopyStrides(params.a_strides, a);
  CopyStrides(params.beta_strides, beta_input);
  if (intermediate_states.has_value()) {
    CopyStrides(params.intermediate_strides, intermediate_states.value());
  }
  params.batch_size = static_cast<int32_t>(batch_size);
  params.num_tokens = static_cast<int32_t>(num_tokens);
  params.num_q_heads = static_cast<int32_t>(num_q_heads);
  params.num_v_heads = static_cast<int32_t>(num_v_heads);
  params.scale = static_cast<float>(scale);
  params.use_qk_l2norm = use_qk_l2norm;
  params.disable_state_update = disable_state_update;
  params.dt_bias_is_float32 = dt_bias.dtype() == dl_float32;
  params.dt_bias_is_bfloat16 = dt_bias.dtype() == dl_bfloat16;
  params.input_indices_are_int64 =
      input_state_indices.has_value() && input_state_indices.value().dtype() == dl_int64;
  params.output_indices_are_int64 =
      output_state_indices.has_value() && output_state_indices.value().dtype() == dl_int64;
  params.use_input_indices = input_state_indices.has_value();
  params.use_output_indices = output_state_indices.has_value();
  params.cache_intermediate_states = intermediate_states.has_value();
  params.scatter_intermediate_states = ssm_state_indices.has_value();
  params.state_is_k_major = state_is_k_major;

  cudaStream_t stream = get_stream(q.device());
  DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16(q.dtype(), DType, [&] {
    cudaError_t status = flat::htcore::LaunchGdnDecode<DType>(stream, params);
    TVM_FFI_ICHECK_EQ(status, cudaSuccess)
        << "GDN decode launch failed: " << cudaGetErrorString(status);
    return true;
  });
}

}  // namespace flashinfer
