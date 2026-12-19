/*
 * Copyright (c) 2026 by Mars Integrated Circuits (Shanghai) Co., Ltd.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 */
#include <algorithm>
#include <cmath>
#include <limits>

#include "flashinfer/flat/htcore/gdn_prefill.cuh"
#include "flashinfer/utils.cuh"
#include "gdn_prefill_extern.inc"
#include "tvm_ffi_utils.h"

using tvm::ffi::Optional;

namespace flashinfer {

void gdn_prefill(TensorView output, TensorView output_state, TensorView q, TensorView k,
                 TensorView v, TensorView cu_seqlens, Optional<TensorView> input_state,
                 Optional<TensorView> alpha, Optional<TensorView> beta, double scale,
                 TensorView workspace_buffer, Optional<TensorView> state_checkpoints,
                 Optional<TensorView> checkpoint_cu_starts, int64_t checkpoint_every_n_tokens,
                 bool use_qk_l2norm_in_kernel, bool use_persistent) {
  CHECK_INPUT(output);
  CHECK_INPUT(output_state);
  CHECK_INPUT(q);
  CHECK_INPUT(k);
  CHECK_INPUT(v);
  CHECK_INPUT(cu_seqlens);
  CHECK_INPUT(workspace_buffer);
  CHECK_DIM(3, q);
  CHECK_DIM(3, k);
  CHECK_DIM(3, v);
  CHECK_DIM(3, output);
  CHECK_DIM(4, output_state);
  CHECK_DIM(1, cu_seqlens);

  TVM_FFI_ICHECK(q.dtype() == dl_float16 || q.dtype() == dl_bfloat16);
  TVM_FFI_ICHECK_EQ(q.dtype(), k.dtype());
  TVM_FFI_ICHECK_EQ(q.dtype(), v.dtype());
  TVM_FFI_ICHECK_EQ(q.dtype(), output.dtype());
  TVM_FFI_ICHECK_EQ(output_state.dtype(), dl_float32);
  TVM_FFI_ICHECK_EQ(cu_seqlens.dtype(), dl_int64);
  TVM_FFI_ICHECK_EQ(workspace_buffer.dtype(), dl_uint8);
  TVM_FFI_ICHECK_GE(workspace_buffer.numel(), 4);
  TVM_FFI_ICHECK_GE(cu_seqlens.size(0), 2);

  const int64_t num_seqs = cu_seqlens.size(0) - 1;
  const int64_t total_tokens = q.size(0);
  const int64_t num_q_heads = q.size(1);
  const int64_t num_k_heads = k.size(1);
  const int64_t num_v_heads = v.size(1);
  const int64_t num_sab_heads = std::max(num_q_heads, num_v_heads);
  const int64_t head_size = q.size(2);
  const int64_t num_chunk_slots =
      (total_tokens + flat::htcore::kGdnChunkSize - 1) / flat::htcore::kGdnChunkSize + num_seqs;
  const int64_t workspace_bytes =
      256 +
      num_chunk_slots * num_sab_heads * flat::htcore::kGdnChunkSize * head_size *
          (q.dtype() == dl_float16 || q.dtype() == dl_bfloat16 ? 2 : 0) +
      num_chunk_slots * num_sab_heads * head_size * head_size *
          (q.dtype() == dl_float16 || q.dtype() == dl_bfloat16 ? 2 : 0) +
      num_chunk_slots * num_sab_heads * flat::htcore::kGdnChunkSize * 4 * sizeof(float);
  TVM_FFI_ICHECK_GE(workspace_buffer.numel(), workspace_bytes);

  TVM_FFI_ICHECK_GT(num_q_heads, 0);
  TVM_FFI_ICHECK_GT(num_k_heads, 0);
  TVM_FFI_ICHECK_GT(num_v_heads, 0);
  TVM_FFI_ICHECK(std::isfinite(scale));

  TVM_FFI_ICHECK_EQ(head_size, flat::htcore::kGdnHeadSize)
      << "Mars GDN prefill only supports head_size=128";
  TVM_FFI_ICHECK_EQ(k.size(0), total_tokens);
  TVM_FFI_ICHECK_EQ(v.size(0), total_tokens);
  TVM_FFI_ICHECK_EQ(output.size(0), total_tokens);
  TVM_FFI_ICHECK_EQ(k.size(2), head_size);
  TVM_FFI_ICHECK_EQ(v.size(2), head_size);
  TVM_FFI_ICHECK_EQ(output.size(1), num_sab_heads);
  TVM_FFI_ICHECK_EQ(output.size(2), head_size);
  TVM_FFI_ICHECK_EQ(output_state.size(0), num_seqs);
  TVM_FFI_ICHECK_EQ(output_state.size(1), num_sab_heads);
  TVM_FFI_ICHECK_EQ(output_state.size(2), head_size);
  TVM_FFI_ICHECK_EQ(output_state.size(3), head_size);

  const bool is_gva = num_v_heads > num_q_heads;
  if (is_gva) {
    TVM_FFI_ICHECK_EQ(num_q_heads, num_k_heads);
    TVM_FFI_ICHECK_EQ(num_v_heads % num_q_heads, 0);
  } else {
    TVM_FFI_ICHECK_EQ(num_k_heads, num_v_heads);
    TVM_FFI_ICHECK_EQ(num_q_heads % num_v_heads, 0);
  }

  if (input_state.has_value()) {
    CHECK_INPUT(input_state.value());
    CHECK_SHAPE(input_state.value(), output_state);
    TVM_FFI_ICHECK_EQ(input_state.value().dtype(), dl_float32);
  }
  if (alpha.has_value()) {
    CHECK_INPUT(alpha.value());
    CHECK_DIM(2, alpha.value());
    TVM_FFI_ICHECK_EQ(alpha.value().dtype(), dl_float32);
    TVM_FFI_ICHECK_EQ(alpha.value().size(0), total_tokens);
    TVM_FFI_ICHECK_EQ(alpha.value().size(1), num_sab_heads);
  }
  if (beta.has_value()) {
    CHECK_INPUT(beta.value());
    CHECK_DIM(2, beta.value());
    TVM_FFI_ICHECK_EQ(beta.value().dtype(), dl_float32);
    TVM_FFI_ICHECK_EQ(beta.value().size(0), total_tokens);
    TVM_FFI_ICHECK_EQ(beta.value().size(1), num_sab_heads);
  }

  const bool enable_checkpointing = checkpoint_every_n_tokens > 0;
  TVM_FFI_ICHECK_GE(checkpoint_every_n_tokens, 0);
  TVM_FFI_ICHECK_LE(checkpoint_every_n_tokens, std::numeric_limits<int32_t>::max());
  if (enable_checkpointing) {
    TVM_FFI_ICHECK_EQ(checkpoint_every_n_tokens % flat::htcore::kGdnChunkSize, 0);
    TVM_FFI_ICHECK(state_checkpoints.has_value());
    TVM_FFI_ICHECK(checkpoint_cu_starts.has_value());
    CHECK_INPUT(state_checkpoints.value());
    CHECK_INPUT(checkpoint_cu_starts.value());
    CHECK_DIM(4, state_checkpoints.value());
    CHECK_DIM(1, checkpoint_cu_starts.value());
    TVM_FFI_ICHECK_EQ(state_checkpoints.value().dtype(), dl_float32);
    TVM_FFI_ICHECK_EQ(checkpoint_cu_starts.value().dtype(), dl_int64);
    TVM_FFI_ICHECK_EQ(state_checkpoints.value().size(1), num_sab_heads);
    TVM_FFI_ICHECK_EQ(state_checkpoints.value().size(2), head_size);
    TVM_FFI_ICHECK_EQ(state_checkpoints.value().size(3), head_size);
    TVM_FFI_ICHECK_EQ(checkpoint_cu_starts.value().size(0), num_seqs + 1);
  } else {
    TVM_FFI_ICHECK(!state_checkpoints.has_value());
    TVM_FFI_ICHECK(!checkpoint_cu_starts.has_value());
  }

  int device_id = 0;
  int sm_count = 1;
  cudaGetDevice(&device_id);
  cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device_id);
  const int hpcc_arch = GetHpccArch();
  cudaStream_t stream = get_stream(q.device());
  const float resolved_scale =
      scale == 0.0 ? 1.f / std::sqrt(static_cast<float>(head_size)) : static_cast<float>(scale);

  DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16(q.dtype(), DType, [&] {
    return DISPATCH_BOOL(is_gva, is_gva, [&] {
      return DISPATCH_BOOL(beta.has_value(), needs_beta, [&] {
        return DISPATCH_BOOL(alpha.has_value(), needs_alpha, [&] {
          return DISPATCH_BOOL(input_state.has_value(), init_state_from_input, [&] {
            return DISPATCH_BOOL(enable_checkpointing, enable_checkpointing, [&] {
              cudaError_t status =
                  flat::htcore::launch_gdn_prefill<DType, is_gva, needs_beta, needs_alpha,
                                                  init_state_from_input, enable_checkpointing>(
                      stream, static_cast<DType*>(output.data_ptr()),
                      static_cast<float*>(output_state.data_ptr()),
                      static_cast<const DType*>(q.data_ptr()),
                      static_cast<const DType*>(k.data_ptr()),
                      static_cast<const DType*>(v.data_ptr()),
                      input_state.has_value()
                          ? static_cast<const float*>(input_state.value().data_ptr())
                          : nullptr,
                      alpha.has_value() ? static_cast<const float*>(alpha.value().data_ptr())
                                        : nullptr,
                      beta.has_value() ? static_cast<const float*>(beta.value().data_ptr())
                                       : nullptr,
                      static_cast<const int64_t*>(cu_seqlens.data_ptr()),
                      static_cast<uint8_t*>(workspace_buffer.data_ptr()), num_seqs, total_tokens,
                      num_q_heads, num_k_heads, num_v_heads, num_sab_heads, head_size,
                      resolved_scale, sm_count, hpcc_arch,
                      state_checkpoints.has_value()
                          ? static_cast<float*>(state_checkpoints.value().data_ptr())
                          : nullptr,
                      checkpoint_cu_starts.has_value()
                          ? static_cast<const int64_t*>(checkpoint_cu_starts.value().data_ptr())
                          : nullptr,
                      checkpoint_every_n_tokens, use_qk_l2norm_in_kernel, use_persistent);
              TVM_FFI_ICHECK_EQ(status, cudaSuccess)
                  << "Mars GDN prefill launch failed: " << cudaGetErrorString(status);
              return true;
            });
          });
        });
      });
    });
  });
}

}  // namespace flashinfer
