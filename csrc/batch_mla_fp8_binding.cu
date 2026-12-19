/*
 * Copyright (c) 2025 Mars Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
 */
#include "batch_mla_config.inc"
#include "tvm_ffi_utils.h"

using tvm::ffi::Array;
using tvm::ffi::Optional;

Array<int64_t> BatchMLAPagedAttentionFP8Plan(TensorView float_workspace_buffer,
                                             TensorView int_workspace_buffer,
                                             TensorView page_locked_int_workspace_buffer,
                                             TensorView qo_indptr, TensorView kv_indptr,
                                             TensorView kv_len, int64_t num_heads,
                                             int64_t head_dim_o, bool causal);

void BatchMLAPagedAttentionFP8Run(TensorView float_workspace_buffer,
                                  TensorView int_workspace_buffer, Array<int64_t> plan_info_vec,
                                  TensorView q_nope, TensorView q_pe, TensorView ckv_cache,
                                  TensorView kpe_cache, TensorView kv_indices, TensorView o,
                                  Optional<TensorView> maybe_lse, int64_t mask_mode_code,
                                  int64_t num_heads, int64_t page_size, double bmm1_scale,
                                  double bmm2_scale);

TVM_FFI_DLL_EXPORT_TYPED_FUNC(plan_fp8, BatchMLAPagedAttentionFP8Plan);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(run_fp8, BatchMLAPagedAttentionFP8Run);
