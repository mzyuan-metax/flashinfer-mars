/*
 * Copyright (c) 2026 by Mars Integrated Circuits (Shanghai) Co., Ltd.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 */
#include "tvm_ffi_utils.h"

using tvm::ffi::Optional;

namespace flashinfer {

void gdn_prefill(TensorView output, TensorView output_state, TensorView q, TensorView k,
                 TensorView v, TensorView cu_seqlens, Optional<TensorView> input_state,
                 Optional<TensorView> alpha, Optional<TensorView> beta, double scale,
                 TensorView workspace_buffer, Optional<TensorView> state_checkpoints,
                 Optional<TensorView> checkpoint_cu_starts, int64_t checkpoint_every_n_tokens,
                 bool use_qk_l2norm_in_kernel, bool use_persistent);

TVM_FFI_DLL_EXPORT_TYPED_FUNC(gdn_prefill, gdn_prefill);

}  // namespace flashinfer
