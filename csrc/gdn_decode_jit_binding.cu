/*
 * Copyright (c) 2026 by Mars Integrated Circuits (Shanghai) Co., Ltd.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 */
#include "tvm_ffi_utils.h"

using tvm::ffi::Optional;

namespace flashinfer {

void gdn_decode(TensorView output, TensorView state, TensorView q, TensorView k, TensorView v,
                TensorView a_log, TensorView a, TensorView dt_bias, TensorView beta_input,
                Optional<TensorView> input_state_indices, Optional<TensorView> output_state_indices,
                Optional<TensorView> intermediate_states, Optional<TensorView> ssm_state_indices,
                double scale, bool use_qk_l2norm, bool disable_state_update, bool state_is_k_major);

TVM_FFI_DLL_EXPORT_TYPED_FUNC(gdn_decode, gdn_decode);

}  // namespace flashinfer
