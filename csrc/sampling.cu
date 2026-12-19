/*
 * Copyright (c) 2024 by FlashInfer team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include <flashinfer/sampling.cuh>

#include "tvm_ffi_utils.h"

using namespace flashinfer;
using tvm::ffi::Optional;

void softmax(TensorView workspace_buffer, TensorView logits, TensorView output,
             Optional<TensorView> maybe_temperature_arr, double temperature_val, bool enable_pdl,
             int64_t cuda_stream) {
  CHECK_INPUT(workspace_buffer);
  CHECK_INPUT(logits);
  CHECK_INPUT(output);
  CHECK_DIM(1, workspace_buffer);
  CHECK_DIM(2, logits);
  CHECK_SHAPE(logits, output);
  CHECK_DEVICE(workspace_buffer, logits);
  CHECK_DEVICE(output, logits);
  CHECK_EQ(logits.dtype(), dl_float32);
  CHECK_EQ(output.dtype(), dl_float32);
  CHECK_EQ(workspace_buffer.dtype(), dl_uint8);
  TVM_FFI_ICHECK(!enable_pdl) << "sampling.softmax does not support PDL on Mars GPUs";
  TVM_FFI_ICHECK(logits.size(0) > 0) << "logits batch size must be greater than zero";
  TVM_FFI_ICHECK(logits.size(1) > 0) << "logits vocab size must be greater than zero";

  float* temperature_arr = nullptr;
  if (maybe_temperature_arr.has_value()) {
    const TensorView temperature = maybe_temperature_arr.value();
    CHECK_INPUT(temperature);
    CHECK_DIM(1, temperature);
    CHECK_DEVICE(temperature, logits);
    CHECK_EQ(temperature.dtype(), dl_float32);
    CHECK_EQ(temperature.size(0), logits.size(0));
    temperature_arr = static_cast<float*>(temperature.data_ptr());
  }

  cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
  cudaError_t status = sampling::OnlineSoftmax<float>(
      static_cast<float*>(logits.data_ptr()), static_cast<float*>(output.data_ptr()),
      logits.size(0), logits.size(1), temperature_arr, static_cast<float>(temperature_val),
      workspace_buffer.data_ptr(), get_numel(workspace_buffer) * get_element_size(workspace_buffer),
      stream);
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "OnlineSoftmax failed with error code " << cudaGetErrorString(status);
}

void sampling_from_probs(TensorView probs, TensorView uniform_samples, TensorView samples,
                         bool deterministic, int64_t cuda_stream) {
  CHECK_INPUT(probs);
  CHECK_INPUT(uniform_samples);
  auto device = probs.device();
  CHECK_DEVICE(uniform_samples, probs);
  CHECK_DIM(2, probs);            // probs: (batch_size, vocab_size)
  CHECK_DIM(1, uniform_samples);  // uniform_samples: (batch_size)
  CHECK_EQ(probs.size(0), uniform_samples.size(0));
  unsigned int batch_size = probs.size(0);
  unsigned int vocab_size = probs.size(1);

  cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
  cudaError_t status = sampling::SamplingFromProb(
      static_cast<float*>(probs.data_ptr()), static_cast<float*>(uniform_samples.data_ptr()),
      static_cast<int*>(samples.data_ptr()), batch_size, vocab_size, deterministic, stream);
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "SamplingFromProbs failed with error code " << cudaGetErrorString(status);
}

void top_p_sampling_from_probs(TensorView probs, TensorView uniform_samples, TensorView samples,
                               TensorView success, Optional<TensorView> maybe_top_p_arr,
                               double top_p_val, bool deterministic, int64_t cuda_stream) {
  CHECK_INPUT(probs);
  CHECK_INPUT(uniform_samples);
  auto device = probs.device();
  CHECK_DEVICE(uniform_samples, probs);
  CHECK_DIM(2, probs);            // probs: (batch_size, vocab_size)
  CHECK_DIM(2, uniform_samples);  // uniform_samples: (max_top_p_rounds, batch_size)
  CHECK_EQ(probs.size(0), uniform_samples.size(1));
  unsigned int batch_size = probs.size(0);
  unsigned int vocab_size = probs.size(1);
  unsigned int max_top_p_rounds = uniform_samples.size(0);
  bool has_top_p_arr = maybe_top_p_arr.has_value();

  cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
  cudaError_t status = sampling::TopPSamplingFromProb<float, int>(
      static_cast<float*>(probs.data_ptr()), static_cast<float*>(uniform_samples.data_ptr()),
      static_cast<int*>(samples.data_ptr()), static_cast<bool*>(success.data_ptr()),
      has_top_p_arr ? static_cast<float*>(maybe_top_p_arr.value().data_ptr()) : nullptr, batch_size,
      top_p_val, vocab_size, max_top_p_rounds, deterministic, stream);
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "TopPSamplingFromProbs failed with error code " << cudaGetErrorString(status);
}

void top_k_sampling_from_probs(TensorView probs, TensorView uniform_samples, TensorView samples,
                               TensorView success, Optional<TensorView> maybe_top_k_arr,
                               int64_t top_k_val, bool deterministic, int64_t cuda_stream) {
  CHECK_INPUT(probs);
  CHECK_INPUT(uniform_samples);
  auto device = probs.device();
  CHECK_DEVICE(uniform_samples, probs);
  CHECK_DIM(2, probs);            // probs: (batch_size, vocab_size)
  CHECK_DIM(2, uniform_samples);  // uniform_samples: (max_top_k_rounds, batch_size)
  CHECK_EQ(probs.size(0), uniform_samples.size(1));
  unsigned int batch_size = probs.size(0);
  unsigned int vocab_size = probs.size(1);
  unsigned int max_top_k_rounds = uniform_samples.size(0);
  bool has_top_k_arr = maybe_top_k_arr.has_value();

  cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
  cudaError_t status = sampling::TopKSamplingFromProb<float, int>(
      static_cast<float*>(probs.data_ptr()), static_cast<float*>(uniform_samples.data_ptr()),
      static_cast<int*>(samples.data_ptr()), static_cast<bool*>(success.data_ptr()),
      has_top_k_arr ? static_cast<float*>(maybe_top_k_arr.value().data_ptr()) : nullptr, batch_size,
      top_k_val, vocab_size, max_top_k_rounds, deterministic, stream);
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "TopKSamplingFromProbs failed with error code " << cudaGetErrorString(status);
}

void min_p_sampling_from_probs(TensorView probs, TensorView uniform_samples, TensorView samples,
                               Optional<TensorView> maybe_min_p_arr, double min_p_val,
                               bool deterministic, int64_t cuda_stream) {
  CHECK_INPUT(probs);
  CHECK_INPUT(uniform_samples);
  auto device = probs.device();
  CHECK_DEVICE(uniform_samples, probs);
  CHECK_DIM(2, probs);            // probs: (batch_size, vocab_size)
  CHECK_DIM(1, uniform_samples);  // uniform_samples: (batch_size)
  unsigned int batch_size = probs.size(0);
  unsigned int vocab_size = probs.size(1);
  CHECK_EQ(uniform_samples.size(0), batch_size);
  bool has_min_p_arr = maybe_min_p_arr.has_value();

  cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
  cudaError_t status = sampling::MinPSamplingFromProb<float, int>(
      static_cast<float*>(probs.data_ptr()), static_cast<float*>(uniform_samples.data_ptr()),
      has_min_p_arr ? static_cast<float*>(maybe_min_p_arr.value().data_ptr()) : nullptr,
      static_cast<int*>(samples.data_ptr()), batch_size, min_p_val, vocab_size, deterministic,
      stream);
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "MinPSamplingFromProb failed with error code " << cudaGetErrorString(status);
}

void top_k_top_p_sampling_from_probs(TensorView probs, TensorView uniform_samples,
                                     TensorView samples, TensorView success,
                                     Optional<TensorView> maybe_top_k_arr, double top_k_val,
                                     Optional<TensorView> maybe_top_p_arr, double top_p_val,
                                     bool deterministic, int64_t cuda_stream) {
  CHECK_INPUT(probs);
  CHECK_INPUT(uniform_samples);
  auto device = probs.device();
  CHECK_DEVICE(uniform_samples, probs);
  CHECK_DIM(2, probs);            // probs: (batch_size, vocab_size)
  CHECK_DIM(2, uniform_samples);  // uniform_samples: (max_rounds, batch_size)
  unsigned int batch_size = probs.size(0);
  unsigned int vocab_size = probs.size(1);
  unsigned int max_rounds = uniform_samples.size(0);
  CHECK_EQ(uniform_samples.size(1), batch_size);
  bool has_top_k_arr = maybe_top_k_arr.has_value();
  bool has_top_p_arr = maybe_top_p_arr.has_value();

  cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
  cudaError_t status = sampling::TopKTopPSamplingFromProb<float, int>(
      static_cast<float*>(probs.data_ptr()), static_cast<float*>(uniform_samples.data_ptr()),
      has_top_k_arr ? static_cast<int*>(maybe_top_k_arr.value().data_ptr()) : nullptr,
      has_top_p_arr ? static_cast<float*>(maybe_top_p_arr.value().data_ptr()) : nullptr,
      static_cast<int*>(samples.data_ptr()), static_cast<bool*>(success.data_ptr()), batch_size,
      top_k_val, top_p_val, vocab_size, max_rounds, deterministic, stream);
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "TopKTopPSamplingFromProbs failed with error code " << cudaGetErrorString(status);
}

void chain_speculative_sampling(TensorView draft_probs, TensorView draft_token_ids,
                                TensorView uniform_samples, TensorView target_probs,
                                TensorView output_token_ids, TensorView output_accepted_token_num,
                                TensorView output_emitted_token_num, bool deterministic,
                                int64_t cuda_stream) {
  CHECK_INPUT(draft_probs);
  CHECK_INPUT(draft_token_ids);
  CHECK_INPUT(uniform_samples);
  CHECK_INPUT(target_probs);
  auto device = draft_probs.device();
  CHECK_DEVICE(draft_token_ids, draft_probs);
  CHECK_DEVICE(uniform_samples, draft_probs);
  CHECK_DEVICE(target_probs, draft_probs);
  CHECK_DIM(3, draft_probs);      // draft_probs: (batch_size, num_speculate_tokens, vocab_size)
  CHECK_DIM(2, draft_token_ids);  // draft_token_ids: (batch_size, num_speculate_tokens)
  CHECK_DIM(2, uniform_samples);  // uniform_samples: (batch_size, num_speculate_tokens + 1)
  CHECK_DIM(3, target_probs);  // target_probs: (batch_size, num_speculate_tokens + 1, vocab_size)
  unsigned int batch_size = draft_probs.size(0);
  unsigned int num_speculate_tokens = draft_probs.size(1);
  unsigned int vocab_size = draft_probs.size(2);
  CHECK_EQ(batch_size, draft_token_ids.size(0));
  CHECK_EQ(batch_size, uniform_samples.size(0));
  CHECK_EQ(batch_size, target_probs.size(0));
  CHECK_EQ(num_speculate_tokens + 1, uniform_samples.size(1));
  CHECK_EQ(num_speculate_tokens + 1, target_probs.size(1));
  CHECK_EQ(vocab_size, target_probs.size(2));
  CHECK_EQ(batch_size, output_accepted_token_num.size(0));
  CHECK_EQ(batch_size, output_emitted_token_num.size(0));

  cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
  cudaError_t status = sampling::ChainSpeculativeSampling<float, int>(
      static_cast<float*>(draft_probs.data_ptr()), static_cast<int*>(draft_token_ids.data_ptr()),
      static_cast<float*>(uniform_samples.data_ptr()), static_cast<float*>(target_probs.data_ptr()),
      static_cast<int*>(output_token_ids.data_ptr()),
      static_cast<int*>(output_accepted_token_num.data_ptr()),
      static_cast<int*>(output_emitted_token_num.data_ptr()), batch_size, num_speculate_tokens,
      vocab_size, deterministic, stream);

  TVM_FFI_ICHECK(status == cudaSuccess)
      << "ChainSpeculativeSampling failed with error code " << cudaGetErrorString(status);
}
