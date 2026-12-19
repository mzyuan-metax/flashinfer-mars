/*
 * 2025 - Modified by Mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
 *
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
#ifndef FLASHINFER_CUTLASS_UTILS_CUH_
#define FLASHINFER_CUTLASS_UTILS_CUH_

#include "cute/tensor.hpp"
#include "hctlass/epilogue/collective/collective_builder.hpp"
#include "hctlass/epilogue/collective/default_epilogue.hpp"
#include "hctlass/epilogue/thread/linear_combination.h"
#include "hctlass/gemm/collective/collective_builder.hpp"
#include "hctlass/gemm/device/gemm_grouped.h"
#include "hctlass/gemm/device/gemm_universal_adapter.h"
#include "hctlass/gemm/dispatch_policy.hpp"
// #include "hctlass/gemm/group_array_problem_shape.hpp"
#include "hctlass/gemm/kernel/default_gemm_grouped.h"
#include "hctlass/gemm/kernel/gemm_universal.hpp"
#include "hctlass/layout/matrix.h"
#include "hctlass/hctlass.h"
#include "hctlass/numeric_types.h"
#include "hctlass/tensor_ref.h"
#include "hctlass/util/command_line.h"
#include "hctlass/util/distribution.h"
#include "hctlass/util/host_tensor.h"
#include "hctlass/util/packed_stride.hpp"
#include "hctlass/util/reference/device/gemm.h"
#include "hctlass/util/reference/device/tensor_compare.h"
#include "hctlass/util/reference/device/tensor_fill.h"
#include "hctlass/util/tensor_view_io.h"

namespace flashinfer {

template <typename T>
struct cutlass_dtype {
  using type = T;
};

template <>
struct cutlass_dtype<half> {
  using type = hctlass::half_t;
};

template <>
struct cutlass_dtype<hpcc_bfloat16> {
  using type = hctlass::bfloat16_t;
};

// template <>
// struct cutlass_dtype<__nv_fp8_e4m3> {
//   using type = hctlass::float_e4m3_t;
// };

// template <>
// struct cutlass_dtype<__nv_fp8_e5m2> {
//   using type = hctlass::float_e5m2_t;
// };

template <typename T>
using cutlass_dtype_t = typename cutlass_dtype<T>::type;

template <typename T>
void compileTimeDebug(T&&) {
  static_assert(sizeof(T) == 0, "Compile time debug");
}

#define CUTLASS_CHECK(cmd)                                                            \
  do {                                                                                \
    auto status = cmd;                                                                \
    if (status != cutlass::Status::kSuccess) {                                        \
      std::ostringstream err_msg;                                                     \
      err_msg << "cutlass " << #cmd << " failed: " << cutlassGetStatusString(status); \
      FLASHINFER_ERROR(err_msg.str());                                                \
    }                                                                                 \
  } while (0)

}  // namespace flashinfer

#endif  // FLASHINFER_CUTLASS_UTILS_CUH_
