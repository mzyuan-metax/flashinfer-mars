/***************************************************************************************************
 * Copyright (c) 2017 - 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/

/*! \file
    \brief Basic include for HCTLASS.
*/

#pragma once
#include "hc_runtime_types.h"
#include "hc_runtime_api.h"
////////////////////////////////////////////////////////////////////////////////////////////////////
#ifdef HCTLASS_NAMESPACE
#define concat_tok(a, b) a ## b
#define mkhctlassnamespace(pre, ns) concat_tok(pre, ns)
#define hctlass mkhctlassnamespace(hctlass_, HCTLASS_NAMESPACE)
#endif

////////////////////////////////////////////////////////////////////////////////////////////////////

#if defined(__HPCCCC__) || (defined(__clang__) && defined(__HPCC__))
  #define HCTLASS_HOST_DEVICE __forceinline__ __device__ __host__
  #define HCTLASS_DEVICE __forceinline__ __device__
#elif defined(__HPCCCC_RTC__)
  #define HCTLASS_HOST_DEVICE __forceinline__ __device__
  #define HCTLASS_DEVICE __forceinline__ __device__
#else
  #define HCTLASS_HOST_DEVICE inline
  #define HCTLASS_DEVICE inline
#endif

////////////////////////////////////////////////////////////////////////////////////////////////////

template<typename T>
HCTLASS_HOST_DEVICE void __HCTLASS_UNUSED(T const &)
{ }

#if defined(__GNUC__)
  #define HCTLASS_UNUSED(expr) __HCTLASS_UNUSED(expr)
#else
  #define HCTLASS_UNUSED(expr) do { ; } while (&expr != &expr)
#endif

#ifdef _MSC_VER
// Provides support for alternative operators 'and', 'or', and 'not'
#include <iso646.h>
#endif // _MSC_VER

#if !defined(__HPCCCC_RTC__)
#include <assert.h>
#endif

#if defined(__HPCC_ARCH__)
  #if defined(_MSC_VER)
    #define HCTLASS_NOT_IMPLEMENTED() { printf("%s not implemented\n", __FUNCSIG__); asm (";hpcc not implemented;\n"); }
  #else
    #define HCTLASS_NOT_IMPLEMENTED() { printf("%s not implemented\n", __PRETTY_FUNCTION__); asm (";hpcc not implemented;\n"); }
  #endif
#else
  #if defined(_MSC_VER)
    #define HCTLASS_NOT_IMPLEMENTED() assert(0 && __FUNCSIG__)
  #else
    #define HCTLASS_NOT_IMPLEMENTED() assert(0 && __PRETTY_FUNCTION__)
  #endif
#endif

////////////////////////////////////////////////////////////////////////////////////////////////////

namespace hctlass {

/// Status code returned by HCTLASS operations
enum class Status {
  kSuccess,                    ///< Operation was successful.
  kErrorMisalignedOperand,     ///< operands fail alignment requirements.
  kErrorInvalidDataType,       ///< DataType fails requirement.
  kErrorInvalidLayout,         ///< Layout fails alignment requirement.
  kErrorInvalidProblem,        ///< Specified problem size is not supported by operator.
  kErrorNotSupported,          ///< Operation is not supported on current device.
  kErrorWorkspaceNull,         ///< The given workspace is null when it is required to be non-null.
  kErrorInternal,              ///< An error within HCTLASS occurred.
  kErrorArchMismatch,          ///< HCTLASS runs on a device that it was not compiled for.
  kErrorInsufficientDriver,    ///< HCTLASS runs with a driver that is too old.
  kErrorMemoryAllocation,      ///< Kernel launch failed due to insufficient device memory.
  kInvalid                     ///< Status is unspecified.
};

/// Convert hctlass status to status strings
HCTLASS_HOST_DEVICE
static char const* hctlassGetStatusString(hctlass::Status status) {
  switch (status) {
    case hctlass::Status::kSuccess:
      return "Success";
    case hctlass::Status::kErrorMisalignedOperand:
      return "Error Misaligned Operand";
    case hctlass::Status::kErrorInvalidDataType:
      return "Error Invalid Data Type";
    case hctlass::Status::kErrorInvalidLayout:
      return "Error Invalid Layout";
    case hctlass::Status::kErrorInvalidProblem:
      return "Error Invalid Problem";
    case hctlass::Status::kErrorNotSupported:
      return "Error Not Supported";
    case hctlass::Status::kErrorWorkspaceNull:
      return "Error Workspace Null";
    case hctlass::Status::kErrorInternal:
      return "Error Internal";
    case hctlass::Status::kErrorInsufficientDriver:
      return "Error Insufficient Driver";
    case hctlass::Status::kErrorArchMismatch:
      return "Error Architecture Mismatch";
    case hctlass::Status::kErrorMemoryAllocation:
      return "Error Memory Allocation failed";
    case hctlass::Status::kInvalid: break;
  }

  return "Invalid status";
}

template<class T>
static __inline__ __host__ hcError_t hcFuncSetAttribute(
  T *entry,
  hcFuncAttribute attr,
  int value
)
{
  return hcFuncSetAttribute((const void *)entry,attr,value);
}

////////////////////////////////////////////////////////////////////////////////////////////////////


#ifndef HCTLASS_CONV_UNIT_TEST_RIGOROUS_SIZE_ENABLED
#define HCTLASS_CONV_UNIT_TEST_RIGOROUS_SIZE_ENABLED 0
#endif


// CUDA 10.1 introduces the mma instruction
#if !defined(HCTLASS_ENABLE_TENSOR_CORE_MMA)
#define HCTLASS_ENABLE_TENSOR_CORE_MMA 0
#endif

////////////////////////////////////////////////////////////////////////////////////////////////////

#define HCTLASS_ASSERT(x) assert(x)

////////////////////////////////////////////////////////////////////////////////////////////////////

// HCTLASS_PRAGMA_(UNROLL|NO_UNROLL) optimization directives for the HPCC compiler.
#if defined(__HPCC_ARCH__) && !defined(__INTELLISENSE__)
  #if defined(__HPCCCC_RTC__) || (defined(__clang__) && defined(__HPCC__))
    #define HCTLASS_PRAGMA_UNROLL _Pragma("unroll")
    #define HCTLASS_PRAGMA_NO_UNROLL _Pragma("unroll 1")
  #else
    // We cannot build with this define for htcc
    //#define HCTLASS_PRAGMA_UNROLL #pragma unroll
    //#define HCTLASS_PRAGMA_NO_UNROLL #pragma unroll 1
    //#define HCTLASS_PRAGMA_UNROLL
    //#define HCTLASS_PRAGMA_NO_UNROLL
    #define HCTLASS_PRAGMA_UNROLL _Pragma("unroll")
    #define HCTLASS_PRAGMA_NO_UNROLL _Pragma("unroll 1")
  #endif

  #define HCTLASS_GEMM_LOOP HCTLASS_PRAGMA_NO_UNROLL

#else

    #define HCTLASS_PRAGMA_UNROLL
    #define HCTLASS_PRAGMA_NO_UNROLL
    #define HCTLASS_GEMM_LOOP

#endif

////////////////////////////////////////////////////////////////////////////////////////////////////

static const int NumThreadsPerWarp = 64;
static const int NumThreadsPerWarpGroup = 128;
static const int NumThreadsPerHalfWarp = NumThreadsPerWarp / 2;
static const int NumThreadsPerQuad = 4;
static const int NumThreadsPerQuadPair = NumThreadsPerQuad * 2;

////////////////////////////////////////////////////////////////////////////////////////////////////

/// Helper function to return true when called by thread 0 of threadblock 0.
HCTLASS_HOST_DEVICE bool thread0() {
  #if defined(__HPCC_ARCH__)
    return (!threadIdx.x && !threadIdx.y && !threadIdx.z) && (!blockIdx.x && !blockIdx.y && !blockIdx.z);
  #else
    return false;
  #endif
}

/// Returns a warp-uniform value indicating the canonical warp index of the calling threads.
/// Threads within the warp must be converged.
HCTLASS_DEVICE
int canonical_warp_idx() {
  #if defined(__HPCC_ARCH__)
    return __shfl_sync(0xffffffff, threadIdx.x / NumThreadsPerWarp, 0);
  #else
    return 0;
  #endif
}

/// Returns a warp-uniform value indicating the canonical warp group index of the calling threads.
/// Threads within the warp must be converged.
HCTLASS_DEVICE
int canonical_warp_group_idx() {
  #if defined(__HPCC_ARCH__)
    return __shfl_sync(0xffffffff, threadIdx.x / NumThreadsPerWarpGroup, 0);
  #else
    return 0;
  #endif
}

////////////////////////////////////////////////////////////////////////////////////////////////////

}  // namespace hctlass

////////////////////////////////////////////////////////////////////////////////////////////////////
