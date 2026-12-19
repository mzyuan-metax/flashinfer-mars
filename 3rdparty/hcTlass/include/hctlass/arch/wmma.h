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
    \brief Templates exposing architecture support for warp matrix multiply-add (WMMA) operations
*/

#pragma once

// HCTLASS WMMA does not support clang at present.
//#if !(defined(__clang__) && defined(__HPCC__))
#if 1

//#if (__CUDACC_VER_MAJOR__ >= 9)
#if 1
#if defined(__HPCC_ARCH__)
   #define HCTLASS_ARCH_WMMA_ENABLED
   #define HCTLASS_ARCH_WMMA_SM70_ENABLED
   #include "__clang_hpcc_mma_functions.h"
#endif
#endif

//#if (__CUDACC_VER_MAJOR__ >= 10)
#if 0
#if defined(__HPCC_ARCH__)
#define HCTLASS_ARCH_INTEGER_MATRIX_MULTIPLY_ENABLED
#define HCTLASS_ARCH_WMMA_SM72_ENABLED
#endif
#endif

//#if (__CUDACC_VER_MAJOR__ >= 10)
#if 0
#if defined(__HPCC_ARCH__)
#define HCTLASS_SUBBYTE_INTEGER_MATRIX_MULTIPLY_ENABLED
#define HCTLASS_ARCH_WMMA_SM75_ENABLED
#endif
#endif

#endif //!(defined(__clang__) && defined(__HPCC__))

#if defined(HCTLASS_ARCH_WMMA_ENABLED)

// #include <mma.h>
#include "hctlass/arch/mma.h"
#include "hctlass/array.h"
#include "hctlass/numeric_types.h"
#include "hctlass/gemm/gemm.h"


/////////////////////////////////////////////////////////////////////////////////////////////////

namespace hctlass {
namespace arch {

////////////////////////////////////////////////////////////////////////////////////////////////
/// Statically maps hctlass data types => hthpcc::wmma data types
/////////////////////////////////////////////////////////////////////////////////////////////////
template <typename Type_>
struct HctlassToWmmaDataType{
  using Type = Type_;
};

/// Statically maps hctlass::half_t => __half
template<>
struct HctlassToWmmaDataType<hctlass::half_t> {
  using Type = __half;
};

#if defined(__HPCC_ARCH__) && (__CUDACC_VER_MAJOR__ >= 11)
template<>
struct HctlassToWmmaDataType<hctlass::bfloat16_t> {
  using Type = hpcc_bfloat16;
};
#endif

/// Statically maps int8_t => char
template<>
struct HctlassToWmmaDataType<int8_t> {
  using Type = signed char;
};

/// Statically maps uint8_t => char
template<>
struct HctlassToWmmaDataType<uint8_t> {
  using Type = unsigned char;
};

/// Statically maps int32_t => int
template<>
struct HctlassToWmmaDataType<int32_t> {
  using Type = int;
};

//#if defined(HCTLASS_SUBBYTE_INTEGER_MATRIX_MULTIPLY_ENABLED)
#if 0
/// Statically maps hctlass::int4b_t => experimental::precision::s4
template<>
struct HctlassToWmmaDataType<hctlass::int4b_t> {
  using Type = hthpcc::wmma::experimental::precision::s4;
};

/// Statically maps hctlass::uint4b_t => experimental::precision::s4
template<>
struct HctlassToWmmaDataType<hctlass::uint4b_t> {
  using Type = hthpcc::wmma::experimental::precision::u4;
};

/// Statically maps hctlass::uint1b_t => experimental::precision::b1
template<>
struct HctlassToWmmaDataType<hctlass::uint1b_t> {
  using Type = hthpcc::wmma::experimental::precision::b1;
};
#endif

////////////////////////////////////////////////////////////////////////////////////////////////
/// Statically maps hctlass::layout => hthpcc::wmma layout tags
////////////////////////////////////////////////////////////////////////////////////////////////
template <typename Layout_>
struct HctlassToWmmaLayout {
};

/// Statically maps hctlass::layout::RowMajor => wmma::row_major layout tags
template <>
struct HctlassToWmmaLayout<hctlass::layout::RowMajor> {
  using Layout = hthpcc::wmma::row_major;
  static hthpcc::wmma::layout_t const value = hthpcc::wmma::layout_t::mem_row_major;
};

////////////////////////////////////////////////////////////////////////////////////////////////
/// Statically maps hctlass::layout::RowMajor => wmma::row_major layout tags
////////////////////////////////////////////////////////////////////////////////////////////////
template <>
struct HctlassToWmmaLayout<hctlass::layout::ColumnMajor> {
  using Layout = hthpcc::wmma::col_major;
  static hthpcc::wmma::layout_t const value = hthpcc::wmma::layout_t::mem_col_major;
};

////////////////////////////////////////////////////////////////////////////////////////////////

////////////////////////////////////////////////////////////////////////////////////////////////
/// Statically maps hthpcc::wmma data types => hctlass data types
/////////////////////////////////////////////////////////////////////////////////////////////////
template <typename Type_>
struct WmmaToHctlassDataType{
  using Type = Type_;
};

/// Statically maps __half => hctlass::half_t
template<>
struct WmmaToHctlassDataType<__half> {
  using Type = hctlass::half_t;
};

#if defined(__HPCC_ARCH__) && (__CUDACC_VER_MAJOR__ >= 11)
template<>
struct WmmaToHctlassDataType<hpcc_bfloat16> {
  using Type = hctlass::bfloat16_t;
};
#endif

////////////////////////////////////////////////////////////////////////////////////////////////

/////////////////////////////////////////////////////////////////////////////////////////////////
// WMMA template structure defines hthpcc::wmma::fragments and static assertion chaeks
// for a specific template paramterized data type (Element[A|B|C]), layout (Layout[A|B|C]),
// and native wmma size (Shape)
/////////////////////////////////////////////////////////////////////////////////////////////////
template <
  typename Shape_,                                   ///< Size of the matrix product (concept: GemmShape)
  typename ElementA_,                                ///< Data type of A elements
  typename LayoutA_,                                 ///< Layout of A matrix (concept: MatrixLayout)
  typename ElementB_,                                ///< Data type of B elements
  typename LayoutB_,                                 ///< Layout of B matrix (concept: MatrixLayout)
  typename ElementC_,                                ///< Element type of C matrix
  typename LayoutC_,                                 /// Layout of C matrix (concept: MatrixLayout)
  typename Operator_ = hctlass::arch::OpMultiplyAdd   ///< Inner product operator (multiply-add, xor.popc)
>
struct Wmma;
/////////////////////////////////////////////////////////////////////////////////////////////////

} // namespace arch
} // namespace hctlass

/////////////////////////////////////////////////////////////////////////////////////////////////

//
// Specializations for each compute capability
//
#ifdef HCTLASS_ARCH_WMMA_SM70_ENABLED
#include "hctlass/arch/wmma_sm70.h"
#endif

#ifdef HCTLASS_ARCH_WMMA_SM72_ENABLED
#include "hctlass/arch/wmma_sm72.h"
#endif

#ifdef HCTLASS_ARCH_WMMA_SM75_ENABLED
#include "hctlass/arch/wmma_sm75.h"
#endif

/////////////////////////////////////////////////////////////////////////////////////////////////

#endif //HCTLASS_ARCH_WMMA_ENABLED
