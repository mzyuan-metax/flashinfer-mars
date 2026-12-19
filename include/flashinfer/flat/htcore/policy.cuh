/*
 * Copyright (c) 2026 by Mars Integrated Circuits (Shanghai) Co., Ltd.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 */
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <hc_runtime.h>

#include <cute/arch/copy_sm80.hpp>
#include <cute/arch/mma_sm80.hpp>
#include <cute/atom/copy_atom.hpp>
#include <cute/atom/mma_atom.hpp>
#include <cute/tensor.hpp>

#include "flashinfer/utils.cuh"

namespace flat::htcore {

using flashinfer::sync_threads;

template <typename Element>
struct MmaPolicy;

template <>
struct MmaPolicy<half> {
  using MmaOp = cute::HPCC_16x16x16_F32F16F16F32;
  using MmaAtom = cute::MMA_Atom<cute::MMA_Traits<MmaOp>>;
  using MmaOpK32 = cute::HPCC_16x16x32_F32F16F16F32;
  using MmaAtomK32 = cute::MMA_Atom<cute::MMA_Traits<MmaOpK32>>;
  static constexpr int kThreads = 64;
};

template <>
struct MmaPolicy<__nv_bfloat16> {
  using MmaOp = cute::HPCC_16x16x16_F32BF16BF16F32;
  using MmaAtom = cute::MMA_Atom<cute::MMA_Traits<MmaOp>>;
  using MmaOpK32 = cute::HPCC_16x16x32_F32BF16BF16F32;
  using MmaAtomK32 = cute::MMA_Atom<cute::MMA_Traits<MmaOpK32>>;
  static constexpr int kThreads = 64;
};

struct CopyPolicy {
  template <typename Element>
  using CopyAtom = cute::Copy_Atom<cute::UniversalCopy<Element>, Element>;

  template <typename Element>
  using CopyAtom64 = cute::Copy_Atom<cute::UniversalCopy<uint64_t>, Element>;

  template <typename Element>
  using CopyAtom128 = cute::Copy_Atom<cute::UniversalCopy<cute::uint128_t>, Element>;

  template <typename Element>
  using LdsTransAtom = cute::Copy_Atom<cute::Copy_Traits<cute::HPCC_LDS_TRANS_4X16>, Element>;

  using Vector128 = cute::uint128_t;

  CUTE_DEVICE static Vector128 load_128(void const* source) {
    Vector128 value;
    cute::UniversalCopy<Vector128>::copy(*static_cast<Vector128 const*>(source), value);
    return value;
  }

  CUTE_DEVICE static void store_128(Vector128 value, void* destination) {
    cute::UniversalCopy<Vector128>::copy(value, *static_cast<Vector128*>(destination));
  }

  CUTE_DEVICE static void wait_global_to_shared() {
    __builtin_htc_arrive_gvmcnt(0);
    __builtin_htc_barrier_inst();
  }
};

struct BarrierPolicy {
  CUTE_DEVICE static void sync() { sync_threads(); }
};

}  // namespace flat::htcore
