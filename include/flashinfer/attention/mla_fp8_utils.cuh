/*
 * Copyright (c) 2025 Mars Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
 */
#ifndef FLASHINFER_MLA_FP8_FA2_UTILS_CUH_
#define FLASHINFER_MLA_FP8_FA2_UTILS_CUH_

#include <cstdint>
#include <sstream>

#include "mla_params.cuh"
#include "prefill_utils.cuh"
#include "variant_helper.cuh"

namespace flashinfer {

namespace mla {

// use ldgbsm_b128
template <typename KTraits>
__device__ __forceinline__ void load_q_nope(typename KTraits::SharedStorage* smem_storage,
                                            typename KTraits::DTypeQ* q_gmem,
                                            const uint32_t q_stride_n, const uint32_t q_stride_h,
                                            const uint32_t q_len, const uint32_t packed_offset,
                                            const uint_fastdiv& num_heads) {
  using DTypeQ = typename KTraits::DTypeQ;
  constexpr uint32_t CTA_TILE_Q = KTraits::CTA_TILE_Q;
  constexpr uint32_t WARPGROUP_SIZE = KTraits::CTA_TILE_Q / 16;
  constexpr uint32_t UPCAST_STRIDE_Q = KTraits::UPCAST_STRIDE_Q_NOPE;
  constexpr uint32_t NUM_MMA_D = KTraits::NUM_MMA_D_CKV;
  constexpr SwizzleMode SWIZZLE_MODE_Q_NOPE = KTraits::SWIZZLE_MODE_Q_NOPE;
  // Only when swizzle==k128, Q_THR_LAYOUT_ROW=8. When modify Swizzle, you need to modify
  // Q_THR_LAYOUT_ROW.
  constexpr uint32_t Q_THR_LAYOUT_ROW = 8;
  const uint32_t lane_idx = threadIdx.x;
  const uint32_t warpgroup_idx = threadIdx.z;
  const uint32_t warp_idx_in_wg = threadIdx.y;

  DTypeQ* q_smem_ptr = smem_storage->q_smem_nope;
  smem_t<SWIZZLE_MODE_Q_NOPE> q_smem(q_smem_ptr);
  uint32_t q_gmem_offset =
      cp_async::get_permuted_offset(lane_idx / 8, lane_idx % 8) * upcast_size<DTypeQ>();
  uint32_t q_smem_offset_w =
      (warpgroup_idx * WARPGROUP_SIZE + warp_idx_in_wg) * Q_THR_LAYOUT_ROW * UPCAST_STRIDE_Q +
      lane_idx;

#pragma unroll
  for (uint32_t mma_q = 0; mma_q < 1; ++mma_q) {
    uint32_t q, r;
    num_heads.divmod(packed_offset + lane_idx / 8 + CTA_TILE_Q * mma_q +
                         warpgroup_idx * Q_THR_LAYOUT_ROW * WARPGROUP_SIZE +
                         warp_idx_in_wg * Q_THR_LAYOUT_ROW,
                     q, r);
    DTypeQ* q_base_ptr = q_gmem + q * q_stride_n + r * q_stride_h;

#pragma unroll
    for (uint32_t mma_d = 0; mma_d < NUM_MMA_D / 8; ++mma_d) {
      q_smem.template load_128b_async<false>(q_smem_offset_w, q_base_ptr + q_gmem_offset,
                                             q < q_len);
      q_smem_offset_w += 64;
      q_base_ptr += 8 * upcast_size<DTypeQ>();
    }
  }
}

// use ldgbsm_b64
template <typename KTraits>
__device__ __forceinline__ void load_q_pe(typename KTraits::SharedStorage* smem_storage,
                                          typename KTraits::DTypeQ* q_gmem,
                                          const uint32_t q_stride_n, const uint32_t q_stride_h,
                                          const uint32_t q_len, const uint32_t packed_offset,
                                          const uint_fastdiv& num_heads) {
  using DTypeQ = typename KTraits::DTypeQ;
  constexpr uint32_t CTA_TILE_Q = KTraits::CTA_TILE_Q;
  constexpr uint32_t WARPGROUP_SIZE = KTraits::CTA_TILE_Q / 16;
  constexpr uint32_t UPCAST_STRIDE_Q = KTraits::UPCAST_STRIDE_Q_PE_64B;
  constexpr uint32_t NUM_MMA_D = KTraits::NUM_MMA_D_KPE;
  constexpr SwizzleMode SWIZZLE_MODE_Q_PE = KTraits::SWIZZLE_MODE_Q_PE;
  constexpr uint32_t Q_THR_LAYOUT_ROW = 8;
  const uint32_t lane_idx = threadIdx.x;
  const uint32_t warpgroup_idx = threadIdx.z;
  const uint32_t warp_idx_in_wg = threadIdx.y;
  const uint32_t tid = threadIdx.z * 256 + threadIdx.y * 64 + lane_idx;

  DTypeQ* q_smem_ptr = smem_storage->q_smem_pe;
  smem_t<SWIZZLE_MODE_Q_PE> q_smem(q_smem_ptr);
  uint32_t q_gmem_offset =
      cp_async::get_permuted_offset_64b<8, SwizzleMode::k64B>(tid % 128 / 8, lane_idx % 8) *
      upcast_size_64b<DTypeQ>();
  uint32_t q_smem_offset_w =
      (warpgroup_idx * WARPGROUP_SIZE + warp_idx_in_wg) * Q_THR_LAYOUT_ROW * UPCAST_STRIDE_Q +
      lane_idx;

#pragma unroll
  for (uint32_t mma_q = 0; mma_q < 1; ++mma_q) {
    uint32_t q, r;
    num_heads.divmod(packed_offset + lane_idx / 8 +
                         warpgroup_idx * Q_THR_LAYOUT_ROW * WARPGROUP_SIZE +
                         warp_idx_in_wg * Q_THR_LAYOUT_ROW,
                     q, r);
    DTypeQ* q_base_ptr = q_gmem + q * q_stride_n + r * q_stride_h;

#pragma unroll
    for (uint32_t mma_d = 0; mma_d < NUM_MMA_D / 4; ++mma_d) {
      q_smem.template load_64b_async<false>(q_smem_offset_w, q_base_ptr + q_gmem_offset, q < q_len);
      q_smem_offset_w += 64;
      q_base_ptr += 8 * upcast_size_64b<DTypeQ>();
    }
  }
}

// use lds_b128
template <typename KTraits>
__device__ __forceinline__ void load_q_nope_smem_reg_(
    typename KTraits::DTypeQ* q_smem_ptr, uint32_t (*q_frag)[KTraits::NUM_MMA_D_CKV / 4][4]) {
  constexpr uint32_t UPCAST_STRIDE_Q = KTraits::UPCAST_STRIDE_Q_NOPE;
  constexpr SwizzleMode SWIZZLE_MODE_Q = KTraits::SWIZZLE_MODE_Q_NOPE;
  constexpr uint32_t NUM_MMA_D = KTraits::NUM_MMA_D_CKV;

  const uint32_t lane_idx = threadIdx.x, warpgroup_idx = threadIdx.z, warp_idx_in_wg = threadIdx.y;
  smem_t<SWIZZLE_MODE_Q> q_smem(q_smem_ptr);

  uint32_t q_smem_offset_r[2];
#pragma unroll
  for (uint32_t i = 0; i < 2; i++) {
    q_smem_offset_r[i] = q_smem.template get_swizzle_offset(
        (warp_idx_in_wg * 2 + lane_idx % 16 / 8) * 8 * UPCAST_STRIDE_Q, lane_idx % 8,
        i * 4 + lane_idx / 16);
  }

#pragma unroll
  for (uint32_t mma_d = 0; mma_d < NUM_MMA_D / 8; ++mma_d) {
#pragma unroll
    for (uint32_t j = 0; j < 2; ++j) {
      uint32_t* frag = &q_frag[0][mma_d * 2 + j][0];
      q_smem.load_128b(q_smem_offset_r[j], frag);
    }

#pragma unroll
    for (uint32_t j = 0; j < 2; ++j) {
      q_smem_offset_r[j] = q_smem_offset_r[j] + 64;
    }
  }
}

// use lds_b64
template <typename KTraits>
__device__ __forceinline__ void load_q_pe_smem_reg_(
    typename KTraits::DTypeQ* q_smem_ptr, uint32_t (*q_frag)[KTraits::NUM_MMA_D_KPE / 2][2]) {
  constexpr uint32_t UPCAST_STRIDE_Q = KTraits::UPCAST_STRIDE_Q_PE_64B;
  constexpr SwizzleMode SWIZZLE_MODE_Q = KTraits::SWIZZLE_MODE_Q_PE;
  constexpr uint32_t NUM_MMA_D = KTraits::NUM_MMA_D_KPE;

  const uint32_t lane_idx = threadIdx.x, warpgroup_idx = threadIdx.z, warp_idx_in_wg = threadIdx.y;
  smem_t<SWIZZLE_MODE_Q> q_smem(q_smem_ptr);

  uint32_t q_smem_offset_r[2];
#pragma unroll
  for (uint32_t i = 0; i < 2; i++) {
    uint32_t base = (warp_idx_in_wg * 2 + lane_idx % 16 / 8) * 8 * UPCAST_STRIDE_Q;
    q_smem_offset_r[i] = q_smem.template get_swizzle_offset_64b(
        base + lane_idx % 8 * 8, lane_idx % 16, i * 4 + lane_idx / 16);
  }

#pragma unroll
  for (uint32_t mma_d = 0; mma_d < NUM_MMA_D / 4; ++mma_d) {
#pragma unroll
    for (uint32_t j = 0; j < 2; ++j) {
      uint32_t* frag = &q_frag[0][mma_d * 2 + j][0];
      q_smem.load_64b(q_smem_offset_r[j], frag);
    }

#pragma unroll
    for (uint32_t j = 0; j < 2; ++j) {
      q_smem_offset_r[j] = q_smem_offset_r[j] + 64;
    }
  }
}

template <typename KTraits>
__device__ __forceinline__ void load_q_smem_reg(
    typename KTraits::SharedStorage* smem_storage,
    uint32_t (*q_nope_frag)[KTraits::NUM_MMA_D_CKV / 4][4],
    uint32_t (*q_rope_frag)[KTraits::NUM_MMA_D_KPE / 2][2]) {
  // lds q_nope
  load_q_nope_smem_reg_<KTraits>(smem_storage->q_smem_nope, q_nope_frag);
  // lds q_rope
  load_q_pe_smem_reg_<KTraits>(smem_storage->q_smem_pe, q_rope_frag);
}

template <typename KTraits>
__device__ __forceinline__ void get_ckv_fp8_gmem_offset(
    uint32_t (*kv_gmem_offset_r)[KTraits::NUM_MMA_D_CKV / 8]) {
  using DTypeKV = typename KTraits::DTypeKV;
  const uint32_t lane_idx = threadIdx.x, warpgroup_idx = threadIdx.z, warp_idx_in_wg = threadIdx.y;
  const uint32_t warp_id = warpgroup_idx * 4 + warp_idx_in_wg;
  bool swap = warp_id % 2 ? (lane_idx / 32 ? false : true) : (lane_idx / 32 ? true : false);

#pragma unroll
  for (uint32_t mma_kv = 0; mma_kv < KTraits::NUM_MMA_KV / 4; ++mma_kv) {
#pragma unroll
    for (uint32_t mma_d = 0; mma_d < KTraits::NUM_MMA_D_CKV / 8; ++mma_d) {
      kv_gmem_offset_r[mma_kv][mma_d] =
          cp_async::get_permuted_offset<4>(lane_idx / 8, mma_d * 4 + lane_idx % 8 / 2) +
          lane_idx % 2;

      if (swap) {
        kv_gmem_offset_r[mma_kv][mma_d] ^= 1;
      }

      kv_gmem_offset_r[mma_kv][mma_d] *= upcast_size<DTypeKV>();
    }
  }
}

// we use ldgbsm_b64 to load kpe for keeping 8x8 threads layout as same as ckv, so they can share
// the kv_indices
template <typename KTraits>
__device__ __forceinline__ void get_kpe_fp8_gmem_offset(
    uint32_t (*kv_gmem_offset_r)[KTraits::NUM_MMA_D_KPE / 4]) {
  using DTypeKV = typename KTraits::DTypeKV;
  const uint32_t lane_idx = threadIdx.x, warpgroup_idx = threadIdx.z, warp_idx_in_wg = threadIdx.y;

#pragma unroll
  for (uint32_t mma_kv = 0; mma_kv < KTraits::NUM_MMA_KV / 4; ++mma_kv) {
#pragma unroll
    for (uint32_t mma_d = 0; mma_d < KTraits::NUM_MMA_D_KPE / 4; ++mma_d) {
      kv_gmem_offset_r[mma_kv][mma_d] = cp_async::get_permuted_offset_64b<8, SwizzleMode::k64B>(
          lane_idx % 32 / 8 + warp_idx_in_wg * 4, mma_d * 8 + lane_idx % 8);

      kv_gmem_offset_r[mma_kv][mma_d] *= upcast_size_64b<DTypeKV>();
    }
  }
}

template <typename KTraits>
__device__ __forceinline__ void get_k_fp8_smem_offset(
    typename KTraits::SharedStorage* smem_storage,
    uint32_t (*k_smem_offset_r)[KTraits::NUM_MMA_KV_PER_WAVE]) {
  using DTypeKV = typename KTraits::DTypeKV;
  constexpr uint32_t UPCAST_STRIDE_K = KTraits::UPCAST_STRIDE_CKV;
  constexpr uint32_t NUM_MMA_D = KTraits::NUM_MMA_D_CKV;
  constexpr uint32_t NUM_MMA_KV_PER_WAVE = KTraits::NUM_MMA_KV_PER_WAVE;
  const uint32_t lane_idx = threadIdx.x;
  const uint32_t warpgroup_idx = threadIdx.z;
  const uint32_t warp_idx_in_wg = threadIdx.y;
  smem_t<KTraits::SWIZZLE_MODE_CKV> smem(smem_storage->ckv_smem[0]);
  static_assert(NUM_MMA_KV_PER_WAVE == 2);

  uint32_t k_smem_r_swap[NUM_MMA_KV_PER_WAVE] = {lane_idx / 16 % 2, lane_idx / 16 % 2};
  if (lane_idx % 16 / 4 % 2) {
    k_smem_r_swap[0] ^= 1;
  } else {
    k_smem_r_swap[1] ^= 1;
  }

#pragma unroll
  for (uint32_t mma_d = 0; mma_d < NUM_MMA_D / 4; ++mma_d) {
#pragma unroll
    for (uint32_t mma_kv = 0; mma_kv < NUM_MMA_KV_PER_WAVE; ++mma_kv) {
      uint32_t base = warpgroup_idx * 32 * UPCAST_STRIDE_K +
                      lane_idx % 16 / 4 * UPCAST_STRIDE_K * 8 + mma_d / 2 * 64;
      k_smem_offset_r[mma_d][mma_kv] =
          smem.template get_swizzle_offset<true>(base, lane_idx % 4 + mma_kv * 4,
                                                 (mma_d % 2 * 4 + lane_idx / 16) / 2) +
          k_smem_r_swap[mma_kv];
    }
  }
}

template <typename KTraits>
__device__ __forceinline__ void get_kpe_fp8_smem_offset(
    typename KTraits::SharedStorage* smem_storage,
    uint32_t (*k_smem_offset_r)[KTraits::NUM_MMA_KV_PER_WAVE]) {
  using DTypeKV = typename KTraits::DTypeKV;
  constexpr uint32_t UPCAST_STRIDE_K = KTraits::UPCAST_STRIDE_KPE_64B;
  constexpr uint32_t NUM_MMA_D = KTraits::NUM_MMA_D_KPE;
  constexpr uint32_t NUM_MMA_KV_PER_WAVE = KTraits::NUM_MMA_KV_PER_WAVE;
  const uint32_t lane_idx = threadIdx.x;
  const uint32_t warpgroup_idx = threadIdx.z;
  const uint32_t warp_idx_in_wg = threadIdx.y;
  smem_t<KTraits::SWIZZLE_MODE_KPE> smem(smem_storage->kpe_p_smem[0]);
  static_assert(NUM_MMA_KV_PER_WAVE == 2);

#pragma unroll
  for (uint32_t mma_d = 0; mma_d < NUM_MMA_D / 4; ++mma_d) {
#pragma unroll
    for (uint32_t j = 0; j < 2; ++j) {
#pragma unroll
      for (uint32_t mma_kv = 0; mma_kv < 2; ++mma_kv) {
        uint32_t base = warpgroup_idx * 32 * UPCAST_STRIDE_K +
                        lane_idx % 16 / 4 * UPCAST_STRIDE_K * 8 + mma_d * 64;
        k_smem_offset_r[mma_d * 2 + j][mma_kv] = smem.template get_swizzle_offset_64b(
            base + (lane_idx % 4 + mma_kv * 4) * 8, lane_idx % 16, lane_idx / 16 + j * 4);
      }
    }
  }
}

template <typename KTraits>
__device__ __forceinline__ void get_v_fp8_smem_offset(
    typename KTraits::SharedStorage* smem_storage,
    uint32_t (*v_smem_offset_r)[KTraits::NUM_MMA_D_CKV / 2]) {
  constexpr uint32_t NUM_MMA_D_CKV = KTraits::NUM_MMA_D_CKV;
  constexpr uint32_t UPCAST_STRIDE_CKV_64B = KTraits::UPCAST_STRIDE_CKV_64B;
  constexpr uint32_t NUM_MMA_KV = KTraits::NUM_MMA_KV;
  smem_t<KTraits::SWIZZLE_MODE_CKV> ckv_smem(smem_storage->ckv_smem[0]);
  const uint32_t lane_idx = threadIdx.x;
  const uint32_t warpgroup_idx = threadIdx.z;

#pragma unroll
  for (uint32_t mma_kv = 0; mma_kv < NUM_MMA_KV / 2; ++mma_kv) {
#pragma unroll
    for (uint32_t mma_d = 0; mma_d < NUM_MMA_D_CKV / 2; ++mma_d) {
      uint32_t base = (mma_d / 8 + warpgroup_idx * NUM_MMA_D_CKV / 2 / 8) * 128 +
                      (mma_kv * 4 + lane_idx / 16) * UPCAST_STRIDE_CKV_64B * 8;
      v_smem_offset_r[mma_kv][mma_d] =
          ckv_smem.template get_swizzle_offset_64b<true>(base, lane_idx / 2 % 8, mma_d / 2 % 4) +
          mma_d % 2 * 2 + lane_idx % 2;
      // t8~t15, t16~t21, t40~t47, t48~t55 need swap
      bool swap = lane_idx / 16 % 2 ? (lane_idx % 16 / 8 ? false : true)
                                    : (lane_idx % 16 / 8 ? true : false);
      if (swap) {
        v_smem_offset_r[mma_kv][mma_d] ^= 2;
      }
    }
  }
}

template <typename KTraits>
__device__ __forceinline__ void get_p_fp8_smem_offset(typename KTraits::SharedStorage* smem_storage,
                                                      uint32_t* p_smem_offset_r) {
  const uint32_t lane_idx = threadIdx.x;
  const uint32_t warp_idx_in_wg = threadIdx.y;

  if constexpr (KTraits::QK_SHARD) {
    smem_t<KTraits::SWIZZLE_MODE_P> p_smem(smem_storage->kpe_p_smem[0]);
    constexpr uint32_t UPCAST_STRIDE_P = KTraits::UPCAST_STRIDE_P_64B;
#pragma unroll
    for (uint32_t mma_kv = 0; mma_kv < KTraits::NUM_MMA_KV / 2; ++mma_kv) {
      p_smem_offset_r[mma_kv] = p_smem.template get_permuted_offset_64b<UPCAST_STRIDE_P>(
          warp_idx_in_wg * 16 + lane_idx % 16, mma_kv * 4 + lane_idx / 16);
    }
  }
}

template <typename KTraits, bool Is_even_MN = false>
__device__ __forceinline__ void load_kv(
    typename KTraits::SharedStorage* smem_storage, typename KTraits::DTypeKV**(ckv_base_ptr),
    typename KTraits::DTypeKV*(*kpe_base_ptr), const uint32_t packed_kv_bound,
    const uint32_t packed_block_iter_base, const uint32_t stage_idx,
    uint32_t (*ckv_gmem_offset_r)[KTraits::NUM_MMA_D_CKV / 8],
    uint32_t (*kpe_gmem_offset_r)[KTraits::NUM_MMA_D_KPE / 4], uint32_t kv_page_idx,
    const uint64_t ckv_stride_page, const uint64_t kpe_stride_page) {
  using DTypeKV = typename KTraits::DTypeKV;
  constexpr uint32_t NUM_MMA_D_CKV = KTraits::NUM_MMA_D_CKV;
  constexpr uint32_t NUM_MMA_D_KPE = KTraits::NUM_MMA_D_KPE;
  constexpr uint32_t CTA_TILE_Q = KTraits::CTA_TILE_Q;
  constexpr uint32_t UPCAST_STRIDE_CKV = KTraits::UPCAST_STRIDE_CKV;
  constexpr uint32_t UPCAST_STRIDE_KPE = KTraits::UPCAST_STRIDE_KPE_64B;
  const uint32_t lane_idx = threadIdx.x;
  const uint32_t warpgroup_idx = threadIdx.z;
  const uint32_t warp_idx_in_wg = threadIdx.y;
  uint32_t packed_block_iter;

  smem_t<KTraits::SWIZZLE_MODE_CKV> ckv_smem(smem_storage->ckv_smem[stage_idx]);
  smem_t<KTraits::SWIZZLE_MODE_KPE> kpe_smem(smem_storage->kpe_p_smem[stage_idx]);

#pragma unroll
  for (uint32_t mma_kv = 0; mma_kv < KTraits::NUM_MMA_KV / 4; ++mma_kv) {
    if constexpr (!Is_even_MN) {
      packed_block_iter = packed_block_iter_base + lane_idx / 8 +
                          (warpgroup_idx + mma_kv * 2) * 32 + warp_idx_in_wg * 8;
    }

    // load ckv
#pragma unroll
    for (uint32_t mma_d = 0; mma_d < KTraits::NUM_MMA_D_CKV / 8; ++mma_d) {
      ckv_smem.template load_128b_async<Is_even_MN>(
          UPCAST_STRIDE_CKV * (warp_idx_in_wg * 8 + warpgroup_idx * 32 + mma_kv * 64) + mma_d * 64 +
              lane_idx,
          ckv_base_ptr[mma_kv] + kv_page_idx * ckv_stride_page + ckv_gmem_offset_r[mma_kv][mma_d],
          Is_even_MN ? true : packed_block_iter < packed_kv_bound);
    }

    // load kpe
#pragma unroll
    for (uint32_t mma_d = 0; mma_d < KTraits::NUM_MMA_D_KPE / 4; ++mma_d) {
      kpe_smem.template load_64b_async<Is_even_MN>(
          UPCAST_STRIDE_KPE * (warp_idx_in_wg * 8 + warpgroup_idx * 32 + mma_kv * 64) + mma_d * 64 +
              lane_idx,
          kpe_base_ptr[mma_kv] + kv_page_idx * kpe_stride_page + kpe_gmem_offset_r[mma_kv][mma_d],
          Is_even_MN ? true : packed_block_iter < packed_kv_bound);
    }

    if constexpr (!Is_even_MN) {
      packed_block_iter += 64;
    }
  }
}

template <typename KTraits>
__device__ __forceinline__ void compute_mla_qk(
    typename KTraits::SharedStorage* smem_storage, const uint32_t stage_idx,
    uint32_t (*q_nope_frag)[KTraits::NUM_MMA_D_CKV / 4][4],
    uint32_t (*q_rope_frag)[KTraits::NUM_MMA_D_KPE / 2][2],
    typename KTraits::DTypeQKAccum (*s_frag)[4],
    uint32_t (*k_smem_offset_r)[KTraits::NUM_MMA_KV_PER_WAVE],
    uint32_t (*kpe_smem_offset_r)[KTraits::NUM_MMA_KV_PER_WAVE]) {
  using DTypeQ = typename KTraits::DTypeQ;
  constexpr uint32_t NUM_MMA_KV = KTraits::NUM_MMA_KV;
  constexpr uint32_t NUM_MMA_D_CKV = KTraits::NUM_MMA_D_CKV;
  constexpr uint32_t NUM_MMA_D_KPE = KTraits::NUM_MMA_D_KPE;
  constexpr uint32_t NUM_MMA_KV_PER_WAVE = KTraits::NUM_MMA_KV_PER_WAVE;
  smem_t<KTraits::SWIZZLE_MODE_CKV> ckv_smem(smem_storage->ckv_smem[stage_idx]);
  smem_t<KTraits::SWIZZLE_MODE_KPE> kpe_smem(smem_storage->kpe_p_smem[stage_idx]);
  const uint32_t lane_idx = threadIdx.x, warpgroup_idx = threadIdx.z, warp_idx_in_wg = threadIdx.y;

#pragma unroll
  for (uint32_t mma_d = 0; mma_d < NUM_MMA_D_CKV / 4; ++mma_d) {
#pragma unroll
    for (uint32_t mma_kv = 0; mma_kv < NUM_MMA_KV_PER_WAVE; ++mma_kv) {
      uint32_t k_frag[4];
      ckv_smem.load_128b(k_smem_offset_r[mma_d][mma_kv], k_frag);
      mma::mma_sync_m16n16k64_row_col_f8f8f32<DTypeQ>(s_frag[mma_kv], q_nope_frag[0][mma_d],
                                                      k_frag);
    }
  }

#pragma unroll
  for (uint32_t mma_d = 0; mma_d < NUM_MMA_D_KPE / 2; ++mma_d) {
#pragma unroll
    for (uint32_t mma_kv = 0; mma_kv < NUM_MMA_KV_PER_WAVE; ++mma_kv) {
      uint32_t k_frag[2];
      kpe_smem.load_64b(kpe_smem_offset_r[mma_d][mma_kv], k_frag);
      mma::mma_sync_m16n16k32_row_col_f8f8f32<DTypeQ>(s_frag[mma_kv], q_rope_frag[0][mma_d],
                                                      k_frag);
    }
  }
}

template <typename KTraits>
__device__ __forceinline__ void compute_p_fp8(typename KTraits::SharedStorage* smem_storage,
                                              const uint32_t stage_idx,
                                              typename KTraits::DTypeQKAccum (*s_frag)[4],
                                              typename KTraits::DTypeQKAccum* d) {
  if constexpr (KTraits::QK_SHARD) {
    const uint32_t lane_idx = threadIdx.x, warpgroup_idx = threadIdx.z,
                   warp_idx_in_wg = threadIdx.y;
    constexpr uint32_t CTA_TILE_Q = KTraits::CTA_TILE_Q;
    constexpr uint32_t NUM_MMA_KV_PER_WAVE = KTraits::NUM_MMA_KV_PER_WAVE;
    // shard s_frag computation on KV dimension across warpgroups, need allgather
    typename KTraits::DTypeKV p_f8[NUM_MMA_KV_PER_WAVE / 2][8];
#pragma unroll
    for (uint32_t mma_kv = 0; mma_kv < NUM_MMA_KV_PER_WAVE / 2; ++mma_kv) {
#pragma unroll
      for (uint32_t j = 0; j < 2; ++j) {
        // TODO(yzhan): cannot work properly
        // vec_cast<typename KTraits::DTypeKV, float>::template cast<4>(&p_f16[mma_kv][0] + j * 4,
        //                                                              s_frag[mma_kv * 2 + j]);
        CVT_PK4_F32TOF8(&p_f8[mma_kv][j * 4], s_frag[mma_kv * 2 + j])
      }

      mma::m16k32_rowsum_f8f8f32(d, p_f8[mma_kv]);
    }

    smem_t<KTraits::SWIZZLE_MODE_P> p_smem(smem_storage->kpe_p_smem[stage_idx]);
    constexpr uint32_t UPCAST_STRIDE_P = KTraits::UPCAST_STRIDE_P_64B;
#pragma unroll
    for (uint32_t mma_kv = 0; mma_kv < NUM_MMA_KV_PER_WAVE / 2; ++mma_kv) {
      uint32_t p_smem_offset_w = p_smem.template get_permuted_offset_64b<UPCAST_STRIDE_P>(
          warp_idx_in_wg * 16 + lane_idx % 16,
          warpgroup_idx * NUM_MMA_KV_PER_WAVE / 2 * 4 + mma_kv * 4 + lane_idx / 16);
      p_smem.store_64b(p_smem_offset_w, (uint32_t*)p_f8[mma_kv]);
    }
    sync_threads();
  }
}

template <typename KTraits>
__device__ __forceinline__ void compute_mla_pv_fp8(
    typename KTraits::SharedStorage* smem_storage, const uint32_t stage_idx,
    typename KTraits::DTypeQKAccum (*s_frag)[4], typename KTraits::DTypeQKAccum* d,
    float (*o_frag)[4], uint32_t (*v_smem_offset_r)[KTraits::NUM_MMA_D_CKV / 2],
    uint32_t* p_smem_offset_r) {
  const uint32_t lane_idx = threadIdx.x, warpgroup_idx = threadIdx.z, warp_idx_in_wg = threadIdx.y;
  constexpr uint32_t NUM_MMA_KV = KTraits::NUM_MMA_KV;
  constexpr uint32_t NUM_MMA_D_CKV = KTraits::NUM_MMA_D_CKV;
  smem_t<KTraits::SWIZZLE_MODE_CKV> ckv_smem(smem_storage->ckv_smem[stage_idx]);
  smem_t<KTraits::SWIZZLE_MODE_P> p_smem(smem_storage->kpe_p_smem[stage_idx]);

  if constexpr (KTraits::QK_SHARD) {
#pragma unroll
    for (uint32_t mma_kv = 0; mma_kv < NUM_MMA_KV / 2; ++mma_kv) {
      uint32_t p_frag[2];
      p_smem.load_64b(p_smem_offset_r[mma_kv], p_frag);

#pragma unroll
      for (uint32_t mma_d = 0; mma_d < NUM_MMA_D_CKV / 2; ++mma_d) {
        uint32_t v_frag[2];
        ckv_smem.load_64b_trans_fp8(v_smem_offset_r[mma_kv][mma_d], v_frag);
        mma::mma_sync_m16n16k32_row_col_f8f8f32<typename KTraits::DTypeKV>(o_frag[mma_d], p_frag,
                                                                           v_frag);
      }
    }
  }
}

}  // namespace mla

}  // namespace flashinfer

#endif  // FLASHINFER_MLA_FP8_FA2_UTILS_CUH_