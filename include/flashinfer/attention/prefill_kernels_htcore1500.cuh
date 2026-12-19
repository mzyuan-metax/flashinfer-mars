/*
 * Copyright (c) 2025 Mars Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
 */
#ifndef FLASHINFER_PREFILL_KERNELS_HTCORE1500_CUH_
#define FLASHINFER_PREFILL_KERNELS_HTCORE1500_CUH_

#include "prefill_utils.cuh"

namespace flashinfer {

template <typename KTraits, typename Params>
__device__ __forceinline__ void batch_prefill_with_ragged_kv_cache_kernel_xc1500(
    const Params params) {
  using DTypeQ = typename Params::DTypeQ;
  using DTypeKV = typename Params::DTypeKV;
  using DTypeO = typename Params::DTypeO;
  using IdType = typename Params::IdType;
  using DTypeQKAccum = typename KTraits::DTypeQKAccum;
  using AttentionVariant = typename KTraits::AttentionVariant;
  [[maybe_unused]] constexpr uint32_t NUM_MMA_Q = KTraits::NUM_MMA_Q;
  [[maybe_unused]] constexpr uint32_t NUM_MMA_KV = KTraits::NUM_MMA_KV;
  [[maybe_unused]] constexpr uint32_t NUM_MMA_D_QK = KTraits::NUM_MMA_D_QK;
  [[maybe_unused]] constexpr uint32_t NUM_MMA_D_VO = KTraits::NUM_MMA_D_VO;
  [[maybe_unused]] constexpr uint32_t HEAD_DIM_QK = KTraits::HEAD_DIM_QK;
  [[maybe_unused]] constexpr uint32_t HEAD_DIM_VO = KTraits::HEAD_DIM_VO;
  [[maybe_unused]] constexpr uint32_t UPCAST_STRIDE_Q = KTraits::UPCAST_STRIDE_Q;
  [[maybe_unused]] constexpr uint32_t UPCAST_STRIDE_K = KTraits::UPCAST_STRIDE_K;
  [[maybe_unused]] constexpr uint32_t UPCAST_STRIDE_V = KTraits::UPCAST_STRIDE_V;
  [[maybe_unused]] constexpr uint32_t UPCAST_STRIDE_V_64B = KTraits::UPCAST_STRIDE_V_64B;
  [[maybe_unused]] constexpr uint32_t UPCAST_STRIDE_O = KTraits::UPCAST_STRIDE_O;
  [[maybe_unused]] constexpr uint32_t CTA_TILE_Q = KTraits::CTA_TILE_Q;
  [[maybe_unused]] constexpr uint32_t CTA_TILE_KV = KTraits::CTA_TILE_KV;
  [[maybe_unused]] constexpr uint32_t NUM_WARPS_Q = KTraits::NUM_WARPS_Q;
  [[maybe_unused]] constexpr uint32_t NUM_WARPS_KV = KTraits::NUM_WARPS_KV;
  [[maybe_unused]] constexpr uint32_t NUM_WARPS = KTraits::NUM_WARPS;
  [[maybe_unused]] constexpr SwizzleMode SWIZZLE_MODE_Q = KTraits::SWIZZLE_MODE_Q;
  [[maybe_unused]] constexpr SwizzleMode SWIZZLE_MODE_KV = KTraits::SWIZZLE_MODE_KV;
  [[maybe_unused]] constexpr uint32_t K_THR_LAYOUT_ROW = KTraits::K_THR_LAYOUT_ROW;
  [[maybe_unused]] constexpr uint32_t K_THR_LAYOUT_COL = KTraits::K_THR_LAYOUT_COL;
  [[maybe_unused]] constexpr uint32_t V_THR_LAYOUT_ROW = KTraits::V_THR_LAYOUT_ROW;
  [[maybe_unused]] constexpr uint32_t V_THR_LAYOUT_COL = KTraits::V_THR_LAYOUT_COL;
  [[maybe_unused]] constexpr MaskMode MASK_MODE = KTraits::MASK_MODE;
  [[maybe_unused]] constexpr bool SWAP_GRID = KTraits::SWAP_GRID;

  DTypeQ* q = params.q;
  IdType* request_indices = params.request_indices;
  IdType* qo_tile_indices = params.qo_tile_indices;
  IdType* kv_tile_indices = params.kv_tile_indices;
  IdType* q_indptr = params.q_indptr;
  IdType* kv_indptr = params.kv_indptr;
  DTypeKV* k = params.k;
  DTypeKV* v = params.v;
  IdType* o_indptr = params.o_indptr;
  DTypeO* o = params.o;
  float* lse = params.lse;
  bool* block_valid_mask = params.block_valid_mask;
  const bool partition_kv = params.partition_kv;
  const uint32_t q_stride_n = params.q_stride_n;
  const uint32_t q_stride_h = params.q_stride_h;
  const uint32_t k_stride_n = params.k_stride_n;
  const uint32_t k_stride_h = params.k_stride_h;
  const uint32_t v_stride_n = params.v_stride_n;
  const uint32_t v_stride_h = params.v_stride_h;
  const int32_t maybe_window_left = params.window_left;
  const uint_fastdiv& group_size = params.group_size;

  static_assert(sizeof(DTypeQ) == 2);
  const uint32_t kv_chunk_size = *(params.kv_chunk_size_ptr);
  const uint32_t lane_idx = threadIdx.x, warp_idx = get_warp_idx<KTraits>();
  uint32_t bx, num_kv_heads, kv_head_idx;
  if constexpr (SWAP_GRID) {
    bx = gridDim.z - blockIdx.z - 1;
    num_kv_heads = gridDim.x;
    kv_head_idx = blockIdx.x;
  } else {
    bx = blockIdx.x;
    num_kv_heads = gridDim.z;
    kv_head_idx = blockIdx.z;
  }

  if (block_valid_mask && !block_valid_mask[bx]) {
    return;
  }

  const uint32_t num_qo_heads = group_size * num_kv_heads;
  const uint32_t request_idx = request_indices[bx], qo_tile_idx = qo_tile_indices[bx],
                 kv_tile_idx = kv_tile_indices[bx];
  extern __shared__ uint8_t smem[];
  auto& smem_storage = reinterpret_cast<typename KTraits::SharedStorage&>(smem);
  AttentionVariant variant(params, /*batch_idx=*/request_idx, smem);
  const uint32_t qo_len = variant.qo_len, kv_len = variant.kv_len,
                 window_left = variant.window_left;
  const uint32_t kv_len_safe = kv_len > 0 ? kv_len : 1;
  const uint32_t max_chunk_size = partition_kv ? kv_chunk_size : kv_len;
  const uint32_t chunk_start = partition_kv ? kv_tile_idx * max_chunk_size : 0;
  const uint32_t chunk_end =
      partition_kv ? min((kv_tile_idx + 1) * max_chunk_size, kv_len) : kv_len;
  const uint32_t chunk_size = chunk_end - chunk_start;
  const uint32_t qo_upper_bound = min(qo_len, ceil_div((qo_tile_idx + 1) * CTA_TILE_Q, group_size));

  uint32_t q_frag[NUM_MMA_Q][NUM_MMA_D_QK / 2][4];
  DTypeQKAccum s_frag[NUM_MMA_Q][NUM_MMA_KV][4];
  alignas(16) float o_frag[NUM_MMA_Q][NUM_MMA_D_VO][4];
  DTypeQKAccum m[NUM_MMA_Q];
  DTypeQKAccum m_prev[NUM_MMA_Q];
  float d[NUM_MMA_Q];

  init_states<KTraits>(variant, o_frag, m, d);

  const uint32_t qo_packed_idx_base =
      (qo_tile_idx * NUM_WARPS_Q + get_warp_idx_q<KTraits>()) * NUM_MMA_Q * 16;
  smem_t<SWIZZLE_MODE_Q> qo_smem(smem_storage.q_smem);
  const uint32_t o_stride_n = num_qo_heads * HEAD_DIM_VO, o_stride_h = HEAD_DIM_VO;

  DTypeQ* q_ptr_base =
      q + q_indptr[request_idx] * q_stride_n + kv_head_idx * group_size * q_stride_h;

  DTypeO* o_ptr_base = partition_kv ? o + (o_indptr[request_idx] + kv_tile_idx) * o_stride_n +
                                          (kv_head_idx * group_size) * o_stride_h
                                    : o + o_indptr[request_idx] * o_stride_n +
                                          (kv_head_idx * group_size) * o_stride_h;

  uint32_t q_smem_offset_r[2];
#pragma unroll
  for (uint32_t i = 0; i < 2; i++) {
    const uint32_t q_smem_col =
        KTraits::USE_DEQUANT_ON_THE_FLY ? (lane_idx / 16) * 2 + i : i * 4 + lane_idx / 16;
    q_smem_offset_r[i] = qo_smem.template get_swizzle_offset(
        (get_warp_idx_q<KTraits>() * NUM_MMA_Q * 2 + lane_idx % 16 / 8) * 8 * UPCAST_STRIDE_Q,
        lane_idx % 8, q_smem_col);
  }

  load_q_global_smem<KTraits, /*LDGBSM*/ true>(qo_packed_idx_base, qo_upper_bound, q_ptr_base,
                                               q_stride_n, q_stride_h, group_size, &qo_smem);
  cp_async_bsm_wait<0>();
  load_q_smem_reg<KTraits, true>(&qo_smem, q_smem_offset_r, q_frag);

  const uint32_t num_iterations = ceil_div(
      (MASK_MODE == MaskMode::kCausal
           ? min(chunk_size,
                 sub_if_greater_or_zero(
                     kv_len - qo_len + ((qo_tile_idx + 1) * CTA_TILE_Q) / group_size, chunk_start))
           : chunk_size),
      CTA_TILE_KV);

  const uint32_t window_iteration =
      ceil_div(sub_if_greater_or_zero(kv_len + (qo_tile_idx + 1) * CTA_TILE_Q / group_size,
                                      qo_len + window_left + chunk_start),
               CTA_TILE_KV);

  const uint32_t mask_iteration =
      (MASK_MODE == MaskMode::kCausal
           ? min(chunk_size,
                 sub_if_greater_or_zero(kv_len + (qo_tile_idx * CTA_TILE_Q) / group_size - qo_len,
                                        chunk_start))
           : chunk_size) /
      CTA_TILE_KV;

  smem_t<SWIZZLE_MODE_KV> k_smem(smem_storage.k_smem), v_smem(smem_storage.v_smem);

  uint32_t k_smem_offset_r[2];
#pragma unroll
  for (uint32_t i = 0; i < 2; i++) {
    k_smem_offset_r[i] = k_smem.template get_swizzle_offset(
        (get_warp_idx_kv<KTraits>() * NUM_MMA_KV * 16 + (lane_idx % 16 / 8) * 8) * UPCAST_STRIDE_K,
        lane_idx % 8, i * 4 + lane_idx / 16);
  }

  uint32_t k_smem_offset_w = warp_idx * K_THR_LAYOUT_ROW * UPCAST_STRIDE_K + lane_idx;
  uint32_t v_smem_offset_w = warp_idx * V_THR_LAYOUT_ROW * UPCAST_STRIDE_V + lane_idx;

  uint32_t v_smem_offset_r[4];
#pragma unroll
  for (uint32_t j = 0; j < 4; ++j) {
    v_smem_offset_r[j] = v_smem.template get_swizzle_offset_64b<true>(
                             (get_warp_idx_kv<KTraits>() * NUM_MMA_KV * 16 + (lane_idx / 32) * 8) *
                                 UPCAST_STRIDE_V_64B,
                             lane_idx / 4 % 8, j) +
                         lane_idx % 4;
  }

  uint32_t k_gmem_offset_r =
      cp_async::get_permuted_offset(lane_idx / 8, lane_idx % 8) * upcast_size<DTypeKV>();

  DTypeKV* k_ptr = k +
                   (kv_indptr[request_idx] + chunk_start + warp_idx * K_THR_LAYOUT_ROW +
                    lane_idx / K_THR_LAYOUT_COL) *
                       k_stride_n +
                   kv_head_idx * k_stride_h + k_gmem_offset_r;

  uint32_t v_gmem_offset_r =
      (cp_async::get_permuted_offset<4>(lane_idx / 8, lane_idx % 8 / 2) + lane_idx % 2) *
      upcast_size<DTypeKV>();
  DTypeKV* v_ptr = v +
                   (kv_indptr[request_idx] + chunk_start + warp_idx * V_THR_LAYOUT_ROW +
                    lane_idx / V_THR_LAYOUT_COL) *
                       v_stride_n +
                   kv_head_idx * v_stride_h + v_gmem_offset_r;

  sync_threads();

  // the number of ldg_bsm insts
  constexpr int NUM_GROUP_K =
      CTA_TILE_KV / K_THR_LAYOUT_ROW / NUM_WARPS * (NUM_MMA_D_QK / (8 / sizeof(DTypeKV)));
  constexpr int NUM_GROUP_V =
      CTA_TILE_KV / K_THR_LAYOUT_ROW / NUM_WARPS * (NUM_MMA_D_VO / (8 / sizeof(DTypeKV)));

  if constexpr (HEAD_DIM_QK != HEAD_DIM_VO) {
    produce_kv<false, KTraits>(k_smem, &k_smem_offset_w, &k_ptr, k_stride_n, 0, chunk_size);

    produce_kv<true, KTraits>(v_smem, &v_smem_offset_w, &v_ptr, v_stride_n, 0, chunk_size);

#pragma unroll 1
    for (uint32_t iter = 0; iter < num_iterations; ++iter) {
      clear<DTypeQKAccum, NUM_MMA_Q * NUM_MMA_KV * 4>(s_frag[0][0]);

      cp_async_bsm_wait<NUM_GROUP_V>();

      // compute attention score
      compute_qk<KTraits>(q_frag, &k_smem, k_smem_offset_r, s_frag);

      logits_transform<KTraits>(
          params, variant, /*batch_idx=*/request_idx, qo_packed_idx_base,
          chunk_start + (iter * NUM_WARPS_KV + get_warp_idx_kv<KTraits>()) * NUM_MMA_KV * 16,
          qo_len, kv_len, group_size, s_frag, kv_head_idx);

      // apply mask
      if (MASK_MODE == MaskMode::kCustom || (iter >= mask_iteration || iter < window_iteration)) {
        logits_mask<KTraits>(
            params, variant, /*batch_idx=*/request_idx, qo_packed_idx_base,
            chunk_start + (iter * NUM_WARPS_KV + get_warp_idx_kv<KTraits>()) * NUM_MMA_KV * 16,
            qo_len, kv_len, chunk_end, group_size, s_frag, kv_head_idx);
      }

      // compute m,d states in online softmax
      update_mdo_states<KTraits>(variant, s_frag, o_frag, m, d);

      cp_async_bsm_wait<0>();

      produce_kv<false, KTraits>(k_smem, &k_smem_offset_w, &k_ptr, k_stride_n,
                                 (iter + 1) * CTA_TILE_KV, chunk_size);

      // compute sfm*v
      compute_sfm_v<KTraits>(&v_smem, v_smem_offset_r, s_frag, o_frag, d);

      block_sync();

      produce_kv<true, KTraits>(v_smem, &v_smem_offset_w, &v_ptr, v_stride_n,
                                (iter + 1) * CTA_TILE_KV, chunk_size);
    }
  } else {
    produce_kv<false, KTraits>(k_smem, &k_smem_offset_w, &k_ptr, k_stride_n, 0, chunk_size);

#pragma unroll 1
    for (uint32_t iter = 0; iter < mask_iteration; ++iter) {
      clear<DTypeQKAccum, NUM_MMA_Q * NUM_MMA_KV * 4>(s_frag[0][0]);

      cp_async_bsm_wait<0>();

      produce_kv<true, KTraits>(v_smem, &v_smem_offset_w, &v_ptr, v_stride_n, iter * CTA_TILE_KV,
                                chunk_size);

      // compute attention score
      compute_qk<KTraits, true>(q_frag, &k_smem, k_smem_offset_r, s_frag);

      logits_transform<KTraits>(
          params, variant, /*batch_idx=*/request_idx, qo_packed_idx_base,
          chunk_start + (iter * NUM_WARPS_KV + get_warp_idx_kv<KTraits>()) * NUM_MMA_KV * 16,
          qo_len, kv_len, group_size, s_frag, kv_head_idx);

      compute_m_max<KTraits>(s_frag, m, m_prev);

      cp_async_bsm_wait<0>();

      update_do_and_exp<KTraits>(variant, s_frag, o_frag, m, d, m_prev);

      produce_kv<false, KTraits>(k_smem, &k_smem_offset_w, &k_ptr, k_stride_n,
                                 (iter + 1) * CTA_TILE_KV, chunk_size);

      // compute sfm*v
      compute_sfm_v<KTraits>(&v_smem, v_smem_offset_r, s_frag, o_frag, d);
    }

#pragma unroll 1
    for (uint32_t iter = mask_iteration; iter < num_iterations; ++iter) {
      clear<DTypeQKAccum, NUM_MMA_Q * NUM_MMA_KV * 4>(s_frag[0][0]);

      cp_async_bsm_wait<0>();

      produce_kv<true, KTraits>(v_smem, &v_smem_offset_w, &v_ptr, v_stride_n, iter * CTA_TILE_KV,
                                chunk_size);

      // compute attention score
      compute_qk<KTraits, true>(q_frag, &k_smem, k_smem_offset_r, s_frag);

      logits_transform<KTraits>(
          params, variant, /*batch_idx=*/request_idx, qo_packed_idx_base,
          chunk_start + (iter * NUM_WARPS_KV + get_warp_idx_kv<KTraits>()) * NUM_MMA_KV * 16,
          qo_len, kv_len, group_size, s_frag, kv_head_idx);

      // apply mask
      logits_mask<KTraits>(
          params, variant, /*batch_idx=*/request_idx, qo_packed_idx_base,
          chunk_start + (iter * NUM_WARPS_KV + get_warp_idx_kv<KTraits>()) * NUM_MMA_KV * 16,
          qo_len, kv_len, chunk_end, group_size, s_frag, kv_head_idx);

      compute_m_max<KTraits>(s_frag, m, m_prev);

      cp_async_bsm_wait<0>();

      update_do_and_exp<KTraits>(variant, s_frag, o_frag, m, d, m_prev);

      produce_kv<false, KTraits>(k_smem, &k_smem_offset_w, &k_ptr, k_stride_n,
                                 (iter + 1) * CTA_TILE_KV, chunk_size);

      // compute sfm*v
      compute_sfm_v<KTraits>(&v_smem, v_smem_offset_r, s_frag, o_frag, d);
    }
  }

  cp_async_bsm_wait<0>();

  finalize_m<KTraits>(variant, m);

  // threadblock synchronization
  threadblock_sync_mdo_states<KTraits>(o_frag, &smem_storage, m, d, warp_idx, lane_idx);

  // normalize d
  normalize_d<KTraits>(o_frag, m, d);

  const uint32_t num_kv_chunks = (kv_len_safe + kv_chunk_size - 1) / kv_chunk_size;

  // write back
  write_o_reg_gmem<KTraits>(o_frag, &qo_smem, o_ptr_base, qo_packed_idx_base, qo_len,
                            /*o_stride_n=*/
                            partition_kv ? num_kv_chunks * o_stride_n : o_stride_n,
                            /*o_stride_h=*/o_stride_h, group_size);

  // write lse
  if constexpr (AttentionVariant::use_softmax) {
    if (lse != nullptr) {
      if (get_warp_idx_kv<KTraits>() == 0) {
#pragma unroll
        for (uint32_t mma_q = 0; mma_q < NUM_MMA_Q; ++mma_q) {
          uint32_t q, r;
          group_size.divmod(qo_packed_idx_base + lane_idx % 16 + mma_q * 16, q, r);
          const uint32_t qo_head_idx = kv_head_idx * group_size + r;
          const uint32_t qo_idx = q;
          if (qo_idx < qo_len) {
            if (partition_kv) {
              lse[(o_indptr[request_idx] + qo_idx * num_kv_chunks + kv_tile_idx) * num_qo_heads +
                  qo_head_idx] = math::ptx_log2(d[mma_q]) + float(m[mma_q]);
            } else {
              lse[(o_indptr[request_idx] + qo_idx) * num_qo_heads + qo_head_idx] =
                  math::ptx_log2(d[mma_q]) + float(m[mma_q]);
            }
          }
        }
      }
    }
  }
}

template <typename KTraits, typename Params>
__device__ __forceinline__ void batch_prefill_with_paged_kv_cache_kernel_xc1500(
    const Params params) {
  using DTypeQ = typename Params::DTypeQ;
  using DTypeKV = typename Params::DTypeKV;
  using DTypeO = typename Params::DTypeO;
  using IdType = typename Params::IdType;
  using DTypeQKAccum = typename KTraits::DTypeQKAccum;
  using AttentionVariant = typename KTraits::AttentionVariant;
  [[maybe_unused]] constexpr uint32_t NUM_MMA_Q = KTraits::NUM_MMA_Q;
  [[maybe_unused]] constexpr uint32_t NUM_MMA_KV = KTraits::NUM_MMA_KV;
  [[maybe_unused]] constexpr uint32_t NUM_MMA_D_QK = KTraits::NUM_MMA_D_QK;
  [[maybe_unused]] constexpr uint32_t NUM_MMA_D_VO = KTraits::NUM_MMA_D_VO;
  [[maybe_unused]] constexpr uint32_t HEAD_DIM_QK = KTraits::HEAD_DIM_QK;
  [[maybe_unused]] constexpr uint32_t HEAD_DIM_VO = KTraits::HEAD_DIM_VO;
  [[maybe_unused]] constexpr uint32_t UPCAST_STRIDE_Q = KTraits::UPCAST_STRIDE_Q;
  [[maybe_unused]] constexpr uint32_t UPCAST_STRIDE_K = KTraits::UPCAST_STRIDE_K;
  [[maybe_unused]] constexpr uint32_t UPCAST_STRIDE_V = KTraits::UPCAST_STRIDE_V;
  [[maybe_unused]] constexpr uint32_t UPCAST_STRIDE_V_64B = KTraits::UPCAST_STRIDE_V_64B;
  [[maybe_unused]] constexpr uint32_t UPCAST_STRIDE_O = KTraits::UPCAST_STRIDE_O;
  [[maybe_unused]] constexpr uint32_t NUM_WARPS_Q = KTraits::NUM_WARPS_Q;
  [[maybe_unused]] constexpr uint32_t NUM_WARPS_KV = KTraits::NUM_WARPS_KV;
  [[maybe_unused]] constexpr SwizzleMode SWIZZLE_MODE_Q = KTraits::SWIZZLE_MODE_Q;
  [[maybe_unused]] constexpr SwizzleMode SWIZZLE_MODE_KV = KTraits::SWIZZLE_MODE_KV;
  [[maybe_unused]] constexpr uint32_t CTA_TILE_Q = KTraits::CTA_TILE_Q;
  [[maybe_unused]] constexpr uint32_t CTA_TILE_KV = KTraits::CTA_TILE_KV;
  [[maybe_unused]] constexpr uint32_t K_THR_LAYOUT_ROW = KTraits::K_THR_LAYOUT_ROW;
  [[maybe_unused]] constexpr uint32_t K_THR_LAYOUT_COL = KTraits::K_THR_LAYOUT_COL;
  [[maybe_unused]] constexpr uint32_t V_THR_LAYOUT_ROW = KTraits::V_THR_LAYOUT_ROW;
  [[maybe_unused]] constexpr uint32_t V_THR_LAYOUT_COL = KTraits::V_THR_LAYOUT_COL;
  [[maybe_unused]] constexpr MaskMode MASK_MODE = KTraits::MASK_MODE;

  IdType* request_indices = params.request_indices;
  IdType* qo_tile_indices = params.qo_tile_indices;
  IdType* kv_tile_indices = params.kv_tile_indices;
  DTypeQ* q = params.q;
  IdType* q_indptr = params.q_indptr;
  IdType* o_indptr = params.o_indptr;
  DTypeO* o = params.o;
  float* lse = params.lse;
  bool* block_valid_mask = params.block_valid_mask;
  const paged_kv_t<DTypeKV, IdType>& paged_kv = params.paged_kv;
  const bool partition_kv = params.partition_kv;
  const int32_t maybe_window_left = params.window_left;
  const uint_fastdiv& group_size = params.group_size;

  static_assert(sizeof(DTypeQ) == 2);
  const uint32_t kv_chunk_size = *(params.kv_chunk_size_ptr);

  const uint32_t bx = blockIdx.x, lane_idx = threadIdx.x, warp_idx = get_warp_idx<KTraits>(),
                 kv_head_idx = blockIdx.z;
  if (block_valid_mask && !block_valid_mask[bx]) {
    return;
  }
  const uint32_t num_kv_heads = gridDim.z, num_qo_heads = num_kv_heads * group_size;
  const uint32_t request_idx = request_indices[bx], qo_tile_idx = qo_tile_indices[bx],
                 kv_tile_idx = kv_tile_indices[bx];
  extern __shared__ uint8_t smem[];
  auto& smem_storage = reinterpret_cast<typename KTraits::SharedStorage&>(smem);
  AttentionVariant variant(params, /*batch_idx=*/request_idx, smem);
  const uint32_t qo_len = variant.qo_len, kv_len = variant.kv_len,
                 window_left = variant.window_left;
  const uint32_t kv_len_safe = kv_len > 0 ? kv_len : 1;
  const uint32_t max_chunk_size = partition_kv ? kv_chunk_size : kv_len;
  const uint32_t chunk_start = partition_kv ? kv_tile_idx * max_chunk_size : 0;
  const uint32_t chunk_end =
      partition_kv ? min((kv_tile_idx + 1) * max_chunk_size, kv_len) : kv_len;
  const uint32_t chunk_size = chunk_end - chunk_start;
  const uint32_t qo_upper_bound = min(qo_len, ceil_div((qo_tile_idx + 1) * CTA_TILE_Q, group_size));

  uint32_t q_frag[NUM_MMA_Q][NUM_MMA_D_QK / 2][4];
  DTypeQKAccum s_frag[NUM_MMA_Q][NUM_MMA_KV][4];
  alignas(16) float o_frag[NUM_MMA_Q][NUM_MMA_D_VO][4];
  DTypeQKAccum m[NUM_MMA_Q];
  float d[NUM_MMA_Q];
  float rope_freq[NUM_MMA_D_QK / 2][4];

  init_states<KTraits>(variant, o_frag, m, d);

  const uint32_t qo_packed_idx_base =
      (qo_tile_idx * NUM_WARPS_Q + get_warp_idx_q<KTraits>()) * NUM_MMA_Q * 16;
  const uint32_t q_stride_n = params.q_stride_n, q_stride_h = params.q_stride_h;
  smem_t<SWIZZLE_MODE_Q> qo_smem(smem_storage.q_smem);
  const uint32_t o_stride_n = num_qo_heads * HEAD_DIM_VO, o_stride_h = HEAD_DIM_VO;
  DTypeQ* q_ptr_base =
      q + q_indptr[request_idx] * q_stride_n + (kv_head_idx * group_size) * q_stride_h;
  DTypeO* o_ptr_base = partition_kv ? o + (o_indptr[request_idx] + kv_tile_idx) * o_stride_n +
                                          (kv_head_idx * group_size) * o_stride_h
                                    : o + o_indptr[request_idx] * o_stride_n +
                                          (kv_head_idx * group_size) * o_stride_h;

  if constexpr (KTraits::USE_DEQUANT_ON_THE_FLY) {
    uint32_t q_smem_offset_r[2];
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
      q_smem_offset_r[i] = qo_smem.template get_swizzle_offset(
          (get_warp_idx_q<KTraits>() * NUM_MMA_Q * 2 + lane_idx % 16 / 8) * 8 * UPCAST_STRIDE_Q,
          lane_idx % 8, (lane_idx / 16) * 2 + i);
    }
    load_q_global_smem<KTraits, /*LDGBSM*/ true>(qo_packed_idx_base, qo_upper_bound, q_ptr_base,
                                                 q_stride_n, q_stride_h, group_size, &qo_smem);
    cp_async_bsm_wait<0>();
    load_q_smem_reg<KTraits, true>(&qo_smem, q_smem_offset_r, q_frag);
  } else {
    uint32_t q_smem_offset_r = qo_smem.template get_permuted_offset<UPCAST_STRIDE_Q>(
        get_warp_idx_q<KTraits>() * NUM_MMA_Q * 16 + lane_idx % 16, lane_idx / 16);
    load_q_global_smem<KTraits, false>(qo_packed_idx_base, qo_upper_bound, q_ptr_base, q_stride_n,
                                       q_stride_h, group_size, &qo_smem);
    sync_threads();
    load_q_smem_reg<KTraits>(&qo_smem, &q_smem_offset_r, q_frag);
  }

  smem_t<SWIZZLE_MODE_KV> k_smem(smem_storage.k_smem), v_smem(smem_storage.v_smem);
  constexpr uint32_t K_PAGE_LDG_COUNT = NUM_MMA_KV * K_THR_LAYOUT_COL / 4 / NUM_WARPS_Q;
  constexpr uint32_t V_PAGE_LDG_COUNT = NUM_MMA_KV * V_THR_LAYOUT_COL / 4 / NUM_WARPS_Q;
  size_t thr_local_k_offset[K_PAGE_LDG_COUNT];
  size_t thr_local_v_offset[V_PAGE_LDG_COUNT];
  uint32_t k_page_idx[K_PAGE_LDG_COUNT];
  uint32_t k_entry_idx[K_PAGE_LDG_COUNT];
  bool k_row_mask[K_PAGE_LDG_COUNT];
  uint32_t v_page_idx[V_PAGE_LDG_COUNT];
  uint32_t v_entry_idx[V_PAGE_LDG_COUNT];
  bool v_row_mask[V_PAGE_LDG_COUNT];

  uint32_t k_smem_offset_r[2];
#pragma unroll
  for (uint32_t i = 0; i < 2; i++) {
    k_smem_offset_r[i] = k_smem.template get_swizzle_offset(
        (get_warp_idx_kv<KTraits>() * NUM_MMA_KV * 16 + (lane_idx % 16 / 8) * 8) * UPCAST_STRIDE_K,
        lane_idx % 8, i * 4 + lane_idx / 16);
  }

  uint32_t k_smem_offset_w = warp_idx * K_THR_LAYOUT_ROW * UPCAST_STRIDE_K + lane_idx;
  uint32_t v_smem_offset_w = warp_idx * V_THR_LAYOUT_ROW * UPCAST_STRIDE_V + lane_idx;

  uint32_t v_smem_offset_r[4];
#pragma unroll
  for (uint32_t j = 0; j < 4; ++j) {
    v_smem_offset_r[j] = v_smem.template get_swizzle_offset_64b<true>(
                             (get_warp_idx_kv<KTraits>() * NUM_MMA_KV * 16 + (lane_idx / 32) * 8) *
                                 UPCAST_STRIDE_V_64B,
                             lane_idx / 4 % 8, j) +
                         lane_idx % 4;
  }

  const IdType last_indptr = paged_kv.indptr[paged_kv.batch_size];
  constexpr bool MANUAL_ARRIVE = true;

  uint32_t packed_page_iter_base = paged_kv.indptr[request_idx] * paged_kv.page_size + chunk_start;
  page_load_k_indices<KTraits, MANUAL_ARRIVE>(k_page_idx, k_entry_idx, k_row_mask, paged_kv,
                                              packed_page_iter_base, last_indptr);
  page_load_v_indices<KTraits, MANUAL_ARRIVE>(v_page_idx, v_entry_idx, v_row_mask, paged_kv,
                                              packed_page_iter_base, last_indptr);
  cp_async_arrive<0>();
  page_compute_k_offset<KTraits>(thr_local_k_offset, k_page_idx, k_entry_idx, k_row_mask, paged_kv,
                                 kv_head_idx);
  page_compute_v_offset<KTraits>(thr_local_v_offset, v_page_idx, v_entry_idx, v_row_mask, paged_kv,
                                 kv_head_idx);

  // k shares smem with q
  sync_threads();
  page_produce_kv<false, KTraits>(k_smem, &k_smem_offset_w, paged_kv, 0, thr_local_k_offset,
                                  chunk_size);
  page_produce_kv<true, KTraits>(v_smem, &v_smem_offset_w, paged_kv, 0, thr_local_v_offset,
                                 chunk_size);

  constexpr int NUM_GROUP_K =
      CTA_TILE_KV / K_THR_LAYOUT_ROW / KTraits::NUM_WARPS * (NUM_MMA_D_QK / (8 / sizeof(DTypeKV)));
  constexpr int NUM_GROUP_V =
      CTA_TILE_KV / K_THR_LAYOUT_ROW / KTraits::NUM_WARPS * (NUM_MMA_D_VO / (8 / sizeof(DTypeKV)));

  const uint32_t num_iterations = ceil_div(
      (MASK_MODE == MaskMode::kCausal
           ? min(chunk_size,
                 sub_if_greater_or_zero(
                     kv_len - qo_len + ceil_div((qo_tile_idx + 1) * CTA_TILE_Q, group_size),
                     chunk_start))
           : chunk_size),
      CTA_TILE_KV);

  const uint32_t window_iteration =
      ceil_div(sub_if_greater_or_zero(kv_len + ceil_div((qo_tile_idx + 1) * CTA_TILE_Q, group_size),
                                      qo_len + window_left + chunk_start),
               CTA_TILE_KV);

  const uint32_t mask_iteration =
      (MASK_MODE == MaskMode::kCausal
           ? min(chunk_size,
                 sub_if_greater_or_zero(kv_len + (qo_tile_idx * CTA_TILE_Q) / group_size - qo_len,
                                        chunk_start))
           : chunk_size) /
      CTA_TILE_KV;

#pragma unroll 1
  for (uint32_t iter = 0; iter + 1 < num_iterations; ++iter) {
    clear<DTypeQKAccum, NUM_MMA_Q * NUM_MMA_KV * 4>(s_frag[0][0]);

    cp_async_bsm_wait<NUM_GROUP_V>();

    // compute attention score
    compute_qk<KTraits>(q_frag, &k_smem, k_smem_offset_r, s_frag);

    logits_transform<KTraits>(
        params, variant, /*batch_idx=*/request_idx, qo_packed_idx_base,
        chunk_start + (iter * NUM_WARPS_KV + get_warp_idx_kv<KTraits>()) * NUM_MMA_KV * 16, qo_len,
        kv_len, group_size, s_frag, kv_head_idx);

    // apply mask
    if (MASK_MODE == MaskMode::kCustom || (iter >= mask_iteration || iter < window_iteration)) {
      logits_mask<KTraits>(
          params, variant, /*batch_idx=*/request_idx, qo_packed_idx_base,
          chunk_start + (iter * NUM_WARPS_KV + get_warp_idx_kv<KTraits>()) * NUM_MMA_KV * 16,
          qo_len, kv_len, chunk_end, group_size, s_frag, kv_head_idx);
    }

    packed_page_iter_base += CTA_TILE_KV;
    page_load_k_indices<KTraits, MANUAL_ARRIVE>(k_page_idx, k_entry_idx, k_row_mask, paged_kv,
                                                packed_page_iter_base, last_indptr);
    page_load_v_indices<KTraits, MANUAL_ARRIVE>(v_page_idx, v_entry_idx, v_row_mask, paged_kv,
                                                packed_page_iter_base, last_indptr);

    // compute m,d states in online softmax
    update_mdo_states<KTraits>(variant, s_frag, o_frag, m, d);

    cp_async_arrive<0>();

    sync_threads();

    page_compute_k_offset<KTraits>(thr_local_k_offset, k_page_idx, k_entry_idx, k_row_mask,
                                   paged_kv, kv_head_idx);
    page_produce_kv<false, KTraits>(k_smem, &k_smem_offset_w, paged_kv, (iter + 1) * CTA_TILE_KV,
                                    thr_local_k_offset, chunk_size);
    page_compute_v_offset<KTraits>(thr_local_v_offset, v_page_idx, v_entry_idx, v_row_mask,
                                   paged_kv, kv_head_idx);

    // compute sfm*v
    compute_sfm_v<KTraits>(&v_smem, v_smem_offset_r, s_frag, o_frag, d);

    block_sync();
    page_produce_kv<true, KTraits>(v_smem, &v_smem_offset_w, paged_kv, (iter + 1) * CTA_TILE_KV,
                                   thr_local_v_offset, chunk_size);
  }

  if (num_iterations > 0) {
    const uint32_t final_iter = num_iterations - 1;
    clear<DTypeQKAccum, NUM_MMA_Q * NUM_MMA_KV * 4>(s_frag[0][0]);

    cp_async_bsm_wait<NUM_GROUP_V>();

    // compute attention score
    compute_qk<KTraits>(q_frag, &k_smem, k_smem_offset_r, s_frag);

    logits_transform<KTraits>(
        params, variant, /*batch_idx=*/request_idx, qo_packed_idx_base,
        chunk_start + (final_iter * NUM_WARPS_KV + get_warp_idx_kv<KTraits>()) * NUM_MMA_KV * 16,
        qo_len, kv_len, group_size, s_frag, kv_head_idx);

    // apply mask
    if (MASK_MODE == MaskMode::kCustom ||
        (final_iter >= mask_iteration || final_iter < window_iteration)) {
      logits_mask<KTraits>(
          params, variant, /*batch_idx=*/request_idx, qo_packed_idx_base,
          chunk_start + (final_iter * NUM_WARPS_KV + get_warp_idx_kv<KTraits>()) * NUM_MMA_KV * 16,
          qo_len, kv_len, chunk_end, group_size, s_frag, kv_head_idx);
    }

    // compute m,d states in online softmax
    update_mdo_states<KTraits>(variant, s_frag, o_frag, m, d);

    cp_async_bsm_wait<0>();

    // compute sfm*v
    compute_sfm_v<KTraits>(&v_smem, v_smem_offset_r, s_frag, o_frag, d);
  }
  cp_async_bsm_wait<0>();
  sync_threads();

  finalize_m<KTraits>(variant, m);

  threadblock_sync_mdo_states<KTraits>(o_frag, &smem_storage, m, d, warp_idx, lane_idx);

  // normalize d
  normalize_d<KTraits>(o_frag, m, d);

  const uint32_t num_kv_chunks = (kv_len_safe + kv_chunk_size - 1) / kv_chunk_size;

  // write_back
  write_o_reg_gmem<KTraits>(o_frag, &qo_smem, o_ptr_base, qo_packed_idx_base, qo_len,
                            /*o_stride_n=*/
                            partition_kv ? num_kv_chunks * o_stride_n : o_stride_n,
                            /*o_stride_h=*/o_stride_h, group_size);

  // write lse
  if constexpr (variant.use_softmax) {
    if (lse != nullptr) {
      if (get_warp_idx_kv<KTraits>() == 0) {
#pragma unroll
        for (uint32_t mma_q = 0; mma_q < NUM_MMA_Q; ++mma_q) {
          uint32_t q, r;
          group_size.divmod(qo_packed_idx_base + lane_idx % 16 + mma_q * 16, q, r);
          const uint32_t qo_head_idx = kv_head_idx * group_size + r;
          const uint32_t qo_idx = q;
          if (qo_idx < qo_upper_bound) {
            if (partition_kv) {
              lse[(o_indptr[request_idx] + qo_idx * num_kv_chunks + kv_tile_idx) * num_qo_heads +
                  qo_head_idx] = math::ptx_log2(d[mma_q]) + float(m[mma_q]);
            } else {
              lse[(o_indptr[request_idx] + qo_idx) * num_qo_heads + qo_head_idx] =
                  math::ptx_log2(d[mma_q]) + float(m[mma_q]);
            }
          }
        }
      }
    }
  }
}

}  // namespace flashinfer

#endif  // FLASHINFER_PREFILL_KERNELS_XC1500_CUH_
