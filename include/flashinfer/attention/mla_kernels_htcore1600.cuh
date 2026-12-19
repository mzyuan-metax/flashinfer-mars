/*
 * Copyright (c) 2025 Mars Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
 */
#ifndef FLASHINFER_MLA_KERNELS_HTCORE1600_CUH_
#define FLASHINFER_MLA_KERNELS_HTCORE1600_CUH_

#include "mla_utils_base.cuh"

namespace flashinfer {

namespace mla {

// NOTE(zhiquan): When smem_size=128KB and NUM_SATGE=2, we only support a tile size of 64x32.
template <typename KTraits, typename Params>
__device__ __forceinline__ void batch_mla_paged_attention_kernel_xc1600_fp8(const Params params) {
  static_assert(KTraits::NUM_STAGES > 1);
  using DTypeQ = typename Params::DTypeQ;
  using DTypeKV = typename Params::DTypeKV;
  using DTypeO = typename Params::DTypeO;
  using IdType = typename Params::IdType;

  extern __shared__ __align__(alignof(typename KTraits::SharedStorage)) uint8_t smem[];
  auto& smem_storage = reinterpret_cast<typename KTraits::SharedStorage&>(smem);

  typename KTraits::AttentionVariant variant(params, blockIdx.y, smem);

  [[maybe_unused]] constexpr uint32_t NUM_MMA_KV = KTraits::NUM_MMA_KV;
  [[maybe_unused]] constexpr uint32_t NUM_MMA_KV_PER_WAVE = KTraits::NUM_MMA_KV_PER_WAVE;
  [[maybe_unused]] constexpr uint32_t NUM_MMA_Q_PER_WAVE = KTraits::NUM_MMA_Q_PER_WAVE;
  [[maybe_unused]] constexpr uint32_t NUM_MMA_D_CKV = KTraits::NUM_MMA_D_CKV;
  [[maybe_unused]] constexpr uint32_t NUM_MMA_D_KPE = KTraits::NUM_MMA_D_KPE;
  [[maybe_unused]] constexpr uint32_t CTA_TILE_Q = KTraits::CTA_TILE_Q;
  [[maybe_unused]] constexpr uint32_t CTA_TILE_KV = KTraits::CTA_TILE_KV;
  [[maybe_unused]] constexpr int32_t NUM_STAGES = KTraits::NUM_STAGES;
  [[maybe_unused]] constexpr bool CAUSAL = KTraits::CAUSAL;
  [[maybe_unused]] constexpr bool QK_SHARD = KTraits::QK_SHARD;

  DTypeQ* q_nope = params.q_nope;
  DTypeQ* q_pe = params.q_pe;
  DTypeKV* ckv = params.ckv;
  DTypeKV* kpe = params.kpe;
  IdType* kv_indices = params.kv_indices;
  DTypeO* partial_o = params.partial_o;
  float* partial_lse = params.partial_lse;
  DTypeO* final_o = params.final_o;
  float* final_lse = params.final_lse;
  IdType* work_indptr = params.work_indptr;

  float s_frag[NUM_MMA_KV_PER_WAVE][4];
  alignas(16) float o_frag[NUM_MMA_D_CKV / 2][4];
  float m[NUM_MMA_Q_PER_WAVE];
  float m_prev;
  float d[NUM_MMA_Q_PER_WAVE];

  const uint_fastdiv& num_heads = params.num_heads;
  const uint_fastdiv& block_size = params.block_size;
  const uint32_t q_nope_stride_n = params.q_nope_stride_n;
  const uint32_t q_nope_stride_h = params.q_nope_stride_h;
  const uint32_t q_pe_stride_n = params.q_pe_stride_n;
  const uint32_t q_pe_stride_h = params.q_pe_stride_h;
  const uint32_t ckv_stride_page = params.ckv_stride_page;
  const uint32_t ckv_stride_n = params.ckv_stride_n;
  const uint32_t kpe_stride_page = params.kpe_stride_page;
  const uint32_t kpe_stride_n = params.kpe_stride_n;
  const uint32_t o_stride_n = params.o_stride_n;
  const uint32_t o_stride_h = params.o_stride_h;
  const uint32_t cluster_tile_q = gridDim.x * CTA_TILE_Q;

#pragma unroll 1
  for (IdType work_idx = work_indptr[blockIdx.y]; work_idx < work_indptr[blockIdx.y + 1];
       ++work_idx) {
    uint32_t q_nope_frag[NUM_MMA_Q_PER_WAVE][NUM_MMA_D_CKV / 4][4];
    uint32_t q_rope_frag[NUM_MMA_Q_PER_WAVE][NUM_MMA_D_KPE / 2][2];

    const uint32_t q_indptr = params.q_indptr[work_idx];
    const uint32_t kv_indptr = params.kv_indptr[work_idx];
    const int32_t partial_indptr = params.partial_indptr[work_idx];
    const uint32_t q_len = params.q_len[work_idx];
    const uint32_t kv_len = params.kv_len[work_idx];
    const uint32_t packed_qo_start = params.q_start[work_idx];
    const uint32_t kv_start = params.kv_start[work_idx];
    const uint32_t kv_end = params.kv_end[work_idx];

    const uint32_t qo_packed_idx_base = packed_qo_start + blockIdx.x * CTA_TILE_Q;
    const uint32_t qo_upperbound = min(q_len, ceil_div(qo_packed_idx_base + CTA_TILE_Q, num_heads));
    const uint32_t warpgroup_idx = threadIdx.z;

    init_states_<KTraits>(o_frag, m, d);

    sync_threads();

    load_q<KTraits>(&smem_storage, q_nope + q_indptr * q_nope_stride_n,
                    q_pe + q_indptr * q_pe_stride_n, q_nope_stride_n, q_nope_stride_h,
                    q_pe_stride_n, q_pe_stride_h, qo_upperbound, qo_packed_idx_base,
                    params.num_heads);

    int kv_tile_idx =
        ceil_div(
            (CAUSAL ? min(kv_end, kv_len - q_len + (packed_qo_start + cluster_tile_q) / num_heads)
                    : kv_end),
            CTA_TILE_KV) -
        1 - (kv_start / CTA_TILE_KV);

    int mask_tile_idx =
        (CAUSAL ? min(kv_end, kv_len - q_len + packed_qo_start / num_heads) : kv_end) /
            CTA_TILE_KV -
        (kv_start / CTA_TILE_KV);

    uint32_t block_iter_base = kv_indptr * block_size + kv_start;
    // 0 <= kv_page_offset < page_size, so kv_page_offset always equals 0 when page_size = 1
    uint32_t ckv_gmem_offset_r[NUM_MMA_KV / 4][NUM_MMA_D_CKV / 8];
    uint32_t kpe_gmem_offset_r[NUM_MMA_KV / 4][NUM_MMA_D_KPE / 4];
    DTypeKV* ckv_base_ptr[NUM_MMA_KV / 4];
    DTypeKV* kpe_base_ptr[NUM_MMA_KV / 4];
    uint32_t k_smem_offset_r[NUM_MMA_D_CKV / 4][NUM_MMA_KV_PER_WAVE];
    uint32_t kpe_smem_offset_r[NUM_MMA_D_KPE / 2][NUM_MMA_KV_PER_WAVE];
    uint32_t v_smem_offset_r[NUM_MMA_KV / 2][NUM_MMA_D_CKV / 2];
    uint32_t p_smem_offset_r[NUM_MMA_KV / 2];

    get_ckv_fp8_gmem_offset<KTraits>(ckv_gmem_offset_r);
    get_kpe_fp8_gmem_offset<KTraits>(kpe_gmem_offset_r);
    get_p_fp8_smem_offset<KTraits>(&smem_storage, p_smem_offset_r);
    get_k_fp8_smem_offset<KTraits>(&smem_storage, k_smem_offset_r);
    get_kpe_fp8_smem_offset<KTraits>(&smem_storage, kpe_smem_offset_r);
    get_v_fp8_smem_offset<KTraits>(&smem_storage, v_smem_offset_r);

    // last kv tile, only last kv tile Is_even_MN should be false
    uint32_t packed_kv_bound = kv_indptr * block_size + kv_len;

    cp_async_bsm_wait<0>();
    load_q_smem_reg<KTraits>(&smem_storage, q_nope_frag, q_rope_frag);
    sync_threads();

    uint32_t kv_bound = kv_indptr + (kv_len + block_size - 1) / block_size;  // ceil_div

    uint32_t kv_page_idx;

    prefetch_kv_indices<KTraits, /*Is_even_MN=*/false>(
        ckv, kpe, block_iter_base + kv_tile_idx * CTA_TILE_KV, block_size, packed_kv_bound,
        kv_indices, ckv_base_ptr, kpe_base_ptr, ckv_stride_n, ckv_stride_page, kpe_stride_n,
        kpe_stride_page, &kv_page_idx);

    cp_async_arrive<0>();

    load_kv<KTraits, /*Is_even_MN=*/false>(
        &smem_storage, ckv_base_ptr, kpe_base_ptr, packed_kv_bound,
        block_iter_base + kv_tile_idx * CTA_TILE_KV, kv_tile_idx % NUM_STAGES, ckv_gmem_offset_r,
        kpe_gmem_offset_r, kv_page_idx, ckv_stride_page, kpe_stride_page);

    cp_async_bsm_wait<0>();

#pragma unroll
    for (int stage_idx = 1; stage_idx < NUM_STAGES; ++stage_idx) {
      if (kv_tile_idx - stage_idx >= 0) {
        prefetch_kv_indices<KTraits, /*Is_even_MN=*/true>(
            ckv, kpe, block_iter_base + (kv_tile_idx - stage_idx) * CTA_TILE_KV, block_size,
            packed_kv_bound, kv_indices, ckv_base_ptr, kpe_base_ptr, ckv_stride_n, ckv_stride_page,
            kpe_stride_n, kpe_stride_page, &kv_page_idx);

        cp_async_arrive<0>();

        load_kv<KTraits, /*Is_even_MN=*/true>(
            &smem_storage, ckv_base_ptr, kpe_base_ptr, packed_kv_bound,
            block_iter_base + (kv_tile_idx - stage_idx) * CTA_TILE_KV,
            (kv_tile_idx - stage_idx) % NUM_STAGES, ckv_gmem_offset_r, kpe_gmem_offset_r,
            kv_page_idx, ckv_stride_page, kpe_stride_page);
      }
    }

    // loop with mask
#pragma unroll 1
    for (; kv_tile_idx >= mask_tile_idx && kv_tile_idx > 0; --kv_tile_idx) {
      clear<float, 4 * NUM_MMA_KV_PER_WAVE>(s_frag[0]);

      compute_mla_qk<KTraits>(&smem_storage, kv_tile_idx % NUM_STAGES, q_nope_frag, q_rope_frag,
                              s_frag, k_smem_offset_r, kpe_smem_offset_r);

      logits_mask_<KTraits>(qo_packed_idx_base, kv_start + kv_tile_idx * CTA_TILE_KV, q_len, kv_len,
                            kv_end, num_heads, s_frag);

      // compute m,d states in online softmax
      update_mdo_states_<KTraits>(&smem_storage, kv_tile_idx % NUM_STAGES, variant, s_frag, o_frag,
                                  m, d, &m_prev);

      compute_p_fp8<KTraits>(&smem_storage, kv_tile_idx % NUM_STAGES, s_frag, d);

      if (kv_tile_idx - NUM_STAGES >= 0) {
        prefetch_kv_indices<KTraits, /*Is_even_MN=*/true>(
            ckv, kpe, block_iter_base + (kv_tile_idx - NUM_STAGES) * CTA_TILE_KV, block_size,
            packed_kv_bound, kv_indices, ckv_base_ptr, kpe_base_ptr, ckv_stride_n, ckv_stride_page,
            kpe_stride_n, kpe_stride_page, &kv_page_idx);
      }

      // compute sfm * v
      compute_mla_pv_fp8<KTraits>(&smem_storage, kv_tile_idx % NUM_STAGES, s_frag, d, o_frag,
                                  v_smem_offset_r, p_smem_offset_r);

      if (kv_tile_idx - NUM_STAGES >= 0) {
        cp_async_bsm_wait<0>();

        load_kv<KTraits, /*Is_even_MN=*/true>(
            &smem_storage, ckv_base_ptr, kpe_base_ptr, packed_kv_bound,
            block_iter_base + (kv_tile_idx - NUM_STAGES) * CTA_TILE_KV,
            (kv_tile_idx - NUM_STAGES) % NUM_STAGES, ckv_gmem_offset_r, kpe_gmem_offset_r,
            kv_page_idx, ckv_stride_page, kpe_stride_page);
      }
    }

    // loop without mask
#pragma unroll 1
    for (; kv_tile_idx + 1 > NUM_STAGES; --kv_tile_idx) {
      clear<float, 4 * NUM_MMA_KV_PER_WAVE>(s_frag[0]);

      compute_mla_qk<KTraits>(&smem_storage, kv_tile_idx % NUM_STAGES, q_nope_frag, q_rope_frag,
                              s_frag, k_smem_offset_r, kpe_smem_offset_r);

      // compute m,d states in online softmax
      update_mdo_states_<KTraits>(&smem_storage, kv_tile_idx % NUM_STAGES, variant, s_frag, o_frag,
                                  m, d, &m_prev);

      compute_p_fp8<KTraits>(&smem_storage, kv_tile_idx % NUM_STAGES, s_frag, d);

      prefetch_kv_indices<KTraits, /*Is_even_MN=*/true>(
          ckv, kpe, block_iter_base + (kv_tile_idx - NUM_STAGES) * CTA_TILE_KV, block_size,
          packed_kv_bound, kv_indices, ckv_base_ptr, kpe_base_ptr, ckv_stride_n, ckv_stride_page,
          kpe_stride_n, kpe_stride_page, &kv_page_idx);

      // compute sfm * v
      compute_mla_pv_fp8<KTraits>(&smem_storage, kv_tile_idx % NUM_STAGES, s_frag, d, o_frag,
                                  v_smem_offset_r, p_smem_offset_r);

      cp_async_bsm_wait<0>();

      load_kv<KTraits, /*Is_even_MN=*/true>(
          &smem_storage, ckv_base_ptr, kpe_base_ptr, packed_kv_bound,
          block_iter_base + (kv_tile_idx - NUM_STAGES) * CTA_TILE_KV,
          (kv_tile_idx - NUM_STAGES) % NUM_STAGES, ckv_gmem_offset_r, kpe_gmem_offset_r,
          kv_page_idx, ckv_stride_page, kpe_stride_page);
    }
    cp_async_bsm_wait<0>();

    // last tiles
    for (; kv_tile_idx >= 0; --kv_tile_idx) {
      clear<float, 4 * NUM_MMA_KV_PER_WAVE>(s_frag[0]);

      compute_mla_qk<KTraits>(&smem_storage, kv_tile_idx % NUM_STAGES, q_nope_frag, q_rope_frag,
                              s_frag, k_smem_offset_r, kpe_smem_offset_r);

      logits_mask_<KTraits>(qo_packed_idx_base, kv_start + kv_tile_idx * CTA_TILE_KV, q_len, kv_len,
                            kv_end, num_heads, s_frag);

      // compute m,d states in online softmax
      update_mdo_states_<KTraits>(&smem_storage, kv_tile_idx % NUM_STAGES, variant, s_frag, o_frag,
                                  m, d, &m_prev);

      compute_p_fp8<KTraits>(&smem_storage, kv_tile_idx % NUM_STAGES, s_frag, d);

      // compute sfm * v
      compute_mla_pv_fp8<KTraits>(&smem_storage, kv_tile_idx % NUM_STAGES, s_frag, d, o_frag,
                                  v_smem_offset_r, p_smem_offset_r);
    }

    sync_threads();

    // normalize and write back
    normalize_d_<KTraits>(&smem_storage, kv_tile_idx % NUM_STAGES, o_frag, m, d);

    finalize_m_<KTraits>(variant, m);

    write_o<KTraits>(
        &smem_storage, final_o + q_indptr * o_stride_n,
        final_lse ? final_lse + q_indptr * num_heads : nullptr,
        (partial_indptr == -1) ? nullptr : partial_o + partial_indptr * KTraits::HEAD_DIM_CKV,
        (partial_indptr == -1) ? nullptr : partial_lse + partial_indptr, o_frag, m, d, o_stride_n,
        o_stride_h, qo_upperbound, qo_packed_idx_base, num_heads);
  }

  auto grid = cg::this_grid();
  grid.sync();

  // the second stage, merge partial outputs
  DevicePersistentMergeStates<KTraits>(
      params.merge_packed_offset_start, params.merge_packed_offset_end,
      params.merge_partial_packed_offset_start, params.merge_partial_packed_offset_end,
      params.merge_partial_stride, partial_o, partial_lse, final_o, final_lse, o_stride_n,
      o_stride_h, num_heads);
}

}  // namespace mla

}  // namespace flashinfer

#endif  // FLASHINFER_MLA_KERNELS_HTCORE1600_CUH_
