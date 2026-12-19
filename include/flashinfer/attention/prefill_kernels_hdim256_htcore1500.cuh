/*
 * Copyright (c) 2025 Mars Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
 */
#ifndef FLASHINFER_PREFILL_KERNELS_HDIM256_HTCORE1500_CUH_
#define FLASHINFER_PREFILL_KERNELS_HDIM256_HTCORE1500_CUH_

#include <type_traits>

#include "prefill_utils.cuh"
namespace flashinfer {
namespace detail {
namespace prefill_hdim256 {

// The launch entry selects this implementation by head dimension alone.
// Keep the original four-part load schedule where its producer layout applies.
template <typename KTraits>
constexpr bool use_sliced_kv =
    KTraits::CTA_TILE_KV == 64 &&
    KTraits::NUM_MMA_KV * KTraits::K_THR_LAYOUT_COL / 4 / KTraits::NUM_WARPS_Q == 2 &&
    KTraits::NUM_MMA_KV * KTraits::V_THR_LAYOUT_COL / 4 / KTraits::NUM_WARPS_Q == 2;

template <bool produce_v, typename KTraits>
__device__ __forceinline__ void produce_kv_slice(
    smem_t<KTraits::SWIZZLE_MODE_KV> smem, uint32_t smem_offset,
    const paged_kv_t<typename KTraits::DTypeKV, typename KTraits::IdType>& paged_kv,
    uint32_t kv_idx_base, const size_t* offsets, uint32_t kv_len, uint32_t part) {
  using DType = typename KTraits::DTypeKV;
  constexpr uint32_t THR_ROW = produce_v ? KTraits::V_THR_LAYOUT_ROW : KTraits::K_THR_LAYOUT_ROW;
  constexpr uint32_t THR_COL = produce_v ? KTraits::V_THR_LAYOUT_COL : KTraits::K_THR_LAYOUT_COL;
  constexpr uint32_t STRIDE = produce_v ? KTraits::UPCAST_STRIDE_V : KTraits::UPCAST_STRIDE_K;
  constexpr uint32_t NUM_MMA_D = produce_v ? KTraits::NUM_MMA_D_VO : KTraits::NUM_MMA_D_QK;
  constexpr uint32_t row_step = KTraits::NUM_WARPS * THR_ROW;
  static_assert(KTraits::SWIZZLE_MODE_KV == SwizzleMode::k128B);
  constexpr uint32_t columns_per_part = NUM_MMA_D / (8 / sizeof(DType)) / 2;
  static_assert(columns_per_part == 1 || columns_per_part == 2);
  static_assert(KTraits::NUM_MMA_KV * THR_COL / 4 / KTraits::NUM_WARPS_Q == 2);
  const uint32_t row = part / 2, column = (part % 2) * columns_per_part;
  const uint32_t kv_idx =
      kv_idx_base + get_warp_idx<KTraits>() * THR_ROW + threadIdx.x / THR_COL + row * row_step;
  auto* gptr = (produce_v ? paged_kv.v_data : paged_kv.k_data) + offsets[row] +
               column * THR_COL * upcast_size<DType>();
  uint32_t destination = smem_offset + row * row_step * STRIDE + column * 64;
#pragma unroll
  for (uint32_t col = 0; col < columns_per_part; ++col) {
    smem.template load_128b_async<false>(destination, gptr, kv_idx < kv_len);
    destination += 64;
    gptr += THR_COL * upcast_size<DType>();
  }
}

// FP16/BF16 QK load/compute order:
// Before: load the current K fragment -> its MMA -> load the next fragment.
// After: prime fragments 0..4; at i, load i+5 before issuing MMA for fragment i.
// Six slots hold six 128-bit K register fragments, not six BSM tile buffers.
// Here the callback distributes V loads across QK. FP8 enqueues V first, then
// reuses shared QK.
template <typename KTraits, typename Prefetch>
__device__ __forceinline__ void compute_qk(
    uint32_t (*q_frag)[KTraits::NUM_MMA_D_QK / 2][4], smem_t<KTraits::SWIZZLE_MODE_KV>* k_smem,
    uint32_t* k_smem_offset_r, typename KTraits::DTypeQKAccum (*s_frag)[KTraits::NUM_MMA_KV][4],
    Prefetch prefetch) {
  if constexpr (KTraits::USE_DEQUANT_ON_THE_FLY) {
#pragma unroll
    for (uint32_t part = 0; part < 4; ++part) prefetch(part);

    flashinfer::compute_qk<KTraits>(q_frag, k_smem, k_smem_offset_r, s_frag);

  } else {
    static_assert(KTraits::LDG_BSM && !KTraits::USE_DEQUANT_ON_THE_FLY);
    static_assert(std::is_same_v<typename KTraits::DTypeQKAccum, float>);
    constexpr uint32_t UPCAST_STRIDE_K = KTraits::UPCAST_STRIDE_K;

    static_assert(KTraits::SWIZZLE_MODE_KV == SwizzleMode::k128B);
    constexpr uint32_t kFragmentsPerSlice = KTraits::NUM_MMA_KV;
    constexpr uint32_t kFragments = KTraits::NUM_MMA_D_QK / 2 * kFragmentsPerSlice;
    constexpr uint32_t kRowStep = 16 * UPCAST_STRIDE_K;
    constexpr uint32_t kColumnStep = 64;
    alignas(16) uint32_t k_frag[6][4];

    auto load_fragment = [&](uint32_t idx) {
      const uint32_t slice = idx / kFragmentsPerSlice;
      const uint32_t offset = k_smem_offset_r[slice % 2] + (slice / 2) * kColumnStep +
                              (idx % kFragmentsPerSlice) * kRowStep;
      k_smem->load_128b(offset, k_frag[idx % 6]);
    };

    load_fragment(0);
    load_fragment(1);
    load_fragment(2);
    load_fragment(3);
    load_fragment(4);
#pragma unroll
    for (uint32_t idx = 0; idx < kFragments; ++idx) {
      if (idx % (kFragments / 4) == 0) {
        prefetch(idx / (kFragments / 4));
      }
      // Carry lookahead loads across the QK head-dimension slices.
      if (idx + 5 < kFragments) {
        load_fragment(idx + 5);
      }
#pragma unroll
      for (uint32_t mma_q = 0; mma_q < KTraits::NUM_MMA_Q; ++mma_q) {
        auto* score = s_frag[mma_q][idx % kFragmentsPerSlice];
        auto* q = q_frag[mma_q][idx / kFragmentsPerSlice];
        auto* k = k_frag[idx % 6];
        mma::mma_sync_m16n16k16_row_col_f16f16f32<typename KTraits::DTypeQ>(score, q, k);
        mma::mma_sync_m16n16k16_row_col_f16f16f32<typename KTraits::DTypeQ>(score, q + 2, k + 2);
      }
    }
  }
}

// FP16/BF16 PV order:
// Before: exp(all S) -> convert all P -> PV over all KV fragments.
// After:  [exp(S_j) -> convert P_j -> PV_j], with next-K loads between work.
// This shortens the exp-only phase while later score fragments remain in FP32.
// FP8 keeps bulk score preparation followed by the original shared FP8 PV.
template <typename KTraits, typename Prefetch>
__device__ __forceinline__ void compute_pv(
    smem_t<KTraits::SWIZZLE_MODE_KV>* v_smem, uint32_t* v_smem_offset_r,
    typename KTraits::DTypeQKAccum (*s_frag)[KTraits::NUM_MMA_KV][4],
    float (*o_frag)[KTraits::NUM_MMA_D_VO][4], float* d, const float* running_max, float sm_scale,
    Prefetch prefetch) {
  if constexpr (KTraits::USE_DEQUANT_ON_THE_FLY) {
    if constexpr (KTraits::AttentionVariant::use_softmax) {
#pragma unroll
      for (uint32_t mma_q = 0; mma_q < KTraits::NUM_MMA_Q; ++mma_q) {
#pragma unroll
        for (uint32_t mma_kv = 0; mma_kv < KTraits::NUM_MMA_KV; ++mma_kv) {
          scale_exp_scores(s_frag[mma_q][mma_kv], sm_scale, -(running_max[mma_q] * sm_scale));
        }
      }
    }
#pragma unroll
    for (uint32_t part = 0; part < 4; ++part) prefetch(part);

    flashinfer::compute_sfm_v<KTraits>(v_smem, v_smem_offset_r, s_frag, o_frag, d);

  } else {
    static_assert(KTraits::LDS_TRANS && KTraits::LDG_BSM && !KTraits::USE_DEQUANT_ON_THE_FLY);

    static_assert(std::is_same_v<typename KTraits::DTypeQKAccum, float>);
    constexpr uint32_t UPCAST_STRIDE_V_64B = KTraits::UPCAST_STRIDE_V_64B;

    typename KTraits::DTypeQ s_frag_f16[KTraits::NUM_MMA_Q][KTraits::NUM_MMA_KV][4];
    if constexpr (!KTraits::AttentionVariant::use_softmax) {
#pragma unroll
      for (uint32_t mma_q = 0; mma_q < KTraits::NUM_MMA_Q; ++mma_q) {
#pragma unroll
        for (uint32_t mma_kv = 0; mma_kv < KTraits::NUM_MMA_KV; ++mma_kv) {
          vec_cast<typename KTraits::DTypeQ, float>::template cast<4>(s_frag_f16[mma_q][mma_kv],
                                                                      s_frag[mma_q][mma_kv]);
        }
      }
    }

    {  // for w600 prefill
#pragma unroll
      for (uint32_t mma_kv = 0; mma_kv < KTraits::NUM_MMA_KV; ++mma_kv) {
        if constexpr (KTraits::NUM_MMA_KV != 1) prefetch(mma_kv);
        if constexpr (KTraits::AttentionVariant::use_softmax) {
          // Make this KV fragment ready for PV while later scores stay in FP32.
#pragma unroll
          for (uint32_t mma_q = 0; mma_q < KTraits::NUM_MMA_Q; ++mma_q) {
            const float m_scale = -(running_max[mma_q] * sm_scale);
            auto* score = s_frag[mma_q][mma_kv];
            scale_exp_scores(score, sm_scale, m_scale);
            vec_cast<typename KTraits::DTypeQ, float>::template cast<4>(s_frag_f16[mma_q][mma_kv],
                                                                        score);
          }
        }
#pragma unroll
        for (uint32_t mma_d = 0; mma_d < KTraits::NUM_MMA_D_VO / 4; ++mma_d) {
          if constexpr (KTraits::NUM_MMA_KV == 1) prefetch(mma_d);
#pragma unroll
          for (uint32_t i = 0; i < 4; ++i) {
            uint32_t b_frag[2];
            v_smem->load_64b_trans(v_smem_offset_r[i], b_frag);
#pragma unroll
            for (uint32_t mma_q = 0; mma_q < KTraits::NUM_MMA_Q; ++mma_q) {
              mma::mma_sync_m16n16k16_row_col_f16f16f32<typename KTraits::DTypeQ>(
                  o_frag[mma_q][mma_d * 4 + i], (uint32_t*)s_frag_f16[mma_q][mma_kv], b_frag);
            }
            v_smem_offset_r[i] += 128;
          }
        }
        if constexpr (KTraits::AttentionVariant::use_softmax) {
#pragma unroll
          for (uint32_t mma_q = 0; mma_q < KTraits::NUM_MMA_Q; ++mma_q) {
            mma::m16k16_rowsum_f16f16f32(&d[mma_q], s_frag_f16[mma_q][mma_kv]);
          }
        }

#pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
          v_smem_offset_r[i] =
              v_smem->template advance_offset_by_row<16, UPCAST_STRIDE_V_64B>(v_smem_offset_r[i]) -
              32 * KTraits::NUM_MMA_D_VO;
        }
      }

#pragma unroll
      for (uint32_t i = 0; i < 4; ++i) {
        v_smem_offset_r[i] -= 16 * KTraits::NUM_MMA_KV * UPCAST_STRIDE_V_64B;
      }
    }
  }
}
}  // namespace prefill_hdim256
}  // namespace detail

// Head-dimension-256 paged prefill, including short Q tiles and FP8 KV.
//
// Steady-state pipeline comparison (logical stages, not cycle-accurate timing):
// Before, generic paged prefill (K_i/V_i already enqueued):
//   QK_i -> transform/mask -> row_max -> rescale O/D -> exp(all S_i)
//   -> wait V_i + CTA sync -> enqueue K_next -> PV_i
//   -> CTA sync -> enqueue V_next.
// After, streamed FP16/BF16 path:
//   QK_i [lookahead K LDS/MMA + enqueue V_i parts]
//   -> transform/mask -> CTA sync (K scratch reuse) -> shared row_max
//   -> rescale O/D -> wait V_i + CTA sync
//   -> [exp(S_j) -> cast P_j -> PV_j, interleaved with K_next loads]
//   -> CTA sync.
// FP8 uses the same outer ownership/synchronization sequence, but retains bulk
// exp and the shared FP8 QK/PV helpers rather than the six-slot/streamed compute.
// Final iteration has no next-K prefetch; its V wait precedes the scratch CTA
// barrier. In the steady-state loop the later V wait still needs its own CTA
// barrier: the earlier scratch barrier cannot establish cross-wave V visibility.
// Helper consolidation only shares implementations; these optimized stages and
// synchronization points are the same as before consolidation.
template <typename KTraits, typename Params, bool SINGLE_TOKEN_PAGE = false,
          bool HEAD_ADJACENT_GRID = false>
__device__ __forceinline__ void batch_prefill_with_paged_kv_cache_kernel_hdim256_xc1500(
    const Params params) {
  using DTypeQ = typename Params::DTypeQ;
  using DTypeKV = typename Params::DTypeKV;
  using DTypeO = typename Params::DTypeO;
  using IdType = typename Params::IdType;
  using DTypeQKAccum = typename KTraits::DTypeQKAccum;
  using AttentionVariant = typename KTraits::AttentionVariant;
  static_assert(KTraits::HEAD_DIM_QK == 256 && KTraits::HEAD_DIM_VO == 256);
  constexpr bool USE_SLIDING_WINDOW = false;
  constexpr bool SKIP_RESCALE = KTraits::MASK_MODE == MaskMode::kNone;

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
  // Only the single-token specialization needs a mutable descriptor copy.
  // Keep the generic path bound to the read-only kernel parameters.
  using PagedKV = paged_kv_t<DTypeKV, IdType>;
  std::conditional_t<SINGLE_TOKEN_PAGE, PagedKV, const PagedKV&> paged_kv = params.paged_kv;
  if constexpr (SINGLE_TOKEN_PAGE) {
    // Expose the page size to the compiler so both divmod and entry-stride
    // arithmetic disappear from the KV loop. All physical strides stay intact.
    paged_kv.page_size.d = 1;
  }
  const bool partition_kv = params.partition_kv;
  const uint_fastdiv& group_size = params.group_size;

  static_assert(sizeof(DTypeQ) == 2);
  const uint32_t kv_chunk_size = *(params.kv_chunk_size_ptr);

  const uint32_t lane_idx = threadIdx.x, warp_idx = get_warp_idx<KTraits>();
  uint32_t bx = blockIdx.x, kv_head_idx = blockIdx.z;
  if constexpr (HEAD_ADJACENT_GRID) {
    // Preserve the logical tile/head pair, including split-KV and padded tiles.
    const uint64_t linear_block = uint64_t(blockIdx.z) * gridDim.x + blockIdx.x;
    bx = linear_block / gridDim.z;
    kv_head_idx = linear_block % gridDim.z;
  }
  if (block_valid_mask && !block_valid_mask[bx]) {
    return;
  }
  const uint32_t num_kv_heads = gridDim.z, num_qo_heads = num_kv_heads * group_size;
  const uint32_t request_idx = request_indices[bx], qo_tile_idx = qo_tile_indices[bx],
                 kv_tile_idx = kv_tile_indices[bx];
  extern __shared__ uint8_t smem[];
  auto& smem_storage = reinterpret_cast<typename KTraits::SharedStorage&>(smem);
  AttentionVariant variant(params, /*batch_idx=*/request_idx, smem);
  const uint32_t qo_len = variant.qo_len, kv_len = variant.kv_len, window_left = [&]() {
    if constexpr (0) {
      return params.window_left >= 0 ? uint32_t(params.window_left) : kv_len;
    } else {
      return variant.window_left;
    }
  }();
  const uint32_t kv_len_safe = kv_len > 0 ? kv_len : 1;
  uint32_t chunk_start, chunk_end;
  if constexpr (USE_SLIDING_WINDOW) {
    const uint32_t kv_start_idx = sub_if_greater_or_zero(
        kv_len + (qo_tile_idx * CTA_TILE_Q) / group_size, qo_len + window_left);
    const uint32_t max_chunk_size = partition_kv ? kv_chunk_size : kv_len - kv_start_idx;
    chunk_start =
        partition_kv ? min(kv_tile_idx * max_chunk_size + kv_start_idx, kv_len) : kv_start_idx;
    chunk_end =
        partition_kv ? min((kv_tile_idx + 1) * max_chunk_size + kv_start_idx, kv_len) : kv_len;
  } else {
    // Preserve the pre-window arithmetic for full attention.
    const uint32_t max_chunk_size = partition_kv ? kv_chunk_size : kv_len;
    chunk_start = partition_kv ? kv_tile_idx * max_chunk_size : 0;
    chunk_end = partition_kv ? min((kv_tile_idx + 1) * max_chunk_size, kv_len) : kv_len;
  }
  const uint32_t chunk_size = chunk_end - chunk_start;

  const auto next_tile = [&](uint32_t iter) {
    return iter + 1;
  };
  const uint32_t qo_upper_bound = min(qo_len, ceil_div((qo_tile_idx + 1) * CTA_TILE_Q, group_size));

  uint32_t q_frag[NUM_MMA_Q][NUM_MMA_D_QK / 2][4];
  DTypeQKAccum s_frag[NUM_MMA_Q][NUM_MMA_KV][4];
  alignas(16) float o_frag[NUM_MMA_Q][NUM_MMA_D_VO][4];
  DTypeQKAccum m[NUM_MMA_Q];
  float d[NUM_MMA_Q];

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
  // K and V share the token-to-page mapping, but use distinct feature swizzles.
  uint32_t v_page_idx_storage[V_PAGE_LDG_COUNT];
  uint32_t v_entry_idx_storage[V_PAGE_LDG_COUNT];
  bool v_row_mask_storage[V_PAGE_LDG_COUNT];
  constexpr bool SHARE_INDICES = SINGLE_TOKEN_PAGE && K_THR_LAYOUT_ROW == V_THR_LAYOUT_ROW &&
                                 K_THR_LAYOUT_COL == V_THR_LAYOUT_COL;
  auto* v_page_idx = SHARE_INDICES ? k_page_idx : v_page_idx_storage;
  auto* v_entry_idx = SHARE_INDICES ? k_entry_idx : v_entry_idx_storage;
  auto* v_row_mask = SHARE_INDICES ? k_row_mask : v_row_mask_storage;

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
  if constexpr (!SHARE_INDICES) {
    page_load_v_indices<KTraits, MANUAL_ARRIVE>(v_page_idx, v_entry_idx, v_row_mask, paged_kv,
                                                packed_page_iter_base, last_indptr);
  }
  cp_async_arrive<0>();
  page_compute_k_offset<KTraits>(thr_local_k_offset, k_page_idx, k_entry_idx, k_row_mask, paged_kv,
                                 kv_head_idx);
  page_compute_v_offset<KTraits>(thr_local_v_offset, v_page_idx, v_entry_idx, v_row_mask, paged_kv,
                                 kv_head_idx);

  // k shares smem with q
  sync_threads();
  page_produce_kv<false, KTraits>(k_smem, &k_smem_offset_w, paged_kv, 0, thr_local_k_offset,
                                  chunk_size);

  const uint32_t num_iterations = [&]() {
    return ceil_div(
        (MASK_MODE == MaskMode::kCausal
              ? min(chunk_size,
                    sub_if_greater_or_zero(
                        kv_len - qo_len + ceil_div((qo_tile_idx + 1) * CTA_TILE_Q, group_size),
                        chunk_start))
              : chunk_size),
        CTA_TILE_KV);
  }();

  uint32_t window_iteration = 0;
  if constexpr (USE_SLIDING_WINDOW) {
    window_iteration = ceil_div(
        sub_if_greater_or_zero(kv_len + ceil_div((qo_tile_idx + 1) * CTA_TILE_Q, group_size),
                               qo_len + window_left + chunk_start),
        CTA_TILE_KV);
  }

  const uint32_t mask_iteration = [&]() {
    if constexpr (0) {
      return min(chunk_size, sub_if_greater_or_zero(
                                 kv_len + ceil_div(qo_tile_idx * CTA_TILE_Q, group_size) - qo_len,
                                 chunk_start)) /
             CTA_TILE_KV;
    } else {
      return (MASK_MODE == MaskMode::kCustom)
                 ? 0
                 : (MASK_MODE == MaskMode::kCausal
                        ? min(chunk_size,
                              sub_if_greater_or_zero(
                                  kv_len + (qo_tile_idx * CTA_TILE_Q) / group_size - qo_len,
                                  chunk_start))
                        : chunk_size) /
                       CTA_TILE_KV;
    }
  }();

#pragma unroll 1
  for (uint32_t iter = 0; next_tile(iter) < num_iterations; iter = next_tile(iter)) {
    clear<DTypeQKAccum, NUM_MMA_Q * NUM_MMA_KV * 4>(s_frag[0][0]);

    cp_async_bsm_wait<0>();
    if constexpr (SINGLE_TOKEN_PAGE) {
      packed_page_iter_base += (next_tile(iter) - iter) * CTA_TILE_KV;
      page_load_k_indices<KTraits, MANUAL_ARRIVE>(k_page_idx, k_entry_idx, k_row_mask, paged_kv,
                                                  packed_page_iter_base, last_indptr);
      if constexpr (!SHARE_INDICES) {
        page_load_v_indices<KTraits, MANUAL_ARRIVE>(v_page_idx, v_entry_idx, v_row_mask, paged_kv,
                                                    packed_page_iter_base, last_indptr);
      }
    }

    // compute attention score
    {
      auto prefetch_v = [&](uint32_t part) {
        if constexpr (detail::prefill_hdim256::use_sliced_kv<KTraits>) {
          detail::prefill_hdim256::produce_kv_slice<true, KTraits>(
              v_smem, v_smem_offset_w, paged_kv, iter * CTA_TILE_KV, thr_local_v_offset, chunk_size,
              part);
        } else if (part == 0) {
          page_produce_kv<true, KTraits>(v_smem, &v_smem_offset_w, paged_kv, iter * CTA_TILE_KV,
                                         thr_local_v_offset, chunk_size);
        }
      };
      detail::prefill_hdim256::compute_qk<KTraits>(q_frag, &k_smem, k_smem_offset_r, s_frag,
                                                   prefetch_v);
    }

    logits_transform<KTraits>(
        params, variant, /*batch_idx=*/request_idx, qo_packed_idx_base,
        chunk_start + (iter * NUM_WARPS_KV + get_warp_idx_kv<KTraits>()) * NUM_MMA_KV * 16, qo_len,
        kv_len, group_size, s_frag, kv_head_idx);

    // apply mask
    if (MASK_MODE == MaskMode::kCustom ||
               (iter >= mask_iteration || iter < window_iteration)) {
      logits_mask<KTraits>(
          params, variant, /*batch_idx=*/request_idx, qo_packed_idx_base,
          chunk_start + (iter * NUM_WARPS_KV + get_warp_idx_kv<KTraits>()) * NUM_MMA_KV * 16,
          qo_len, kv_len, chunk_end, group_size, s_frag, kv_head_idx);
    }

    if constexpr (!SINGLE_TOKEN_PAGE) {
      packed_page_iter_base += (next_tile(iter) - iter) * CTA_TILE_KV;
      page_load_k_indices<KTraits, MANUAL_ARRIVE>(k_page_idx, k_entry_idx, k_row_mask, paged_kv,
                                                  packed_page_iter_base, last_indptr);
      if constexpr (!SHARE_INDICES) {
        page_load_v_indices<KTraits, MANUAL_ARRIVE>(v_page_idx, v_entry_idx, v_row_mask, paged_kv,
                                                    packed_page_iter_base, last_indptr);
      }
    }
    // compute m,d states in online softmax
    {
      // QK has consumed K. Each wave borrows its own next-K producer region.
      sync_threads();
      auto* scratch =
          reinterpret_cast<volatile float*>(k_smem.base + k_smem_offset_w - threadIdx.x);
      DTypeQKAccum m_prev[NUM_MMA_Q];
      compute_m_max<KTraits, true>(s_frag, m, m_prev, scratch);
      update_do_and_exp<KTraits, false, SKIP_RESCALE>(variant, s_frag, o_frag, m, d, m_prev);
    }

    cp_async_arrive<0>();
    // PV reads V produced by all waves. The earlier row-max barrier precedes
    // this GVM wait, so it cannot guarantee cross-wave V visibility.
    sync_threads();

    page_compute_k_offset<KTraits>(thr_local_k_offset, k_page_idx, k_entry_idx, k_row_mask,
                                   paged_kv, kv_head_idx);

    page_compute_v_offset<KTraits>(thr_local_v_offset, v_page_idx, v_entry_idx, v_row_mask,
                                   paged_kv, kv_head_idx);

    // compute sfm*v
    {
      auto prefetch_k = [&](uint32_t part) {
        if constexpr (detail::prefill_hdim256::use_sliced_kv<KTraits>) {
          detail::prefill_hdim256::produce_kv_slice<false, KTraits>(
              k_smem, k_smem_offset_w, paged_kv, next_tile(iter) * CTA_TILE_KV, thr_local_k_offset,
              chunk_size, part);
        } else if (part == 0) {
          page_produce_kv<false, KTraits>(k_smem, &k_smem_offset_w, paged_kv,
                                          next_tile(iter) * CTA_TILE_KV, thr_local_k_offset,
                                          chunk_size);
        }
      };
      detail::prefill_hdim256::compute_pv<KTraits>(&v_smem, v_smem_offset_r, s_frag, o_frag, d, m,
                                                   variant.sm_scale_log2, prefetch_k);
    }

    block_sync();
  }

  if (num_iterations > 0) {
    const uint32_t final_iter = [&]() {
      return num_iterations - 1;
    }();
    clear<DTypeQKAccum, NUM_MMA_Q * NUM_MMA_KV * 4>(s_frag[0][0]);

    cp_async_bsm_wait<0>();

    // compute attention score
    {
      auto prefetch_v = [&](uint32_t part) {
        if constexpr (detail::prefill_hdim256::use_sliced_kv<KTraits>) {
          detail::prefill_hdim256::produce_kv_slice<true, KTraits>(
              v_smem, v_smem_offset_w, paged_kv, final_iter * CTA_TILE_KV, thr_local_v_offset,
              chunk_size, part);
        } else if (part == 0) {
          page_produce_kv<true, KTraits>(v_smem, &v_smem_offset_w, paged_kv,
                                         final_iter * CTA_TILE_KV, thr_local_v_offset, chunk_size);
        }
      };
      detail::prefill_hdim256::compute_qk<KTraits>(q_frag, &k_smem, k_smem_offset_r, s_frag,
                                                   prefetch_v);
    }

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
    {
      // QK has consumed K. Each wave borrows its own next-K producer region.
      cp_async_arrive<0>();
      sync_threads();
      auto* scratch =
          reinterpret_cast<volatile float*>(k_smem.base + k_smem_offset_w - threadIdx.x);
      DTypeQKAccum m_prev[NUM_MMA_Q];
      compute_m_max<KTraits, true>(s_frag, m, m_prev, scratch);
      update_do_and_exp<KTraits, false, SKIP_RESCALE>(variant, s_frag, o_frag, m, d, m_prev);
    }

    // compute sfm*v
    detail::prefill_hdim256::compute_pv<KTraits>(&v_smem, v_smem_offset_r, s_frag, o_frag, d, m,
                                                 variant.sm_scale_log2, [](uint32_t) {});
  }
  cp_async_bsm_wait<0>();
  sync_threads();

  finalize_m<KTraits>(variant, m);

  threadblock_sync_mdo_states<KTraits>(o_frag, &smem_storage, m, d, warp_idx, lane_idx);

  // normalize d
  normalize_d<KTraits>(o_frag, m, d);

  uint32_t num_kv_chunks;
  if constexpr (USE_SLIDING_WINDOW) {
    num_kv_chunks = ceil_div(
        min(kv_len_safe, window_left + (MASK_MODE == MaskMode::kCausal ? CTA_TILE_Q : qo_len)),
        kv_chunk_size);
  } else {
    num_kv_chunks = (kv_len_safe + kv_chunk_size - 1) / kv_chunk_size;
  }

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

#endif  // FLASHINFER_PREFILL_KERNELS_HDIM256_HTCORE1500_CUH_
