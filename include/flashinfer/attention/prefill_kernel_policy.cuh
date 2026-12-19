/*
 * Copyright (c) 2025 Mars Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
 */
#ifndef FLASHINFER_ATTENTION_PREFILL_KERNEL_POLICY_CUH_
#define FLASHINFER_ATTENTION_PREFILL_KERNEL_POLICY_CUH_

#include <cstddef>
#include <cstdint>

#include "../exception.h"

namespace flashinfer {

// Only capture-invariant inputs belong here. KV lengths and split-KV decisions
// are owned by the scheduler and must not change a captured kernel specialization.
struct PagedPrefillKernelContext {
  int arch;
  uint32_t cta_tile_q;
  uint32_t head_dim_qk;
  uint32_t head_dim_vo;
  uint32_t gqa_group_size;
  size_t kv_element_size;
};

struct PagedPrefillMergeContext {
  int arch;
  uint32_t max_num_rows;
  uint32_t max_num_splits;
  uint32_t head_dim;
  size_t element_size;
};

constexpr bool UseDirectPagedPrefillMerge(const PagedPrefillMergeContext& ctx) {
  // The padded tile count is a capture-invariant upper bound on the number
  // of splits for one row, not a measure of active work. Keep larger merges
  // on the pipelined kernel, independently of the attention tile selection.
  return ctx.arch == 1600 && ctx.max_num_rows == 1 && ctx.max_num_splits > 0 &&
         ctx.max_num_splits <= 32 && ctx.head_dim == 256 && ctx.element_size == 2;
}

// IDs describe the compile-time (Q warps, KV warps, KV MMA tiles) tuple.
// Matching rules may reuse an existing configuration without adding a kernel.
enum class PagedPrefillKernelConfig {
  kQ4KV1MMA4,
  kQ4KV1MMA2,
  kQ1KV1MMA2,
  kQ1KV4MMA1,
  kQ1KV1MMA1,
  kUnsupported,
};

constexpr PagedPrefillKernelConfig SelectPagedPrefillKernelConfig(
    const PagedPrefillKernelContext& ctx) {
  if (ctx.cta_tile_q == 128) {
    return PagedPrefillKernelConfig::kQ4KV1MMA4;
  }

  // Keep workload-specific rules before the fallback for each Q tile.
  // This rule selects a 32-row KV tile and avoids the cross-warp reduction
  // for small Q tiles. Split-KV eligibility is intentionally independent.
  const bool use_small_kv_tile =
      ctx.arch == 1600 && ctx.head_dim_qk == 256 && ctx.head_dim_vo == 256 &&
      (ctx.gqa_group_size == 4 || ctx.gqa_group_size == 6) && ctx.kv_element_size == 2;
  if (ctx.cta_tile_q == 64) {
    return use_small_kv_tile ? PagedPrefillKernelConfig::kQ4KV1MMA2
                             : PagedPrefillKernelConfig::kQ4KV1MMA4;
  }
  if (ctx.cta_tile_q == 16) {
    if (use_small_kv_tile) {
      return PagedPrefillKernelConfig::kQ1KV1MMA2;
    }
    return ctx.arch >= 1500 ? PagedPrefillKernelConfig::kQ1KV4MMA1
                            : PagedPrefillKernelConfig::kQ1KV1MMA1;
  }
  return PagedPrefillKernelConfig::kUnsupported;
}

}  // namespace flashinfer

// Bind a selected ID to constexpr template arguments. Preserve the per-Q-tile
// instantiation sets: adding a matching rule does not instantiate other tuples.
#define DISPATCH_PAGED_PREFILL_KERNEL_CONFIG(CTA_TILE_Q, CONFIG, NUM_WARPS_Q, NUM_WARPS_KV, \
                                             NUM_MMA_KV, ...)                               \
  if constexpr (CTA_TILE_Q == 128) {                                                        \
    FLASHINFER_CHECK((CONFIG) == flashinfer::PagedPrefillKernelConfig::kQ4KV1MMA4,          \
                     "Unsupported paged prefill kernel configuration");                     \
    constexpr size_t NUM_WARPS_Q = 4;                                                       \
    constexpr size_t NUM_WARPS_KV = 1;                                                      \
    constexpr size_t NUM_MMA_KV = 4;                                                        \
    __VA_ARGS__                                                                             \
  } else if constexpr (CTA_TILE_Q == 64) {                                                  \
    constexpr size_t NUM_WARPS_Q = 4;                                                       \
    constexpr size_t NUM_WARPS_KV = 1;                                                      \
    if ((CONFIG) == flashinfer::PagedPrefillKernelConfig::kQ4KV1MMA2) {                     \
      constexpr size_t NUM_MMA_KV = 2;                                                      \
      __VA_ARGS__                                                                           \
    } else {                                                                                \
      FLASHINFER_CHECK((CONFIG) == flashinfer::PagedPrefillKernelConfig::kQ4KV1MMA4,        \
                       "Unsupported paged prefill kernel configuration");                   \
      constexpr size_t NUM_MMA_KV = 4;                                                      \
      __VA_ARGS__                                                                           \
    }                                                                                       \
  } else if constexpr (CTA_TILE_Q == 16) {                                                  \
    constexpr size_t NUM_WARPS_Q = 1;                                                       \
    if ((CONFIG) == flashinfer::PagedPrefillKernelConfig::kQ1KV1MMA2) {                     \
      constexpr size_t NUM_WARPS_KV = 1;                                                    \
      constexpr size_t NUM_MMA_KV = 2;                                                      \
      __VA_ARGS__                                                                           \
    } else if ((CONFIG) == flashinfer::PagedPrefillKernelConfig::kQ1KV4MMA1) {              \
      constexpr size_t NUM_WARPS_KV = 4;                                                    \
      constexpr size_t NUM_MMA_KV = 1;                                                      \
      __VA_ARGS__                                                                           \
    } else {                                                                                \
      FLASHINFER_CHECK((CONFIG) == flashinfer::PagedPrefillKernelConfig::kQ1KV1MMA1,        \
                       "Unsupported paged prefill kernel configuration");                   \
      constexpr size_t NUM_WARPS_KV = 1;                                                    \
      constexpr size_t NUM_MMA_KV = 1;                                                      \
      __VA_ARGS__                                                                           \
    }                                                                                       \
  }

#endif  // FLASHINFER_ATTENTION_PREFILL_KERNEL_POLICY_CUH_
