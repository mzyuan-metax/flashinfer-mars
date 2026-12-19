/*
 * Copyright (c) 2025 Mars Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
 */
#ifndef FLASHINFER_ATTENTION_PREFILL_SCHEDULER_POLICY_CUH_
#define FLASHINFER_ATTENTION_PREFILL_SCHEDULER_POLICY_CUH_

#include <cstdint>

namespace flashinfer {

struct PrefillSplitKVContext {
  int arch;
  uint32_t head_dim_vo;
  uint32_t cta_tile_q;
  uint32_t gqa_group_size;
  bool is_ragged;
};

struct PrefillSplitKVConfig {
  uint32_t min_kv_chunk_tokens;
};

constexpr PrefillSplitKVConfig SelectPrefillSplitKVConfig(const PrefillSplitKVContext& ctx) {
  // Match scheduling rules independently of the kernel policy. In particular,
  // this existing rule does not restrict QK head dimension or KV element type.
  // Small paged-query tiles allow finer KV partitions to fill the device.
  if (!ctx.is_ragged && ctx.arch == 1600 && ctx.head_dim_vo == 256 && ctx.cta_tile_q == 16 &&
      (ctx.gqa_group_size == 4 || ctx.gqa_group_size == 6)) {
    return {64};
  }
  return {128};
}

}  // namespace flashinfer

#endif  // FLASHINFER_ATTENTION_PREFILL_SCHEDULER_POLICY_CUH_
