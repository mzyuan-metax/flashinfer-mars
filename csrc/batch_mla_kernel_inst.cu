/*
 * Copyright (c) 2025 by FlashInfer team.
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
#include <flashinfer/attention/mla.cuh>

#include "batch_mla_config.inc"

namespace flashinfer {

namespace mla {

using Params = MLAParams<DTypeQ, DTypeKV, DTypeO, IdType>;

#define INSTANTIATE_BATCH_MLA(mask_mode, cta_tile_q)                                 \
  template cudaError_t                                                               \
  BatchMLAPagedAttention<mask_mode, HEAD_DIM_CKV, HEAD_DIM_KPE, cta_tile_q, Params>( \
      Params params, uint32_t num_blks_x, uint32_t num_blks_y, cudaStream_t stream)

#define INSTANTIATE_BATCH_MLA_FOR_TILE(cta_tile_q)      \
  INSTANTIATE_BATCH_MLA(MaskMode::kNone, cta_tile_q);   \
  INSTANTIATE_BATCH_MLA(MaskMode::kCausal, cta_tile_q); \
  INSTANTIATE_BATCH_MLA(MaskMode::kCustom, cta_tile_q)

INSTANTIATE_BATCH_MLA_FOR_TILE(16);
INSTANTIATE_BATCH_MLA_FOR_TILE(32);
INSTANTIATE_BATCH_MLA_FOR_TILE(64);

#undef INSTANTIATE_BATCH_MLA_FOR_TILE
#undef INSTANTIATE_BATCH_MLA

}  // namespace mla

}  // namespace flashinfer
