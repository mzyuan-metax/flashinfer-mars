/*
 * Copyright (c) 2025 Mars Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
 */
#ifndef FLASHINFER_MLA_FP8_FA2_CUH_
#define FLASHINFER_MLA_FP8_FA2_CUH_

#include "mla_kernels_htcore1600.cuh"

namespace flashinfer {

namespace mla {

template <typename KTraits, typename Params>
__global__ __launch_bounds__(KTraits::NUM_THREADS) void BatchMLAPagedAttentionKernelFP8(
    const Params params) {
#if (__HPCC_ARCH__ == 1600)
  batch_mla_paged_attention_kernel_xc1600_fp8<KTraits, Params>(params);
#else
  FLASHINFER_RUNTIME_ASSERT("Unsupported HPCC architecture");
#endif
}

#define DISPATCH_SMEM_CONFIG(smem_limit_per_sm, NUM_STAGES, CTA_TILE_KV, QK_SHARD, LDS_TRANS, ...) \
  if (smem_limit_per_sm >= 128 * 1024) {                                                           \
    constexpr uint32_t NUM_STAGES = 2;                                                             \
    constexpr uint32_t CTA_TILE_KV = 64;                                                           \
    constexpr bool QK_SHARD = true;                                                                \
    constexpr bool LDS_TRANS = true;                                                               \
    __VA_ARGS__;                                                                                   \
  } else {                                                                                         \
    std::ostringstream err;                                                                        \
    err << "Unsupported shared memory size: " << smem_limit_per_sm;                                \
    FLASHINFER_ERROR(err.str());                                                                   \
    return cudaErrorNotSupported;                                                                  \
  }

template <MaskMode MASK_MODE, uint32_t HEAD_DIM_CKV, uint32_t HEAD_DIM_KPE, uint32_t CTA_TILE_Q,
          typename Params>
cudaError_t BatchMLAPagedAttentionFP8(Params params, uint32_t num_blks_x, uint32_t num_blks_y,
                                      cudaStream_t stream) {
  using DTypeQ = typename Params::DTypeQ;
  using DTypeKV = typename Params::DTypeKV;
  using DTypeO = typename Params::DTypeO;
  using IdType = typename Params::IdType;
  if (MASK_MODE == MaskMode::kCustom) {
    return cudaErrorNotSupported;
  }
  constexpr bool CAUSAL = MASK_MODE == MaskMode::kCausal;

  dim3 nblks(num_blks_x, num_blks_y);
  dim3 nthrs(64, CTA_TILE_Q / 16, 2);
  // get GPU shared memory size
  int device;
  int smem_limit_per_sm;
  cudaGetDevice(&device);
  cudaDeviceGetAttribute(&smem_limit_per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, device);

  DISPATCH_SMEM_CONFIG(smem_limit_per_sm, NUM_STAGES, CTA_TILE_KV, QK_SHARD, LDS_TRANS, {
    using KTraits = KernelTraits<CAUSAL, NUM_STAGES, QK_SHARD, HEAD_DIM_CKV, HEAD_DIM_KPE,
                                 CTA_TILE_Q, CTA_TILE_KV, DTypeQ, DTypeKV, DTypeO, IdType>;
    size_t smem_size = sizeof(typename KTraits::SharedStorage);
    auto kernel = BatchMLAPagedAttentionKernelFP8<KTraits, Params>;
    void* args[] = {(void*)&params};

    FLASHINFER_CUDA_CALL(
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
    FLASHINFER_CUDA_CALL(
        cudaLaunchCooperativeKernel((void*)kernel, nblks, nthrs, args, smem_size, stream));
  });

  return cudaSuccess;
}

}  // namespace mla

}  // namespace flashinfer

#endif  // FLASHINFER_MLA_FP8_FA2_CUH_
