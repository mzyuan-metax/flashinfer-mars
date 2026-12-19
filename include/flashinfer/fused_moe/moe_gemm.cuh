/*
 * Copyright (c) 2025 Mars Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
 */
#pragma once

#include <hpcc_bfloat16.h>

#include <cassert>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "hctlassEx.h"

namespace flashinfer {
namespace fused_moe {

// Type Traits
template <typename T>
struct HctlassTypeTraits;

template <>
struct HctlassTypeTraits<int8_t> {
  static constexpr hctlassExDataType value = hctlassExDataType::HCTLASS_EX_DATATYPE_INT8;
};

template <>
struct HctlassTypeTraits<hpcc_bfloat16> {
  static constexpr hctlassExDataType value = hctlassExDataType::HCTLASS_EX_DATATYPE_BF16;
};

template <typename T>
constexpr hctlassExDataType get_hctlass_datatype() {
  return HctlassTypeTraits<T>::value;
}

// Valid Type Combinations
template <typename AType, typename BType, typename CType>
struct IsValidTypeCombo : std::false_type {};

template <>
struct IsValidTypeCombo<int8_t, int8_t, hpcc_bfloat16> : std::true_type {};

template <>
struct IsValidTypeCombo<hpcc_bfloat16, hpcc_bfloat16, hpcc_bfloat16> : std::true_type {};

template <typename AType, typename BType, typename CType>
inline constexpr bool is_valid_type_combo_v = IsValidTypeCombo<AType, BType, CType>::value;

// ============================================================================
// Shared Configuration
// ============================================================================

class SharedConfig {
 public:
  // basic config
  hctlassExHandle_t handle_;
  int num_experts_;
  int num_valid_tokens_;  // num_tokens * topk

  // Routing data（Host）
  const int32_t* topk_ids_;  // [num_tokens, topk]

  // runtime config
  bool mul_weight_;
  hctlassExDataType compute_type_;
  hctlassExEpilogueType epilogue_type_;
  hctlassExFuseMoeGemmAlgo_t algo_;
  hcStream_t stream_;

 public:
  SharedConfig(
      hctlassExHandle_t handle, int num_experts, int num_valid_tokens, const int32_t* topk_ids,
      hctlassExDataType compute_type = hctlassExDataType::HCTLASS_EX_DATATYPE_FP32,
      hctlassExEpilogueType epilogue_type = hctlassExEpilogueType::HCTLASS_EX_EPILOGUE_TYPE_AvBv,
      hctlassExFuseMoeGemmAlgo_t algo =
          hctlassExFuseMoeGemmAlgo_t::HCTLASS_EX_FUSE_MOE_ALGO_DEFAULT,
      hcStream_t stream = nullptr)
      : handle_(handle),
        num_experts_(num_experts),
        num_valid_tokens_(num_valid_tokens),
        topk_ids_(topk_ids),
        compute_type_(compute_type),
        epilogue_type_(epilogue_type),
        algo_(algo),
        stream_(stream) {}
};

// ============================================================================
// MoE GEMM Instance
// ============================================================================

template <typename AType, typename BType, typename CType>
class MoEGemmInstance {
  static_assert(is_valid_type_combo_v<AType, BType, CType>,
                "Invalid type combination. Supported: "
                "<int8_t, int8_t, hpcc_bfloat16> or <hpcc_bfloat16, hpcc_bfloat16, hpcc_bfloat16>");

 public:
  // tensor dimensions
  int M_;
  int K_;
  int N_;

  // data pointers
  const AType* A_ptr_;
  const BType* B_ptr_;
  CType* C_ptr_;

  // quantization scales for int8
  const float* scale_a_;
  const float* scale_b_;

  // HCTLASS Layouts
  hctlassExMatrixLayout_t layoutA_;
  hctlassExMatrixLayout_t layoutB_;
  hctlassExMatrixLayout_t layoutC_;

  // HCTLASS Descriptors
  hctlassExDesc_t hctlass_desc_;
  hctlassExFuseMoeDesc_t fuse_moe_desc_;

  // Routing metadata
  int topk_;
  int blocksize_m_;
  int EM_;      // padded M
  int grid_m_;  // total block num
  bool mul_weight_;
  const float* topk_weights_ones_;

 public:
  MoEGemmInstance()
      : M_(0),
        K_(0),
        N_(0),
        A_ptr_(nullptr),
        B_ptr_(nullptr),
        C_ptr_(nullptr),
        scale_a_(nullptr),
        scale_b_(nullptr),
        topk_weights_ones_(nullptr),
        topk_(0),
        blocksize_m_(0),
        EM_(0),
        grid_m_(0),
        mul_weight_(true) {}

  ~MoEGemmInstance() {}

  void execute(const SharedConfig& shared, int M, int K, int N, const AType* A_ptr,
               const BType* B_ptr, CType* C_ptr, int topk, const float* scale_a = nullptr,
               const float* scale_b = nullptr, const float* topk_weights_ones = nullptr,
               bool mul_weight = true) {
    M_ = M;
    K_ = K;
    N_ = N;
    A_ptr_ = A_ptr;
    B_ptr_ = B_ptr;
    C_ptr_ = C_ptr;
    topk_ = topk;
    scale_a_ = scale_a;
    scale_b_ = scale_b;
    topk_weights_ones_ = topk_weights_ones;
    mul_weight_ = mul_weight;

    // for int8
    if constexpr (std::is_same_v<AType, int8_t>) {
      if (!scale_a_ || !scale_b_) {
        throw std::invalid_argument("INT8 GEMM requires scale_a and scale_b");
      }
    }

    hctlassExMatrixLayoutCreate(&layoutA_, get_hctlass_datatype<AType>(), M_, K_, K_);
    hctlassExMatrixLayoutCreate(&layoutB_, get_hctlass_datatype<BType>(), K_, N_, K_);
    hctlassExMatrixLayoutCreate(&layoutC_, get_hctlass_datatype<CType>(), shared.num_valid_tokens_,
                                N_, N_);

    hctlassExOrder_t row_major = hctlassExOrder_t::HCTLASS_EX_ORDER_ROW_MAJOR;
    hctlassExOrder_t column_major = hctlassExOrder_t::HCTLASS_EX_ORDER_COLUMN_MAJOR;
    hctlassExMatrixLayoutSetAttribute(
        layoutA_, hctlassExMatrixLayoutAttribute_t::HCTLASS_EX_MATRIX_LAYOUT_ORDER, &row_major,
        sizeof(hctlassExOrder_t));
    hctlassExMatrixLayoutSetAttribute(
        layoutB_, hctlassExMatrixLayoutAttribute_t::HCTLASS_EX_MATRIX_LAYOUT_ORDER, &column_major,
        sizeof(hctlassExOrder_t));
    hctlassExMatrixLayoutSetAttribute(
        layoutC_, hctlassExMatrixLayoutAttribute_t::HCTLASS_EX_MATRIX_LAYOUT_ORDER, &row_major,
        sizeof(hctlassExOrder_t));

    int64_t batch_A = 1;
    int64_t batch_B = shared.num_experts_;
    int64_t batch_C = 1;
    hctlassExMatrixLayoutSetAttribute(
        layoutA_, hctlassExMatrixLayoutAttribute_t::HCTLASS_EX_MATRIX_LAYOUT_BATCH_COUNT, &batch_A,
        sizeof(int64_t));

    hctlassExMatrixLayoutSetAttribute(
        layoutB_, hctlassExMatrixLayoutAttribute_t::HCTLASS_EX_MATRIX_LAYOUT_BATCH_COUNT, &batch_B,
        sizeof(int64_t));

    hctlassExMatrixLayoutSetAttribute(
        layoutC_, hctlassExMatrixLayoutAttribute_t::HCTLASS_EX_MATRIX_LAYOUT_BATCH_COUNT, &batch_C,
        sizeof(int64_t));

    hctlassExCreateDesc(&hctlass_desc_);

    // set compute type
    hctlassExDescSetAttribute(hctlass_desc_,
                              hctlassExDescAttributes_t::HCTLASS_EX_DESC_COMPUTE_TYPE,
                              &shared.compute_type_, sizeof(hctlassExDataType));

    // set epilogue type
    hctlassExDescSetAttribute(hctlass_desc_,
                              hctlassExDescAttributes_t::HCTLASS_EX_DESC_EPILOGUE_TYPE,
                              &shared.epilogue_type_, sizeof(hctlassExEpilogueType));

    // set mul_weight type
    hctlassExDescSetAttribute(hctlass_desc_, hctlassExDescAttributes_t::HCTLASS_EX_DESC_MUL_WEIGHT,
                              &mul_weight_, sizeof(bool));

    // for int8 set scales
    if constexpr (std::is_same_v<AType, int8_t>) {
      // set scale_a
      float* scale_a;
      hcMalloc(&scale_a, sizeof(float));
      hcMemcpy(scale_a, scale_a_, M_ * sizeof(float), hcMemcpyHostToDevice);
      hctlassExDescSetAttribute(hctlass_desc_,
                                hctlassExDescAttributes_t::HCTLASS_EX_DESC_A_SCALE_POINTER,
                                &scale_a, sizeof(scale_a));
      hctlassExDescSetAttribute(hctlass_desc_,
                                hctlassExDescAttributes_t::HCTLASS_EX_DESC_A_SCALE_TYPE,
                                &shared.compute_type_, sizeof(hctlassExDataType));

      // set scale_b
      float* scale_b;
      hcMalloc(&scale_b, sizeof(float));
      hcMemcpy(scale_b, scale_b_, N_ * shared.num_experts_ * sizeof(float), hcMemcpyHostToDevice);
      hctlassExDescSetAttribute(hctlass_desc_,
                                hctlassExDescAttributes_t::HCTLASS_EX_DESC_B_SCALE_POINTER,
                                &scale_b, sizeof(scale_b));
      hctlassExDescSetAttribute(hctlass_desc_,
                                hctlassExDescAttributes_t::HCTLASS_EX_DESC_B_SCALE_TYPE,
                                &shared.compute_type_, sizeof(hctlassExDataType));
    }

    if (hctlassExFuseMoeGemmGetBlocksizeM(shared.handle_, hctlass_desc_, layoutA_, layoutB_,
                                          layoutC_, topk_, &shared.algo_, &blocksize_m_) !=
        hctlassExStatus::HCTLASS_EX_STATUS_SUCCESS) {
      printf("Unsupported Shape, Get BlocksizeM Failed!\n");
    }

    std::vector<int32_t> token_ids_host;                                   // [EM]
    std::vector<int32_t> expert_ids_host;                                  // [grid_m]
    std::vector<int32_t> gemm_m_host(shared.num_experts_, 0);              // [num_experts]
    std::vector<std::vector<int32_t>> token_ids_vec(shared.num_experts_);  // [num_experts]

    for (int i = 0; i < shared.num_valid_tokens_; i++) {
      int expert_id = shared.topk_ids_[i];
      if (expert_id < 0 || expert_id >= shared.num_experts_) {
        throw std::runtime_error("Invalid expert_id in topk_ids");
      }
      gemm_m_host[expert_id]++;
      token_ids_vec[expert_id].push_back(i);
    }

    for (int expert_id = 0; expert_id < shared.num_experts_; expert_id++) {
      int original_m = gemm_m_host[expert_id];
      int grid_m_i = (original_m + blocksize_m_ - 1) / blocksize_m_;
      gemm_m_host[expert_id] = grid_m_i * blocksize_m_;

      while (token_ids_vec[expert_id].size() < gemm_m_host[expert_id]) {
        token_ids_vec[expert_id].push_back(shared.num_valid_tokens_);
      }
      if (token_ids_vec[expert_id].size() > 0) {
        token_ids_host.insert(token_ids_host.end(), token_ids_vec[expert_id].begin(),
                              token_ids_vec[expert_id].end());
      }
      for (int grid_id = 0; grid_id < grid_m_i; grid_id++) {
        expert_ids_host.push_back(expert_id);
      }
      grid_m_ += grid_m_i;
    }

    EM_ = token_ids_host.size();

    int32_t* token_ids_dev;
    hcMalloc(&token_ids_dev, EM_ * sizeof(int32_t));

    int32_t* expert_ids_dev;
    hcMalloc(&expert_ids_dev, grid_m_ * sizeof(int32_t));

    int32_t* num_tokens_post_padded_dev;
    hcMalloc(&num_tokens_post_padded_dev, sizeof(int32_t));

    hcMemcpy(token_ids_dev, token_ids_host.data(), EM_ * sizeof(int32_t), hcMemcpyHostToDevice);

    hcMemcpy(expert_ids_dev, expert_ids_host.data(), grid_m_ * sizeof(int32_t),
             hcMemcpyHostToDevice);

    hcMemcpy(num_tokens_post_padded_dev, &EM_, 1 * sizeof(int32_t), hcMemcpyHostToDevice);

    hctlassExFuseMoeDescCreate(&fuse_moe_desc_, topk_weights_ones_, token_ids_dev, expert_ids_dev,
                               num_tokens_post_padded_dev, EM_, topk_, mul_weight_);

    if (hctlassExFuseMoeGemmBasic(shared.handle_, hctlass_desc_, A_ptr_, layoutA_, B_ptr_, layoutB_,
                                  C_ptr_, layoutC_, fuse_moe_desc_, &shared.algo_, nullptr, 0,
                                  shared.stream_) != hctlassExStatus::HCTLASS_EX_STATUS_SUCCESS) {
      printf("FuseMoeGemm execution failed\n");
    }

    hcDeviceSynchronize();

    cleanup();
  }

 private:
  void cleanup() {
    if (layoutA_) hctlassExMatrixLayoutDestroy(layoutA_);
    if (layoutB_) hctlassExMatrixLayoutDestroy(layoutB_);
    if (layoutC_) hctlassExMatrixLayoutDestroy(layoutC_);
    if (fuse_moe_desc_) hctlassExFuseMoeDescDestroy(fuse_moe_desc_);
    if (hctlass_desc_) hctlassExDestroyDesc(hctlass_desc_);
  }
};

}  // namespace fused_moe
}  // namespace flashinfer
