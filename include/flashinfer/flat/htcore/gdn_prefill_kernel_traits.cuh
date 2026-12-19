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

#include <cute/algorithm/copy.hpp>
#include <cute/tensor.hpp>
#include <type_traits>

#include "flashinfer/flat/htcore/policy.cuh"

namespace flat::htcore {

// Eight-token by hdim64 blocks. The XOR belongs to the global-memory load mapping so
// ldg_bsm destinations remain lane-contiguous, while 128-bit LDS reads are conflict-free.
template <typename Element, int columns>
struct Hdim64Swizzle {
  static_assert(sizeof(Element) == 2);
  static_assert(columns % 64 == 0);
  static constexpr int kElementsPerVector = 16 / sizeof(Element);
  static constexpr int kVectorsPerRow = columns / kElementsPerVector;
  static constexpr int kVectorsPerHdimBlock = 64 / kElementsPerVector;
  static constexpr int kRowsPerBlock = 8;

  using AtomLayout = decltype(cute::composition(
      cute::Swizzle<3, 3, 3>{},
      cute::Layout<cute::Shape<cute::_8, cute::_64>, cute::Stride<cute::_64, cute::_1>>{}));
  using NoSwizzleAtomLayout =
      cute::Layout<cute::Shape<cute::_8, cute::_64>, cute::Stride<cute::_64, cute::_1>>;
  using SmemLayout = decltype(cute::tile_to_shape(
      AtomLayout{}, cute::Shape<cute::Int<64>, cute::Int<columns>>{}, cute::GenRowMajor{}));
  using NoSwizzleSmemLayout = decltype(cute::tile_to_shape(
      NoSwizzleAtomLayout{}, cute::Shape<cute::Int<64>, cute::Int<columns>>{},
      cute::GenRowMajor{}));

  CUTE_DEVICE static int vector_offset(int row, int vector_in_row) {
    return SmemLayout{}(row, vector_in_row * kElementsPerVector) / kElementsPerVector;
  }
};

// A 16-token by hdim64 242-swizzled key tile. The prepare store additionally
// exchanges adjacent 128-bit destinations for lanes 32-63 in each wave.
template <typename Element, int columns>
struct GdnPrepareKeySwizzle {
  static_assert(sizeof(Element) == 2);
  static_assert(columns % 64 == 0);
  static constexpr int kElementsPerVector = 16 / sizeof(Element);
  static constexpr int kVectorsPerRow = columns / kElementsPerVector;
  static constexpr int kVectorsPerHdimBlock = 64 / kElementsPerVector;
  static constexpr int kRowsPerWave = 8;

  using NoSwizzleAtomLayout =
      cute::Layout<cute::Shape<cute::_16, cute::_64>, cute::Stride<cute::_64, cute::_1>>;
  using AtomLayout = decltype(cute::composition(cute::Swizzle<2, 4, 2>{}, NoSwizzleAtomLayout{}));
  using SmemLayout = decltype(cute::tile_to_shape(
      AtomLayout{}, cute::Shape<cute::Int<64>, cute::Int<columns>>{}, cute::GenRowMajor{}));

  CUTE_DEVICE static int store_vector_offset(int row, int vector_in_row) {
    return SmemLayout{}(row, vector_in_row * kElementsPerVector) / kElementsPerVector;
  }
};

template <typename Element_, int head_size_ = 128, int chunk_size_ = 64, int num_waves_ = 8>
struct GdnPrefillKernelTraits {
  using Element = Element_;
  using MmaPolicyType = MmaPolicy<Element>;

  static constexpr int kHeadSize = head_size_;
  static constexpr int kChunkSize = chunk_size_;
  static constexpr int kNumWaves = num_waves_;
  static constexpr int kThreadsPerWave = MmaPolicyType::kThreads;
  static constexpr int kNumThreads = kNumWaves * kThreadsPerWave;
  static constexpr int kHdimBlockSize = 64;
  static constexpr int kElementsPerVector = sizeof(cute::uint128_t) / sizeof(Element);
  static constexpr int kKeyThreadsPerRow = kHdimBlockSize / kElementsPerVector;
  static constexpr int kValueThreadsPerRow = kHeadSize / kElementsPerVector;
  static constexpr int kVectorsPerRow = kHeadSize / kElementsPerVector;
  static constexpr int kChunkElements = kChunkSize * kHeadSize;
  static constexpr int kChunkVectors = kChunkElements / kElementsPerVector;

  static_assert(sizeof(Element) == 2);
  static_assert(kHeadSize == 128);
  static_assert(kChunkSize == 64);
  static_assert(kNumWaves == 8);
  static_assert(kNumThreads == kChunkSize * kKeyThreadsPerRow);
  static_assert(kNumThreads % kValueThreadsPerRow == 0);

  using ChunkSmemLayout = cute::Layout<cute::Shape<cute::Int<kChunkSize>, cute::Int<kHeadSize>>,
                                       cute::Stride<cute::Int<kHeadSize>, cute::_1>>;
  using SquareSmemLayout = cute::Layout<cute::Shape<cute::Int<kChunkSize>, cute::Int<kChunkSize>>,
                                        cute::Stride<cute::Int<kChunkSize>, cute::_1>>;
  using KeySmemLayout = typename GdnPrepareKeySwizzle<Element, kHeadSize>::SmemLayout;
  // KeySmemLayout orders 16x64 atoms by token group and then hdim panel.
  using KeyTransposedAliasedNoSwizzleSmemLayout = cute::Layout<
      cute::Shape<cute::Shape<cute::_64, cute::_2>, cute::Shape<cute::_16, cute::_4>>,
      cute::Stride<cute::Stride<cute::_1, cute::Int<16 * kHdimBlockSize>>,
                   cute::Stride<cute::Int<kHdimBlockSize>, cute::Int<2 * 16 * kHdimBlockSize>>>>;
  using KeyTransposedSmemLayout = decltype(cute::composition(
      cute::Swizzle<2, 4, 2>{}, KeyTransposedAliasedNoSwizzleSmemLayout{}));

  using TiledMma = cute::TiledMMA<typename MmaPolicyType::MmaAtomK32,
                                  cute::Layout<cute::Shape<cute::_4, cute::_2, cute::_1>>,
                                  cute::Layout<cute::Shape<cute::_1, cute::_1, cute::_1>>>;
  using SmemCopyAtom64 = typename CopyPolicy::template CopyAtom64<Element>;
  using SmemCopyAtom128 = typename CopyPolicy::template CopyAtom128<Element>;
  using LdsTransAtom = typename CopyPolicy::template LdsTransAtom<Element>;
};

template <typename Element_, int value_tile_>
struct GdnPrefillStateKernelTraits {
  using Element = Element_;
  using MmaPolicyType = MmaPolicy<Element>;
  using MmaElement = typename cute::MMA_Traits<typename MmaPolicyType::MmaOp>::ElementAVal;

  static constexpr int kHeadSize = 128;
  static constexpr int kChunkSize = 64;
  static constexpr int kValueTile = value_tile_;
  static constexpr bool kDirectStateProjection = kValueTile == 64;
  static constexpr int kNumWaves = kDirectStateProjection ? 4 : 8;
  static constexpr int kThreadsPerWave = MmaPolicyType::kThreads;
  static constexpr int kNumThreads = kNumWaves * kThreadsPerWave;
  static constexpr int kHdimBlockSize = 64;
  static constexpr int kElementsPerVector = sizeof(cute::uint128_t) / sizeof(Element);
  static constexpr int kVectorsPerHdimBlock = kHdimBlockSize / kElementsPerVector;
  static constexpr int kVectorsPerRow = kHeadSize / kElementsPerVector;
  static constexpr int kChunkElements = kChunkSize * kHeadSize;
  static constexpr int kChunkVectors = kChunkElements / kElementsPerVector;
  static constexpr int kStateElements = kValueTile * kHeadSize;
  static constexpr int kValueElements = kChunkSize * kValueTile;
  static constexpr int kStateValueSmemElements =
      kDirectStateProjection ? kValueElements : kStateElements;
  static constexpr int kProjectionColumnPanels = kValueTile / (kDirectStateProjection ? 64 : 32);
  static constexpr int kIncrementColumnPanels = kHeadSize / (kValueTile == 32 ? 64 : 16);
  static constexpr int kStateSwizzleRows = 8;
  static constexpr int kKeySwizzleRows = 16;
  static constexpr int kHdimPanels = kHeadSize / kHdimBlockSize;
  static constexpr int kTokenGroups = kChunkSize / kKeySwizzleRows;

  static_assert(sizeof(Element) == 2);
  static_assert(kValueTile == 32 || kValueTile == 64);
  static_assert(kNumThreads == (kDirectStateProjection ? 256 : 512));
  static_assert(kChunkSize % 32 == 0);
  static_assert(kHeadSize % 32 == 0);

  using WNoSwizzleAtomLayout = cute::Layout<cute::Shape<cute::_8, cute::Int<kHdimBlockSize>>,
                                            cute::Stride<cute::Int<kHdimBlockSize>, cute::_1>>;
  using WSwizzleAtomLayout =
      decltype(cute::composition(cute::Swizzle<3, 3, 3>{}, WNoSwizzleAtomLayout{}));
  using WNoSwizzleSmemLayout = decltype(cute::tile_to_shape(
      WNoSwizzleAtomLayout{}, cute::Shape<cute::Int<kChunkSize>, cute::Int<kHeadSize>>{},
      cute::GenRowMajor{}));
  // ldg_bsm writes lane-contiguous hdim64 panels. W's 333 permutation belongs
  // to the global source mapping, and the projection MMA reads the same BSM
  // allocation through the physical W view.
  using WLoadSmemLayout = WNoSwizzleSmemLayout;
  using WSmemLayout = decltype(cute::tile_to_shape(
      WSwizzleAtomLayout{}, cute::Shape<cute::Int<kChunkSize>, cute::Int<kHeadSize>>{},
      cute::GenRowMajor{}));

  using StateNoSwizzleAtomLayout =
      cute::Layout<cute::Shape<cute::Int<kStateSwizzleRows>, cute::Int<kHdimBlockSize>>,
                   cute::Stride<cute::Int<kHdimBlockSize>, cute::_1>>;
  using StateSwizzleAtomLayout =
      decltype(cute::composition(cute::Swizzle<3, 3, 3>{}, StateNoSwizzleAtomLayout{}));
  using StateNoSwizzleSmemLayout = decltype(cute::tile_to_shape(
      StateNoSwizzleAtomLayout{}, cute::Shape<cute::Int<kValueTile>, cute::Int<kHeadSize>>{},
      cute::GenRowMajor{}));
  using StateSmemLayout = decltype(cute::tile_to_shape(
      StateSwizzleAtomLayout{}, cute::Shape<cute::Int<kValueTile>, cute::Int<kHeadSize>>{},
      cute::GenRowMajor{}));

  using KeyLoadNoSwizzleAtomLayout =
      cute::Layout<cute::Shape<cute::Int<kKeySwizzleRows>, cute::Int<kHdimBlockSize>>,
                   cute::Stride<cute::Int<kHdimBlockSize>, cute::_1>>;
  using KeyLoadSmemLayout = decltype(cute::tile_to_shape(
      KeyLoadNoSwizzleAtomLayout{}, cute::Shape<cute::Int<kChunkSize>, cute::Int<kHeadSize>>{}));
  using ValueSmemLayout = cute::Layout<cute::Shape<cute::Int<kChunkSize>, cute::Int<kValueTile>>,
                                       cute::Stride<cute::Int<kValueTile>, cute::_1>>;
  using ValueTransposedSmemLayout =
      cute::Layout<cute::Shape<cute::Int<kValueTile>, cute::Int<kChunkSize>>,
                   cute::Stride<cute::_1, cute::Int<kValueTile>>>;
  using KeyTransposedNoSwizzleAtomLayout =
      cute::Layout<cute::Shape<cute::Int<kHdimBlockSize>, cute::Int<kChunkSize>>,
                   cute::Stride<cute::_1, cute::Int<kHdimBlockSize>>>;
  using KeyTransposedNoSwizzleSmemLayout =
      decltype(cute::tile_to_shape(KeyTransposedNoSwizzleAtomLayout{},
                                   cute::Shape<cute::Int<kHeadSize>, cute::Int<kChunkSize>>{}));
  using KeyTransposedAliasedNoSwizzleSmemLayout =
      cute::Layout<cute::Shape<cute::Shape<cute::Int<kHdimBlockSize>, cute::Int<kHdimPanels>>,
                               cute::Shape<cute::Int<kKeySwizzleRows>, cute::Int<kTokenGroups>>>,
                   cute::Stride<cute::Stride<cute::_1, cute::Int<kHdimBlockSize * kChunkSize>>,
                                cute::Stride<cute::Int<kHdimBlockSize>,
                                             cute::Int<kKeySwizzleRows * kHdimBlockSize>>>>;
  using KeyTransposedAliasedSmemLayout = decltype(cute::composition(
      cute::Swizzle<2, 4, 2>{}, KeyTransposedAliasedNoSwizzleSmemLayout{}));
  using KeyTransposedSmemLayout = KeyTransposedAliasedSmemLayout;

  // A BV64 wave owns the same 16 value rows across all K columns in both
  // GEMMs. K16 projection B then has exactly the increment C lane layout.
  using ProjectionMmaAtom =
      std::conditional_t<kDirectStateProjection, typename MmaPolicyType::MmaAtom,
                         typename MmaPolicyType::MmaAtomK32>;
  using ProjectionAtomLayout =
      std::conditional_t<kDirectStateProjection,
                         cute::Layout<cute::Shape<cute::_1, cute::_4, cute::_1>>,
                         cute::Layout<cute::Shape<cute::_4, cute::_2, cute::_1>>>;
  using ProjectionTiledMma =
      cute::TiledMMA<ProjectionMmaAtom, ProjectionAtomLayout,
                     cute::Layout<cute::Shape<cute::_1, cute::_1, cute::_1>>>;
  using IncrementAtomLayout =
      std::conditional_t<kValueTile == 32, cute::Layout<cute::Shape<cute::_2, cute::_4, cute::_1>>,
                         cute::Layout<cute::Shape<cute::_4, cute::_1, cute::_1>>>;
  using IncrementTiledMma = cute::TiledMMA<typename MmaPolicyType::MmaAtomK32, IncrementAtomLayout,
                                           cute::Layout<cute::Shape<cute::_1, cute::_1, cute::_1>>>;

  using SmemCopyAtom64 = typename CopyPolicy::template CopyAtom64<Element>;
  using SmemCopyAtom128 = typename CopyPolicy::template CopyAtom128<Element>;
  using StateCopyAtom128 = typename CopyPolicy::template CopyAtom128<float>;
  using LdsTransAtom = typename CopyPolicy::template LdsTransAtom<MmaElement>;

  using GmemCopyAtom = cute::Copy_Atom<cute::UniversalCopy<cute::uint128_t>, Element>;
  using GmemValueLayout = cute::Layout<cute::Shape<cute::_1, cute::Int<kElementsPerVector>>>;
  using OperandGmemThreadLayout =
      cute::Layout<cute::Shape<cute::Int<kChunkSize>, cute::Int<kVectorsPerHdimBlock>>,
                   cute::Stride<cute::Int<kVectorsPerHdimBlock>, cute::_1>>;
  using OperandGmemTiledCopy =
      decltype(cute::make_tiled_copy(GmemCopyAtom{}, OperandGmemThreadLayout{}, GmemValueLayout{}));

  CUTE_DEVICE static int w_source_swizzle_offset(int thread_idx) {
    const int row = thread_idx / kVectorsPerHdimBlock;
    const int vector = thread_idx % kVectorsPerHdimBlock;
    return ((vector ^ (row & 7)) - vector) * kElementsPerVector;
  }

  CUTE_DEVICE static int key_source_swizzle_offset(int thread_idx) {
    // Apply K's 242 permutation on the global source side. CuTe's consumer
    // layout supplies the matching lds_trans addresses without an additional
    // pointer correction.
    constexpr int kThreadsPerSwizzleRow = 8;
    constexpr int kThreadsPerSwizzleColumn = 2;
    constexpr int kSwizzleColumnWidth = 16;
    const int row_idx = thread_idx / kThreadsPerSwizzleRow;
    const int column_idx = thread_idx % kThreadsPerSwizzleRow / kThreadsPerSwizzleColumn;
    const int swizzled_column_idx = column_idx ^ (row_idx & 3);
    return (swizzled_column_idx - column_idx) * kSwizzleColumnWidth;
  }
};

template <typename Element_>
struct GdnPrefillOutputKernelTraits {
  using Element = Element_;
  using MmaPolicyType = MmaPolicy<Element>;
  using MmaElement = typename cute::MMA_Traits<typename MmaPolicyType::MmaOp>::ElementAVal;

  static constexpr int kHeadSize = 128;
  static constexpr int kChunkSize = 64;
  static constexpr int kValueTile = 64;
  static constexpr int kNumValueTiles = kHeadSize / kValueTile;
  static constexpr int kNumWaves = 8;
  static constexpr int kThreadsPerWave = MmaPolicyType::kThreads;
  static constexpr int kNumThreads = kNumWaves * kThreadsPerWave;
  static constexpr int kHdimBlockSize = 64;
  static constexpr int kElementsPerVector = sizeof(cute::uint128_t) / sizeof(Element);
  static constexpr int kVectorsPerHdimBlock = kHdimBlockSize / kElementsPerVector;
  static constexpr int kVectorsPerRow = kHeadSize / kElementsPerVector;
  static constexpr int kChunkElements = kChunkSize * kHeadSize;
  static constexpr int kScoreElements = kChunkSize * kChunkSize;
  static constexpr int kStateElements = kValueTile * kHeadSize;
  static constexpr int kValueElements = kChunkSize * kValueTile;

  static_assert(sizeof(Element) == 2);
  static_assert(kNumThreads == 512);
  static_assert(kNumThreads == kChunkSize * kVectorsPerHdimBlock);
  static_assert(kHeadSize % kValueTile == 0);

  using OperandNoSwizzleAtomLayout =
      cute::Layout<cute::Shape<cute::_16, cute::Int<kHdimBlockSize>>,
                   cute::Stride<cute::Int<kHdimBlockSize>, cute::_1>>;
  using OperandSwizzleAtomLayout =
      decltype(cute::composition(cute::Swizzle<2, 4, 2>{}, OperandNoSwizzleAtomLayout{}));
  // Direct ldg_bsm writes the no-swizzle hdim64 panels. The MMA consumer reads
  // the same storage through the physical 242 layout.
  using OperandLoadSmemLayout = decltype(cute::tile_to_shape(
      OperandNoSwizzleAtomLayout{}, cute::Shape<cute::Int<kChunkSize>, cute::Int<kHeadSize>>{}));
  using OperandSmemLayout = decltype(cute::tile_to_shape(
      OperandSwizzleAtomLayout{}, cute::Shape<cute::Int<kChunkSize>, cute::Int<kHeadSize>>{}));
  using StateLoadSmemLayout = decltype(cute::tile_to_shape(
      OperandNoSwizzleAtomLayout{}, cute::Shape<cute::Int<kValueTile>, cute::Int<kHeadSize>>{}));
  using StateSmemLayout = decltype(cute::tile_to_shape(
      OperandSwizzleAtomLayout{}, cute::Shape<cute::Int<kValueTile>, cute::Int<kHeadSize>>{}));
  using ScoreSmemLayout = cute::Layout<cute::Shape<cute::Int<kChunkSize>, cute::Int<kChunkSize>>,
                                       cute::Stride<cute::Int<kChunkSize>, cute::_1>>;
  using ValueSmemLayout = cute::Layout<cute::Shape<cute::Int<kChunkSize>, cute::Int<kValueTile>>,
                                       cute::Stride<cute::Int<kValueTile>, cute::_1>>;
  using ValueTransposedSmemLayout =
      cute::Layout<cute::Shape<cute::Int<kValueTile>, cute::Int<kChunkSize>>,
                   cute::Stride<cute::_1, cute::Int<kValueTile>>>;

  using OutputTiledMma = cute::TiledMMA<typename MmaPolicyType::MmaAtomK32,
                                        cute::Layout<cute::Shape<cute::_4, cute::_2, cute::_1>>,
                                        cute::Layout<cute::Shape<cute::_1, cute::_1, cute::_1>>>;
  using SmemCopyAtom64 = typename CopyPolicy::template CopyAtom64<Element>;
  using SmemCopyAtom128 = typename CopyPolicy::template CopyAtom128<Element>;
  using LdsTransAtom = typename CopyPolicy::template LdsTransAtom<MmaElement>;

  CUTE_DEVICE static int source_swizzle_offset(int thread_idx) {
    constexpr int kThreadsPerSwizzleRow = 8;
    constexpr int kThreadsPerSwizzleColumn = 2;
    constexpr int kSwizzleColumnWidth = 16;
    const int row_idx = thread_idx / kThreadsPerSwizzleRow;
    const int column_idx = thread_idx % kThreadsPerSwizzleRow / kThreadsPerSwizzleColumn;
    const int swizzled_column_idx = column_idx ^ (row_idx & 3);
    return (swizzled_column_idx - column_idx) * kSwizzleColumnWidth;
  }
};

}  // namespace flat::htcore
