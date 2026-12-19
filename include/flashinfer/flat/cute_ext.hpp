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
#pragma once

#include <utility>

#include "cute/tensor.hpp"

namespace flat {

using namespace cute;

// CuTe's tiled_divide returns ((tile modes), rest modes). FLAT collectives
// address the tile modes independently, so flatten the resulting layout.
template <typename Tensor, typename Tile>
__forceinline__ __host__ __device__ constexpr auto flat_divide(Tensor&& tensor, Tile&& tile) {
  auto divided = cute::tiled_divide(std::forward<Tensor>(tensor), std::forward<Tile>(tile));
  return cute::make_tensor(divided.data(), cute::flatten(divided.layout()));
}

}  // namespace flat
