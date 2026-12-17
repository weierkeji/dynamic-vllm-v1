// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include <cuda_runtime.h>
#include <cstdint>

struct Move {
  int from, to, in_offset, out_offset, bytes;
};

__global__ void move_tiles(const Move* plan, const uintptr_t* rows, int stride,
                           unsigned long long* errors) {
  const auto m = plan[blockIdx.x];
  const auto* row = rows + blockIdx.y * stride;
  auto* from = reinterpret_cast<const uint4*>(row[m.from] + m.in_offset);
  auto* to = reinterpret_cast<uint4*>(row[m.to] + m.out_offset);
  for (int i = threadIdx.x; i < m.bytes / 16; i += blockDim.x) {
    uint4 v = from[i];
    if (!errors) {
      to[i] = v;
    } else {
      uint4 u = to[i];
      if (v.x != u.x || v.y != u.y || v.z != u.z || v.w != u.w)
        atomicAdd(errors, 1ULL);
    }
  }
}

extern "C" int move_rows(const Move* plan, int size, const uintptr_t* rows,
                         int n, int stride, cudaStream_t stream,
                         unsigned long long* errors) {
  move_tiles<<<dim3(size, n), 256, 0, stream>>>(plan, rows, stride, errors);
  return cudaGetLastError();
}
