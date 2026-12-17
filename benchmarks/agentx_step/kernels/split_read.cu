// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

using Byte = unsigned char;

// One descriptor per manager block and DCP stripe, shared by all DSA layers.
struct Stripe {
  const Byte* page;
  int stripe, cp;
};

struct Pages {
  const Stripe* map;
  const Byte* cache;
  int rows, stride, off4, off8, cp;

  template <bool index>
  __device__ const Byte* read(int id, int row, const float** scale) const {
    constexpr int width = index ? 16 : 64;
    auto x = map[id * (rows / width) + row / width];
    const Byte* base = cache + int64_t(id) * stride;
    int rank_count = cp;
    if (x.page) {
      rank_count = x.cp;
      base = x.page + (x.cp == 8 ? off8 : off4);
      row = x.stripe * width + row % width;
    }
    if (!index) return base + row * 656;
    int block = 256 / rank_count;
    base += (row / block) * block * 132;
    int t = row % block;
    *scale = reinterpret_cast<const float*>(base + block * 128) + t;
    return base + t * 128;
  }
};

template <bool index, bool decode>
__global__ void gather(Pages src, Byte* out, float* scales, const int* blocks,
                       const int* starts, int count, int stride, int total) {
  const int i = blockIdx.x * 8 + threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  if (i >= total) return;
  int block, row;
  if (decode) {
    block = i / src.rows;
    row = i % src.rows;
  } else {
    if (index && i >= starts[count]) return;
    int left = 0, right = count;
    while (left + 1 < right) {
      int mid = (left + right) >> 1;
      if (starts[mid] <= i)
        left = mid;
      else
        right = mid;
    }
    int pos = i - starts[left];
    int size = index ? 256 / src.cp : src.rows;
    block = blocks[left * stride + pos / size];
    row = pos % size;
    if (index) {
      const int units = src.stride / (size * 132);
      row += block % units * size;
      block /= units;
    }
  }
  const float* sf = nullptr;
  const Byte* p = src.read<index>(block, row, &sf);
  if (index) {
    if (decode) {
      int n = 256 / src.cp;
      Byte* page = out + (i / n) * n * 132;
      reinterpret_cast<int*>(page + i % n * 128)[lane] =
          reinterpret_cast<const int*>(p)[lane];
      if (!lane) reinterpret_cast<float*>(page + n * 128)[i % n] = *sf;
    } else {
      reinterpret_cast<int*>(out)[i * 32 + lane] =
          reinterpret_cast<const int*>(p)[lane];
      if (!lane) scales[i] = *sf;
    }
  } else if (decode) {
    for (int j = lane; j < 41; j += 32)
      reinterpret_cast<uint4*>(out + i * 656)[j] =
          reinterpret_cast<const uint4*>(p)[j];
  } else {
    auto* dst = reinterpret_cast<__nv_bfloat16*>(out) + i * 576;
#pragma unroll
    for (int part = 0; part < 2; ++part) {
      const int off = lane * 8 + part * 256;
      const float s = reinterpret_cast<const float*>(p + 512)[off / 128];
      uint2 raw = reinterpret_cast<const uint2*>(p)[off / 8];
      uint4 bf;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        auto f = reinterpret_cast<const __nv_fp8_e4m3*>(&raw)[j];
        reinterpret_cast<__nv_bfloat16*>(&bf)[j] =
            __float2bfloat16(float(f) * s);
      }
      reinterpret_cast<uint4*>(dst)[off / 8] = bf;
    }
    reinterpret_cast<int*>(dst + 512)[lane] =
        reinterpret_cast<const int*>(p + 528)[lane];
  }
}

extern "C" int read_split(int index, int decode, const Stripe* map,
                          const Byte* cache, int rows, int stride, int off4,
                          int off8, int cp, Byte* out, float* scales,
                          const int* blocks, const int* starts, int count,
                          int ld, int total, cudaStream_t stream) {
  if (!total) return 0;
  Pages src{map, cache, rows, stride, off4, off8, cp};
  auto kernel = index ? (decode ? gather<true, true> : gather<true, false>)
                      : (decode ? gather<false, true> : gather<false, false>);
  kernel<<<(total + 7) / 8, 256, 0, stream>>>(src, out, scales, blocks, starts,
                                              count, ld, total);
  return cudaGetLastError();
}

extern "C" int free_va(uintptr_t ptr, size_t n) {
  return cuMemAddressFree(ptr, n);
}
