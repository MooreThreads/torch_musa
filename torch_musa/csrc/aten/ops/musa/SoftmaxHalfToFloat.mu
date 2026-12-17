#include <ATen/MemoryOverlap.h>
#include <ATen/WrapDimUtils.h>
#include <ATen/core/Tensor.h>
#include <ATen/ops/empty.h>
#include <c10/util/Exception.h>
#include <math.h>
#include <musa_fp16.h>
#include <musa_runtime.h>
#include <stdint.h>
#include <algorithm>
#include <limits>

#include "torch_musa/csrc/aten/musa/MUSAContext.h"
#include "torch_musa/csrc/aten/ops/SoftmaxKernel.h"
#include "torch_musa/csrc/core/MUSAException.h"
#include "torch_musa/csrc/core/MUSAGuard.h"
#include "torch_musa/csrc/core/MUSAStream.h"

namespace at::musa {
namespace {

constexpr int kBlock = 256;
constexpr int kWarps = kBlock / 32;
constexpr int kStagedMaxCols = 8192;
constexpr int kChunk = 4096;
constexpr int kBwdChunk = 8192;
constexpr int kDualMaxCols = 4096;
constexpr int kVecMinCols = 512;
constexpr int64_t kMaxGridBlocks = int64_t{65535} * 1024;

__device__ __forceinline__ float fast_expf(float x) {
  return __expf(x);
}

__device__ __forceinline__ float fast_logf(float x) {
  return __logf(x);
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  }
  return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, o);
  }
  return v;
}

template <bool IS_MAX>
__device__ __forceinline__ float block_reduce(float v, float* sbuf) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wid = tid >> 5;
  v = IS_MAX ? warp_reduce_max(v) : warp_reduce_sum(v);
  if (lane == 0) {
    sbuf[wid] = v;
  }
  __syncthreads();
  if (wid == 0) {
    v = (lane < kWarps) ? sbuf[lane] : (IS_MAX ? -INFINITY : 0.0f);
    v = IS_MAX ? warp_reduce_max(v) : warp_reduce_sum(v);
    if (lane == 0) {
      sbuf[0] = v;
    }
  }
  __syncthreads();
  float res = sbuf[0];
  __syncthreads();
  return res;
}

template <bool IS_MAX>
__device__ __forceinline__ float block_reduce4(float v, float* sbuf) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wid = tid >> 5;
  v = IS_MAX ? warp_reduce_max(v) : warp_reduce_sum(v);
  if (lane == 0) {
    sbuf[wid] = v;
  }
  __syncthreads();
  if (wid == 0) {
    v = (lane < 4) ? sbuf[lane] : (IS_MAX ? -INFINITY : 0.0f);
    v = IS_MAX ? warp_reduce_max(v) : warp_reduce_sum(v);
    if (lane == 0) {
      sbuf[0] = v;
    }
  }
  __syncthreads();
  float res = sbuf[0];
  __syncthreads();
  return res;
}

__device__ __forceinline__ void unpack8(const uint4& v, float* f) {
  const __half* h = reinterpret_cast<const __half*>(&v);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    f[i] = __half2float(h[i]);
  }
}

__device__ __forceinline__ void stage_half(
    const __half* __restrict__ x,
    float* __restrict__ s,
    int len,
    int tid,
    bool vec) {
  if (vec) {
    const int n8 = len >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    for (int i = tid; i < n8; i += kBlock) {
      uint4 v = xv[i];
      float f[8];
      unpack8(v, f);
      const int b = i << 3;
      s[b + 0] = f[0];
      s[b + 1] = f[1];
      s[b + 2] = f[2];
      s[b + 3] = f[3];
      s[b + 4] = f[4];
      s[b + 5] = f[5];
      s[b + 6] = f[6];
      s[b + 7] = f[7];
    }
  } else {
    for (int c = tid; c < len; c += kBlock) {
      s[c] = __half2float(x[c]);
    }
  }
}

// Forward, narrow rows: stage row in shared memory, single global read.
__global__ void __launch_bounds__(kBlock) fwd_staged_kernel(
    const __half* __restrict__ input,
    float* __restrict__ output,
    int64_t rows,
    int cols,
    int is_log,
    bool vec) {
  extern __shared__ float s[];
  __shared__ float sbuf[kWarps];
  const int tid = static_cast<int>(threadIdx.x);

  for (int64_t row = static_cast<int64_t>(blockIdx.x); row < rows;
       row += static_cast<int64_t>(gridDim.x)) {
    const __half* x_row = input + row * cols;
    float* y_row = output + row * cols;

    stage_half(x_row, s, cols, tid, vec);
    __syncthreads();

    float m = -INFINITY;
    for (int c = tid; c < cols; c += kBlock) {
      m = fmaxf(m, s[c]);
    }
    m = block_reduce<true>(m, sbuf);

    float sum = 0.0f;
    if (is_log) {
      for (int c = tid; c < cols; c += kBlock) {
        sum += fast_expf(s[c] - m);
      }
    } else {
      for (int c = tid; c < cols; c += kBlock) {
        float e = fast_expf(s[c] - m);
        s[c] = e;
        sum += e;
      }
    }
    sum = block_reduce<false>(sum, sbuf);

    if (is_log) {
      float ls = fast_logf(sum);
      if (vec) {
        const int n8 = cols >> 3;
        float4* yv = reinterpret_cast<float4*>(y_row);
        for (int i = tid; i < n8; i += kBlock) {
          const int b = i << 3;
          yv[2 * i] = make_float4(
              (s[b] - m) - ls,
              (s[b + 1] - m) - ls,
              (s[b + 2] - m) - ls,
              (s[b + 3] - m) - ls);
          yv[2 * i + 1] = make_float4(
              (s[b + 4] - m) - ls,
              (s[b + 5] - m) - ls,
              (s[b + 6] - m) - ls,
              (s[b + 7] - m) - ls);
        }
      } else {
        for (int c = tid; c < cols; c += kBlock) {
          y_row[c] = (s[c] - m) - ls;
        }
      }
    } else {
      float inv = 1.0f / sum;
      if (vec) {
        const int n8 = cols >> 3;
        float4* yv = reinterpret_cast<float4*>(y_row);
        for (int i = tid; i < n8; i += kBlock) {
          const int b = i << 3;
          yv[2 * i] = make_float4(
              s[b] * inv, s[b + 1] * inv, s[b + 2] * inv, s[b + 3] * inv);
          yv[2 * i + 1] = make_float4(
              s[b + 4] * inv, s[b + 5] * inv, s[b + 6] * inv, s[b + 7] * inv);
        }
      } else {
        for (int c = tid; c < cols; c += kBlock) {
          y_row[c] = s[c] * inv;
        }
      }
    }
    __syncthreads();
  }
}

// Register-resident forward for cols == 1024 (4 elements/thread, 256 threads).
__global__ void __launch_bounds__(kBlock) fwd_reg1024_kernel(
    const __half* __restrict__ input,
    float* __restrict__ output,
    int64_t rows,
    int is_log) {
  __shared__ float sbuf[kWarps];
  const int tid = static_cast<int>(threadIdx.x);

  for (int64_t row = static_cast<int64_t>(blockIdx.x); row < rows;
       row += static_cast<int64_t>(gridDim.x)) {
    const __half* x_row = input + row * 1024;
    float* y_row = output + row * 1024;

    uint2 v = reinterpret_cast<const uint2*>(x_row)[tid];
    const __half* h = reinterpret_cast<const __half*>(&v);
    float f[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      f[k] = __half2float(h[k]);
    }

    float m = -INFINITY;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      m = fmaxf(m, f[k]);
    }
    m = block_reduce<true>(m, sbuf);

    float sum = 0.0f;
    if (is_log) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        sum += fast_expf(f[k] - m);
      }
    } else {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float e = fast_expf(f[k] - m);
        f[k] = e;
        sum += e;
      }
    }
    sum = block_reduce<false>(sum, sbuf);

    if (is_log) {
      float ls = fast_logf(sum);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        f[k] = f[k] - m - ls;
      }
    } else {
      float inv = 1.0f / sum;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        f[k] = f[k] * inv;
      }
    }

    reinterpret_cast<float4*>(y_row)[tid] = make_float4(f[0], f[1], f[2], f[3]);
  }
}

// Register-resident forward for cols == 512 (4 elements/thread, 128 threads).
__global__ void __launch_bounds__(128) fwd_reg512_kernel(
    const __half* __restrict__ input,
    float* __restrict__ output,
    int64_t rows,
    int is_log) {
  __shared__ float sbuf[4];
  const int tid = static_cast<int>(threadIdx.x);

  for (int64_t row = static_cast<int64_t>(blockIdx.x); row < rows;
       row += static_cast<int64_t>(gridDim.x)) {
    const __half* x_row = input + row * 512;
    float* y_row = output + row * 512;

    uint2 v = reinterpret_cast<const uint2*>(x_row)[tid];
    const __half* h = reinterpret_cast<const __half*>(&v);
    float f[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      f[k] = __half2float(h[k]);
    }

    float m = -INFINITY;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      m = fmaxf(m, f[k]);
    }
    m = block_reduce4<true>(m, sbuf);

    float sum = 0.0f;
    if (is_log) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        sum += fast_expf(f[k] - m);
      }
    } else {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float e = fast_expf(f[k] - m);
        f[k] = e;
        sum += e;
      }
    }
    sum = block_reduce4<false>(sum, sbuf);

    if (is_log) {
      float ls = fast_logf(sum);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        f[k] = f[k] - m - ls;
      }
    } else {
      float inv = 1.0f / sum;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        f[k] = f[k] * inv;
      }
    }

    reinterpret_cast<float4*>(y_row)[tid] = make_float4(f[0], f[1], f[2], f[3]);
  }
}

// Register-resident split-row forward partial (2048-col chunks, cols % 8 == 0).
__global__ void __launch_bounds__(kBlock) fwd_reg_split_kernel(
    const __half* __restrict__ input,
    float* __restrict__ pmax,
    float* __restrict__ psum,
    int64_t total_blocks,
    int cols,
    int splits,
    int chunk) {
  __shared__ float sbuf[kWarps];
  const int tid = static_cast<int>(threadIdx.x);

  for (int64_t blk = static_cast<int64_t>(blockIdx.x); blk < total_blocks;
       blk += static_cast<int64_t>(gridDim.x)) {
    int64_t row = blk / splits;
    int part = static_cast<int>(blk - row * splits);
    int c0 = part * chunk;
    int c1 = c0 + chunk;
    if (c1 > cols) {
      c1 = cols;
    }
    int len = c1 - c0;
    const __half* x_row = input + row * cols + c0;

    const int n8 = len >> 3;
    float f[8];
    if (tid < n8) {
      uint4 v = reinterpret_cast<const uint4*>(x_row)[tid];
      unpack8(v, f);
    } else {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        f[k] = -INFINITY;
      }
    }

    float m = -INFINITY;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      m = fmaxf(m, f[k]);
    }
    m = block_reduce<true>(m, sbuf);

    float sum = 0.0f;
    if (tid < n8 && m > -INFINITY) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        sum += fast_expf(f[k] - m);
      }
    }
    sum = block_reduce<false>(sum, sbuf);

    if (tid == 0) {
      pmax[row * splits + part] = m;
      psum[row * splits + part] = sum;
    }
  }
}

// Generic split-row forward partial (shared-memory staged).
__global__ void __launch_bounds__(kBlock) fwd_partial_kernel(
    const __half* __restrict__ input,
    float* __restrict__ pmax,
    float* __restrict__ psum,
    int64_t total_blocks,
    int cols,
    int splits,
    int chunk,
    bool vec) {
  extern __shared__ float s[];
  __shared__ float sbuf[kWarps];
  const int tid = static_cast<int>(threadIdx.x);

  for (int64_t blk = static_cast<int64_t>(blockIdx.x); blk < total_blocks;
       blk += static_cast<int64_t>(gridDim.x)) {
    int64_t row = blk / splits;
    int part = static_cast<int>(blk - row * splits);
    int c0 = part * chunk;
    int c1 = c0 + chunk;
    if (c1 > cols) {
      c1 = cols;
    }
    int len = c1 - c0;
    const __half* x_row = input + row * cols + c0;

    stage_half(x_row, s, len, tid, vec);
    __syncthreads();

    float m = -INFINITY;
    for (int i = tid; i < len; i += kBlock) {
      m = fmaxf(m, s[i]);
    }
    m = block_reduce<true>(m, sbuf);

    float sum = 0.0f;
    if (m > -INFINITY) {
      for (int i = tid; i < len; i += kBlock) {
        sum += fast_expf(s[i] - m);
      }
    }
    sum = block_reduce<false>(sum, sbuf);

    if (tid == 0) {
      pmax[row * splits + part] = m;
      psum[row * splits + part] = sum;
    }
    __syncthreads();
  }
}

// Split-row forward apply with folded partial reduction.
__global__ void __launch_bounds__(kBlock) fwd_apply_kernel(
    const __half* __restrict__ input,
    float* __restrict__ output,
    const float* __restrict__ pmax,
    const float* __restrict__ psum,
    int64_t total_blocks,
    int cols,
    int splits,
    int chunk,
    int msplits,
    int is_log,
    bool vec) {
  __shared__ float sbuf[kWarps];
  const int tid = static_cast<int>(threadIdx.x);

  for (int64_t blk = static_cast<int64_t>(blockIdx.x); blk < total_blocks;
       blk += static_cast<int64_t>(gridDim.x)) {
    int64_t row = blk / splits;
    int part = static_cast<int>(blk - row * splits);
    int c0 = part * chunk;
    int c1 = c0 + chunk;
    if (c1 > cols) {
      c1 = cols;
    }
    int len = c1 - c0;
    const __half* x_row = input + row * cols;
    float* y_row = output + row * cols;

    const float* pm = pmax + row * msplits;
    const float* ps = psum + row * msplits;
    float m = -INFINITY;
    for (int p = tid; p < msplits; p += kBlock) {
      m = fmaxf(m, pm[p]);
    }
    m = block_reduce<true>(m, sbuf);

    float sum = 0.0f;
    if (m > -INFINITY) {
      for (int p = tid; p < msplits; p += kBlock) {
        if (pm[p] > -INFINITY) {
          sum += ps[p] * fast_expf(pm[p] - m);
        }
      }
    }
    sum = block_reduce<false>(sum, sbuf);
    float gmax = m;
    float gsum = is_log ? fast_logf(sum) : 1.0f / sum;

    const __half* xc = x_row + c0;
    float* yc = y_row + c0;
    if (is_log) {
      if (vec) {
        const int n8 = len >> 3;
        const uint4* xv = reinterpret_cast<const uint4*>(xc);
        float4* yv = reinterpret_cast<float4*>(yc);
        for (int i = tid; i < n8; i += kBlock) {
          uint4 v = xv[i];
          float f[8];
          unpack8(v, f);
          yv[2 * i] = make_float4(
              (f[0] - gmax) - gsum,
              (f[1] - gmax) - gsum,
              (f[2] - gmax) - gsum,
              (f[3] - gmax) - gsum);
          yv[2 * i + 1] = make_float4(
              (f[4] - gmax) - gsum,
              (f[5] - gmax) - gsum,
              (f[6] - gmax) - gsum,
              (f[7] - gmax) - gsum);
        }
      } else {
        for (int c = tid; c < len; c += kBlock) {
          yc[c] = (__half2float(xc[c]) - gmax) - gsum;
        }
      }
    } else {
      if (vec) {
        const int n8 = len >> 3;
        const uint4* xv = reinterpret_cast<const uint4*>(xc);
        float4* yv = reinterpret_cast<float4*>(yc);
        for (int i = tid; i < n8; i += kBlock) {
          uint4 v = xv[i];
          float f[8];
          unpack8(v, f);
          yv[2 * i] = make_float4(
              fast_expf(f[0] - gmax) * gsum,
              fast_expf(f[1] - gmax) * gsum,
              fast_expf(f[2] - gmax) * gsum,
              fast_expf(f[3] - gmax) * gsum);
          yv[2 * i + 1] = make_float4(
              fast_expf(f[4] - gmax) * gsum,
              fast_expf(f[5] - gmax) * gsum,
              fast_expf(f[6] - gmax) * gsum,
              fast_expf(f[7] - gmax) * gsum);
        }
      } else {
        for (int c = tid; c < len; c += kBlock) {
          yc[c] = fast_expf(__half2float(xc[c]) - gmax) * gsum;
        }
      }
    }
  }
}

// Register-resident backward for cols == 1024 (4 floats/thread, 256 threads).
__global__ void __launch_bounds__(kBlock) bwd_reg1024_kernel(
    const float* __restrict__ grad_out,
    const float* __restrict__ output,
    __half* __restrict__ grad_in,
    int64_t rows,
    int is_log) {
  __shared__ float sbuf[kWarps];
  const int tid = static_cast<int>(threadIdx.x);

  for (int64_t row = static_cast<int64_t>(blockIdx.x); row < rows;
       row += static_cast<int64_t>(gridDim.x)) {
    const float* g_row = grad_out + row * 1024;
    const float* y_row = output + row * 1024;
    __half* gi_row = grad_in + row * 1024;

    float4 gv = reinterpret_cast<const float4*>(g_row)[tid];
    float4 yv = reinterpret_cast<const float4*>(y_row)[tid];
    float g[4] = {gv.x, gv.y, gv.z, gv.w};
    float y[4] = {yv.x, yv.y, yv.z, yv.w};

    float acc = 0.0f;
    if (is_log) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        acc += g[k];
      }
    } else {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        acc += g[k] * y[k];
      }
    }
    acc = block_reduce<false>(acc, sbuf);

    uint2 u;
    __half* hp = reinterpret_cast<__half*>(&u);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      hp[k] = __float2half(
          is_log ? (g[k] - fast_expf(y[k]) * acc) : (y[k] * (g[k] - acc)));
    }
    reinterpret_cast<uint2*>(gi_row)[tid] = u;
  }
}

// Register-resident backward for cols == 512 (4 floats/thread, 128 threads).
__global__ void __launch_bounds__(128) bwd_reg512_kernel(
    const float* __restrict__ grad_out,
    const float* __restrict__ output,
    __half* __restrict__ grad_in,
    int64_t rows,
    int is_log) {
  __shared__ float sbuf[4];
  const int tid = static_cast<int>(threadIdx.x);

  for (int64_t row = static_cast<int64_t>(blockIdx.x); row < rows;
       row += static_cast<int64_t>(gridDim.x)) {
    const float* g_row = grad_out + row * 512;
    const float* y_row = output + row * 512;
    __half* gi_row = grad_in + row * 512;

    float4 gv = reinterpret_cast<const float4*>(g_row)[tid];
    float4 yv = reinterpret_cast<const float4*>(y_row)[tid];
    float g[4] = {gv.x, gv.y, gv.z, gv.w};
    float y[4] = {yv.x, yv.y, yv.z, yv.w};

    float acc = 0.0f;
    if (is_log) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        acc += g[k];
      }
    } else {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        acc += g[k] * y[k];
      }
    }
    acc = block_reduce4<false>(acc, sbuf);

    uint2 u;
    __half* hp = reinterpret_cast<__half*>(&u);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      hp[k] = __float2half(
          is_log ? (g[k] - fast_expf(y[k]) * acc) : (y[k] * (g[k] - acc)));
    }
    reinterpret_cast<uint2*>(gi_row)[tid] = u;
  }
}

// Backward, narrow rows: dual-stage (g, y) when cols <= 4096, else
// single-stage.
__global__ void __launch_bounds__(kBlock) bwd_staged_kernel(
    const float* __restrict__ grad_out,
    const float* __restrict__ output,
    __half* __restrict__ grad_in,
    int64_t rows,
    int cols,
    int is_log,
    bool vec,
    bool dual) {
  extern __shared__ float s[];
  float* s2 = dual ? (s + cols) : nullptr;
  __shared__ float sbuf[kWarps];
  const int tid = static_cast<int>(threadIdx.x);

  for (int64_t row = static_cast<int64_t>(blockIdx.x); row < rows;
       row += static_cast<int64_t>(gridDim.x)) {
    const float* g_row = grad_out + row * cols;
    const float* y_row = output + row * cols;
    __half* gi_row = grad_in + row * cols;

    float acc = 0.0f;
    if (dual) {
      if (vec) {
        const int n4 = cols >> 2;
        const float4* gv = reinterpret_cast<const float4*>(g_row);
        const float4* yv = reinterpret_cast<const float4*>(y_row);
        for (int i = tid; i < n4; i += kBlock) {
          float4 g4 = gv[i];
          float4 y4 = yv[i];
          const int b = i << 2;
          s[b] = g4.x;
          s[b + 1] = g4.y;
          s[b + 2] = g4.z;
          s[b + 3] = g4.w;
          s2[b] = y4.x;
          s2[b + 1] = y4.y;
          s2[b + 2] = y4.z;
          s2[b + 3] = y4.w;
          if (is_log) {
            acc += g4.x + g4.y + g4.z + g4.w;
          } else {
            acc += g4.x * y4.x + g4.y * y4.y + g4.z * y4.z + g4.w * y4.w;
          }
        }
      } else {
        for (int c = tid; c < cols; c += kBlock) {
          float g = g_row[c];
          float y = y_row[c];
          s[c] = g;
          s2[c] = y;
          acc += is_log ? g : g * y;
        }
      }
    } else if (is_log) {
      for (int c = tid; c < cols; c += kBlock) {
        float g = g_row[c];
        s[c] = g;
        acc += g;
      }
    } else {
      for (int c = tid; c < cols; c += kBlock) {
        float y = y_row[c];
        s[c] = y;
        acc += g_row[c] * y;
      }
    }
    acc = block_reduce<false>(acc, sbuf);

    if (dual) {
      if (is_log) {
        for (int c = tid; c < cols; c += kBlock) {
          gi_row[c] = __float2half(s[c] - fast_expf(s2[c]) * acc);
        }
      } else {
        for (int c = tid; c < cols; c += kBlock) {
          gi_row[c] = __float2half(s2[c] * (s[c] - acc));
        }
      }
    } else if (is_log) {
      for (int c = tid; c < cols; c += kBlock) {
        gi_row[c] = __float2half(s[c] - fast_expf(y_row[c]) * acc);
      }
    } else {
      for (int c = tid; c < cols; c += kBlock) {
        gi_row[c] = __float2half(s[c] * (g_row[c] - acc));
      }
    }
    __syncthreads();
  }
}

// Backward, wide rows: split-row partial reduction (8192-col chunks).
__global__ void __launch_bounds__(kBlock) bwd_partial_kernel(
    const float* __restrict__ grad_out,
    const float* __restrict__ output,
    float* __restrict__ pdot,
    int64_t total_blocks,
    int cols,
    int splits,
    int chunk,
    int is_log,
    bool vec) {
  __shared__ float sbuf[kWarps];
  const int tid = static_cast<int>(threadIdx.x);

  for (int64_t blk = static_cast<int64_t>(blockIdx.x); blk < total_blocks;
       blk += static_cast<int64_t>(gridDim.x)) {
    int64_t row = blk / splits;
    int part = static_cast<int>(blk - row * splits);
    int c0 = part * chunk;
    int c1 = c0 + chunk;
    if (c1 > cols) {
      c1 = cols;
    }
    int len = c1 - c0;
    const float* g_row = grad_out + row * cols + c0;
    const float* y_row = output + row * cols + c0;

    float acc = 0.0f;
    if (vec) {
      const int n4 = len >> 2;
      const float4* gv = reinterpret_cast<const float4*>(g_row);
      const float4* yv = reinterpret_cast<const float4*>(y_row);
      for (int i = tid; i < n4; i += kBlock) {
        float4 g4 = gv[i];
        if (is_log) {
          acc += g4.x + g4.y + g4.z + g4.w;
        } else {
          float4 y4 = yv[i];
          acc += g4.x * y4.x + g4.y * y4.y + g4.z * y4.z + g4.w * y4.w;
        }
      }
    } else {
      for (int c = tid; c < len; c += kBlock) {
        if (is_log) {
          acc += g_row[c];
        } else {
          acc += g_row[c] * y_row[c];
        }
      }
    }
    acc = block_reduce<false>(acc, sbuf);
    if (tid == 0) {
      pdot[row * splits + part] = acc;
    }
  }
}

// Backward, wide rows: folded dot merge and half store.
__global__ void __launch_bounds__(kBlock) bwd_apply_kernel(
    const float* __restrict__ grad_out,
    const float* __restrict__ output,
    __half* __restrict__ grad_in,
    const float* __restrict__ pdot,
    int64_t total_blocks,
    int cols,
    int splits,
    int chunk,
    int is_log,
    bool vec) {
  __shared__ float sbuf[kWarps];
  const int tid = static_cast<int>(threadIdx.x);

  for (int64_t blk = static_cast<int64_t>(blockIdx.x); blk < total_blocks;
       blk += static_cast<int64_t>(gridDim.x)) {
    int64_t row = blk / splits;
    int part = static_cast<int>(blk - row * splits);
    int c0 = part * chunk;
    int c1 = c0 + chunk;
    if (c1 > cols) {
      c1 = cols;
    }
    int len = c1 - c0;
    const float* gc = grad_out + row * cols + c0;
    const float* yc = output + row * cols + c0;
    __half* gic = grad_in + row * cols + c0;

    const float* pd = pdot + row * splits;
    float acc = 0.0f;
    for (int p = tid; p < splits; p += kBlock) {
      acc += pd[p];
    }
    acc = block_reduce<false>(acc, sbuf);

    if (is_log) {
      if (vec) {
        const int n4 = len >> 2;
        const float4* gv = reinterpret_cast<const float4*>(gc);
        const float4* yv = reinterpret_cast<const float4*>(yc);
        for (int i = tid; i < n4; i += kBlock) {
          float4 g4 = gv[i];
          float4 y4 = yv[i];
          const int b = i << 2;
          gic[b] = __float2half(g4.x - fast_expf(y4.x) * acc);
          gic[b + 1] = __float2half(g4.y - fast_expf(y4.y) * acc);
          gic[b + 2] = __float2half(g4.z - fast_expf(y4.z) * acc);
          gic[b + 3] = __float2half(g4.w - fast_expf(y4.w) * acc);
        }
      } else {
        for (int c = tid; c < len; c += kBlock) {
          gic[c] = __float2half(gc[c] - fast_expf(yc[c]) * acc);
        }
      }
    } else {
      if (vec) {
        const int n4 = len >> 2;
        const float4* gv = reinterpret_cast<const float4*>(gc);
        const float4* yv = reinterpret_cast<const float4*>(yc);
        for (int i = tid; i < n4; i += kBlock) {
          float4 g4 = gv[i];
          float4 y4 = yv[i];
          const int b = i << 2;
          gic[b] = __float2half(y4.x * (g4.x - acc));
          gic[b + 1] = __float2half(y4.y * (g4.y - acc));
          gic[b + 2] = __float2half(y4.z * (g4.z - acc));
          gic[b + 3] = __float2half(y4.w * (g4.w - acc));
        }
      } else {
        for (int c = tid; c < len; c += kBlock) {
          gic[c] = __float2half(yc[c] * (gc[c] - acc));
        }
      }
    }
  }
}

inline bool Aligned16(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

inline unsigned int GridCount(int64_t total_blocks) {
  return static_cast<unsigned int>(std::min(total_blocks, kMaxGridBlocks));
}

template <bool is_log_softmax>
void SoftmaxHalfToFloatOutImpl(
    const Tensor& input,
    int64_t dim,
    const Tensor& output) {
  c10::musa::MUSAGuard device_guard(input.device());
  const int64_t dim_ = maybe_wrap_dim(dim, input.dim());
  if (input.numel() == 0) {
    return;
  }
  if (input.dim() == 0) {
    output.fill_(is_log_softmax ? 0.0f : 1.0f);
    return;
  }

  const bool last_dim = (dim_ == input.dim() - 1);
  Tensor in_resolved = input.resolve_neg();
  Tensor in_contig = last_dim ? in_resolved.contiguous()
                              : in_resolved.movedim(dim_, -1).contiguous();
  const bool direct_out = last_dim && output.is_contiguous() &&
      !output.is_neg() &&
      at::get_overlap_status(output, in_contig) == at::MemOverlapStatus::No;
  Tensor out_buf = direct_out
      ? output
      : at::empty(
            in_contig.sizes(),
            output.options().memory_format(at::MemoryFormat::Contiguous));

  const int64_t cols64 = in_contig.size(-1);
  TORCH_CHECK(
      cols64 <= std::numeric_limits<int>::max(),
      "softmax half_to_float dimension size exceeds int32 limit: ",
      cols64);
  const int cols = static_cast<int>(cols64);
  const int64_t rows = in_contig.numel() / cols64;

  const __half* in = reinterpret_cast<const __half*>(in_contig.data_ptr());
  float* out = out_buf.data_ptr<float>();
  auto stream = at::musa::getCurrentMUSAStream();

  const bool vec = (cols % 8 == 0) && (cols >= kVecMinCols) && Aligned16(in) &&
      Aligned16(out);
  const int is_log = is_log_softmax ? 1 : 0;

  if (Aligned16(in) && Aligned16(out)) {
    if (cols == 512) {
      fwd_reg512_kernel<<<GridCount(rows), 128, 0, stream>>>(
          in, out, rows, is_log);
      C10_MUSA_KERNEL_LAUNCH_CHECK();
      if (!direct_out) {
        output.copy_(last_dim ? out_buf : out_buf.movedim(-1, dim_));
      }
      return;
    }
    if (cols == 1024) {
      fwd_reg1024_kernel<<<GridCount(rows), kBlock, 0, stream>>>(
          in, out, rows, is_log);
      C10_MUSA_KERNEL_LAUNCH_CHECK();
      if (!direct_out) {
        output.copy_(last_dim ? out_buf : out_buf.movedim(-1, dim_));
      }
      return;
    }
  }

  if (cols <= kStagedMaxCols) {
    size_t smem = static_cast<size_t>(cols) * sizeof(float);
    fwd_staged_kernel<<<GridCount(rows), kBlock, smem, stream>>>(
        in, out, rows, cols, is_log, vec);
    C10_MUSA_KERNEL_LAUNCH_CHECK();
  } else if ((cols % 8 == 0) && Aligned16(in)) {
    constexpr int fchunk = 2048;
    int msplits = (cols + fchunk - 1) / fchunk;
    int splits = (cols + kChunk - 1) / kChunk;
    Tensor scratch =
        at::empty({rows * msplits * 2}, out_buf.options().dtype(at::kFloat));
    float* pmax = scratch.data_ptr<float>();
    float* psum = pmax + rows * msplits;
    int64_t total_mblocks = rows * msplits;
    int64_t total_blocks = rows * splits;
    fwd_reg_split_kernel<<<GridCount(total_mblocks), kBlock, 0, stream>>>(
        in, pmax, psum, total_mblocks, cols, msplits, fchunk);
    C10_MUSA_KERNEL_LAUNCH_CHECK();
    fwd_apply_kernel<<<GridCount(total_blocks), kBlock, 0, stream>>>(
        in,
        out,
        pmax,
        psum,
        total_blocks,
        cols,
        splits,
        kChunk,
        msplits,
        is_log,
        vec);
    C10_MUSA_KERNEL_LAUNCH_CHECK();
  } else {
    int splits = (cols + kChunk - 1) / kChunk;
    Tensor scratch =
        at::empty({rows * splits * 2}, out_buf.options().dtype(at::kFloat));
    float* pmax = scratch.data_ptr<float>();
    float* psum = pmax + rows * splits;
    int64_t total_blocks = rows * splits;
    size_t smem = static_cast<size_t>(kChunk) * sizeof(float);
    fwd_partial_kernel<<<GridCount(total_blocks), kBlock, smem, stream>>>(
        in, pmax, psum, total_blocks, cols, splits, kChunk, vec);
    C10_MUSA_KERNEL_LAUNCH_CHECK();
    fwd_apply_kernel<<<GridCount(total_blocks), kBlock, 0, stream>>>(
        in,
        out,
        pmax,
        psum,
        total_blocks,
        cols,
        splits,
        kChunk,
        splits,
        is_log,
        vec);
    C10_MUSA_KERNEL_LAUNCH_CHECK();
  }

  if (!direct_out) {
    output.copy_(last_dim ? out_buf : out_buf.movedim(-1, dim_));
  }
}

template <bool is_log_softmax>
void SoftmaxBackwardHalfToFloatOutImpl(
    const Tensor& grad_output,
    const Tensor& output,
    int64_t dim,
    const Tensor& grad_input) {
  c10::musa::MUSAGuard device_guard(grad_output.device());
  const int64_t dim_ = maybe_wrap_dim(dim, grad_output.dim());
  if (grad_output.numel() == 0) {
    return;
  }
  if (grad_output.dim() == 0) {
    grad_input.fill_(0.0f);
    return;
  }

  const bool last_dim = (dim_ == grad_output.dim() - 1);
  Tensor g_resolved = grad_output.resolve_neg();
  Tensor y_resolved = output.resolve_neg();
  Tensor g_contig = last_dim ? g_resolved.contiguous()
                             : g_resolved.movedim(dim_, -1).contiguous();
  Tensor y_contig = last_dim ? y_resolved.contiguous()
                             : y_resolved.movedim(dim_, -1).contiguous();
  const bool direct_out = last_dim && grad_input.is_contiguous() &&
      !grad_input.is_neg() &&
      at::get_overlap_status(grad_input, g_contig) ==
          at::MemOverlapStatus::No &&
      at::get_overlap_status(grad_input, y_contig) == at::MemOverlapStatus::No;
  Tensor gi_buf = direct_out
      ? grad_input
      : at::empty(
            g_contig.sizes(),
            grad_input.options().memory_format(at::MemoryFormat::Contiguous));

  const int64_t cols64 = g_contig.size(-1);
  TORCH_CHECK(
      cols64 <= std::numeric_limits<int>::max(),
      "softmax backward half_to_float dimension size exceeds int32 limit: ",
      cols64);
  const int cols = static_cast<int>(cols64);
  const int64_t rows = g_contig.numel() / cols64;

  const float* g = g_contig.data_ptr<float>();
  const float* y = y_contig.data_ptr<float>();
  __half* gi = reinterpret_cast<__half*>(gi_buf.data_ptr());
  auto stream = at::musa::getCurrentMUSAStream();

  const bool vec = (cols % 8 == 0) && (cols >= kVecMinCols) && Aligned16(g) &&
      Aligned16(y) && Aligned16(gi);
  const int is_log = is_log_softmax ? 1 : 0;

  if (Aligned16(g) && Aligned16(y) && Aligned16(gi)) {
    if (cols == 512) {
      bwd_reg512_kernel<<<GridCount(rows), 128, 0, stream>>>(
          g, y, gi, rows, is_log);
      C10_MUSA_KERNEL_LAUNCH_CHECK();
      if (!direct_out) {
        grad_input.copy_(last_dim ? gi_buf : gi_buf.movedim(-1, dim_));
      }
      return;
    }
    if (cols == 1024) {
      bwd_reg1024_kernel<<<GridCount(rows), kBlock, 0, stream>>>(
          g, y, gi, rows, is_log);
      C10_MUSA_KERNEL_LAUNCH_CHECK();
      if (!direct_out) {
        grad_input.copy_(last_dim ? gi_buf : gi_buf.movedim(-1, dim_));
      }
      return;
    }
  }

  if (cols <= kStagedMaxCols) {
    bool dual = cols <= kDualMaxCols;
    size_t smem = static_cast<size_t>(dual ? 2 * cols : cols) * sizeof(float);
    bwd_staged_kernel<<<GridCount(rows), kBlock, smem, stream>>>(
        g, y, gi, rows, cols, is_log, vec, dual);
    C10_MUSA_KERNEL_LAUNCH_CHECK();
  } else {
    int splits = (cols + kBwdChunk - 1) / kBwdChunk;
    Tensor scratch =
        at::empty({rows * splits}, g_contig.options().dtype(at::kFloat));
    float* pdot = scratch.data_ptr<float>();
    int64_t total_blocks = rows * splits;
    bwd_partial_kernel<<<GridCount(total_blocks), kBlock, 0, stream>>>(
        g, y, pdot, total_blocks, cols, splits, kBwdChunk, is_log, vec);
    C10_MUSA_KERNEL_LAUNCH_CHECK();
    bwd_apply_kernel<<<GridCount(total_blocks), kBlock, 0, stream>>>(
        g, y, gi, pdot, total_blocks, cols, splits, kBwdChunk, is_log, vec);
    C10_MUSA_KERNEL_LAUNCH_CHECK();
  }

  if (!direct_out) {
    grad_input.copy_(last_dim ? gi_buf : gi_buf.movedim(-1, dim_));
  }
}

} // namespace

void SoftmaxHalfToFloatOut(
    const Tensor& input,
    int64_t dim,
    const Tensor& output) {
  SoftmaxHalfToFloatOutImpl<false>(input, dim, output);
}

void LogSoftmaxHalfToFloatOut(
    const Tensor& input,
    int64_t dim,
    const Tensor& output) {
  SoftmaxHalfToFloatOutImpl<true>(input, dim, output);
}

void SoftmaxBackwardHalfToFloatOut(
    const Tensor& grad_output,
    const Tensor& output,
    int64_t dim,
    const Tensor& grad_input) {
  SoftmaxBackwardHalfToFloatOutImpl<false>(
      grad_output, output, dim, grad_input);
}

void LogSoftmaxBackwardHalfToFloatOut(
    const Tensor& grad_output,
    const Tensor& output,
    int64_t dim,
    const Tensor& grad_input) {
  SoftmaxBackwardHalfToFloatOutImpl<true>(grad_output, output, dim, grad_input);
}

} // namespace at::musa
