#include <ATen/core/Tensor.h>
#include <c10/util/Exception.h>
#include <musa_runtime.h>

#include <cstdint>

#include "torch_musa/csrc/aten/musa/Exceptions.h"
#include "torch_musa/csrc/aten/musa/MUSAContext.h"

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#else
#include <ATen/ops/empty.h>
#endif

namespace at {
namespace musa {

namespace {

constexpr int kChunkSize = 8192;
constexpr int kThreadsPerBlock = 256;
constexpr int kItemsPerThread = kChunkSize / kThreadsPerBlock; // 32
constexpr int kMaxSortK = 2048;
constexpr int kWarpsPerBlock = kThreadsPerBlock / 32; // 8
constexpr int kChunkedRowThreshold = 128;
constexpr int64_t kMaxChunkedWorkspaceBytes = 64LL * 1024 * 1024;

// Maps IEEE-754 float to a uint32_t priority key where LARGER key == HIGHER
// priority. Matches PyTorch's total order:
//   -Inf < finite < -0.0 == +0.0 < +Inf < NaN (both +NaN and -NaN).
// Key 0u is strictly reserved below all valid values for Bitonic sort padding.
__device__ __forceinline__ uint32_t FloatToPriorityKey(float v, bool largest) {
  uint32_t u = __float_as_uint(v);
  if (u == 0x80000000u) {
    u = 0x00000000u;
  }
  uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
  uint32_t ordered =
      ((u & 0x7FFFFFFFu) > 0x7F800000u) ? 0xFFFFFFFEu : (u ^ mask);
  return largest ? ordered : ~ordered;
}

__host__ __device__ __forceinline__ int NextPow2(int v) {
  int p = 1;
  while (p < v) {
    p <<= 1;
  }
  return p;
}

// Single-block-per-row 4-pass MSB radix selection with 128-bit float4 global
// loads and optional dynamic-shared-memory Bitonic sort (when sorted && k <=
// kMaxSortK). Keeping the sort buffer in dynamic shared memory halves shared
// memory usage on unsorted launches and improves SM occupancy.
__global__ void WideTopKRadixKernel(
    const float* __restrict__ input,
    float* __restrict__ out_values,
    int64_t* __restrict__ out_indices,
    int rows,
    int width,
    int k,
    bool largest,
    bool sorted) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows || k <= 0 || width <= 0) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const float* x_row = input + static_cast<int64_t>(row) * width;
  float* v_row = out_values + static_cast<int64_t>(row) * k;
  int64_t* i_row = out_indices + static_cast<int64_t>(row) * k;

  const bool vec_ok =
      ((width & 3) == 0) && ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0);
  const int n4 = width >> 2;
  const bool do_sort = sorted && (k <= kMaxSortK);

  __shared__ uint32_t s_hist[256];
  __shared__ uint32_t s_prefix;
  __shared__ uint32_t s_mask;
  __shared__ int s_rem_k;
  __shared__ int s_pos;

  extern __shared__ uint32_t s_dyn[];
  const int n_pad = do_sort ? NextPow2(k) : 0;
  uint32_t* s_keys = s_dyn;
  int32_t* s_idxs = reinterpret_cast<int32_t*>(s_dyn + n_pad);

  if (tid == 0) {
    s_prefix = 0u;
    s_mask = 0u;
    s_rem_k = k;
  }
  __syncthreads();

  // 4-pass 8-bit MSB radix selection to locate the exact k-th priority key.
  for (int shift = 24; shift >= 0; shift -= 8) {
    s_hist[tid] = 0u;
    __syncthreads();

    const uint32_t prefix = s_prefix;
    const uint32_t mask = s_mask;

    if (vec_ok) {
      const float4* x4 = reinterpret_cast<const float4*>(x_row);
      for (int g = tid; g < n4; g += kThreadsPerBlock) {
        float4 v = x4[g];
        uint32_t k0 = FloatToPriorityKey(v.x, largest);
        uint32_t k1 = FloatToPriorityKey(v.y, largest);
        uint32_t k2 = FloatToPriorityKey(v.z, largest);
        uint32_t k3 = FloatToPriorityKey(v.w, largest);
        if ((k0 & mask) == prefix) {
          atomicAdd(&s_hist[(k0 >> shift) & 0xFFu], 1u);
        }
        if ((k1 & mask) == prefix) {
          atomicAdd(&s_hist[(k1 >> shift) & 0xFFu], 1u);
        }
        if ((k2 & mask) == prefix) {
          atomicAdd(&s_hist[(k2 >> shift) & 0xFFu], 1u);
        }
        if ((k3 & mask) == prefix) {
          atomicAdd(&s_hist[(k3 >> shift) & 0xFFu], 1u);
        }
      }
    } else {
      for (int c = tid; c < width; c += kThreadsPerBlock) {
        uint32_t key = FloatToPriorityKey(x_row[c], largest);
        if ((key & mask) == prefix) {
          atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
        }
      }
    }
    __syncthreads();

    if (tid == 0) {
      int rem = s_rem_k;
      uint32_t chosen = 0u;
      for (int b = 255; b >= 0; --b) {
        int cnt = static_cast<int>(s_hist[b]);
        if (cnt >= rem) {
          chosen = static_cast<uint32_t>(b);
          break;
        }
        rem -= cnt;
      }
      s_rem_k = rem;
      s_prefix = prefix | (chosen << shift);
      s_mask = mask | (0xFFu << shift);
    }
    __syncthreads();
  }

  const uint32_t thresh = s_prefix;

  if (tid == 0) {
    s_pos = 0;
  }
  __syncthreads();

  auto emit = [&](uint32_t key, float val, int32_t col) {
    int pos = atomicAdd(&s_pos, 1);
    if (pos < k) {
      if (do_sort) {
        s_keys[pos] = key;
        s_idxs[pos] = col;
      } else {
        v_row[pos] = val;
        i_row[pos] = static_cast<int64_t>(col);
      }
    }
  };

  // Phase 1: collect all elements strictly above threshold (guaranteed < k).
  if (vec_ok) {
    const float4* x4 = reinterpret_cast<const float4*>(x_row);
    for (int g = tid; g < n4; g += kThreadsPerBlock) {
      float4 v = x4[g];
      int32_t c = g * 4;
      uint32_t k0 = FloatToPriorityKey(v.x, largest);
      uint32_t k1 = FloatToPriorityKey(v.y, largest);
      uint32_t k2 = FloatToPriorityKey(v.z, largest);
      uint32_t k3 = FloatToPriorityKey(v.w, largest);
      if (k0 > thresh) {
        emit(k0, v.x, c);
      }
      if (k1 > thresh) {
        emit(k1, v.y, c + 1);
      }
      if (k2 > thresh) {
        emit(k2, v.z, c + 2);
      }
      if (k3 > thresh) {
        emit(k3, v.w, c + 3);
      }
    }
  } else {
    for (int c = tid; c < width; c += kThreadsPerBlock) {
      float val = x_row[c];
      uint32_t key = FloatToPriorityKey(val, largest);
      if (key > thresh) {
        emit(key, val, c);
      }
    }
  }
  __syncthreads();

  // Phase 2: fill remaining slots up to exact k with elements equal to thresh.
  if (vec_ok) {
    const float4* x4 = reinterpret_cast<const float4*>(x_row);
    for (int g = tid; g < n4; g += kThreadsPerBlock) {
      if (s_pos >= k) {
        break;
      }
      float4 v = x4[g];
      int32_t c = g * 4;
      uint32_t k0 = FloatToPriorityKey(v.x, largest);
      uint32_t k1 = FloatToPriorityKey(v.y, largest);
      uint32_t k2 = FloatToPriorityKey(v.z, largest);
      uint32_t k3 = FloatToPriorityKey(v.w, largest);
      if (k0 == thresh) {
        emit(k0, v.x, c);
      }
      if (s_pos >= k) {
        break;
      }
      if (k1 == thresh) {
        emit(k1, v.y, c + 1);
      }
      if (s_pos >= k) {
        break;
      }
      if (k2 == thresh) {
        emit(k2, v.z, c + 2);
      }
      if (s_pos >= k) {
        break;
      }
      if (k3 == thresh) {
        emit(k3, v.w, c + 3);
      }
    }
  } else {
    for (int c = tid; c < width; c += kThreadsPerBlock) {
      if (s_pos >= k) {
        break;
      }
      float val = x_row[c];
      uint32_t key = FloatToPriorityKey(val, largest);
      if (key == thresh) {
        emit(key, val, c);
      }
    }
  }
  __syncthreads();

  // Optional in-block Bitonic sort (descending priority key, ascending index).
  if (do_sort) {
    for (int i = k + tid; i < n_pad; i += kThreadsPerBlock) {
      s_keys[i] = 0u;
      s_idxs[i] = 0x7FFFFFFF;
    }
    __syncthreads();

    for (int size = 2; size <= n_pad; size <<= 1) {
      for (int stride = size >> 1; stride > 0; stride >>= 1) {
        for (int idx = tid; idx < (n_pad >> 1); idx += kThreadsPerBlock) {
          int pos = 2 * idx - (idx & (stride - 1));
          int partner = pos + stride;
          bool desc = ((pos & size) == 0);
          uint32_t k0 = s_keys[pos];
          uint32_t k1 = s_keys[partner];
          int32_t i0 = s_idxs[pos];
          int32_t i1 = s_idxs[partner];
          bool gt = (k0 > k1) || (k0 == k1 && i0 < i1);
          bool need_swap = desc ? (!gt) : gt;
          if (need_swap) {
            s_keys[pos] = k1;
            s_keys[partner] = k0;
            s_idxs[pos] = i1;
            s_idxs[partner] = i0;
          }
        }
        __syncthreads();
      }
    }

    for (int i = tid; i < k; i += kThreadsPerBlock) {
      int32_t orig_c = s_idxs[i];
      i_row[i] = static_cast<int64_t>(orig_c);
      v_row[i] = x_row[orig_c];
    }
  }
}

// Stage 1 for low-row wide inputs (e.g. LLM vocabulary top-k): each block
// loads one 8192-element chunk once into registers via float4 loads, runs
// 4-pass radix selection with warp-private histograms, and writes per-chunk
// top-k candidates to scratch.
__global__ void ChunkTopKKernel(
    const float* __restrict__ input,
    uint32_t* __restrict__ scratch_keys,
    int32_t* __restrict__ scratch_idx,
    int rows,
    int width,
    int k,
    bool largest,
    int num_chunks) {
  const int chunk = static_cast<int>(blockIdx.x);
  const int row = static_cast<int>(blockIdx.y);
  if (row >= rows) {
    return;
  }
  const int chunk_start = chunk * kChunkSize;
  if (chunk_start >= width) {
    return;
  }
  const int chunk_len =
      (width - chunk_start < kChunkSize) ? (width - chunk_start) : kChunkSize;
  const int k_eff = (k < chunk_len) ? k : chunk_len;
  const int tid = static_cast<int>(threadIdx.x);
  const float* x_row = input + static_cast<int64_t>(row) * width;

  __shared__ uint32_t s_hist[256];
  __shared__ uint32_t s_whist[kWarpsPerBlock * 256];
  __shared__ uint32_t s_sc[4]; // [0]=prefix [1]=mask [2]=rem_k [3]=pos

  uint32_t mykeys[kItemsPerThread];
  const bool vec_ok = ((chunk_len & 3) == 0) &&
      ((reinterpret_cast<uintptr_t>(x_row + chunk_start) & 15u) == 0);
  if (vec_ok) {
    const float4* x4 = reinterpret_cast<const float4*>(x_row + chunk_start);
    const int n4 = chunk_len >> 2;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      int c4 = tid + i * kThreadsPerBlock;
      if (c4 < n4) {
        float4 v = x4[c4];
        mykeys[i * 4 + 0] = FloatToPriorityKey(v.x, largest);
        mykeys[i * 4 + 1] = FloatToPriorityKey(v.y, largest);
        mykeys[i * 4 + 2] = FloatToPriorityKey(v.z, largest);
        mykeys[i * 4 + 3] = FloatToPriorityKey(v.w, largest);
      } else {
        mykeys[i * 4 + 0] = 0u;
        mykeys[i * 4 + 1] = 0u;
        mykeys[i * 4 + 2] = 0u;
        mykeys[i * 4 + 3] = 0u;
      }
    }
  } else {
#pragma unroll
    for (int i = 0; i < kItemsPerThread; ++i) {
      int c = (tid + (i >> 2) * kThreadsPerBlock) * 4 + (i & 3);
      mykeys[i] = (c < chunk_len)
          ? FloatToPriorityKey(x_row[chunk_start + c], largest)
          : 0u;
    }
  }

  if (tid == 0) {
    s_sc[0] = 0u;
    s_sc[1] = 0u;
    s_sc[2] = static_cast<uint32_t>(k_eff);
    s_sc[3] = 0u;
  }
  __syncthreads();

  const int warp = tid >> 5;

  for (int shift = 24; shift >= 0; shift -= 8) {
#pragma unroll
    for (int i = tid; i < kWarpsPerBlock * 256; i += kThreadsPerBlock) {
      s_whist[i] = 0u;
    }
    __syncthreads();

    const uint32_t prefix = s_sc[0];
    const uint32_t mask = s_sc[1];

#pragma unroll
    for (int i = 0; i < kItemsPerThread; ++i) {
      int c = (tid + (i >> 2) * kThreadsPerBlock) * 4 + (i & 3);
      if (c < chunk_len) {
        uint32_t key = mykeys[i];
        if ((key & mask) == prefix) {
          atomicAdd(&s_whist[warp * 256 + ((key >> shift) & 0xFFu)], 1u);
        }
      }
    }
    __syncthreads();

    uint32_t sum = 0u;
#pragma unroll
    for (int w = 0; w < kWarpsPerBlock; ++w) {
      sum += s_whist[w * 256 + tid];
    }
    s_hist[tid] = sum;
    __syncthreads();

    if (tid == 0) {
      int rem = static_cast<int>(s_sc[2]);
      uint32_t chosen = 0u;
      for (int b = 255; b >= 0; --b) {
        int cnt = static_cast<int>(s_hist[b]);
        if (cnt >= rem) {
          chosen = static_cast<uint32_t>(b);
          break;
        }
        rem -= cnt;
      }
      s_sc[2] = static_cast<uint32_t>(rem);
      s_sc[0] = prefix | (chosen << shift);
      s_sc[1] = mask | (0xFFu << shift);
    }
    __syncthreads();
  }

  const uint32_t thresh = s_sc[0];
  const int64_t base =
      (static_cast<int64_t>(row) * num_chunks + chunk) * k;

  if (tid == 0) {
    s_sc[3] = 0u;
  }
  __syncthreads();

#pragma unroll
  for (int i = 0; i < kItemsPerThread; ++i) {
    int c = (tid + (i >> 2) * kThreadsPerBlock) * 4 + (i & 3);
    if (c < chunk_len) {
      uint32_t key = mykeys[i];
      if (key > thresh) {
        uint32_t pos = atomicAdd(&s_sc[3], 1u);
        if (pos < static_cast<uint32_t>(k_eff)) {
          scratch_keys[base + pos] = key;
          scratch_idx[base + pos] = static_cast<int32_t>(chunk_start + c);
        }
      }
    }
  }
  __syncthreads();

#pragma unroll
  for (int i = 0; i < kItemsPerThread; ++i) {
    int c = (tid + (i >> 2) * kThreadsPerBlock) * 4 + (i & 3);
    if (c < chunk_len && s_sc[3] < static_cast<uint32_t>(k_eff)) {
      uint32_t key = mykeys[i];
      if (key == thresh) {
        uint32_t pos = atomicAdd(&s_sc[3], 1u);
        if (pos < static_cast<uint32_t>(k_eff)) {
          scratch_keys[base + pos] = key;
          scratch_idx[base + pos] = static_cast<int32_t>(chunk_start + c);
        }
      }
    }
  }
}

// Stage 2 for low-row wide inputs: merges per-chunk candidates via 4-pass radix
// selection and runs optional in-block Bitonic sort.
__global__ void MergeTopKKernel(
    const float* __restrict__ input,
    const uint32_t* __restrict__ scratch_keys,
    const int32_t* __restrict__ scratch_idx,
    float* __restrict__ out_values,
    int64_t* __restrict__ out_indices,
    int rows,
    int width,
    int k,
    bool sorted,
    int num_chunks) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const float* x_row = input + static_cast<int64_t>(row) * width;
  float* v_row = out_values + static_cast<int64_t>(row) * k;
  int64_t* i_row = out_indices + static_cast<int64_t>(row) * k;

  __shared__ uint32_t s_hist[256];
  __shared__ uint32_t s_sc[4];

  const bool do_sort = sorted && (k <= kMaxSortK);
  extern __shared__ uint32_t s_dyn[];
  const int n_pad = do_sort ? NextPow2(k) : 0;
  uint32_t* s_sel_keys = s_dyn;
  int32_t* s_sel_idxs = reinterpret_cast<int32_t*>(s_dyn + n_pad);

  if (tid == 0) {
    s_sc[0] = 0u;
    s_sc[1] = 0u;
    s_sc[2] = static_cast<uint32_t>(k);
    s_sc[3] = 0u;
  }
  __syncthreads();

  for (int shift = 24; shift >= 0; shift -= 8) {
    s_hist[tid] = 0u;
    __syncthreads();

    const uint32_t prefix = s_sc[0];
    const uint32_t mask = s_sc[1];

    for (int c = 0; c < num_chunks; ++c) {
      int cs = c * kChunkSize;
      if (cs >= width) {
        break;
      }
      int k_eff_c = (k < width - cs) ? k : (width - cs);
      const int64_t base = (static_cast<int64_t>(row) * num_chunks + c) * k;
      for (int j = tid; j < k_eff_c; j += kThreadsPerBlock) {
        uint32_t key = scratch_keys[base + j];
        if ((key & mask) == prefix) {
          atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
        }
      }
    }
    __syncthreads();

    if (tid == 0) {
      int rem = static_cast<int>(s_sc[2]);
      uint32_t chosen = 0u;
      for (int b = 255; b >= 0; --b) {
        int cnt = static_cast<int>(s_hist[b]);
        if (cnt >= rem) {
          chosen = static_cast<uint32_t>(b);
          break;
        }
        rem -= cnt;
      }
      s_sc[2] = static_cast<uint32_t>(rem);
      s_sc[0] = prefix | (chosen << shift);
      s_sc[1] = mask | (0xFFu << shift);
    }
    __syncthreads();
  }

  const uint32_t thresh = s_sc[0];

  if (tid == 0) {
    s_sc[3] = 0u;
  }
  __syncthreads();

  for (int c = 0; c < num_chunks; ++c) {
    int cs = c * kChunkSize;
    if (cs >= width) {
      break;
    }
    int k_eff_c = (k < width - cs) ? k : (width - cs);
    const int64_t base = (static_cast<int64_t>(row) * num_chunks + c) * k;
    for (int j = tid; j < k_eff_c; j += kThreadsPerBlock) {
      uint32_t key = scratch_keys[base + j];
      if (key > thresh) {
        uint32_t pos = atomicAdd(&s_sc[3], 1u);
        if (pos < static_cast<uint32_t>(k)) {
          int32_t idx = scratch_idx[base + j];
          if (do_sort) {
            s_sel_keys[pos] = key;
            s_sel_idxs[pos] = idx;
          } else {
            v_row[pos] = x_row[idx];
            i_row[pos] = static_cast<int64_t>(idx);
          }
        }
      }
    }
  }
  __syncthreads();

  for (int c = 0; c < num_chunks; ++c) {
    int cs = c * kChunkSize;
    if (cs >= width) {
      break;
    }
    int k_eff_c = (k < width - cs) ? k : (width - cs);
    const int64_t base = (static_cast<int64_t>(row) * num_chunks + c) * k;
    for (int j = tid; j < k_eff_c; j += kThreadsPerBlock) {
      if (s_sc[3] >= static_cast<uint32_t>(k)) {
        break;
      }
      uint32_t key = scratch_keys[base + j];
      if (key == thresh) {
        uint32_t pos = atomicAdd(&s_sc[3], 1u);
        if (pos < static_cast<uint32_t>(k)) {
          int32_t idx = scratch_idx[base + j];
          if (do_sort) {
            s_sel_keys[pos] = key;
            s_sel_idxs[pos] = idx;
          } else {
            v_row[pos] = x_row[idx];
            i_row[pos] = static_cast<int64_t>(idx);
          }
        }
      }
    }
  }
  __syncthreads();

  if (do_sort) {
    for (int i = k + tid; i < n_pad; i += kThreadsPerBlock) {
      s_sel_keys[i] = 0u;
      s_sel_idxs[i] = 0x7FFFFFFF;
    }
    __syncthreads();

    for (int size = 2; size <= n_pad; size <<= 1) {
      for (int stride = size >> 1; stride > 0; stride >>= 1) {
        for (int idx = tid; idx < (n_pad >> 1); idx += kThreadsPerBlock) {
          int pos = 2 * idx - (idx & (stride - 1));
          int partner = pos + stride;
          bool desc = ((pos & size) == 0);
          uint32_t k0 = s_sel_keys[pos];
          uint32_t k1 = s_sel_keys[partner];
          int32_t i0 = s_sel_idxs[pos];
          int32_t i1 = s_sel_idxs[partner];
          bool gt = (k0 > k1) || (k0 == k1 && i0 < i1);
          bool need_swap = desc ? (!gt) : gt;
          if (need_swap) {
            s_sel_keys[pos] = k1;
            s_sel_keys[partner] = k0;
            s_sel_idxs[pos] = i1;
            s_sel_idxs[partner] = i0;
          }
        }
        __syncthreads();
      }
    }

    for (int i = tid; i < k; i += kThreadsPerBlock) {
      int32_t idx = s_sel_idxs[i];
      i_row[i] = static_cast<int64_t>(idx);
      v_row[i] = x_row[idx];
    }
  }
}

} // namespace

void WideTopKFp32Musa(
    const Tensor& input,
    Tensor& values,
    Tensor& indices,
    int64_t k,
    bool largest,
    bool sorted) {
  const int64_t width_64 = input.size(-1);
  const int64_t rows_64 = input.numel() / width_64;
  if (rows_64 == 0 || k == 0) {
    return;
  }

  const int rows = static_cast<int>(rows_64);
  const int width = static_cast<int>(width_64);
  const int k_int = static_cast<int>(k);
  musaStream_t stream = at::musa::getCurrentMUSAStream();

  const float* x_ptr = input.data_ptr<float>();
  float* v_ptr = values.data_ptr<float>();
  int64_t* i_ptr = indices.data_ptr<int64_t>();

  const size_t sort_smem = (sorted && k_int <= kMaxSortK)
      ? static_cast<size_t>(2) * static_cast<size_t>(NextPow2(k_int)) *
          sizeof(uint32_t)
      : 0;

  const int num_chunks = (width + kChunkSize - 1) / kChunkSize;
  const int64_t nk =
      static_cast<int64_t>(rows) * static_cast<int64_t>(num_chunks) * k;
  const int64_t workspace_bytes = nk * 8;

  if (rows < kChunkedRowThreshold && num_chunks > 1 && k_int <= kMaxSortK &&
      workspace_bytes <= kMaxChunkedWorkspaceBytes) {
    Tensor workspace = at::empty(
        {workspace_bytes},
        input.options().dtype(at::kByte).memory_format(
            MemoryFormat::Contiguous));
    uint32_t* scratch_keys =
        reinterpret_cast<uint32_t*>(workspace.data_ptr<uint8_t>());
    int32_t* scratch_idx = reinterpret_cast<int32_t*>(
        workspace.data_ptr<uint8_t>() + nk * sizeof(uint32_t));

    dim3 grid1(num_chunks, rows);
    ChunkTopKKernel<<<grid1, kThreadsPerBlock, 0, stream>>>(
        x_ptr, scratch_keys, scratch_idx, rows, width, k_int, largest,
        num_chunks);
    AT_MUSA_CHECK(musaGetLastError());

    MergeTopKKernel<<<rows, kThreadsPerBlock, sort_smem, stream>>>(
        x_ptr, scratch_keys, scratch_idx, v_ptr, i_ptr, rows, width, k_int,
        sorted, num_chunks);
    AT_MUSA_CHECK(musaGetLastError());
    return;
  }

  WideTopKRadixKernel<<<rows, kThreadsPerBlock, sort_smem, stream>>>(
      x_ptr, v_ptr, i_ptr, rows, width, k_int, largest, sorted);
  AT_MUSA_CHECK(musaGetLastError());
}

} // namespace musa
} // namespace at
