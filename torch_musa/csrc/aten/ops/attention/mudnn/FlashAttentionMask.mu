#include "torch_musa/csrc/aten/ops/attention/mudnn/FlashAttentionMask.h"

#include <ATen/ops/empty.h>
#include <musa_runtime.h>

#include <algorithm>

#include "torch_musa/csrc/aten/musa/Exceptions.h"
#include "torch_musa/csrc/core/MUSAStream.h"

namespace at::musa {
namespace {

constexpr int kThreads = 128;

int Blocks(int64_t rows) {
  return std::min<int64_t>(rows, 65535);
}

__device__ int64_t ClampLength(int64_t length, int64_t capacity) {
  return length < 0 ? 0 : (length > capacity ? capacity : length);
}

__device__ int64_t
BoundOffset(const int32_t* offsets, int64_t i, int64_t total) {
  return ClampLength(offsets[i], total);
}

struct Segment {
  int64_t begin;
  int64_t length;
};

__device__ Segment ReadSegment(
    const int32_t* offsets,
    int64_t batch_index,
    int64_t total,
    int64_t max_length) {
  if (!offsets) {
    return {0, max_length};
  }
  const auto begin = BoundOffset(offsets, batch_index, total);
  const auto end = BoundOffset(offsets, batch_index + 1, total);
  return {begin, ClampLength(end - begin, max_length)};
}

__device__ int64_t ActiveLength(
    Segment segment,
    const int32_t* used_lengths,
    int64_t batch_index) {
  return used_lengths ? ClampLength(used_lengths[batch_index], segment.length)
                      : segment.length;
}

struct InputStrides {
  int64_t batch;
  int64_t row;
  int64_t head;
  int64_t element;
};

__global__ void PrepareRows(
    const uint16_t* input,
    uint16_t* output,
    const int32_t* offsets,
    const int32_t* used_lengths,
    int64_t rows,
    int64_t width,
    int64_t total,
    int64_t max_length,
    int64_t dim,
    InputStrides strides) {
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const auto batch_index = row / max_length;
    const auto local = row % max_length;
    const auto segment = ReadSegment(offsets, batch_index, total, max_length);
    const auto active = ActiveLength(segment, used_lengths, batch_index);
    const bool keep = local < active;
    const auto source = !keep ? 0
        : offsets             ? (segment.begin + local) * strides.row
                  : batch_index * strides.batch + local * strides.row;
    for (int64_t col = threadIdx.x; col < width; col += blockDim.x) {
      const auto lane = strides.element == 1 && strides.head == dim
          ? col
          : col / dim * strides.head + col % dim * strides.element;
      output[row * width + col] = keep ? input[source + lane] : 0;
    }
  }
}

__global__ void PackRows(
    const uint16_t* padded,
    uint16_t* packed,
    const int32_t* offsets,
    int64_t batch,
    int64_t total,
    int64_t width,
    int64_t max_length) {
  for (int64_t token = blockIdx.x; token < total; token += gridDim.x) {
    // Find the first segment ending after this token. Empty segments are
    // skipped and each packed output row has exactly one writer.
    int64_t lo = 0, hi = batch;
    while (lo < hi) {
      const auto mid = lo + (hi - lo) / 2;
      if (BoundOffset(offsets, mid + 1, total) <= token) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    const auto segment = lo < batch
        ? ReadSegment(offsets, lo, total, max_length)
        : Segment{total, 0};
    const auto local = token - segment.begin;
    const bool valid = local >= 0 && local < segment.length;
    for (int64_t col = threadIdx.x; col < width; col += blockDim.x) {
      packed[token * width + col] =
          valid ? padded[(lo * max_length + local) * width + col] : 0;
    }
  }
}

__device__ unsigned char KeepKey(int64_t key, int64_t lower, int64_t upper) {
  return lower <= key && key < upper;
}

__global__ void MakeMask(
    unsigned char* mask,
    const int32_t* query_offsets,
    const int32_t* key_offsets,
    const int32_t* used_key_lengths,
    int64_t rows,
    int64_t total_q,
    int64_t total_k,
    int64_t max_q,
    int64_t max_k,
    int64_t window_left,
    int64_t window_right) {
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const auto batch_index = row / max_q;
    const auto i = row % max_q;
    const auto q = ReadSegment(query_offsets, batch_index, total_q, max_q);
    const auto k = ReadSegment(key_offsets, batch_index, total_k, max_k);
    const auto active_k = ActiveLength(k, used_key_lengths, batch_index);
    const auto center = i + active_k - q.length;
    const auto lower =
        window_left == -1 ? 0 : ClampLength(center - window_left, active_k);
    const auto upper = i >= q.length ? 0
        : window_right == -1         ? active_k
                             : ClampLength(center + window_right + 1, active_k);
    auto* out = mask + row * max_k;

    static_assert(sizeof(bool) == sizeof(unsigned char));
    // A contiguous bool mask has one byte per key. Vectorize only aligned rows.
    if (reinterpret_cast<uintptr_t>(out) % alignof(uchar4) == 0) {
      const auto vectors = max_k / 4;
      auto* vector_out = reinterpret_cast<uchar4*>(out);
      for (int64_t col = threadIdx.x; col < vectors; col += blockDim.x) {
        const auto j = col * 4;
        vector_out[col] = make_uchar4(
            KeepKey(j, lower, upper),
            KeepKey(j + 1, lower, upper),
            KeepKey(j + 2, lower, upper),
            KeepKey(j + 3, lower, upper));
      }
      for (int64_t j = vectors * 4 + threadIdx.x; j < max_k; j += blockDim.x) {
        out[j] = KeepKey(j, lower, upper);
      }
    } else {
      for (int64_t j = threadIdx.x; j < max_k; j += blockDim.x) {
        out[j] = KeepKey(j, lower, upper);
      }
    }
  }
}

const int32_t* DataPtrOrNull(const Tensor& tensor) {
  return tensor.defined() ? tensor.const_data_ptr<int32_t>() : nullptr;
}

} // namespace

Tensor PrepareFlashAttention(
    const Tensor& input,
    const Tensor& offsets,
    const Tensor& used_lengths,
    int64_t batch,
    int64_t max_length) {
  if (!offsets.defined() && !used_lengths.defined()) {
    return input.stride(-1) == 1 ? input : input.contiguous();
  }
  TORCH_CHECK(
      input.is_musa() && input.element_size() == sizeof(uint16_t),
      "PrepareFlashAttention expects a 16-bit MUSA tensor");
  const auto heads = input.size(-2);
  const auto dim = input.size(-1);
  auto padded = at::empty({batch, max_length, heads, dim}, input.options());
  const int64_t rows = batch * max_length;
  if (rows == 0 || heads * dim == 0) {
    return padded;
  }
  const InputStrides strides{
      offsets.defined() ? 0 : input.stride(0),
      input.stride(-3),
      input.stride(-2),
      input.stride(-1)};
  PrepareRows<<<Blocks(rows), kThreads, 0, c10::musa::getCurrentMUSAStream()>>>(
      static_cast<const uint16_t*>(input.const_data_ptr()),
      static_cast<uint16_t*>(padded.mutable_data_ptr()),
      DataPtrOrNull(offsets),
      DataPtrOrNull(used_lengths),
      rows,
      heads * dim,
      input.size(0),
      max_length,
      dim,
      strides);
  C10_MUSA_KERNEL_LAUNCH_CHECK();
  return padded;
}

Tensor PackFlashAttention(
    const Tensor& padded,
    const Tensor& offsets,
    int64_t total_length) {
  TORCH_CHECK(
      padded.is_musa() && padded.element_size() == sizeof(uint16_t) &&
          offsets.defined() && offsets.is_contiguous(),
      "PackFlashAttention expects a 16-bit MUSA tensor and contiguous offsets");
  const auto contig_padded = padded.contiguous();
  const auto heads = contig_padded.size(2);
  const auto dim = contig_padded.size(3);
  auto packed = at::empty({total_length, heads, dim}, contig_padded.options());
  if (total_length == 0 || heads * dim == 0) {
    return packed;
  }
  PackRows<<<
      Blocks(total_length),
      kThreads,
      0,
      c10::musa::getCurrentMUSAStream()>>>(
      static_cast<const uint16_t*>(contig_padded.const_data_ptr()),
      static_cast<uint16_t*>(packed.mutable_data_ptr()),
      DataPtrOrNull(offsets),
      padded.size(0),
      total_length,
      heads * dim,
      padded.size(1));
  C10_MUSA_KERNEL_LAUNCH_CHECK();
  return packed;
}

Tensor MakeFlashAttentionMask(
    const Tensor& query,
    const Tensor& key,
    const Tensor& query_offsets,
    const Tensor& key_offsets,
    const Tensor& used_key_lengths,
    int64_t batch,
    int64_t max_q,
    int64_t max_k,
    int64_t window_left,
    int64_t window_right) {
  auto mask = at::empty({batch, 1, max_q, max_k}, query.options().dtype(kBool));
  const auto rows = batch * max_q;
  if (rows == 0 || max_k == 0) {
    return mask;
  }
  MakeMask<<<Blocks(rows), kThreads, 0, c10::musa::getCurrentMUSAStream()>>>(
      static_cast<unsigned char*>(mask.mutable_data_ptr()),
      DataPtrOrNull(query_offsets),
      DataPtrOrNull(key_offsets),
      DataPtrOrNull(used_key_lengths),
      rows,
      query.size(0),
      key.size(0),
      max_q,
      max_k,
      std::min(window_left, max_q + max_k),
      std::min(window_right, max_q + max_k));
  C10_MUSA_KERNEL_LAUNCH_CHECK();
  return mask;
}

} // namespace at::musa
