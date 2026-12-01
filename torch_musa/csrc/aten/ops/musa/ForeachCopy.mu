#include <ATen/Dispatch.h>
#include <ATen/OpMathType.h>
#include <ATen/native/ForeachUtils.h>
#include <ATen/ops/_foreach_copy_native.h>
#include <torch/library.h>
#include <ATen/native/musa/ForeachFunctors.muh>
#include <ATen/native/musa/MemoryAccess.muh>
#include <ATen/native/musa/MultiTensorApply.muh>

#include "torch_musa/csrc/aten/musa/MUSAContext.h"

#include <algorithm>
#include <limits>
#include <type_traits>

namespace at::musa {
namespace {

using at::native::kILP;
using at::native::store_args;

constexpr int64_t kCopyChunkSize = 16384;
constexpr int64_t kCopyMixedChunkSize = 1024;
constexpr int kCopyMixedVectorWidth = 32;
constexpr int kCopyBlockSize = 1024;
constexpr int kCopyMaxTensors = 64;
constexpr uint32_t kLimitedLaunchArch = 310;

struct CopyMetadata {
  const void* src[kCopyMaxTensors];
  void* dst[kCopyMaxTensors];
  int64_t numel[kCopyMaxTensors];
  int64_t block_end[kCopyMaxTensors];
  int count;
};
static_assert(sizeof(CopyMetadata) + sizeof(double) <= 4096);

int get_launch_block_count(int64_t blocks) {
  if (at::musa::getMUSAArch() >= kLimitedLaunchArch) {
    return static_cast<int>(blocks);
  }
  const int64_t max_blocks =
      static_cast<int64_t>(
          at::musa::getCurrentDeviceProperties()->multiProcessorCount) *
      2;
  return static_cast<int>(std::min(blocks, max_blocks));
}

template <typename dst_t, typename src_t, bool apply_mul, bool wide = false>
C10_LAUNCH_BOUNDS_1(kCopyBlockSize)
__global__ void copy_kernel(
    CopyMetadata tensor_list,
    at::opmath_type<dst_t> multiplier) {
  using opmath_t = at::opmath_type<dst_t>;
  constexpr auto chunk_size = wide ? kCopyMixedChunkSize : kCopyChunkSize;
  const int64_t total_blocks = tensor_list.block_end[tensor_list.count - 1];
  for (int64_t block_idx = blockIdx.x; block_idx < total_blocks;
       block_idx += gridDim.x) {
    int tensor_loc;
    if (wide && kCopyMixedChunkSize / kCopyMixedVectorWidth == 32 &&
        tensor_list.count > 1 && tensor_list.count <= 32) {
      // Count the tensor boundaries preceding this block in one warp.
      const bool before = threadIdx.x < tensor_list.count &&
          block_idx >= tensor_list.block_end[threadIdx.x];
      tensor_loc = __popc(__ballot_sync(0xffffffff, before));
    } else {
      int low = 0;
      int high = tensor_list.count - (wide ? 1 : 0);
      while (low < high) {
        const int mid = (low + high) / 2;
        if (block_idx < tensor_list.block_end[mid]) {
          high = mid;
        } else {
          low = mid + 1;
        }
      }
      tensor_loc = low;
    }
    const int64_t chunk_idx = block_idx -
        (tensor_loc == 0 ? 0 : tensor_list.block_end[tensor_loc - 1]);
    auto numel = tensor_list.numel[tensor_loc];

    src_t* src_ptr = (src_t*)tensor_list.src[tensor_loc];
    src_ptr += chunk_idx * chunk_size;
    dst_t* dst_ptr = (dst_t*)tensor_list.dst[tensor_loc];
    dst_ptr += chunk_idx * chunk_size;

    constexpr int vector_width = wide ? kCopyMixedVectorWidth : 8;
    using src_vec = at::native::memory::aligned_vector<src_t, vector_width>;
    using dst_vec = at::native::memory::aligned_vector<dst_t, vector_width>;
    const bool all_aligned =
        reinterpret_cast<uintptr_t>(src_ptr) % alignof(src_vec) == 0 &&
        reinterpret_cast<uintptr_t>(dst_ptr) % alignof(dst_vec) == 0;
    numel -= chunk_idx * chunk_size;
    dst_t dst_values[kILP];

    if (numel % vector_width == 0 && chunk_size % vector_width == 0 &&
        all_aligned) {
      for (int64_t start = threadIdx.x;
           start * vector_width < numel && start * vector_width < chunk_size;
           start += wide ? chunk_size / vector_width : blockDim.x) {
        if constexpr (wide) {
          constexpr int part_width = vector_width / 2;
          using src_part =
              at::native::memory::aligned_vector<src_t, part_width>;
          using dst_part =
              at::native::memory::aligned_vector<dst_t, part_width>;
#pragma unroll
          for (int part = 0; part < 2; ++part) {
            const auto values =
                reinterpret_cast<const src_part*>(src_ptr)[start * 2 + part];
            dst_part result;
#pragma unroll
            for (int index = 0; index < part_width; ++index) {
              if constexpr (apply_mul) {
                result.val[index] = static_cast<dst_t>(
                    static_cast<opmath_t>(values.val[index]) * multiplier);
              } else {
                result.val[index] = static_cast<dst_t>(values.val[index]);
              }
            }
            reinterpret_cast<dst_part*>(dst_ptr)[start * 2 + part] = result;
          }
        } else {
          const auto values = reinterpret_cast<const src_vec*>(src_ptr)[start];
          dst_vec result;
#pragma unroll
          for (int index = 0; index < vector_width; ++index) {
            if constexpr (apply_mul) {
              result.val[index] = static_cast<dst_t>(
                  static_cast<opmath_t>(values.val[index]) * multiplier);
            } else {
              result.val[index] = static_cast<dst_t>(values.val[index]);
            }
          }
          reinterpret_cast<dst_vec*>(dst_ptr)[start] = result;
        }
      }
    } else {
      for (int64_t start = 0; start < numel && start < chunk_size;
           start += blockDim.x * kILP) {
#pragma unroll
        for (int index = 0; index < kILP; ++index) {
          const auto offset = start + threadIdx.x + index * blockDim.x;
          if (offset < numel && offset < chunk_size) {
            if constexpr (apply_mul) {
              dst_values[index] = static_cast<dst_t>(
                  static_cast<opmath_t>(src_ptr[offset]) * multiplier);
            } else {
              dst_values[index] = static_cast<dst_t>(src_ptr[offset]);
            }
          }
        }
        store_args(dst_ptr, dst_values, start, chunk_size, numel);
      }
    }
  }
}

template <typename dst_t, typename src_t, bool apply_mul>
void launch_copy(
    at::TensorList dst,
    at::TensorList src,
    at::opmath_type<dst_t> multiplier = 0) {
  const c10::musa::MUSAGuard device_guard(dst[0].device());
  size_t index = 0;
  while (index < src.size()) {
    CopyMetadata metadata{};
    int64_t blocks = 0;
    for (; index < src.size() && metadata.count < kCopyMaxTensors; ++index) {
      const auto numel = src[index].numel();
      if (numel == 0) {
        continue;
      }
      const int loc = metadata.count++;
      metadata.src[loc] = src[index].const_data_ptr();
      metadata.dst[loc] = dst[index].mutable_data_ptr();
      metadata.numel[loc] = numel;
      blocks += (numel - 1) / kCopyChunkSize + 1;
      metadata.block_end[loc] = blocks;
    }
    if (metadata.count != 0) {
      TORCH_CHECK(
          blocks <= std::numeric_limits<int>::max(),
          "foreach copy grid exceeds the supported block count");
      if constexpr (sizeof(src_t) == 2 && std::is_same_v<dst_t, float>) {
        using wide_src =
            at::native::memory::aligned_vector<src_t, kCopyMixedVectorWidth>;
        using wide_dst =
            at::native::memory::aligned_vector<dst_t, kCopyMixedVectorWidth>;
        // Keep the original path for small batches and partial vectors.
        bool use_wide = blocks >= kCopyBlockSize;
        for (int loc = 0; use_wide && loc < metadata.count; ++loc) {
          const auto src_address =
              reinterpret_cast<uintptr_t>(metadata.src[loc]);
          const auto dst_address =
              reinterpret_cast<uintptr_t>(metadata.dst[loc]);
          use_wide = metadata.numel[loc] % kCopyMixedVectorWidth == 0 &&
              src_address % alignof(wide_src) == 0 &&
              dst_address % alignof(wide_dst) == 0;
        }
        if (use_wide) {
          blocks = 0;
          for (int loc = 0; loc < metadata.count; ++loc) {
            blocks += (metadata.numel[loc] - 1) / kCopyMixedChunkSize + 1;
            metadata.block_end[loc] = blocks;
          }
          TORCH_CHECK(
              blocks <= std::numeric_limits<int>::max(),
              "foreach copy grid exceeds the supported block count");
          const int launch_blocks = get_launch_block_count(blocks);
          copy_kernel<dst_t, src_t, apply_mul, true>
              <<<launch_blocks,
                 kCopyMixedChunkSize / kCopyMixedVectorWidth,
                 0,
                 at::musa::getCurrentMUSAStream()>>>(metadata, multiplier);
          C10_MUSA_KERNEL_LAUNCH_CHECK();
          continue;
        }
      }
      const int block_size = blocks >= kCopyBlockSize ? kCopyBlockSize : 512;
      const int launch_blocks = get_launch_block_count(blocks);
      copy_kernel<dst_t, src_t, apply_mul>
          <<<launch_blocks, block_size, 0, at::musa::getCurrentMUSAStream()>>>(
              metadata, multiplier);
      C10_MUSA_KERNEL_LAUNCH_CHECK();
    }
  }
}

bool can_use_fast_path(at::TensorList dst, at::TensorList src) {
  const auto is_supported_dtype = [](at::ScalarType dtype) {
    return dtype == at::kHalf || dtype == at::kBFloat16 ||
        dtype == at::kFloat || dtype == at::kDouble;
  };
  return dst[0].device().type() == c10::DeviceType::PrivateUse1 &&
      is_supported_dtype(dst[0].scalar_type()) &&
      is_supported_dtype(src[0].scalar_type()) &&
      at::native::_check_tensors_share_device_and_dtype(
             {dst, src}, /*skip_cross_list_dtype_check=*/true) &&
      at::native::_check_tensors_share_sizes_and_strides({dst, src});
}

void slow_copy_mul(at::TensorList dst, at::TensorList src, double multiplier) {
  for (const auto index : c10::irange(dst.size())) {
    const auto compute_dtype =
        dst[index].scalar_type() == at::kDouble ? at::kDouble : at::kFloat;
    dst[index].copy_(src[index].to(compute_dtype).mul(multiplier));
  }
}

} // namespace

void ForeachCopy_(at::TensorList self, at::TensorList src, bool non_blocking) {
  at::native::check_foreach_api_restrictions(self, src);
  for (const auto index : c10::irange(self.size())) {
    if (self[index].is_conj() || self[index].is_neg() || src[index].is_conj() ||
        src[index].is_neg()) {
      return at::native::foreach_tensor_copy_list_kernel_slow_(
          self, src, non_blocking);
    }
  }
  if (!can_use_fast_path(self, src)) {
    return at::native::foreach_tensor_copy_list_kernel_cuda_(
        self, src, non_blocking);
  }

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      self[0].scalar_type(),
      "foreach_copy_musa",
      [&]() {
        using dst_t = scalar_t;
        AT_DISPATCH_FLOATING_TYPES_AND2(
            at::ScalarType::Half,
            at::ScalarType::BFloat16,
            src[0].scalar_type(),
            "foreach_copy_musa_source",
            [&]() { launch_copy<dst_t, scalar_t, false>(self, src); });
      });
  at::native::increment_version(self);
}

void ForeachCopyMul_(
    at::TensorList dst,
    at::TensorList src,
    double multiplier) {
  at::native::check_foreach_api_restrictions(dst, src);
  bool has_lazy_view = false;
  for (const auto index : c10::irange(dst.size())) {
    TORCH_CHECK(
        dst[index].device().type() == c10::DeviceType::PrivateUse1 &&
            src[index].device().type() == c10::DeviceType::PrivateUse1,
        "foreach_copy_mul_ expects MUSA tensors");
    TORCH_CHECK(
        dst[index].is_floating_point() && src[index].is_floating_point(),
        "foreach_copy_mul_ only supports floating-point tensors");
    has_lazy_view |= dst[index].is_conj() || dst[index].is_neg() ||
        src[index].is_conj() || src[index].is_neg();
  }
  if (has_lazy_view || !can_use_fast_path(dst, src)) {
    slow_copy_mul(dst, src, multiplier);
    return;
  }

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      dst[0].scalar_type(),
      "foreach_copy_mul_musa",
      [&]() {
        using dst_t = scalar_t;
        using opmath_t = at::opmath_type<dst_t>;
        AT_DISPATCH_FLOATING_TYPES_AND2(
            at::ScalarType::Half,
            at::ScalarType::BFloat16,
            src[0].scalar_type(),
            "foreach_copy_mul_musa_source",
            [&]() {
              launch_copy<dst_t, scalar_t, true>(
                  dst, src, static_cast<opmath_t>(multiplier));
            });
      });
  at::native::increment_version(dst);
}

} // namespace at::musa

TORCH_LIBRARY_FRAGMENT(musa, m) {
  m.def(
      "foreach_copy_mul_(Tensor(a!)[] dst, Tensor[] src, float multiplier) -> ()");
}

TORCH_LIBRARY_IMPL(musa, PrivateUse1, m) {
  m.impl("foreach_copy_mul_", TORCH_FN(at::musa::ForeachCopyMul_));
}
