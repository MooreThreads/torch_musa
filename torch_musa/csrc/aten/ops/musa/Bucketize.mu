#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <ATen/core/Tensor.h>

#include <cstdint>

#include "torch_musa/csrc/aten/musa/MUSAContextLight.h"
#include "torch_musa/csrc/aten/musa/MUSAMacros.muh"
#include "torch_musa/csrc/aten/musa/MUSAMath.muh"
#include "torch_musa/csrc/aten/ops/Bucketize.h"
#include "torch_musa/csrc/aten/utils/Utils.h"
#include "torch_musa/csrc/core/MUSAStream.h"

namespace at {
namespace native {

namespace {

constexpr int kBlockSize = 512;

template <typename DstDtype, typename SrcDtype, bool CacheBoundaries>
__global__ void BucketizeKernel(
    DstDtype* out_ptr,
    const SrcDtype* in_ptr,
    const SrcDtype* bd_ptr,
    bool right,
    int64_t elements,
    int64_t bd_num) {
  if constexpr (CacheBoundaries) {
    __shared__ SrcDtype shared_bd[kBlockSize];
    if (threadIdx.x < bd_num) {
      shared_bd[threadIdx.x] = bd_ptr[threadIdx.x];
    }
    __SYNCTHREADS;
    bd_ptr = shared_bd;
  }

  for (int64_t index =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < elements;
       index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const SrcDtype in_val = in_ptr[index];
    int64_t start_bd = 0;
    int64_t end_bd = bd_num;
    while (start_bd < end_bd) {
      const int64_t mid_bd = start_bd + ((end_bd - start_bd) >> 1);
      const SrcDtype mid_val = bd_ptr[mid_bd];
      // Match PyTorch's search: a NaN input advances toward the end.
      if (right ? !(mid_val > in_val) : !(mid_val >= in_val)) {
        start_bd = mid_bd + 1;
      } else {
        end_bd = mid_bd;
      }
    }
    out_ptr[index] = static_cast<DstDtype>(start_bd);
  }
}

template <typename DstDtype, typename SrcDtype>
void LaunchBucketize(
    Tensor& out,
    const Tensor& in,
    const Tensor& boundaries,
    bool right) {
  const int64_t elements = in.numel();
  const int64_t bd_num = boundaries.numel();
  const int blocks = std::min<int64_t>(
      at::musa::ceil_div<int64_t>(elements, kBlockSize),
      at::musa::getCurrentDeviceProperties()->multiProcessorCount);
  auto stream = c10::musa::getCurrentMUSAStream();
  auto* output = out.mutable_data_ptr<DstDtype>();
  const auto* input = in.const_data_ptr<SrcDtype>();
  const auto* bounds = boundaries.const_data_ptr<SrcDtype>();
  if (bd_num <= kBlockSize) {
    BucketizeKernel<DstDtype, SrcDtype, true>
        <<<blocks, kBlockSize, 0, stream>>>(
            output, input, bounds, right, elements, bd_num);
  } else {
    BucketizeKernel<DstDtype, SrcDtype, false>
        <<<blocks, kBlockSize, 0, stream>>>(
            output, input, bounds, right, elements, bd_num);
  }
  C10_MUSA_KERNEL_LAUNCH_CHECK();
}

} // namespace

void BucketizeRun(
    Tensor& out,
    const Tensor& in,
    const Tensor& boundaries,
    bool right) {
  AT_DISPATCH_ALL_TYPES_AND2(
      at::kHalf, at::kBFloat16, in.scalar_type(), "bucketize_musa", [&] {
        AT_DISPATCH_INDEX_TYPES(out.scalar_type(), "bucketize_musa_out", [&] {
          LaunchBucketize<index_t, scalar_t>(out, in, boundaries, right);
        });
      });
}

} // namespace native
} // namespace at
