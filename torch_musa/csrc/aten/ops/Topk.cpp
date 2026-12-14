#include <ATen/Config.h>
#include <ATen/NativeFunctions.h>
#include <ATen/native/Pool.h>
#include <torch/library.h>

#include <limits>

#include "torch_musa/csrc/aten/mudnn/TopK.h"
#include "torch_musa/csrc/aten/ops/TensorFactory.h"
#include "torch_musa/csrc/aten/utils/MudnnUtils.h"
#include "torch_musa/csrc/aten/utils/Utils.h"

#include <mudnn.h>

namespace at {
namespace musa {

extern void WideTopKFp32Musa(
    const Tensor& input,
    Tensor& values,
    Tensor& indices,
    int64_t k,
    bool largest,
    bool sorted);

namespace {

constexpr int64_t kWideTopKMinWidth = 5120;
constexpr int64_t kWideTopKMaxSortedK = 2048;

bool CanUseWideFp32TopK(
    const Tensor& self,
    const Tensor& values,
    const Tensor& indices,
    int64_t k,
    int64_t slice_size,
    bool sorted) {
  if (self.scalar_type() != kFloat || values.scalar_type() != kFloat ||
      indices.scalar_type() != kLong) {
    return false;
  }
  if (self.dim() == 0 || slice_size <= kWideTopKMinWidth ||
      slice_size >= std::numeric_limits<int32_t>::max()) {
    return false;
  }
  if (sorted && k > kWideTopKMaxSortedK) {
    return false;
  }
  const int64_t rows = self.numel() / slice_size;
  if (rows <= 0 || rows > std::numeric_limits<int32_t>::max()) {
    return false;
  }
  return true;
}

} // namespace

std::tuple<Tensor&, Tensor&> TopkOut(
    const Tensor& self,
    int64_t k,
    int64_t dim,
    bool largest,
    bool sorted,
    Tensor& values,
    Tensor& indices) {
  TORCH_CHECK(
      self.device().type() == kMUSA,
      "Device of input tensor of TopK must be MTGPU, but now is ",
      self.device());
  TORCH_CHECK(
      values.device().type() == kMUSA,
      "Device of value tensor of TopK must be MTGPU, but now is ",
      values.device());
  TORCH_CHECK(
      indices.device().type() == kMUSA,
      "Device of indices tensor of TopK must be MTGPU, but now is ",
      indices.device());

  c10::musa::MUSAGuard device_guard(self.device());
  int64_t wraped_dim = maybe_wrap_dim(dim, self.dim(), /*wrap_scalar=*/true);
  TORCH_CHECK(
      k >= 0 && k <= (self.dim() > 0 ? self.size(wraped_dim) : 1),
      "selected index k out of range");
  int64_t slice_size = self.dim() == 0 ? 1 : self.size(wraped_dim);
  TORCH_CHECK(k >= 0 && k <= slice_size, "k not in range for dimension");

  // Build the output size, which is the dim being selected set to
  // size k
  DimVector topk_size(self.sizes().vec());
  if (topk_size.size() > 0) {
    topk_size[wraped_dim] = k;
  }
  values.resize_(topk_size);
  indices.resize_(topk_size);

  if (self.numel() == 0 || k == 0) {
    return std::forward_as_tuple(values, indices);
  }

  if (CanUseWideFp32TopK(self, values, indices, k, slice_size, sorted)) {
    const int64_t last_dim = self.dim() - 1;
    if (wraped_dim == last_dim) {
      Tensor self_contig = self.is_contiguous() ? self : self.contiguous();
      const bool values_direct =
          values.is_contiguous() && !values.is_alias_of(self_contig);
      const bool indices_direct = indices.is_contiguous() &&
          !indices.is_alias_of(self_contig) && !indices.is_alias_of(values);
      Tensor values_buf = values_direct
          ? values
          : at::empty(
                topk_size,
                values.options().memory_format(MemoryFormat::Contiguous));
      Tensor indices_buf = indices_direct
          ? indices
          : at::empty(
                topk_size,
                indices.options().memory_format(MemoryFormat::Contiguous));
      WideTopKFp32Musa(
          self_contig, values_buf, indices_buf, k, largest, sorted);
      if (!values_direct) {
        values.copy_(values_buf);
      }
      if (!indices_direct) {
        indices.copy_(indices_buf);
      }
    } else {
      Tensor self_moved = self.movedim(wraped_dim, -1).contiguous();
      DimVector moved_out_size(self_moved.sizes().vec());
      moved_out_size.back() = k;
      Tensor values_buf = at::empty(
          moved_out_size,
          values.options().memory_format(MemoryFormat::Contiguous));
      Tensor indices_buf = at::empty(
          moved_out_size,
          indices.options().memory_format(MemoryFormat::Contiguous));
      WideTopKFp32Musa(self_moved, values_buf, indices_buf, k, largest, sorted);
      values.copy_(values_buf.movedim(-1, wraped_dim));
      indices.copy_(indices_buf.movedim(-1, wraped_dim));
    }
    return std::forward_as_tuple(values, indices);
  }

  auto self_contiguous = FormatContiguous(self, MemoryFormat::Contiguous);

  auto mt_input = CreateMUTensor(self_contiguous);
  muTensor mt_values = CreateMUTensor(values);
  muTensor mt_indices = CreateMUTensor(indices);

  muHandle& h = GetMudnnHandle();
  ::musa::dnn::TopK mTopk;
  ::at::musa::SetTopK(mTopk, k, wraped_dim, largest, sorted);

  CHECK_MUDNN_STATUS(
      mTopk.Run(h, mt_values, mt_indices, mt_input, InternalMemAlloc), "Run");
  return std::forward_as_tuple(values, indices);
}

std::tuple<Tensor, Tensor> Topk(
    const Tensor& self,
    int64_t k,
    int64_t dim,
    bool largest,
    bool sorted) {
  auto values =
      at::empty({0}, self.options().memory_format(MemoryFormat::Contiguous));
  auto indices = at::empty(
      {0}, self.options().memory_format(MemoryFormat::Contiguous).dtype(kLong));
  TopkOut(self, k, dim, largest, sorted, values, indices);
  return std::forward_as_tuple(values, indices);
}

} // namespace musa
} // namespace at
