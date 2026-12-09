#include <ATen/Config.h>
#include <ATen/ExpandUtils.h>
#include <ATen/native/Pool.h>
#include <torch/library.h>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#include <ATen/NativeFunctions.h>
#else
#include <ATen/ops/empty_strided.h>
#include <ATen/ops/sort.h>
#include <ATen/ops/sort_native.h>
#include <ATen/ops/sort_ops.h>
#endif

#include "torch_musa/csrc/aten/mudnn/Sort.h"
#include "torch_musa/csrc/aten/ops/TensorFactory.h"
#include "torch_musa/csrc/aten/utils/MudnnUtils.h"
#include "torch_musa/csrc/aten/utils/Utils.h"

using namespace ::at::musa;

#include <mudnn.h>

namespace at {
namespace musa {

void SortCall(
    Tensor& values,
    Tensor& indices,
    const Tensor& in,
    int64_t dim,
    bool descending,
    bool stable) {
  if C10_UNLIKELY (in.numel() == 0) {
    return;
  }
  if (in.dim() == 0 && in.numel() == 1) {
    values.copy_(in);
    indices.zero_();
    return;
  }
  muTensor input_ = CreateMUTensor(in);
  muTensor values_ = CreateMUTensor(values);
  muTensor indices_ = CreateMUTensor(indices);

  muHandle& h = GetMudnnHandle();
  ::musa::dnn::Sort mSort;
  ::at::musa::SetSort(mSort, dim, descending, stable);
  CHECK_MUDNN_STATUS(
      mSort.Run(h, values_, indices_, input_, InternalMemAlloc),
      "Sort run kernel failed");
}

std::tuple<Tensor&, Tensor&> SortOut(
    const Tensor& self,
    int64_t dim,
    bool descending,
    Tensor& values,
    Tensor& indices) {
  if (C10_UNLIKELY(self.numel() == 0)) {
    return std::forward_as_tuple(values, indices);
  }
  c10::musa::MUSAGuard device_guard(self.device());
  int64_t dim_ = maybe_wrap_dim(dim, self.dim(), true);
  auto self_ = self.contiguous();
  values.resize_(self_.sizes());
  indices.resize_(self_.sizes());

  // default statble is false
  SortCall(values, indices, self_, dim_, descending, false);
  return std::forward_as_tuple(values, indices);
}

std::tuple<Tensor, Tensor> Sort(
    const Tensor& self,
    int64_t dim,
    bool descending) {
  auto self_ = self.contiguous();
  Tensor values = at::empty(self_.sizes(), self_.options());
  Tensor indices = at::empty(self_.sizes(), self_.options().dtype(kLong));

  return SortOut(self_, dim, descending, values, indices);
}

std::tuple<Tensor&, Tensor&> SortStableOut(
    const Tensor& self,
    c10::optional<bool> stable,
    int64_t dim,
    bool descending,
    Tensor& values,
    Tensor& indices) {
  if (C10_UNLIKELY(self.numel() == 0)) {
    return std::forward_as_tuple(values, indices);
  }
  c10::musa::MUSAGuard device_guard(self.device());
  int64_t dim_ = maybe_wrap_dim(dim, self.dim(), true);
  auto self_ = self.contiguous();
  values.resize_(self_.sizes());
  indices.resize_(self_.sizes());

  TORCH_INTERNAL_ASSERT(
      stable.has_value(),
      "sort_out(): c10::optional<bool> for stable has to have value.");
  bool stable_ = stable.value();

  // muDNN only supports contiguous input/output.  If the caller-visible
  // output layout is strided, compute into contiguous temporaries and copy
  // back so that the output still satisfies the structured meta contract.
  const bool needs_copy_back =
      !values.is_contiguous() || !indices.is_contiguous();
  Tensor values_out =
      needs_copy_back ? at::empty(self_.sizes(), values.options()) : values;
  Tensor indices_out =
      needs_copy_back ? at::empty(self_.sizes(), indices.options()) : indices;

  SortCall(values_out, indices_out, self_, dim_, descending, stable_);
  if (needs_copy_back) {
    values.copy_(values_out);
    indices.copy_(indices_out);
  }
  return std::forward_as_tuple(values, indices);
}

std::tuple<Tensor, Tensor> SortStable(
    const Tensor& self,
    c10::optional<bool> stable,
    int64_t dim,
    bool descending) {
  // Match the structured meta kernel: preserve the input layout when it is
  // non-overlapping and dense, otherwise use the inferred dense strides.
  std::vector<int64_t> strides = self.is_non_overlapping_and_dense()
      ? self.strides().vec()
      : at::infer_dense_strides(self.sizes(), self.strides());
  Tensor values = at::empty_strided(self.sizes(), strides, self.options());
  Tensor indices =
      at::empty_strided(self.sizes(), strides, self.options().dtype(kLong));

  return SortStableOut(self, stable, dim, descending, values, indices);
}

Tensor ArgsortStable(
    const Tensor& self,
    bool stable,
    int64_t dim,
    bool descending) {
  return std::get<1>(at::sort(self, stable, dim, descending));
}

} // namespace musa
} // namespace at
