#include <ATen/WrapDimUtils.h>
#include <ATen/native/Sorting.h>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#include <ATen/NativeFunctions.h>
#else
#include <ATen/ops/empty.h>
#include <ATen/ops/sort_native.h>
#endif

#include "torch_musa/csrc/aten/mudnn/Sort.h"
#include "torch_musa/csrc/aten/utils/MudnnUtils.h"

namespace at {
namespace musa {

void SortCall(
    const Tensor& values,
    const Tensor& indices,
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
  // muDNN Sort doesn't support Double/Bool, so use the CUDA-porting kernels,
  // which match the upstream CUDA sort implementation.
  if (C10_UNLIKELY(
          in.scalar_type() == at::ScalarType::Double ||
          in.scalar_type() == at::ScalarType::Bool)) {
    at::native::sort_stub(
        in.device().type(), in, values, indices, dim, descending, stable);
    return;
  }

  // muDNN only supports contiguous input/output.  If the caller-visible
  // output layout is strided, compute into contiguous temporaries and copy
  // back so that the output still satisfies the structured meta contract.
  auto contiguous_input = in.contiguous();
  const bool needs_copy_back =
      !values.is_contiguous() || !indices.is_contiguous();
  Tensor values_out =
      needs_copy_back ? at::empty(in.sizes(), values.options()) : values;
  Tensor indices_out =
      needs_copy_back ? at::empty(in.sizes(), indices.options()) : indices;

  muTensor input_ = CreateMUTensor(contiguous_input);
  muTensor values_ = CreateMUTensor(values_out);
  muTensor indices_ = CreateMUTensor(indices_out);

  muHandle& h = GetMudnnHandle();
  ::musa::dnn::Sort mSort;
  ::at::musa::SetSort(mSort, dim, descending, stable);
  CHECK_MUDNN_STATUS(
      mSort.Run(h, values_, indices_, input_, InternalMemAlloc),
      "Sort run kernel failed");
  if (needs_copy_back) {
    values.copy_(values_out);
    indices.copy_(indices_out);
  }
}

TORCH_IMPL_FUNC(SortStableOut)
(const Tensor& self,
 std::optional<bool> stable,
 int64_t dim,
 bool descending,
 const Tensor& values,
 const Tensor& indices) {
  dim = maybe_wrap_dim(dim, self.dim());
  SortCall(values, indices, self, dim, descending, stable.value_or(false));
}

} // namespace musa
} // namespace at
