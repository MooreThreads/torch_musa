#include <ATen/core/Tensor.h>
#include <ATen/native/BucketizationUtils.h>
#include <ATen/native/Resize.h>

#include <optional>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#include <ATen/NativeFunctions.h>
#else
#include <ATen/ops/bucketize_native.h>
#include <ATen/ops/empty.h>
#endif

#include "torch_musa/csrc/aten/ops/Bucketize.h"

namespace at {
namespace musa {

Tensor& BucketizeOut(
    const Tensor& self,
    const Tensor& boundaries,
    bool out_int32,
    bool right,
    Tensor& result) {
  TORCH_CHECK(
      boundaries.dim() == 1,
      "boundaries tensor must be 1 dimension, but got dim(",
      boundaries.dim(),
      ")");
  at::native::searchsorted_pre_check(
      boundaries, self, result, out_int32, right, std::nullopt, Tensor());
  at::native::resize_output(result, self.sizes());
  if (self.numel() == 0) {
    return result;
  }

  Tensor trimmed_input, trimmed_boundaries;
  at::native::searchsorted_maybe_trim_input_tensors(
      trimmed_input, trimmed_boundaries, self, boundaries);
  Tensor out = result.is_contiguous()
      ? result
      : at::empty(result.sizes(), result.options());
  at::native::BucketizeRun(
      out,
      trimmed_input.defined() ? trimmed_input : self,
      trimmed_boundaries.defined() ? trimmed_boundaries : boundaries,
      right);
  if (!result.is_contiguous()) {
    result.copy_(out);
  }

  return result;
}

Tensor Bucketize(
    const Tensor& self,
    const Tensor& boundaries,
    bool out_int32,
    bool right) {
  const auto out_dtype = out_int32 ? at::kInt : at::kLong;
  Tensor result = at::empty({0}, self.options().dtype(out_dtype));
  BucketizeOut(self, boundaries, out_int32, right, result);
  return result;
}

Tensor Bucketize(
    const Scalar& self,
    const Tensor& boundaries,
    bool out_int32,
    bool right) {
  const Tensor& scalar_tensor =
      at::native::searchsorted_scalar_tensor(self, boundaries.device());
  return Bucketize(scalar_tensor, boundaries, out_int32, right);
}

} // namespace musa
} // namespace at
