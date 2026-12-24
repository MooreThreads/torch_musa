#include <ATen/Config.h>
#include <ATen/ExpandUtils.h>
#include <ATen/NativeFunctions.h>
#include <ATen/TensorUtils.h>
#include <ATen/WrapDimUtils.h>
#include <ATen/native/ReduceOpsUtils.h>
#include <torch/library.h>

#include "torch_musa/csrc/aten/mudnn/Softmax.h"
#include "torch_musa/csrc/aten/ops/SoftmaxKernel.h"
#include "torch_musa/csrc/aten/ops/TensorFactory.h"
#include "torch_musa/csrc/aten/utils/MudnnUtils.h"
#include "torch_musa/csrc/aten/utils/Utils.h"

#include <mudnn.h>

namespace at {
namespace musa {
using SOFTMAX_MODE = ::musa::dnn::Softmax::Mode;

const char* HalfConversionMsg = "conversion is supported for Half type only";

void CheckSoftmaxBackwardDtype(
    ScalarType grad_dtype,
    ScalarType output_dtype,
    ScalarType input_dtype) {
  TORCH_CHECK(
      grad_dtype == output_dtype,
      "expected grad_output and output types to match");
  TORCH_CHECK(
      grad_dtype == input_dtype ||
          (grad_dtype == at::kFloat && input_dtype == at::kHalf),
      "expected input and grad types to match, or input to be at::Half "
      "and grad to be at::Float");
}

void SoftMaxCall(
    const Tensor& output,
    const int64_t dim,
    const Tensor& input,
    SOFTMAX_MODE mode) {
  muHandle& h = GetMudnnHandle();
  ::musa::dnn::Softmax softmax;
  auto input_m = CreateMUTensor(input);
  auto output_m = CreateMUTensor(output);
  const int64_t dim_ = maybe_wrap_dim(dim, input.dim());
  ::at::musa::SetSoftmax(softmax, mode, static_cast<int>(dim_));
  CHECK_MUDNN_STATUS(softmax.Run(h, output_m, input_m), "Run");
}

void SoftmaxImpl(
    const Tensor& input,
    const int64_t dim,
    const bool half_to_float,
    SOFTMAX_MODE mode,
    const Tensor& output) {
  if (half_to_float) {
    TORCH_CHECK(input.scalar_type() == at::kHalf, HalfConversionMsg);
    TORCH_CHECK(
        output.scalar_type() == at::kFloat,
        "softmax with half_to_float expects Float32 output, got ",
        output.scalar_type());
    if (mode == SOFTMAX_MODE::LOGSOFTMAX) {
      LogSoftmaxHalfToFloatOut(input, dim, output);
    } else {
      SoftmaxHalfToFloatOut(input, dim, output);
    }
    return;
  }
  if (input.numel() == 0) {
    return;
  }
  auto contiguous_input =
      FormatContiguous(input.alias(), at::MemoryFormat::Contiguous);
  const bool need_copy = !output.is_contiguous(at::MemoryFormat::Contiguous);
  auto contiguous_output =
      FormatContiguous(output.alias(), at::MemoryFormat::Contiguous);
  SoftMaxCall(contiguous_output, dim, contiguous_input, mode);
  if (need_copy) {
    output.copy_(contiguous_output);
  }
}

void SoftmaxBwdInternal(
    const Tensor& grad_output,
    const Tensor& output,
    const int64_t dim,
    ScalarType input_dtype,
    const char* op_name,
    SOFTMAX_MODE mode,
    const Tensor& grad_input) {
  const bool half_to_float = grad_output.scalar_type() != input_dtype;
  if (half_to_float) {
    TORCH_CHECK(
        grad_output.scalar_type() == at::kFloat &&
            output.scalar_type() == at::kFloat && input_dtype == at::kHalf &&
            grad_input.scalar_type() == at::kHalf,
        "expected Float32 grad_output/output and Float16 grad_input for "
        "half_to_float softmax backward");
    if (mode == SOFTMAX_MODE::LOGSOFTMAX) {
      LogSoftmaxBackwardHalfToFloatOut(grad_output, output, dim, grad_input);
    } else {
      SoftmaxBackwardHalfToFloatOut(grad_output, output, dim, grad_input);
    }
    return;
  }
  const int64_t dim_ = maybe_wrap_dim(dim, grad_output.dim());

  if (output.numel() == 0) {
    return;
  }
  auto contiguous_grad_output =
      FormatContiguous(grad_output.alias(), at::MemoryFormat::Contiguous);
  auto contiguous_output =
      FormatContiguous(output.alias(), at::MemoryFormat::Contiguous);
  muHandle& h = GetMudnnHandle();
  ::musa::dnn::Softmax softmax;
  auto mt_grad_output = CreateMUTensor(contiguous_grad_output);
  auto mt_output = CreateMUTensor(contiguous_output);
  const bool need_copy =
      !grad_input.is_contiguous(at::MemoryFormat::Contiguous);
  auto contiguous_grad_input =
      FormatContiguous(grad_input.alias(), at::MemoryFormat::Contiguous);
  auto mt_grad_input = CreateMUTensor(contiguous_grad_input);
  ::at::musa::SetSoftmax(softmax, mode, static_cast<int>(dim_));
  CHECK_MUDNN_STATUS(
      softmax.RunBwd(h, mt_grad_input, mt_output, mt_grad_output), "Run");
  if (need_copy) {
    grad_input.copy_(contiguous_grad_input);
  }
}

TORCH_IMPL_FUNC(SoftmaxOutBwd)
(const Tensor& grad_output,
 const Tensor& output,
 int64_t dim,
 ScalarType input_dtype,
 const Tensor& grad_input) {
  CheckSoftmaxBackwardDtype(
      grad_output.scalar_type(), output.scalar_type(), input_dtype);
  if (grad_output.scalar_type() == kDouble) {
    SoftmaxBackwardDoubleOut(grad_output, output, dim, grad_input);
    return;
  }
  SoftmaxBwdInternal(
      grad_output,
      output,
      dim,
      input_dtype,
      "softmax_backward",
      SOFTMAX_MODE::SOFTMAX,
      grad_input);
}

TORCH_IMPL_FUNC(LogSoftmaxDataOutBwd)
(const Tensor& grad_output,
 const Tensor& output,
 int64_t dim,
 ScalarType input_dtype,
 const Tensor& out) {
  CheckSoftmaxBackwardDtype(
      grad_output.scalar_type(), output.scalar_type(), input_dtype);
  if (grad_output.scalar_type() == kDouble) {
    LogSoftmaxBackwardDoubleOut(grad_output, output, dim, out);
    return;
  }
  SoftmaxBwdInternal(
      grad_output,
      output,
      dim,
      input_dtype,
      "logsoftmax_backward",
      SOFTMAX_MODE::LOGSOFTMAX,
      out);
}

TORCH_IMPL_FUNC(SoftmaxOut)
(const Tensor& self,
 const int64_t dim,
 const bool half_to_float,
 const Tensor& output) {
  if (self.scalar_type() == kDouble) {
    TORCH_CHECK(!half_to_float, HalfConversionMsg);
    SoftmaxDoubleOut(self, dim, output);
    return;
  }
  SoftmaxImpl(self, dim, half_to_float, SOFTMAX_MODE::SOFTMAX, output);
}

TORCH_IMPL_FUNC(LogSoftmaxOut)
(const Tensor& self,
 const int64_t dim,
 const bool half_to_float,
 const Tensor& output) {
  if (self.scalar_type() == kDouble) {
    TORCH_CHECK(!half_to_float, HalfConversionMsg);
    LogSoftmaxDoubleOut(self, dim, output);
    return;
  }
  SoftmaxImpl(self, dim, half_to_float, SOFTMAX_MODE::LOGSOFTMAX, output);
}

Tensor& LogSumExpOutImpl(Tensor& result, const Tensor& self, IntArrayRef dims) {
  auto run_logsumexp = [](Tensor& result, const Tensor& self, int dim) {
    c10::musa::MUSAGuard device_guard(self.device());

    Tensor self_contig = FormatContiguous(self, at::MemoryFormat::Contiguous);
    Tensor result_contig =
        FormatContiguous(result, at::MemoryFormat::Contiguous);
    muHandle& h = GetMudnnHandle();
    ::musa::dnn::Softmax desc;
    auto input_m = CreateMUTensor(self_contig);
    auto output_m = CreateMUTensor(result_contig);
    ::at::musa::SetSoftmax(desc, ::musa::dnn::Softmax::Mode::LOGSUMEXP, dim);
    CHECK_MUDNN_STATUS(desc.Run(h, output_m, input_m), "Run");
    if (!result.is_contiguous()) {
      result.copy_(result_contig);
    }
  };

  if (dims.size() > 1) {
    Tensor cur_self = self;
    Tensor cur_result;
    int dims_size = dims.size();
    for (int i = 0; i < dims_size; ++i) {
      DimVector cur_dim({dims[i]});
      maybe_wrap_dims(cur_dim, self.dim());
      if (i == (dims_size - 1)) {
        cur_result = result;
      } else {
        auto cur_shape =
            at::meta::get_reduction_shape(cur_self, cur_dim, /*keepdim=*/true);
        cur_result = at::empty(
            cur_shape,
            result.options().memory_format(at::MemoryFormat::Contiguous));
      }
      run_logsumexp(cur_result, cur_self, static_cast<int>(cur_dim[0]));
      cur_self = cur_result;
    }
  } else {
    run_logsumexp(result, self, static_cast<int>(dims[0]));
  }

  return result;
}

Tensor& LogSumExpOut(
    const Tensor& self,
    IntArrayRef dims,
    bool keepdim,
    Tensor& result) {
  c10::musa::MUSAGuard device_guard(self.device());
  TORCH_MUSA_CHECK_FLOATING_TYPES(result.scalar_type(), "LogSumExpOut");

  if (at::isIntegralType(self.scalar_type(), /*includeBool=*/true)) {
    // for integral inputs, promote input to default floating type.
    auto default_dtype = at::typeMetaToScalarType(c10::get_default_dtype());
    LogSumExpOutImpl(result, self.to(default_dtype), dims);
  } else {
    LogSumExpOutImpl(result, self, dims);
  }

  return result;
}

Tensor LogSumExp(const Tensor& self, IntArrayRef dims, bool keepdim) {
  TensorOptions result_options;
  DimVector dims_vec(dims);
  maybe_wrap_dims(dims_vec, self.dim());
  auto shape = at::meta::get_reduction_shape(self, dims_vec, keepdim);

  if (at::isIntegralType(self.scalar_type(), /*includeBool=*/true)) {
    // even for integral inputs, result is floating dtype
    auto default_dtype = at::typeMetaToScalarType(c10::get_default_dtype());
    result_options = self.options().dtype(default_dtype);
  } else {
    result_options = self.options();
  }
  auto result = at::empty(
      shape, result_options.memory_format(at::MemoryFormat::Contiguous));
  return LogSumExpOut(self, dims_vec, keepdim, result);
}

} // namespace musa
} // namespace at
