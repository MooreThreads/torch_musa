#include <limits>

#include <ATen/TensorIterator.h>
#include <ATen/native/BinaryOps.h>
#include <ATen/native/TensorCompare.h>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#else
#include <ATen/ops/empty_like.h>
#endif

#include "torch_musa/csrc/aten/mudnn/Unary.h"
#include "torch_musa/csrc/aten/ops/ElemwiseHelpers.h"
#include "torch_musa/csrc/aten/utils/MudnnUtils.h"
#include "torch_musa/csrc/aten/utils/Utils.h"
#include "torch_musa/csrc/core/MUSAGuard.h"

namespace at {
namespace musa {

template <typename T>
void CallCLIP(
    const std::string& op_name,
    Tensor& o,
    const Tensor& i,
    T min_val,
    T max_val) {
  if (C10_UNLIKELY(i.numel() == 0)) {
    return;
  }
  auto in = CreateMUTensor(i);
  auto out = CreateMUTensor(o);

  ::musa::dnn::Unary op;
  SetUnary(op, ::musa::dnn::Unary::Mode::CLIP, min_val, max_val);

  muHandle& h = GetMudnnHandle();
  CHECK_MUDNN_STATUS(op.Run(h, out, in), "Run " + op_name);
}

void ClampScalarCall(
    const std::string& op_name,
    Tensor& out,
    const Tensor& self,
    bool has_min,
    const c10::optional<Scalar>& min,
    bool has_max,
    const c10::optional<Scalar>& max) {
  if (C10_UNLIKELY(self.numel() == 0)) {
    TORCH_CHECK(
        out.numel() == 0,
        "clamp output should be empty if input a empty tensor");
    return;
  }
  const auto t_type = self.scalar_type();
  switch (t_type) {
    case ScalarType::Double: {
      auto iter = TensorIterator::unary_op(out, self);
      if (has_min && has_max) {
        at::native::clamp_scalar_stub(
            iter.device_type(), iter, min.value(), max.value());
      } else if (has_min) {
        at::native::clamp_min_scalar_stub(
            iter.device_type(), iter, min.value());
      } else {
        at::native::clamp_max_scalar_stub(
            iter.device_type(), iter, max.value());
      }
      break;
    }
    case ScalarType::Float:
    case ScalarType::Half:
    case ScalarType::BFloat16: {
      // DBL_MIN = 2.22507e-308 which is positive, so we must use lowest or
      // (-max) there !!!
      const double min_val = has_min ? min.value().to<double>()
                                     : std::numeric_limits<double>::lowest();

      const double max_val = has_max ? max.value().to<double>()
                                     : std::numeric_limits<double>::max();
      CallCLIP(op_name, out, self, min_val, max_val);
      break;
    }
    case ScalarType::Long: {
      // LONG_MIN = -9223372036854775808, LONG_MAX = 9223372036854775807
      const int64_t min_val = has_min ? min.value().to<int64_t>()
                                      : std::numeric_limits<int64_t>::min();
      const int64_t max_val = has_max ? max.value().to<int64_t>()
                                      : std::numeric_limits<int64_t>::max();
      CallCLIP(op_name, out, self, min_val, max_val);
      break;
    }
    case ScalarType::Int: {
      // INT_MIN = - 2**32, INT_MAX = 2**32 - 1
      const int32_t min_val = has_min ? min.value().to<int32_t>()
                                      : std::numeric_limits<int32_t>::min();
      const int32_t max_val = has_max ? max.value().to<int32_t>()
                                      : std::numeric_limits<int32_t>::max();
      int64_t min_val_ = (int64_t)min_val;
      int64_t max_val_ = (int64_t)max_val;
      CallCLIP(op_name, out, self, min_val_, max_val_);
      break;
    }
    default:
      TORCH_CHECK(false, "ClampScalar Unsupported tensor dtype: ", t_type);
      throw;
  }
}

namespace {

Tensor ClampTensorImpl(
    const Tensor& output,
    const Tensor& self,
    const c10::optional<Tensor>& min,
    const c10::optional<Tensor>& max) {
  const c10::musa::MUSAGuard device_guard(self.device());
  TORCH_CHECK(
      min.has_value() || max.has_value(),
      "torch.clamp: either min, max or both tensors must be defined");
  MusaTensorIterator iter;
  iter.add_output(output);
  iter.add_input(self);
  if (min.has_value()) {
    iter.add_input(*min);
  }
  if (max.has_value()) {
    iter.add_input(*max);
  }
  TensorIteratorConfig config;
  config.set_check_mem_overlap(true)
      .promote_inputs_to_common_dtype(true)
      .cast_common_dtype_to_outputs(true)
      .enforce_safe_casting_to_output(true);
  iter.build(config);
  TORCH_CHECK(
      !isComplexType(iter.common_dtype()),
      "clamp is not supported for complex types");
  if (iter.numel() != 0) {
    if (iter.common_dtype() == ScalarType::Double) {
      if (min.has_value() && max.has_value()) {
        at::native::clamp_stub(iter.device_type(), iter);
      } else if (min.has_value()) {
        at::native::maximum_stub(iter.device_type(), iter);
      } else {
        at::native::minimum_stub(iter.device_type(), iter);
      }
    } else if (min.has_value() && max.has_value()) {
      TernaryCall(iter, TERNARY_MODE::CLAMP, "clamp");
    } else {
      BinaryCall(
          iter, min.has_value() ? BINARY_MODE::MAX : BINARY_MODE::MIN, "clamp");
    }
  }
  iter.cast_outputs();
  return iter.output();
}

} // namespace

Tensor Clamp(
    const Tensor& self,
    const c10::optional<Scalar>& min,
    const c10::optional<Scalar>& max) {
  const bool has_min = (min.has_value());
  const bool has_max = (max.has_value());
  TORCH_CHECK(
      has_min || has_max,
      "torch.clamp: either min, max or both scalars must be defined")
  const c10::musa::MUSAGuard device_guard(self.device());
  Tensor output = at::empty_like(
      self,
      c10::TensorOptions(self.suggest_memory_format())
          .dtype(self.scalar_type()));

  ClampScalarCall(__func__, output, self, has_min, min, has_max, max);

  return output;
}

Tensor& Clamp_(
    Tensor& self,
    const c10::optional<at::Scalar>& min,
    const c10::optional<at::Scalar>& max) {
  const bool has_min = (min.has_value());
  const bool has_max = (max.has_value());
  TORCH_CHECK(
      has_min || has_max,
      "torch.clamp: either min, max or both scalars must be defined");
  const c10::musa::MUSAGuard device_guard(self.device());
  ClampScalarCall(__func__, self, self, has_min, min, has_max, max);

  return self;
}

Tensor& ClampOut(
    const Tensor& self,
    const c10::optional<Scalar>& min,
    const c10::optional<Scalar>& max,
    Tensor& out) {
  const bool has_min = (min.has_value());
  const bool has_max = (max.has_value());
  TORCH_CHECK(
      has_min || has_max,
      "torch.clamp: either min, max or both scalars must be defined")
  const c10::musa::MUSAGuard device_guard(self.device());

  out.resize_as_(self);
  at::MemoryFormat output_memory_format = out.suggest_memory_format();
  Tensor input = self.suggest_memory_format() == output_memory_format
      ? self
      : FormatContiguous(self, output_memory_format);
  ClampScalarCall(__func__, out, input, has_min, min, has_max, max);

  return out;
}

Tensor ClampMin(const Tensor& self, const Scalar& min) {
  const c10::musa::MUSAGuard device_guard(self.device());
  Tensor output = at::empty_like(
      self,
      c10::TensorOptions(self.suggest_memory_format())
          .dtype(self.scalar_type()));
  ClampScalarCall(
      __func__,
      output,
      self,
      true,
      c10::optional<Scalar>(min),
      false,
      c10::optional<Scalar>());
  return output;
}

Tensor& ClampMin_(Tensor& self, const Scalar& min) {
  const c10::musa::MUSAGuard device_guard(self.device());
  Tensor output = at::empty_like(
      self,
      c10::TensorOptions(self.suggest_memory_format())
          .dtype(self.scalar_type()));
  ClampScalarCall(
      __func__,
      output,
      self,
      true,
      c10::optional<Scalar>(min),
      false,
      c10::optional<Scalar>());
  self.copy_(output);
  return self;
}

Tensor& ClampMinOut(const Tensor& self, const Scalar& min, Tensor& out) {
  const c10::musa::MUSAGuard device_guard(self.device());

  out.resize_as_(self);
  at::MemoryFormat output_memory_format = out.suggest_memory_format();
  Tensor input = self.suggest_memory_format() == output_memory_format
      ? self
      : FormatContiguous(self, output_memory_format);
  ClampScalarCall(
      __func__,
      out,
      input,
      true,
      c10::optional<Scalar>(min),
      false,
      c10::optional<Scalar>());
  return out;
}

Tensor ClampMax(const Tensor& self, const Scalar& max) {
  const c10::musa::MUSAGuard device_guard(self.device());
  Tensor output = at::empty_like(
      self,
      c10::TensorOptions(self.suggest_memory_format())
          .dtype(self.scalar_type()));
  ClampScalarCall(
      __func__,
      output,
      self,
      false,
      c10::optional<Scalar>(),
      true,
      c10::optional<Scalar>(max));
  return output;
}

Tensor& ClampMax_(Tensor& self, const Scalar& max) {
  const c10::musa::MUSAGuard device_guard(self.device());
  Tensor output = at::empty_like(
      self,
      c10::TensorOptions(self.suggest_memory_format())
          .dtype(self.scalar_type()));
  ClampScalarCall(
      __func__,
      output,
      self,
      false,
      c10::optional<Scalar>(),
      true,
      c10::optional<Scalar>(max));
  self.copy_(output);
  return self;
}

Tensor& ClampMaxOut(const Tensor& self, const Scalar& max, Tensor& out) {
  const c10::musa::MUSAGuard device_guard(self.device());

  out.resize_as_(self);
  at::MemoryFormat output_memory_format = out.suggest_memory_format();
  Tensor input = self.suggest_memory_format() == output_memory_format
      ? self
      : FormatContiguous(self, output_memory_format);
  ClampScalarCall(
      __func__,
      out,
      input,
      false,
      c10::optional<Scalar>(),
      true,
      c10::optional<Scalar>(max));
  return out;
}

Tensor& ClampMaxTensorOut(
    const Tensor& self,
    const Tensor& max,
    Tensor& output) {
  ClampTensorImpl(output, self, c10::nullopt, max);
  return output;
}

Tensor ClampMaxTensor(const Tensor& self, const Tensor& max) {
  return ClampTensorImpl(Tensor(), self, c10::nullopt, max);
}

Tensor& ClampMaxTensor_(Tensor& self, const Tensor& max) {
  ClampTensorImpl(self, self, c10::nullopt, max);
  return self;
}

Tensor& ClampMinTensorOut(
    const Tensor& self,
    const Tensor& min,
    Tensor& output) {
  ClampTensorImpl(output, self, min, c10::nullopt);
  return output;
}

Tensor ClampMinTensor(const Tensor& self, const Tensor& min) {
  return ClampTensorImpl(Tensor(), self, min, c10::nullopt);
}

Tensor& ClampMinTensor_(Tensor& self, const Tensor& min) {
  ClampTensorImpl(self, self, min, c10::nullopt);
  return self;
}

Tensor& ClampTensorOut(
    const Tensor& self,
    const c10::optional<Tensor>& min,
    const c10::optional<Tensor>& max,
    Tensor& output) {
  ClampTensorImpl(output, self, min, max);
  return output;
}

Tensor& ClampTensor_(
    Tensor& self,
    const c10::optional<Tensor>& min,
    const c10::optional<Tensor>& max) {
  ClampTensorImpl(self, self, min, max);
  return self;
}

Tensor ClampTensor(
    const Tensor& self,
    const c10::optional<Tensor>& min,
    const c10::optional<Tensor>& max) {
  return ClampTensorImpl(Tensor(), self, min, max);
}

} // namespace musa
} // namespace at
