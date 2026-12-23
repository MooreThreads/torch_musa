#include <ATen/native/PointwiseOps.h>
#include <c10/util/ArrayRef.h>
#include <torch/library.h>
#include <optional>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#include <ATen/NativeFunctions.h>
#else
#include <ATen/ops/addcdiv_native.h>
#include <ATen/ops/addcmul_native.h>
#include <ATen/ops/full_like.h>
#include <ATen/ops/result_type.h>
#include <ATen/ops/result_type_native.h>
#include <ATen/ops/where_native.h>
#endif

#include <ATen/TensorIterator.h>

#include "torch_musa/csrc/aten/mudnn/Ternary.h"
#include "torch_musa/csrc/aten/ops/ElemwiseHelpers.h"
#include "torch_musa/csrc/aten/ops/TensorFactory.h"
#include "torch_musa/csrc/aten/utils/MudnnUtils.h"
#include "torch_musa/csrc/aten/utils/Utils.h"

namespace at {
namespace musa {
using TERNARY_MODE = ::musa::dnn::Ternary::Mode;

namespace {
void TernaryCall(
    const Tensor& output,
    const Tensor& self,
    const Tensor& input1,
    const Tensor& input2,
    TERNARY_MODE m,
    const Scalar& alpha_scalar) {
  if (C10_UNLIKELY(
          input1.numel() == 0 || input2.numel() == 0 || self.numel() == 0)) {
    return;
  }
  muHandle& h = GetMudnnHandle();
  ::musa::dnn::Ternary top;

  if (!alpha_scalar.equal(1)) {
    if (m == TERNARY_MODE::ADDCMUL) {
      m = TERNARY_MODE::ADDCMUL_ALPHA;
    } else if (m == TERNARY_MODE::ADDCDIV) {
      m = TERNARY_MODE::ADDCDIV_ALPHA;
    }
    if (self.is_floating_point()) {
      SetTernary(top, m, alpha_scalar.toDouble());
    } else {
      SetTernary(top, m, alpha_scalar.toLong());
    }
  } else {
    SetTernary(top, m);
  }

  auto input1_mt = CreateMUTensor(input1);
  auto input2_mt = CreateMUTensor(input2);
  auto self_mt = CreateMUTensor(self);
  auto om_mt = CreateMUTensor(output);
  CHECK_MUDNN_STATUS(top.Run(h, om_mt, self_mt, input1_mt, input2_mt), "Run");
}

bool CanUseMudnnTernary(const TensorIteratorBase& iter) {
  const auto dtype = iter.common_dtype();
  if (iter.output().dim() > MudnnMaxTensorDim() ||
      (dtype != kFloat && dtype != kHalf && dtype != kBFloat16 &&
       !c10::isIntegralType(dtype, false))) {
    return false;
  }
  for (int index = 0; index < iter.ntensors(); ++index) {
    const auto& operand = iter.tensor(index);
    if (!operand.is_privateuseone() || operand.scalar_type() != dtype ||
        !operand.is_contiguous() ||
        operand.suggest_memory_format() != MemoryFormat::Contiguous ||
        (index > 0 && operand.is_alias_of(iter.output()))) {
      return false;
    }
  }
  return true;
}

} // anonymous namespace

Tensor& WhereSelfOut(
    const Tensor& condition,
    const Tensor& self,
    const Tensor& other,
    Tensor& out) {
  using Proxy = typename c10::MaybeOwned<Tensor>;
  Proxy proxy_self, proxy_other;
  const auto result_type = native::result_type(self, other);
  if (c10::isComplexType(result_type) || result_type == ScalarType::Double ||
      c10::isFloat8Type(result_type)) {
    return at::native::where_self_out(condition, self, other, out);
  }
  if (result_type != self.scalar_type()) {
    proxy_self = Proxy::owned(self.to(result_type));
  } else {
    proxy_self = Proxy::borrowed(self);
  }
  if (result_type != other.scalar_type()) {
    proxy_other = Proxy::owned(other.to(result_type));
  } else {
    proxy_other = Proxy::borrowed(other);
  }

  const auto out_device = OutDevice(condition, *proxy_self, *proxy_other);
  Proxy proxy_cond;
  if (condition.device() != out_device && condition.dim() == 0) {
    proxy_cond = Proxy::owned(condition.to(out_device));
  } else {
    proxy_cond = Proxy::borrowed(condition);
  }
  if (proxy_self->device() != out_device && proxy_self->dim() == 0) {
    proxy_self = Proxy::owned(proxy_self->to(out_device));
  }
  if (proxy_other->device() != out_device && proxy_other->dim() == 0) {
    proxy_other = Proxy::owned(proxy_other->to(out_device));
  }

  if (proxy_cond->scalar_type() == ScalarType::Byte) {
    TORCH_WARN_ONCE(
        "where received a uint8 condition tensor. This behavior is deprecated "
        "and will be removed in a future version of PyTorch. Use a boolean "
        "condition instead.");
    proxy_cond = Proxy::owned(proxy_cond->to(ScalarType::Bool));
  } else {
    TORCH_CHECK(
        proxy_cond->scalar_type() == ScalarType::Bool,
        "where expected condition to be a boolean tensor, but got a "
        "tensor with dtype ",
        proxy_cond->scalar_type());
  }

  MusaTensorIterator iter;
  iter.add_output(out);
  iter.add_input(*proxy_cond);
  iter.add_input(*proxy_self);
  iter.add_input(*proxy_other);
  {
    TensorIteratorConfig config;
    config.check_all_same_dtype(false);
    iter.build(config);
  }

  if (iter.numel() != 0) {
    TernaryCall(iter, TERNARY_MODE::SELECT, "WhereSelfOut");
  }
  return out;
}

Tensor WhereSelf(
    const Tensor& condition,
    const Tensor& self,
    const Tensor& other) {
  const auto out_device = OutDevice(condition, self, other);
  const auto result_type = native::result_type(self, other);
  Tensor output =
      at::empty({0}, self.options().dtype(result_type).device(out_device));
  WhereSelfOut(condition, self, other, output);
  return output;
}

TORCH_IMPL_FUNC(AddcMulOut)
(const Tensor& self,
 const Tensor& input1,
 const Tensor& input2,
 const Scalar& value,
 const Tensor& output) {
  if (CanUseMudnnTernary(*this)) {
    TernaryCall(output, self, input1, input2, TERNARY_MODE::ADDCMUL, value);
  } else {
    at::native::addcmul_stub(device_type(), *this, value);
  }
}

TORCH_IMPL_FUNC(AddcDivOut)
(const Tensor& self,
 const Tensor& input1,
 const Tensor& input2,
 const Scalar& value,
 const Tensor& output) {
  if (CanUseMudnnTernary(*this)) {
    TernaryCall(output, self, input1, input2, TERNARY_MODE::ADDCDIV, value);
  } else {
    at::native::addcdiv_stub(device_type(), *this, value);
  }
}

} // namespace musa
} // namespace at
