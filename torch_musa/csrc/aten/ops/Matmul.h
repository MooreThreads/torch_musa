#ifndef TORCH_MUSA_CSRC_ATEN_OPS_MATMUL_H_
#define TORCH_MUSA_CSRC_ATEN_OPS_MATMUL_H_

#include <ATen/core/Tensor.h>

#include <optional>

namespace at::musa {

void MmCall(
    const Tensor& l,
    const Tensor& r,
    const std::optional<Tensor>& bias,
    Tensor& out,
    const at::Scalar& alpha = 1,
    const at::Scalar beta = 0);

} // namespace at::musa

#endif // TORCH_MUSA_CSRC_ATEN_OPS_MATMUL_H_
