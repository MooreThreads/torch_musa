#ifndef ATEN_SRC_ATEN_NATIVE_MUSA_TENSORSHAPE_H_
#define ATEN_SRC_ATEN_NATIVE_MUSA_TENSORSHAPE_H_

#include <ATen/core/Tensor.h>

namespace at {
namespace native {

void IndexSelectRun(
    const int desc_dim,
    Tensor& out,
    const Tensor& index,
    const Tensor& in);
} // namespace native
} // namespace at

#endif // ATEN_SRC_ATEN_NATIVE_MUSA_TENSORSHAPE_H_
