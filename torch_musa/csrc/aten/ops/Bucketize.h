#ifndef ATEN_SRC_ATEN_NATIVE_MUSA_BUCKETIZE_H_
#define ATEN_SRC_ATEN_NATIVE_MUSA_BUCKETIZE_H_

#include <ATen/core/Tensor.h>

namespace at {
namespace native {

void BucketizeRun(
    Tensor& out,
    const Tensor& in,
    const Tensor& boundaries,
    bool right);

} // namespace native
} // namespace at

#endif // ATEN_SRC_ATEN_NATIVE_MUSA_BUCKETIZE_H_
