#ifndef ATEN_SRC_ATEN_NATIVE_MUSA_TRIANGULAR_H_
#define ATEN_SRC_ATEN_NATIVE_MUSA_TRIANGULAR_H_

#include <ATen/core/Tensor.h>

namespace at {
namespace native {

void TriuRun(Tensor& o, const Tensor& i, const int64_t diag);
void TrilRun(Tensor& o, const Tensor& i, const int64_t diag);

enum class TriangularMode { TRIU, TRIL };

} // namespace native
} // namespace at

#endif // ATEN_SRC_ATEN_NATIVE_MUSA_TRIANGULAR_H_
