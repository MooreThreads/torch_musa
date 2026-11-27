#ifndef Q_H
#define Q_H

#include <ATen/core/Tensor.h>
#include <string_view>

namespace at {
namespace native {
void matmul_kernel(
    int M,
    int N,
    int K,
    at::Tensor mat1,
    double input_scale,
    int64_t input_zero_point,
    at::Tensor mat2,
    at::Tensor weight_scales,
    at::Tensor weight_zero_points,
    at::Tensor bias,
    at::Tensor& result,
    double output_scale,
    int64_t output_zero_point,
    c10::ScalarType output_dtype,
    const std::string_view& unary_post_op);

void int8_gemm(
    int64_t m,
    int64_t n,
    int64_t k,
    const int8_t* mat1_ptr,
    int64_t mat1_ld,
    const int8_t* mat2_ptr,
    int64_t mat2_ld,
    int32_t* result_ptr,
    int64_t result_ld);
} // namespace native
} // namespace at
#endif
