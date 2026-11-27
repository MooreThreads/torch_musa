#ifndef Q_CONV
#define Q_CONV

#include <ATen/core/Tensor.h>
#include <string_view>

namespace at {
namespace native {
void conv_kernel(
    at::Tensor input,
    double input_scale,
    int64_t input_zp,
    at::Tensor weight,
    at::Tensor weight_scales,
    at::Tensor weight_zps,
    at::Tensor bias,
    at::Tensor& output,
    IntArrayRef stride,
    IntArrayRef padding,
    IntArrayRef dilation,
    int64_t groups,
    double output_scale,
    int64_t output_zero_point,
    c10::ScalarType output_dtype,
    const std::string_view& attr);

void conv_binary_kernel(
    at::Tensor input,
    double input_scale,
    int64_t input_zp,
    at::Tensor weight,
    at::Tensor weight_scales,
    at::Tensor weight_zps,
    at::Tensor accum,
    at::Tensor bias,
    at::Tensor& output,
    IntArrayRef stride,
    IntArrayRef padding,
    IntArrayRef dilation,
    int64_t groups,
    double output_scale,
    int64_t output_zero_point,
    c10::ScalarType output_dtype,
    const std::string_view& attr,
    double accum_scale,
    int64_t accum_zero_point,
    double alpha_value,
    const std::string_view& unary_attr);
} // namespace native
} // namespace at
#endif
