#ifndef TORCH_MUSA_CSRC_ATEN_OPS_SOFTMAX_KERNEL_H_
#define TORCH_MUSA_CSRC_ATEN_OPS_SOFTMAX_KERNEL_H_

#include <ATen/core/Tensor.h>

namespace at::musa {

void SoftmaxDoubleOut(const Tensor& input, int64_t dim, const Tensor& output);

void SoftmaxBackwardDoubleOut(
    const Tensor& grad_output,
    const Tensor& output,
    int64_t dim,
    const Tensor& grad_input);

void LogSoftmaxDoubleOut(
    const Tensor& input,
    int64_t dim,
    const Tensor& output);

void LogSoftmaxBackwardDoubleOut(
    const Tensor& grad_output,
    const Tensor& output,
    int64_t dim,
    const Tensor& grad_input);

void SoftmaxHalfToFloatOut(
    const Tensor& input,
    int64_t dim,
    const Tensor& output);

void LogSoftmaxHalfToFloatOut(
    const Tensor& input,
    int64_t dim,
    const Tensor& output);

void SoftmaxBackwardHalfToFloatOut(
    const Tensor& grad_output,
    const Tensor& output,
    int64_t dim,
    const Tensor& grad_input);

void LogSoftmaxBackwardHalfToFloatOut(
    const Tensor& grad_output,
    const Tensor& output,
    int64_t dim,
    const Tensor& grad_input);

} // namespace at::musa

namespace at::native {

void SoftmaxDoubleForwardBridge(
    const Tensor& input,
    int64_t dim,
    const Tensor& output);

void SoftmaxDoubleBackwardBridge(
    const Tensor& grad_product,
    const Tensor& output,
    int64_t dim,
    const Tensor& grad_input);

void LogSoftmaxDoubleForwardBridge(
    const Tensor& input,
    int64_t dim,
    const Tensor& output);

void LogSoftmaxDoubleBackwardBridge(
    const Tensor& grad_output,
    const Tensor& output,
    int64_t dim,
    const Tensor& grad_input);

} // namespace at::native

#endif // TORCH_MUSA_CSRC_ATEN_OPS_SOFTMAX_KERNEL_H_
