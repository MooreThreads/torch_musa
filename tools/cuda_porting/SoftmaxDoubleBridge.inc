#pragma once

// Included once by the generated ATen/native/musa/SoftMax.mu.

namespace at::native {

void SoftmaxDoubleForwardBridge(
    const Tensor& input,
    int64_t dim,
    const Tensor& output) {
  host_softmax<
      SoftMaxForwardEpilogue,
      SoftMaxForwardWithMulEpilogue,
      false,
      false>(input, dim, false, output);
}

void SoftmaxDoubleBackwardBridge(
    const Tensor& grad_product,
    const Tensor& output,
    int64_t dim,
    const Tensor& grad_input) {
  host_softmax_backward<SoftMaxBackwardEpilogue, false>(
      grad_product, output, dim, false, grad_input);
}

void LogSoftmaxDoubleForwardBridge(
    const Tensor& input,
    int64_t dim,
    const Tensor& output) {
  host_softmax<
      LogSoftMaxForwardEpilogue,
      LogSoftMaxForwardEpilogue,
      true,
      false>(input, dim, false, output);
}

void LogSoftmaxDoubleBackwardBridge(
    const Tensor& grad_output,
    const Tensor& output,
    int64_t dim,
    const Tensor& grad_input) {
  host_softmax_backward<LogSoftMaxBackwardEpilogue, true>(
      grad_output, output, dim, false, grad_input);
}

} // namespace at::native
