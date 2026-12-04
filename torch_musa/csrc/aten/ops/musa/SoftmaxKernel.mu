#include <ATen/MemoryOverlap.h>
#include <ATen/TensorIterator.h>
#include <ATen/ops/empty.h>
#include <ATen/native/musa/Loops.muh>

#include "torch_musa/csrc/aten/ops/SoftmaxKernel.h"

namespace at::musa {
namespace {

bool CanWriteDirectly(const Tensor& output, const Tensor& input) {
  return output.is_contiguous() &&
      at::get_overlap_status(output, input) == at::MemOverlapStatus::No;
}

template <bool is_log_softmax>
void SoftmaxDoubleOutImpl(
    const Tensor& input,
    int64_t dim,
    const Tensor& output) {
  if (input.numel() == 0) {
    return;
  }
  const bool direct = CanWriteDirectly(output, input);
  auto contiguous_output =
      direct ? output : at::empty(output.sizes(), output.options());
  if constexpr (is_log_softmax) {
    native::LogSoftmaxDoubleForwardBridge(input, dim, contiguous_output);
  } else {
    native::SoftmaxDoubleForwardBridge(input, dim, contiguous_output);
  }
  if (!direct) {
    output.copy_(contiguous_output);
  }
}

template <bool is_log_softmax>
void SoftmaxBackwardDoubleOutImpl(
    const Tensor& grad_output,
    const Tensor& output,
    int64_t dim,
    const Tensor& grad_input) {
  if (grad_output.numel() == 0) {
    return;
  }
  bool direct = CanWriteDirectly(grad_input, output);
  if constexpr (is_log_softmax) {
    direct = direct &&
        at::get_overlap_status(grad_input, grad_output) ==
            at::MemOverlapStatus::No;
  }
  auto contiguous_grad_input =
      direct ? grad_input : at::empty(grad_input.sizes(), grad_input.options());
  if constexpr (is_log_softmax) {
    native::LogSoftmaxDoubleBackwardBridge(
        grad_output, output, dim, contiguous_grad_input);
  } else {
    auto product = at::empty(grad_output.sizes(), grad_output.options());
    // at::mul routes FP64 tensors through the CPU fallback in
    // BinaryMulFallThroughCPU, so build the product on MUSA explicitly.
    auto iter = TensorIterator::binary_op(product, grad_output, output);
    native::gpu_kernel_nocast(
        iter, [] GPU_LAMBDA(double grad, double probability) {
          return grad * probability;
        });
    native::SoftmaxDoubleBackwardBridge(
        product, output, dim, contiguous_grad_input);
  }
  if (!direct) {
    grad_input.copy_(contiguous_grad_input);
  }
}

} // namespace

void SoftmaxDoubleOut(const Tensor& input, int64_t dim, const Tensor& output) {
  SoftmaxDoubleOutImpl<false>(input, dim, output);
}

void SoftmaxBackwardDoubleOut(
    const Tensor& grad_output,
    const Tensor& output,
    int64_t dim,
    const Tensor& grad_input) {
  SoftmaxBackwardDoubleOutImpl<false>(grad_output, output, dim, grad_input);
}

void LogSoftmaxDoubleOut(
    const Tensor& input,
    int64_t dim,
    const Tensor& output) {
  SoftmaxDoubleOutImpl<true>(input, dim, output);
}

void LogSoftmaxBackwardDoubleOut(
    const Tensor& grad_output,
    const Tensor& output,
    int64_t dim,
    const Tensor& grad_input) {
  SoftmaxBackwardDoubleOutImpl<true>(grad_output, output, dim, grad_input);
}

} // namespace at::musa
