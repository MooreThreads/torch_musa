#define TORCH_ASSERT_NO_OPERATORS
#include <ATen/AccumulateType.h>
#include <ATen/Dispatch.h>
#include <ATen/native/DispatchStub.h>
#include <ATen/native/ReduceOps.h>
#include <ATen/native/SharedReduceOps.h>
#include <ATen/native/TensorIterator.h>
#include <ATen/musa/NumericLimits.muh>

#include "torch_musa/csrc/aten/ops/musa/Reduce.muh"

namespace at::native {

template <typename scalar_t, typename out_t = scalar_t>
void std_var_kernel_impl(
    TensorIterator& iter,
    double correction,
    bool take_sqrt) {
  // reducing unrolling factor to 2 for welford kernel
  // This is necessary to lower register usage that leads to register spills.
  using accscalar_t = at::acc_type<scalar_t, true>;
  using ops_t =
      WelfordOps<scalar_t, accscalar_t, int32_t, thrust::pair<out_t, out_t>>;
  ops_t ops(static_cast<accscalar_t>(correction), take_sqrt);
  at::native_musa_reduce::gpu_reduce_kernel<scalar_t, out_t, 2>(
      iter, ops, typename ops_t::acc_t{});
}

static void std_var_kernel_cuda(
    TensorIterator& iter,
    double correction,
    bool take_sqrt) {
  const auto input_dtype = iter.input_dtype();
  if (input_dtype == kHalf && iter.dtype() == kFloat) {
    // type promotion that does cast and reduction in a single kernel
    std_var_kernel_impl<at::Half, float>(iter, correction, take_sqrt);
  } else if (input_dtype == kBFloat16 && iter.dtype() == kFloat) {
    // type promotion that does cast and reduction in a single kernel
    std_var_kernel_impl<at::BFloat16, float>(iter, correction, take_sqrt);
  } else {
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half,
        at::ScalarType::BFloat16,
        iter.dtype(),
        "std_cuda",
        [&]() { std_var_kernel_impl<scalar_t>(iter, correction, take_sqrt); });
  }
}

template <
    typename scalar_t,
    typename acc_t = scalar_t,
    typename out_t = scalar_t>
void mean_kernel_impl(TensorIterator& iter) {
  //  returns acc_t for all non-complex dtypes and returns T for c10::complex<T>
  using factor_t = typename c10::scalar_value_type<acc_t>::type;
  factor_t factor =
      static_cast<factor_t>(iter.num_output_elements()) / iter.numel();
  at::native_musa_reduce::gpu_reduce_kernel<scalar_t, out_t>(
      iter, MeanOps<scalar_t, acc_t, factor_t, out_t>{factor});
}

static void mean_kernel_cuda(TensorIterator& iter) {
  if (iter.dtype() == kHalf) {
    mean_kernel_impl<at::Half, float>(iter);
  } else if (iter.dtype(1) == kHalf && iter.dtype() == kFloat) {
    // type promotion that does cast and reduction in a single kernel
    mean_kernel_impl<at::Half, float, float>(iter);
  } else if (iter.dtype() == kBFloat16) {
    mean_kernel_impl<at::BFloat16, float>(iter);
  } else if (iter.dtype(1) == kBFloat16 && iter.dtype() == kFloat) {
    // type promotion that does cast and reduction in a single kernel
    mean_kernel_impl<at::BFloat16, float, float>(iter);
  } else {
    AT_DISPATCH_ALL_TYPES_AND_COMPLEX(
        iter.dtype(), "mean_cuda", [&]() { mean_kernel_impl<scalar_t>(iter); });
  }
}

REGISTER_DISPATCH(std_var_stub, &std_var_kernel_cuda);
REGISTER_DISPATCH(mean_stub, &mean_kernel_cuda);

template <bool is_max>
static void arg_extreme_kernel(TensorIterator& iter) {
  AT_DISPATCH_ALL_TYPES_AND2(
      kHalf, kBFloat16, iter.input_dtype(), "arg_extreme_musa", [&]() {
        using acc_t = at::opmath_type<scalar_t>;
        using ops_t =
            std::conditional_t<is_max, ArgMaxOps<acc_t>, ArgMinOps<acc_t>>;
        const auto initial = is_max ? at::numeric_limits<acc_t>::lower_bound()
                                    : at::numeric_limits<acc_t>::upper_bound();
        at::native_musa_reduce::gpu_reduce_kernel<scalar_t, int64_t>(
            iter, ops_t{}, thrust::pair<acc_t, int64_t>(initial, 0));
      });
}

REGISTER_DISPATCH(argmax_stub, &arg_extreme_kernel<true>);
REGISTER_DISPATCH(argmin_stub, &arg_extreme_kernel<false>);

} // namespace at::native
