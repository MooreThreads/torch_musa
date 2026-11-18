# pylint: disable=missing-function-docstring, missing-module-docstring redefined-outer-name, unused-import
import torch
import pytest
from torch_musa import testing

import torch_musa

input_data = [
    {"input": torch.randn(20, 3, 10, 10)},
    {"input": torch.randn(23, 7, 50, 48)[::2, ::3, ::3, ::2]},
    {"input": torch.randn(0, 2, 10, 10)},
    {"input": torch.randn(5, 1, 10, 10).to(memory_format=torch.channels_last)},
    {"input": torch.randn(20, 3, 10, 10).to(memory_format=torch.channels_last)},
    {"input": torch.randn(0, 3, 10, 10).to(memory_format=torch.channels_last)},
]

kernel_size = [2, 3, (3, 2), (3, 3), (5, 5)]

stride = [1, 3, (2, 1)]

padding = [0, 1, (1, 1)]

ceil_mode = [False, True]

count_include_pad = [True, False]

divisor_override = [None, 1, 2]

dilation = [1, 2]
return_indice = [False, True]


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("input_data", input_data)
@pytest.mark.parametrize("kernel_size", kernel_size)
@pytest.mark.parametrize("stride", stride)
@pytest.mark.parametrize("padding", padding)
@pytest.mark.parametrize("ceil_mode", ceil_mode)
@pytest.mark.parametrize("count_include_pad", count_include_pad)
@pytest.mark.parametrize("divisor_override", divisor_override)
def test_avgpool2d(
    input_data,
    kernel_size,
    stride,
    padding,
    ceil_mode,
    count_include_pad,
    divisor_override,
):
    input_params = {
        "kernel_size": kernel_size,
        "stride": stride,
        "padding": padding,
        "ceil_mode": ceil_mode,
        "count_include_pad": count_include_pad,
        "divisor_override": divisor_override,
    }
    test = testing.OpTest(
        func=torch.nn.AvgPool2d,
        input_args=input_params,
    )
    test.check_result(input_data)


@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.float16, torch.bfloat16],
    ids=["fp32", "fp16", "bf16"],
)
@pytest.mark.parametrize(
    "shape,channels_last",
    [
        pytest.param((3, 7, 9), False, id="chw"),
        pytest.param((2, 3, 7, 9), False, id="nchw"),
        pytest.param((2, 3, 7, 9), True, id="channels_last"),
    ],
)
@pytest.mark.parametrize(
    "count_include_pad", [False, True], ids=["exclude_pad", "include_pad"]
)
@pytest.mark.parametrize(
    "divisor_override", [None, 7], ids=["default_divisor", "override_divisor"]
)
class TestAvgPool2dBackward:
    """Check AvgPool2d gradients through autograd and the out overload."""

    @pytest.fixture
    def pool_kwargs(self, count_include_pad, divisor_override):
        return {
            "kernel_size": (3, 2),
            "stride": (2, 1),
            "padding": (1, 0),
            "ceil_mode": False,
            "count_include_pad": count_include_pad,
            "divisor_override": divisor_override,
        }

    @staticmethod
    def _prepare_case(dtype, shape, channels_last, pool_kwargs):
        generator = torch.Generator().manual_seed(162)
        input_cpu = torch.randn(shape, generator=generator).to(dtype)
        if channels_last:
            input_cpu = input_cpu.contiguous(memory_format=torch.channels_last)

        input_musa = input_cpu.to("musa")
        if channels_last:
            assert input_musa.is_contiguous(memory_format=torch.channels_last)

        reference_input = input_cpu.float().requires_grad_()
        expected_output = torch.nn.AvgPool2d(**pool_kwargs)(reference_input)
        grad_output = torch.randn(expected_output.shape, generator=generator).to(dtype)
        expected_output.backward(grad_output.float())
        return (
            input_musa,
            grad_output.to(input_musa.device),
            expected_output.detach().to(dtype),
            reference_input.grad.to(dtype),
        )

    @testing.test_on_nonzero_card_if_multiple_musa_device(1)
    def test_avgpool2d_backward(self, dtype, shape, channels_last, pool_kwargs):
        input_musa, grad_output, expected_output, expected_grad = self._prepare_case(
            dtype, shape, channels_last, pool_kwargs
        )
        grad_input = torch.ops.aten.avg_pool2d_backward.default(
            grad_output, input_musa, **pool_kwargs
        )
        assert grad_input.stride() == input_musa.stride()
        torch.testing.assert_close(grad_input.cpu(), expected_grad)

        input_musa.requires_grad_()
        result = torch.nn.AvgPool2d(**pool_kwargs)(input_musa)
        result.backward(grad_output)

        assert result.dtype == dtype
        assert input_musa.grad.dtype == dtype
        torch.testing.assert_close(result.cpu(), expected_output)
        torch.testing.assert_close(input_musa.grad.cpu(), expected_grad)

    @testing.test_on_nonzero_card_if_multiple_musa_device(1)
    def test_avgpool2d_backward_out(self, dtype, shape, channels_last, pool_kwargs):
        input_musa, grad_output, _, expected_grad = self._prepare_case(
            dtype, shape, channels_last, pool_kwargs
        )
        grad_input = input_musa.new_empty((0,))
        returned = torch.ops.aten.avg_pool2d_backward.grad_input(
            grad_output, input_musa, **pool_kwargs, grad_input=grad_input
        )

        assert returned.data_ptr() == grad_input.data_ptr()
        assert grad_input.stride() == input_musa.stride()
        torch.testing.assert_close(grad_input.cpu(), expected_grad)


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("input_data", input_data)
@pytest.mark.parametrize("kernel_size", kernel_size)
@pytest.mark.parametrize("stride", stride)
@pytest.mark.parametrize("padding", padding)
@pytest.mark.parametrize("dilation", dilation)
@pytest.mark.parametrize("return_indice", return_indice)
@pytest.mark.parametrize("ceil_mode", ceil_mode)
def test_maxpool2d(
    input_data,
    kernel_size,
    stride,
    padding,
    dilation,
    return_indice,
    ceil_mode,
):
    input_params = {
        "kernel_size": kernel_size,
        "stride": stride,
        "padding": padding,
        "dilation": dilation,
        "return_indices": return_indice,
        "ceil_mode": ceil_mode,
    }
    test = testing.OpTest(func=torch.nn.MaxPool2d, input_args=input_params)
    test.check_result(input_data)
    test.check_grad_fn()


input_data = [
    torch.randn(2, 3, 8, 8).requires_grad_(),
    torch.randn(0, 3, 8, 8).requires_grad_(),
    torch.randn(1, 3, 9, 9).requires_grad_(),
    torch.randn(4, 2, 10, 10).requires_grad_(),
]


pool_params = [
    {"kernel_size": 2, "output_size": (5, 5), "return_indices": False},
    {"kernel_size": (2, 2), "output_size": (6, 6), "return_indices": True},
    {"kernel_size": 2, "output_ratio": 0.5, "return_indices": False},
    {"kernel_size": (2, 2), "output_ratio": (0.7, 0.8), "return_indices": True},
]


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("input_data", input_data)
@pytest.mark.parametrize("params", pool_params)
@pytest.mark.parametrize("dtype", [torch.float32])
def test_fractional_max_pool2d(input_data, params, dtype):
    input_data = input_data.to(dtype)
    batch_size, channel = input_data.shape[:2]
    random_samples = torch.rand(batch_size, channel, 2)
    params["_random_samples"] = random_samples
    m = torch.nn.FractionalMaxPool2d(**params)
    test = testing.OpTest(func=m, input_args={"input": input_data})
    test.check_result(train=True)
