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


AVGPOOL2D_BWD_CASES = [
    # (shape, ksize, stride, pad, ceil_mode, count_include_pad, divisor_override)
    ((4, 8, 16, 16), 2, 2, 0, False, True, None),
    ((4, 8, 15, 13), 2, 2, 0, False, True, None),
    ((4, 8, 15, 13), 2, 2, 0, True, True, None),
    ((4, 8, 15, 13), 2, 2, 0, True, False, None),
    ((4, 16, 35, 35), 3, 1, 1, False, True, None),
    ((4, 16, 35, 35), 3, 1, 1, False, False, None),
    ((4, 8, 32, 32), 3, 2, 1, False, True, None),
    ((4, 8, 32, 32), 3, 2, 1, False, False, None),
    ((4, 16, 14, 14), 7, 1, 3, False, True, None),
    ((4, 16, 14, 14), 7, 1, 3, False, False, None),
    ((2, 4, 16, 160), 3, 2, 1, False, True, None),
    ((2, 4, 6, 38), (3, 3), (1, 17), (0, 0), False, True, None),
    ((4, 8, 12, 12), 3, 2, 1, False, True, 4),
    ((4, 8, 12, 12), 3, 2, 1, False, True, -2),
    ((8, 14, 14), 3, 1, 1, False, False, None),
    ((0, 4, 10, 10), 2, 2, 0, False, True, None),
]


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("case", AVGPOOL2D_BWD_CASES)
def test_avgpool2d_backward_low_precision(dtype, case):
    (
        shape,
        ksize,
        strd,
        pad,
        ceil_m,
        count_pad,
        div_override,
    ) = case
    torch.manual_seed(42)
    x_cpu = torch.randn(shape, dtype=dtype).float().requires_grad_(True)
    x_musa = x_cpu.detach().to(device="musa", dtype=dtype).requires_grad_(True)

    pool = torch.nn.AvgPool2d(
        kernel_size=ksize,
        stride=strd,
        padding=pad,
        ceil_mode=ceil_m,
        count_include_pad=count_pad,
        divisor_override=div_override,
    )
    y_cpu = pool(x_cpu)
    y_musa = pool(x_musa)
    grad_out = torch.randn(y_cpu.shape, dtype=dtype)
    y_cpu.backward(grad_out.float())
    y_musa.backward(grad_out.to("musa"))

    assert x_musa.grad.dtype == dtype
    assert x_musa.grad.shape == x_musa.shape
    tol = 5e-3 if dtype == torch.float16 else 2e-2
    torch.testing.assert_close(
        x_musa.grad.cpu().float(), x_cpu.grad, rtol=tol, atol=tol
    )


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("layout", ["channels_last", "strided"])
def test_avgpool2d_backward_layouts_low_precision(dtype, layout):
    torch.manual_seed(7)
    base = torch.randn(6, 12, 20, 20, dtype=dtype)
    if layout == "channels_last":
        x_src = base.to(memory_format=torch.channels_last)
    else:
        x_src = base[::2, ::2, ::2, ::2]

    x_cpu = x_src.detach().float().requires_grad_(True)
    x_musa = x_src.detach().to("musa").requires_grad_(True)

    pool = torch.nn.AvgPool2d(
        kernel_size=3, stride=1, padding=1, count_include_pad=False
    )
    y_cpu = pool(x_cpu)
    y_musa = pool(x_musa)
    grad_out = torch.randn(y_cpu.shape, dtype=dtype)
    if layout == "strided":
        grad_out_m = (
            torch.randn(
                grad_out.shape[0] * 2,
                grad_out.shape[1],
                grad_out.shape[2],
                grad_out.shape[3],
                dtype=dtype,
                device="musa",
            )[::2]
        )
        grad_out_m.copy_(grad_out.to("musa"))
    else:
        grad_out_m = grad_out.to("musa", memory_format=torch.channels_last)

    y_cpu.backward(grad_out.float())
    y_musa.backward(grad_out_m)

    assert x_musa.grad.dtype == dtype
    if layout == "channels_last":
        assert x_musa.grad.is_contiguous(memory_format=torch.channels_last)
    tol = 5e-3 if dtype == torch.float16 else 2e-2
    torch.testing.assert_close(
        x_musa.grad.cpu().float(), x_cpu.grad, rtol=tol, atol=tol
    )


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_avgpool2d_backward_out_and_alias_low_precision(dtype):
    torch.manual_seed(13)
    x_cpu = torch.randn(2, 4, 10, 10, dtype=dtype)
    go_cpu = torch.randn(2, 4, 10, 10, dtype=dtype)
    ref = torch.ops.aten.avg_pool2d_backward(
        go_cpu.float(), x_cpu.float(), [3, 3], [1, 1], [1, 1], False, True, None
    )

    x_m = x_cpu.to("musa")
    go_m = go_cpu.to("musa")
    tol = 5e-3 if dtype == torch.float16 else 2e-2

    # Non-contiguous pre-allocated out tensor
    out_backing = torch.empty(4, 4, 10, 10, dtype=dtype, device="musa")
    out_view = out_backing[::2]
    torch.ops.aten.avg_pool2d_backward.grad_input(
        go_m, x_m, [3, 3], [1, 1], [1, 1], False, True, None, grad_input=out_view
    )
    torch.testing.assert_close(out_view.cpu().float(), ref, rtol=tol, atol=tol)

    # Aliased grad_input == grad_output (must not race in-place)
    aliased = go_m.clone()
    torch.ops.aten.avg_pool2d_backward.grad_input(
        aliased, x_m, [3, 3], [1, 1], [1, 1], False, True, None, grad_input=aliased
    )
    torch.testing.assert_close(aliased.cpu().float(), ref, rtol=tol, atol=tol)


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_avgpool2d_autocast_backward(dtype):
    torch.manual_seed(99)
    conv = torch.nn.Conv2d(8, 8, kernel_size=3, padding=1).to("musa")
    pool = torch.nn.AvgPool2d(kernel_size=2, stride=2)
    x = torch.randn(2, 8, 16, 16, device="musa", requires_grad=True)
    with torch.amp.autocast("musa", dtype=dtype):
        y = pool(conv(x))
        loss = y.sum()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert conv.weight.grad is not None and torch.isfinite(conv.weight.grad).all()
