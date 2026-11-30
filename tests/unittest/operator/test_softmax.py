"""Test softmax operators."""

# pylint: disable=missing-function-docstring, unused-import
import random
import pytest
import torch
import torch_musa
from torch_musa import testing

configs = [
    # shape, dim
    [(1024,), 0],
    [(4, 256), 1],
    [(4, 256, 2), 0],
    [(4, 256, 2, 2), 1],
    [(4, 1, 20, 20), 2],
    [(4, 20, 1, 1), 0],
    [(5, 64, 30, 2, 3), 1],
    [(7, 1, 2048, 2, 3, 4), 2],
    [(2, 4, 8, 16, 32, 2, 2), 3],
    [(2, 3, 4, 5, 6, 7, 8, 1), 2],
    [(0, 3, 4, 5, 6, 7, 8, 1), 2],
]


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("config", configs)
@pytest.mark.parametrize("functor", [torch.nn.Softmax, torch.nn.LogSoftmax])
def test_softmax_fp32(config, functor):
    shape, dim = config
    if functor == torch.nn.LogSoftmax:
        abs_diff = 1e-5
    else:
        abs_diff = 1e-6
    test = testing.OpTest(
        func=functor,
        input_args={"dim": dim},
        comparators=testing.DefaultComparator(abs_diff=abs_diff),
    )
    input_tensor = torch.randn(shape, dtype=torch.float32, requires_grad=True)
    if input_tensor.dim() == 4 and random.random() < 0.5:
        input_tensor = input_tensor.to(memory_format=torch.channels_last)
    test.check_result({"input": input_tensor}, train=True)
    test.check_grad_fn()


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("func", [torch.softmax, torch.log_softmax])
@pytest.mark.parametrize(
    "input_type, shape, dim",
    [
        ("random", (8, 1, 2, 102), -1),
        ("zeros", (8, 1, 2, 102), -1),
        ("empty", (8, 0, 2, 102), 1),
    ],
)
def test_softmax_functional(func, input_type, shape, dim):
    """Check singleton strides and empty inputs through forward and autograd."""
    strides = (204, 1, 102, 1)
    cpu_input = torch.randn(shape) if input_type == "random" else torch.zeros(shape)
    musa_input = cpu_input.to("musa").as_strided(shape, strides).requires_grad_()
    cpu_input.requires_grad_()
    grad = torch.randn(shape)
    expected = func(cpu_input, dim=dim)
    actual = func(musa_input, dim=dim)
    expected.backward(grad)
    actual.backward(grad.to("musa"))
    torch.testing.assert_close(actual.cpu(), expected, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(
        musa_input.grad.cpu(), cpu_input.grad, atol=1e-6, rtol=1e-5
    )
    assert musa_input.stride() == strides


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("func", [torch.softmax, torch.log_softmax])
@pytest.mark.parametrize("shape, dim", [((8, 1, 2, 102), -1), ((8, 0, 2, 102), 1)])
@pytest.mark.parametrize("out_layout", ["resize", "strided", "singleton_stride"])
def test_softmax_out(func, shape, dim, out_layout):
    """Check structured forward/backward out resizing and output strides."""
    cpu_input = torch.randn(shape, requires_grad=True)
    grad = torch.randn(shape)
    expected = func(cpu_input, dim=dim)
    expected.backward(grad)
    musa_input = cpu_input.detach().to("musa")
    if out_layout == "resize":
        out = torch.empty(0, device="musa")
    elif out_layout == "strided":
        out = torch.empty((*shape, 2), device="musa")[..., 0]
    else:
        out = torch.empty_strided(shape, (204, 1, 102, 1), device="musa")
    strides = out.stride()
    grad_input = torch.empty_strided(out.shape, strides, device="musa")
    assert func(musa_input, dim=dim, out=out) is out
    backward = getattr(torch.ops.aten, f"_{func.__name__}_backward_data")
    kwargs = {"out" if func == torch.log_softmax else "grad_input": grad_input}
    assert backward.out(grad.to("musa"), out, dim, out.dtype, **kwargs) is grad_input
    torch.testing.assert_close(out.cpu(), expected, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(grad_input.cpu(), cpu_input.grad, atol=1e-6, rtol=1e-5)
    if out_layout != "resize":
        assert out.stride() == grad_input.stride() == strides


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("config", configs)
@pytest.mark.parametrize("functor", [torch.nn.Softmax, torch.nn.LogSoftmax])
def test_softmax_fp16(config, functor):
    shape, dim = config
    if functor == torch.nn.LogSoftmax:
        abs_diff, rel_diff = 5e-3, 5e-3
    else:
        abs_diff, rel_diff = 5e-4, 1e-3
    test = testing.OpTest(
        func=functor,
        input_args={"dim": dim},
        comparators=testing.DefaultComparator(abs_diff, rel_diff),
    )
    input_tensor = (
        torch.randn(shape, dtype=torch.float16).to(torch.float32).requires_grad_()
    )
    if input_tensor.dim() == 4 and random.random() < 0.5:
        input_tensor = input_tensor.to(memory_format=torch.channels_last)
    test.check_musafp16_vs_musafp32({"input": input_tensor}, train=True)
    test.check_grad_fn(fp16=True)


@pytest.mark.skipif(
    testing.get_musa_arch() < 22, reason="bf16 is not supported on arch older than qy2"
)
@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("config", configs)
@pytest.mark.parametrize("functor", [torch.nn.Softmax, torch.nn.LogSoftmax])
def test_softmax_bf16(config, functor):
    shape, dim = config
    if functor == torch.nn.LogSoftmax:
        abs_diff, rel_diff = 1e-1, 1e-1
    else:
        abs_diff, rel_diff = 5e-2, 1e-5
    test = testing.OpTest(
        func=functor,
        input_args={"dim": dim},
        comparators=testing.DefaultComparator(abs_diff=abs_diff, rel_diff=rel_diff),
    )
    input_tensor = torch.randn(shape, dtype=torch.bfloat16).requires_grad_()
    if input_tensor.dim() == 4 and random.random() < 0.5:
        input_tensor = input_tensor.to(memory_format=torch.channels_last)
    test.check_result({"input": input_tensor}, train=True)
    test.check_grad_fn(bf16=True)
