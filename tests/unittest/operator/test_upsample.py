"""Test upsampling operators."""

# pylint: disable=missing-function-docstring, redefined-outer-name, unused-import
from functools import partial
import pytest
import torch
from torch_musa import testing


all_support_types = [torch.float32]
if testing.get_musa_arch() >= 22:
    all_support_types += [torch.float16, torch.bfloat16]
scale_factor = [2, 3]


upsample1d_configs = [
    # shape, memory_format
    [[2, 10, 10], None],
    [[10, 256, 300], None],
    [[4, 228, 304], None],
    [[2, 32, 32], None],
]
upsample2d_configs = [
    # shape, memory_format
    [[2, 1, 10, 10], None],
    [[4, 16, 32, 32], None],
    [[4, 16, 32, 32], torch.channels_last],
    [[4, 16, 1, 1], torch.channels_last],
    [[0, 16, 1, 1], None],
]
upsample3d_configs = [
    # shape, memory_format
    [[2, 1, 1, 10, 10], None],
    [[4, 25, 16, 32, 32], None],
    [[0, 3, 4, 5, 6], None],
    [[4, 25, 16, 32, 32], torch.channels_last_3d],
    [[0, 3, 4, 5, 6], torch.channels_last_3d],
    [[4, 25, 16, 32, 32], None],
]


def get_upsample_diff(dtype):
    if dtype in [torch.float16, torch.bfloat16]:
        abs_diff = 1e-2
        rel_diff = 1e-2
    else:
        abs_diff = 1e-5
        rel_diff = 1e-5
    return abs_diff, rel_diff


def function(input_data, dtype, func):
    if isinstance(input_data["input"], torch.Tensor):
        input_data["input"] = input_data["input"].to(dtype)
    abs_diff, rel_diff = get_upsample_diff(dtype)
    test = testing.OpTest(
        func=func,
        input_args=input_data,
        comparators=testing.DefaultComparator(abs_diff=abs_diff, rel_diff=rel_diff),
    )
    if dtype in [torch.float16, torch.bfloat16]:
        test.check_musafp16_vs_musafp32()
        test.check_grad_fn(fp16=True)
    else:
        test.check_result()
        test.check_grad_fn()


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("config", upsample1d_configs)
@pytest.mark.parametrize("dtype", all_support_types)
@pytest.mark.parametrize("scale_factor", scale_factor)
@pytest.mark.parametrize("align_corners", [False, True])
def test_upsample_linear(config, dtype, scale_factor, align_corners):
    shape, memory_format = config
    if memory_format is not None:
        input_data = {"input": torch.randn(shape).to(memory_format=memory_format)}
    else:
        input_data = {"input": torch.randn(shape)}
    linear = partial(
        torch.nn.functional.interpolate,
        mode="linear",
        scale_factor=scale_factor,
        align_corners=align_corners,
    )
    function(input_data, dtype, linear)


def linear_backward_weights(length_in, length_out, align_corners):
    """Analytic 1D linear-interpolation weights, shape [length_out, length_in]."""
    positions = torch.arange(length_out, dtype=torch.float64)
    if align_corners:
        positions = positions * (length_in - 1) / (length_out - 1)
    else:
        positions = ((positions + 0.5) * length_in / length_out - 0.5).clamp(min=0)
    left = positions.floor().long()
    right = (left + 1).clamp(max=length_in - 1)
    fraction = positions - left
    weights = torch.zeros(length_out, length_in, dtype=torch.float64)
    rows = torch.arange(length_out)
    weights.index_put_((rows, left), 1 - fraction, accumulate=True)
    weights.index_put_((rows, right), fraction, accumulate=True)
    return weights


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize(
    "mode,shape,size,align_corners,antialias,grad_index",
    [
        # 1D linear, including the training repro [4096, 1, 12] -> [60].
        # grad_index=None uses a random upstream gradient; grad_index=1 is the
        # single-frame probe, which must split the gradient over two positions.
        (mode, shape, (60,), align_corners, False, None)
        for mode in ["linear"]
        for shape in [(1, 1, 12), (2, 1, 12), (8, 1, 12), (4096, 1, 12)]
        for align_corners in [False, True]
    ]
    + [
        ("linear", (1, 1, 12), (60,), align_corners, False, 1)
        for align_corners in [False, True]
    ]
    + [
        (mode, (2, 3, 7, 9), (4, 6), align_corners, antialias, None)
        for mode in ["bilinear", "bicubic"]
        for align_corners in [False, True]
        for antialias in [False, True]
    ]
    + [
        ("trilinear", (2, 3, 3, 4, 5), (5, 7, 8), align_corners, False, None)
        for align_corners in [False, True]
    ]
    + [
        (mode, shape, size, None, False, None)
        for mode in ["nearest", "nearest-exact"]
        for shape, size in [
            ((2, 3, 7), (11,)),
            ((2, 3, 7, 9), (4, 6)),
            ((2, 3, 3, 4, 5), (5, 7, 8)),
        ]
    ],
)
def test_upsample_backward_modes(
    mode, shape, size, align_corners, antialias, grad_index
):
    # Compare actual gradients: checking grad_fn alone cannot detect a backend
    # that computes nearest-neighbor gradients for a linear forward operation.
    generator = torch.Generator().manual_seed(0)
    cpu_input = torch.randn(shape, generator=generator).requires_grad_()
    musa_input = cpu_input.detach().musa().requires_grad_()
    kwargs = {
        "size": size,
        "mode": mode,
        "align_corners": align_corners,
        "antialias": antialias,
    }
    cpu_output = torch.nn.functional.interpolate(cpu_input, **kwargs)
    musa_output = torch.nn.functional.interpolate(musa_input, **kwargs)
    grad_output = torch.randn(cpu_output.shape, generator=generator)
    if grad_index is not None:
        grad_output.zero_()
        grad_output[..., grad_index] = 1
    cpu_output.backward(grad_output)
    musa_output.backward(grad_output.musa())
    torch.testing.assert_close(musa_output.cpu(), cpu_output, atol=3e-5, rtol=1e-4)
    torch.testing.assert_close(
        musa_input.grad.cpu(), cpu_input.grad, atol=3e-5, rtol=1e-4
    )
    if mode == "linear":
        weights = linear_backward_weights(shape[-1], size[0], align_corners)
        expected = torch.matmul(grad_output.double(), weights).float()
        torch.testing.assert_close(cpu_input.grad, expected, atol=3e-5, rtol=1e-5)
        torch.testing.assert_close(
            musa_input.grad.cpu(), expected, atol=3e-5, rtol=1e-5
        )


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("config", upsample2d_configs)
@pytest.mark.parametrize("dtype", all_support_types)
@pytest.mark.parametrize("scale_factor", scale_factor)
@pytest.mark.parametrize("align_corners", [False, True])
@pytest.mark.parametrize("antialias", [False, True])
def test_upsample_bilinear(config, dtype, scale_factor, align_corners, antialias):
    shape, memory_format = config
    if memory_format is not None:
        input_data = {"input": torch.randn(shape).to(memory_format=memory_format)}
    else:
        input_data = {"input": torch.randn(shape)}
    bilinear = partial(
        torch.nn.functional.interpolate,
        mode="bilinear",
        scale_factor=scale_factor,
        align_corners=align_corners,
        antialias=antialias,
    )
    function(input_data, dtype, bilinear)


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("config", upsample3d_configs)
@pytest.mark.parametrize("dtype", all_support_types)
@pytest.mark.parametrize("scale_factor", scale_factor)
def test_upsample_trilinear(config, dtype, scale_factor):
    shape, memory_format = config
    if memory_format is not None:
        input_data = {"input": torch.randn(shape).to(memory_format=memory_format)}
    else:
        input_data = {"input": torch.randn(shape)}
    linear = partial(
        torch.nn.functional.interpolate, mode="trilinear", scale_factor=scale_factor
    )
    function(input_data, dtype, linear)


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize(
    "config", upsample1d_configs + upsample2d_configs + upsample3d_configs
)
@pytest.mark.parametrize("dtype", all_support_types + [torch.uint8])
@pytest.mark.parametrize("scale_factor", scale_factor)
@pytest.mark.parametrize("exact", [True, False])
def test_upsample_nearest(config, dtype, scale_factor, exact):
    shape, memory_format = config
    if memory_format is not None:
        input_data = {"input": torch.randn(shape).to(memory_format=memory_format)}
    else:
        input_data = {"input": torch.randn(shape)}
    linear = partial(
        torch.nn.functional.interpolate,
        mode="nearest-exact" if exact else "nearest",
        scale_factor=scale_factor,
    )
    function(input_data, dtype, linear)


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("config", upsample2d_configs)
@pytest.mark.parametrize("dtype", all_support_types)
@pytest.mark.parametrize("scale_factor", scale_factor)
@pytest.mark.parametrize("align_corners", [False, True])
@pytest.mark.parametrize("antialias", [False, True])
def test_upsample_bicubic(config, dtype, scale_factor, align_corners, antialias):
    shape, memory_format = config
    if memory_format is not None:
        input_data = {"input": torch.randn(shape).to(memory_format=memory_format)}
    else:
        input_data = {"input": torch.randn(shape)}
    bilinear = partial(
        torch.nn.functional.interpolate,
        mode="bicubic",
        scale_factor=scale_factor,
        align_corners=align_corners,
        antialias=antialias,
    )
    function(input_data, dtype, bilinear)
