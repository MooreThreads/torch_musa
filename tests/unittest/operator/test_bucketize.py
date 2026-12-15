"""Test bucketize operators."""

# pylint: disable=missing-function-docstring, redefined-outer-name, unused-import
import itertools

import torch
import pytest
import torch_musa

from torch_musa import testing

input_data = testing.get_raw_data()
support_dtypes = [
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.float16,
    torch.float32,
    torch.float64,
]
if testing.get_musa_arch() >= 22:
    support_dtypes.append(torch.bfloat16)

rights = [True, False]


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("input_data", input_data)
@pytest.mark.parametrize("dtype", support_dtypes)
@pytest.mark.parametrize("right", rights)
def test_bucketize(input_data, dtype, right):
    input_args = {}
    input_args["input"] = input_data.to(dtype)
    input_args["boundaries"] = torch.tensor([2.0, 4.0])
    input_args["right"] = right
    test = testing.OpTest(func=torch.bucketize, input_args=input_args)
    test.check_result()
    test.check_grad_fn()
    test.check_out_ops()


scalar_input_data = [
    torch.tensor(1, dtype=torch.int32),
    torch.tensor(1.0),
    torch.tensor(1, dtype=torch.int64),
]


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("input_data", scalar_input_data)
@pytest.mark.parametrize("dtype", support_dtypes)
@pytest.mark.parametrize("right", rights)
def test_bucketize_scalar(input_data, dtype, right):
    input_args = {}
    input_args["input"] = input_data.to(dtype)
    input_args["boundaries"] = torch.tensor([2.0, 4.0])
    input_args["right"] = right
    test = testing.OpTest(func=torch.bucketize, input_args=input_args)
    test.check_result()
    test.check_grad_fn()
    test.check_out_ops()


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("boundary_count", [4, 512, 513])
@pytest.mark.parametrize("right", rights)
@pytest.mark.parametrize("out_int32", [False, True])
def test_bucketize_nan(boundary_count, right, out_int32):
    boundaries = torch.arange(boundary_count, dtype=torch.float32)
    values = torch.tensor(
        [float("nan"), 0.0, 1.5, float("nan"), boundary_count - 1],
        dtype=torch.float32,
    )
    expected = torch.bucketize(values, boundaries, right=right, out_int32=out_int32)
    assert expected[0].item() == boundary_count

    musa_values = values.musa()
    musa_boundaries = boundaries.musa()
    result = torch.bucketize(
        musa_values, musa_boundaries, right=right, out_int32=out_int32
    )
    assert result.dtype == expected.dtype
    assert torch.equal(result.cpu(), expected)

    out = torch.empty_like(result)
    torch.bucketize(
        musa_values, musa_boundaries, right=right, out_int32=out_int32, out=out
    )
    assert torch.equal(out.cpu(), expected)


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize(
    "input_dtype, boundary_dtype",
    list(itertools.product(support_dtypes, support_dtypes)),
)
@pytest.mark.parametrize("right", rights)
@pytest.mark.parametrize("out_int32", [False, True])
def test_bucketize_dtype_pairs(input_dtype, boundary_dtype, right, out_int32):
    """Cover both sides of the dtype pair, matching the kernel dispatch table."""
    input_args = {
        "input": torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=input_dtype),
        "boundaries": torch.tensor([0, 2, 4], dtype=boundary_dtype),
        "right": right,
        "out_int32": out_int32,
    }
    test = testing.OpTest(func=torch.bucketize, input_args=input_args)
    test.check_result()
    test.check_grad_fn()
    test.check_out_ops()


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize(
    "input_dtype, boundary_dtype",
    [
        (torch.bool, torch.int64),
        (torch.bool, torch.float32),
        (torch.int64, torch.bool),
        (torch.float32, torch.bool),
    ],
)
@pytest.mark.parametrize("right", rights)
@pytest.mark.parametrize("out_int32", [False, True])
def test_bucketize_bool_mixed_dtypes(input_dtype, boundary_dtype, right, out_int32):
    """Bool mixes with numeric dtypes through result_type promotion."""
    input_args = {
        "input": torch.tensor([[False, True], [True, False]], dtype=input_dtype),
        "boundaries": torch.tensor([False, True], dtype=boundary_dtype),
        "right": right,
        "out_int32": out_int32,
    }
    test = testing.OpTest(func=torch.bucketize, input_args=input_args)
    test.check_result()
    test.check_out_ops()


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
def test_bucketize_bool_bool_raises():
    """bool/bool is not supported by upstream dispatch."""
    input_t = torch.tensor(
        [[False, True], [True, False]], dtype=torch.bool, device="musa"
    )
    boundaries = torch.tensor([False, True], dtype=torch.bool, device="musa")
    with pytest.raises(RuntimeError, match="(?i)bool"):
        torch.bucketize(input_t, boundaries)


@pytest.mark.parametrize("out_int32", [False, True])
def test_bucketize_empty_bool(out_int32):
    values = torch.empty((2, 0), dtype=torch.bool, device="musa")
    boundaries = torch.tensor([False, True], device="musa")
    expected = torch.bucketize(values.cpu(), boundaries.cpu(), out_int32=out_int32)
    result = torch.bucketize(values, boundaries, out_int32=out_int32)
    torch.testing.assert_close(result.cpu(), expected)

    out = torch.empty(0, dtype=expected.dtype, device="musa")
    torch.bucketize(values, boundaries, out_int32=out_int32, out=out)
    torch.testing.assert_close(out.cpu(), expected)


def test_bucketize_requires_same_device():
    if torch.musa.device_count() < 2:
        pytest.skip("Requires two MUSA devices")
    values = torch.empty(0, device="musa:0")
    boundaries = torch.arange(4, dtype=torch.float32, device="musa:1")
    out = torch.empty(0, dtype=torch.int64, device=values.device)
    with pytest.raises(RuntimeError, match="same device"):
        torch.bucketize(values, boundaries)
    with pytest.raises(RuntimeError, match="same device"):
        torch.bucketize(values, boundaries, out=out)


@pytest.mark.parametrize("right", rights)
def test_bucketize_strided_mixed_dtypes(right):
    values = torch.tensor([[0.5, 2.0, float("nan")], [-1.0, 3.5, 6.0]])
    boundaries = torch.arange(8, dtype=torch.int32)
    expected = torch.bucketize(values.t(), boundaries[::2], right=right)
    storage = torch.full((3, 4), -1, dtype=torch.int64, device="musa")
    out = storage[:, ::2]
    torch.bucketize(values.musa().t(), boundaries.musa()[::2], right=right, out=out)
    torch.testing.assert_close(out.cpu(), expected)
    assert (storage[:, 1::2].cpu() == -1).all()
