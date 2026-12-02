"""Test bucketize operators."""

# pylint: disable=missing-function-docstring, redefined-outer-name, unused-import
import torch
import pytest
import torch_musa

from torch_musa import testing

input_data = testing.get_raw_data()
support_dtypes = [torch.float32, torch.int64, torch.int32]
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
