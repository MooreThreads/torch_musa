"""Test mv operators."""

# pylint: disable=missing-function-docstring, redefined-outer-name, unused-import
import torch
import pytest
import torch_musa

from torch_musa import testing

input_data_mv = [
    {
        "input": torch.randn(4, 0),
        "vec": torch.randn(0),
    },
    {
        "input": torch.randn(4, 9),
        "vec": torch.randn(9),
    },
    {
        "input": torch.randn(100, 30),
        "vec": torch.randn(30),
    },
    {
        "input": torch.randn(2, 256),
        "vec": torch.randn(256),
    },
]


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("input_data_mv", input_data_mv)
def test_mv(input_data_mv):
    test = testing.OpTest(
        func=torch.mv,
        input_args=input_data_mv,
        comparators=testing.DefaultComparator(abs_diff=1e-3),
    )
    test.check_result()
    test.check_out_ops()
    test.check_grad_fn()


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("input_data_mv", input_data_mv)
def test_mv_fp16(input_data_mv):
    test = testing.OpTest(
        func=torch.mv,
        input_args=input_data_mv,
        comparators=testing.DefaultComparator(abs_diff=5e-2, rel_diff=5e-3),
    )
    test.check_musafp16_vs_musafp32()
    test.check_out_ops(fp16=True)
    test.check_grad_fn(fp16=True)


@pytest.mark.filterwarnings("ignore:An output with one or more elements was resized")
@pytest.mark.parametrize("op", (torch.mv, torch.addmv))
@pytest.mark.parametrize("size", (0, 1, 4))
def test_double_mv_out_resize(op, size):
    backing = torch.arange(12, dtype=torch.float64).reshape(4, 3)
    vec = torch.tensor([1.0, 2.0, 3.0], dtype=backing.dtype)
    bias = torch.tensor([2.0], dtype=backing.dtype)
    args = (bias,) if op is torch.addmv else ()
    expected = op(*args, backing[:2], vec)
    out = torch.empty(size, device="musa", dtype=backing.dtype)
    device_args = tuple(arg.musa() for arg in args)
    result = op(*device_args, backing.musa()[:2], vec.musa(), out=out)
    assert result is out
    assert out.shape == (2,)
    torch.testing.assert_close(out.cpu(), expected)


def test_double_addmv_inplace_rejects_broadcast():
    bias = torch.ones(1, dtype=torch.float64, device="musa")
    mat = bias.new_ones((2, 3))
    vec = bias.new_ones(3)
    with pytest.raises(RuntimeError, match="Bad in-place call"):
        bias.addmv_(mat, vec)
