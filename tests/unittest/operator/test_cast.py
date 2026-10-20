"""Test cast operators."""

# pylint: disable=missing-function-docstring, redefined-outer-name, unused-import
import numpy as np
import torch
import pytest
import torch_musa

from torch_musa import testing

input_data = testing.get_raw_data()
all_dtypes = [
    torch.bool,
    torch.uint8,
    torch.float32,
    torch.int32,
    torch.float64,
    torch.int64,
]


cast_dtypes = [
    torch.float64,
    torch.float32,
    torch.int64,
    torch.int32,
    torch.uint8,
    torch.bool,
]


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("input_data", input_data)
@pytest.mark.parametrize("src_dtype", all_dtypes)
@pytest.mark.parametrize("dst_dtype", cast_dtypes)
def test_cast(input_data, src_dtype, dst_dtype):
    call_cast_func(input_data, src_dtype, dst_dtype)


def call_cast_func(input_data, src_dtype, dst_dtype):
    # this cast will call Permute op or memcpy func
    if src_dtype == dst_dtype:
        return
    src_tensor_mtgpu = input_data.clone().detach().to(dtype=src_dtype, device="musa")
    dst_tensor_mtgpu = src_tensor_mtgpu.to(dst_dtype)
    mtgpu_result = dst_tensor_mtgpu.cpu().detach()

    src_tensor_cpu = input_data.clone().detach().to(dtype=src_dtype, device="cpu")
    dst_tensor_cpu = src_tensor_cpu.to(dst_dtype)
    cpu_result = dst_tensor_cpu.detach()

    comparator = testing.DefaultComparator()
    assert comparator(mtgpu_result, cpu_result)
    assert mtgpu_result.dtype == cpu_result.dtype
    assert mtgpu_result.shape == cpu_result.shape


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_cast_e8m0(dtype):
    source = torch.tensor(
        [0, 0.5, 0.75, 1, 1.5, 2, 3, 4, float("inf"), float("nan")], dtype=dtype
    )
    expected = source.to(torch.float8_e8m0fnu)
    result = source.musa().to(torch.float8_e8m0fnu)
    assert torch.equal(result.view(torch.uint8).cpu(), expected.view(torch.uint8))
    torch.testing.assert_close(
        result.to(dtype).cpu(), expected.to(dtype), equal_nan=True
    )


@pytest.mark.parametrize("to_fp4", [True, False])
def test_cast_fp4_rejected(to_fp4):
    source_dtype = torch.uint8 if to_fp4 else torch.float4_e2m1fn_x2
    target_dtype = torch.float4_e2m1fn_x2 if to_fp4 else torch.uint8
    source = torch.arange(16, dtype=torch.uint8).musa().view(source_dtype)
    with pytest.raises(RuntimeError, match="copy_.*does not support casting Float4"):
        source.to(target_dtype)


input_data = [
    torch.randn(5, 3) + 1j * torch.randn(5, 3),
    torch.randint(10, (5, 3)) + 1j * torch.randint(10, (5, 3)),
]
all_dtypes = [
    torch.complex32,
    torch.complex64,
    torch.complex128,
    torch.float,
    torch.half,
]


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("input_data", input_data)
@pytest.mark.parametrize("src_dtype", all_dtypes)
def test_cast_to_complex(input_data, src_dtype):
    call_cast_func(input_data, src_dtype, torch.bool)
