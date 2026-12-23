"""Test copysign operators."""

# pylint: disable=missing-function-docstring, redefined-outer-name, unused-import
import pytest
import torch
from torch_musa import testing

# Supported dtypes for copysign
dtypes = [
    torch.float32,
    torch.float16,
    torch.bfloat16,
    torch.int32,
    torch.int64,
]

input_data = [
    {"input": torch.randn(5, 3), "other": torch.randn(3)},
    {"input": torch.randn(10, 5, 3), "other": torch.randn(5, 3)},
    {"input": torch.randn(10, 5, 3), "other": torch.randn(3)},
    {"input": torch.randn(4096, 2048), "other": torch.randn(2048)},
    {
        "input": torch.randn(5, 3) + 1j * torch.randn(5, 3),
        "other": torch.randn(5, 3) + 1j * torch.randn(5, 3),
    },
]


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("input_data", input_data)
@pytest.mark.parametrize("dtype", dtypes)
def test_copy_d2d(input_data, dtype):
    # gen cpu res
    dst = input_data["input"].clone().to(dtype)
    src = input_data["other"].clone().to(dtype)
    cpu_out = dst.copy_(src)

    # gen musa res
    musa_dst = input_data["input"].clone().musa().to(dtype)
    musa_src = input_data["other"].clone().musa().to(dtype)
    musa_out = musa_dst.copy_(musa_src)

    test = testing.OpTest(
        func=torch.copysign,
        input_args=input_data,
        comparators=testing.DefaultComparator(abs_diff=1e-6),
    )
    test.compare_res(cpu_out, musa_out.cpu())


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("input_data", input_data)
@pytest.mark.parametrize("dtype", dtypes)
def test_copy_h2d(input_data, dtype):
    # gen cpu res
    dst = input_data["input"].clone().to(dtype)
    src = input_data["other"].clone().to(dtype)
    cpu_out = dst.copy_(src)

    # gen musa res
    musa_dst = input_data["input"].clone().musa().to(dtype)
    musa_src = input_data["other"].clone().to(dtype)
    musa_out = musa_dst.copy_(musa_src)

    test = testing.OpTest(
        func=torch.copysign,
        input_args=input_data,
        comparators=testing.DefaultComparator(abs_diff=1e-6),
    )
    test.compare_res(cpu_out, musa_out.cpu())


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize(
    "input_data", [{"input": torch.randn(10, 5, 3), "other": torch.randn(5)}]
)
@pytest.mark.parametrize("dtype", dtypes)
def test_copy_uncontiguous(input_data, dtype):
    # gen cpu res
    dst = input_data["input"].clone().to(dtype).select(-1, 0)
    src = input_data["other"].clone().to(dtype)
    cpu_out = dst.copy_(src)

    # gen musa res
    musa_dst = input_data["input"].clone().musa().to(dtype).select(-1, 0)
    musa_src = input_data["other"].clone().to(dtype)
    musa_out = musa_dst.copy_(musa_src)

    test = testing.OpTest(
        func=torch.copysign,
        input_args=input_data,
        comparators=testing.DefaultComparator(abs_diff=1e-6),
    )
    test.compare_res(cpu_out, musa_out.cpu())


STORAGE_DTYPES = [torch.float4_e2m1fn_x2, torch.float8_e8m0fnu]


@pytest.mark.parametrize("dtype", STORAGE_DTYPES)
@pytest.mark.parametrize(
    "copy_case",
    [
        "contiguous",
        "transpose",
        "slice",
        "broadcast",
        "strided_destination",
        "h2d",
    ],
)
def test_copy_fp4(dtype, copy_case):
    if copy_case == "strided_destination":
        source = torch.arange(64, dtype=torch.uint8).reshape(8, 8)
        storage = torch.full((16, 16), 255, dtype=torch.uint8, device="musa")
        destination = storage.view(dtype)[1::2, ::2]
        destination.copy_(source.view(dtype))
        assert torch.equal(destination.view(torch.uint8).cpu(), source)
        assert torch.equal(
            storage[::2].cpu(), torch.full((8, 16), 255, dtype=torch.uint8)
        )
        assert torch.equal(
            storage[1::2, 1::2].cpu(), torch.full((8, 8), 255, dtype=torch.uint8)
        )
        return

    source = torch.arange(256, dtype=torch.int64).to(torch.uint8).reshape(16, 16)
    if copy_case == "h2d":
        destination = torch.empty(source.shape, dtype=dtype, device="musa")
        destination.copy_(source.view(dtype))
        assert destination.dtype == dtype
        assert torch.equal(destination.view(torch.uint8).cpu(), source)
        return

    source_device = source.musa().view(dtype)
    if copy_case == "transpose":
        source = source.t()
        source_device = source_device.t()
    elif copy_case == "slice":
        source = source[1::2, 2::3]
        source_device = source_device[1::2, 2::3]
    elif copy_case == "broadcast":
        source = source[:1]
        source_device = source_device[:1]
    destination = torch.empty(
        (16, 16) if copy_case == "broadcast" else source.shape,
        device="musa",
        dtype=dtype,
    )
    destination.copy_(source_device)
    assert destination.dtype == dtype
    assert torch.equal(
        destination.view(torch.uint8).cpu(), source.expand(destination.shape)
    )
    assert torch.equal(source_device.contiguous().view(torch.uint8).cpu(), source)
    assert torch.equal(source_device.clone().view(torch.uint8).cpu(), source)
    host_destination = torch.empty_like(destination, device="cpu")
    host_destination.copy_(destination)
    assert torch.equal(
        host_destination.view(torch.uint8), source.expand(destination.shape)
    )


@pytest.mark.parametrize("dtype", STORAGE_DTYPES)
def test_copy_fp4_peer(dtype):
    if torch.musa.device_count() < 2:
        pytest.skip("Requires two MUSA devices")
    source = torch.arange(256, dtype=torch.int64).to(torch.uint8).reshape(16, 16)
    device_source = source.to("musa:0").view(dtype).t()
    destination = torch.empty((16, 16), dtype=dtype, device="musa:1")
    stream = torch.musa.Stream(device=1)
    with torch.musa.stream(stream):
        destination.copy_(device_source, non_blocking=True)
        result = destination.clone()
    stream.synchronize()
    assert torch.equal(result.view(torch.uint8).cpu(), source.t())


@pytest.mark.parametrize("dtype", (torch.uint16, torch.uint32, torch.uint64))
@pytest.mark.parametrize("shape", ((3,), (2, 3)))
def test_unsigned_copy(dtype, shape):
    values = torch.tensor([0, 1, 100], dtype=dtype)
    source = values.musa()
    target = torch.empty(shape, dtype=dtype, device="musa")
    target.copy_(source)
    torch.testing.assert_close(target.cpu(), values.expand(shape))
