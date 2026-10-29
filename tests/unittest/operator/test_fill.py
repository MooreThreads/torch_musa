"""Test fill operator."""

# pylint: disable=missing-function-docstring, redefined-outer-name, unused-import
import math

import torch
import pytest
import torch_musa
from torch_musa import testing

data_type = testing.get_all_types()
input_data = [
    {"input": torch.rand(5, 3, 2), "value": 10},
    {"input": torch.rand(5, 3, 2), "value": torch.tensor(0.5)},
    {"input": torch.rand(5, 0, 2), "value": 10},
    {"input": torch.rand(5, 0, 2), "value": torch.tensor(127)},
    {"input": torch.rand(0, 0, 0), "value": 10},
    {"input": torch.rand(0, 0, 0), "value": torch.tensor(3)},
    {"input": torch.rand(5, 3, 1, 2, 3), "value": 10},
]

for data in testing.get_raw_data():
    input_data.append({"input": data, "value": 10})


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("input_data", input_data)
@pytest.mark.parametrize("data_type", data_type)
def test_fill(input_data, data_type):
    test = testing.OpTest(
        func=torch.fill,
        input_args={
            "input": input_data["input"].to(data_type),
            "value": input_data["value"],
        },
    )
    test.check_result()
    test = testing.InplaceOpChek(
        func_name=torch.fill.__name__ + "_",
        self_tensor=input_data["input"].to(data_type),
        input_args={"value": input_data["value"]},
    )
    test.check_address()
    test.check_res()


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize("input_data", input_data)
@pytest.mark.parametrize("data_type", data_type)
def test_masked_fill(input_data, data_type):
    data = input_data["input"].clone().to(data_type)
    mask = torch.randint(0, 2, data.shape, dtype=torch.bool)
    mask.as_strided_(size=data.shape, stride=data.stride())
    mdata = data.clone().musa()
    mmask = mask.musa()
    value = input_data["value"]
    data.masked_fill_(mask, value)
    mdata.masked_fill_(mmask, value)
    assert torch.allclose(data, mdata.cpu())


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.parametrize(
    "shape,mask_shape,mask_channels_last",
    [
        ((2, 3, 4, 6), (), False),
        ((2, 3, 4, 6), (6,), False),
        ((2, 3, 4, 6), (4, 6), False),
        ((2, 3, 4, 6), (1, 1, 1, 6), False),
        ((2, 3, 4, 6), (2, 3, 4, 6), False),
        ((2, 3, 4, 6), (2, 3, 4, 6), True),
        ((2, 3, 4, 5, 6), (), False),
        ((2, 3, 4, 5, 6), (6,), False),
        ((2, 3, 4, 5, 6), (5, 6), False),
        ((2, 3, 4, 5, 6), (1, 1, 1, 1, 6), False),
        ((2, 3, 4, 5, 6), (2, 3, 4, 5, 6), False),
        ((2, 3, 4, 5, 6), (2, 3, 4, 5, 6), True),
    ],
)
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float16, torch.bfloat16, torch.int64, torch.bool]
)
@pytest.mark.parametrize("value_kind", ["scalar", "cpu_tensor", "musa_tensor"])
def test_masked_fill_layout(shape, mask_shape, mask_channels_last, dtype, value_kind):
    memory_format = torch.channels_last if len(shape) == 4 else torch.channels_last_3d
    inputs = torch.arange(math.prod(shape)).reshape(shape).to(dtype)
    inputs = inputs.to(memory_format=memory_format)
    mask = (torch.arange(math.prod(mask_shape)).reshape(mask_shape) % 2) == 0
    cpu_value = 0 if value_kind == "scalar" else torch.tensor(0)
    expected = inputs.masked_fill(mask, cpu_value)
    actual = inputs.to("musa")
    device_mask = mask.to("musa")
    if len(mask_shape) > 0 and device_mask.numel() > 1:
        if mask_channels_last:
            device_mask = device_mask.to(memory_format=memory_format)
        elif mask_shape != shape and math.prod(mask_shape) != mask_shape[-1]:
            device_mask = torch.stack((device_mask, device_mask), dim=-1)[..., 0]
            assert not device_mask.is_contiguous()
    value = cpu_value.to("musa") if value_kind == "musa_tensor" else cpu_value
    pointer = actual.data_ptr()
    input_stride = actual.stride()
    mask_shape_before = device_mask.shape
    mask_stride = device_mask.stride()
    assert actual.is_contiguous(memory_format=memory_format)
    assert device_mask.device == actual.device
    result = actual.masked_fill_(device_mask, value)
    assert result.data_ptr() == pointer
    assert actual.stride() == input_stride
    assert device_mask.shape == mask_shape_before
    assert device_mask.stride() == mask_stride
    assert torch.equal(result.cpu(), expected)
