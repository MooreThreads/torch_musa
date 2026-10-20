# pylint: disable=missing-module-docstring, missing-function-docstring, redefined-outer-name
import importlib.util
from pathlib import Path

import pytest
import torch

import torch_musa  # pylint: disable=unused-import


def _load_quack_mx_utils():
    # Load this file directly to avoid the cuda.bindings import in rmsnorm.
    module_path = Path(torch.__file__).parent / "_vendor" / "quack" / "mx_utils.py"
    spec = importlib.util.spec_from_file_location(
        "_torch_vendor_quack_mx_utils", module_path
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_MX_UTILS = _load_quack_mx_utils()


@pytest.mark.parametrize("quantize", [_MX_UTILS.to_mxfp4, _MX_UTILS.to_nvfp4])
@pytest.mark.parametrize("input_kind", ["normal", "rounding", "zeros"])
def test_fp4_quant(quantize, input_kind):
    if input_kind == "zeros":
        source = torch.zeros(8, 32)
    elif input_kind == "rounding":
        # fmt: off
        source = (
            torch.tensor([
                -6, -5, -3.5, -2.5, -1.75, -1.25, -0.75, -0.25,
                0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, 6,
            ])
            .repeat(16)
            .reshape(8, 32)
        )
        # fmt: on
    else:
        source = torch.linspace(-12, 12, 256).reshape(8, 32)
    expected = quantize(source)
    result = quantize(source.musa())
    for actual, reference in zip(result, expected):
        assert actual.device.type == "musa"
        if actual.dtype in (torch.float8_e8m0fnu, torch.float8_e4m3fn):
            actual = actual.view(torch.uint8)
            reference = reference.view(torch.uint8)
        assert torch.equal(actual.cpu(), reference)
    packed = result[0].view(torch.float4_e2m1fn_x2)
    assert packed.shape == (8, 16)
    assert torch.equal(packed.clone().view(torch.uint8).cpu(), expected[0])
