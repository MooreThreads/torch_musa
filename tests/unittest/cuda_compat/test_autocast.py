"""autocast and GradScaler adaptation."""

# pylint: disable=not-callable

import pytest
import torch

import torch_musa

pytestmark = pytest.mark.skipif(
    not torch_musa.is_available(), reason="requires a MUSA device"
)


def _matmul_dtype(device_type):
    model = torch.nn.Linear(4, 4).to("musa")
    with torch.amp.autocast(device_type=device_type):
        output = model(torch.randn(2, 4, device="musa"))
    return output.dtype


def test_amp_autocast_accepts_cuda():
    """torch.amp.autocast accepts device_type='cuda'."""
    assert _matmul_dtype("cuda") == torch.float16


def test_amp_autocast_accepts_positional_device_type():
    """autocast accepts cuda as a positional device type."""
    model = torch.nn.Linear(4, 4).to("musa")
    with torch.amp.autocast("cuda"):
        output = model(torch.randn(2, 4, device="musa"))
    assert output.dtype == torch.float16


def test_cuda_autocast_queries_and_dtype_setting():
    """Query and change the autocast dtype through the CUDA device type."""
    assert torch.is_autocast_enabled("cuda") is False
    with torch.amp.autocast("cuda"):
        assert torch.is_autocast_enabled("cuda") is True
        assert torch.get_autocast_dtype("cuda") == torch.float16

    torch.set_autocast_dtype("cuda", torch.bfloat16)
    try:
        model = torch.nn.Linear(4, 4).to("musa")
        with torch.amp.autocast("cuda"):
            assert torch.get_autocast_dtype("cuda") == torch.bfloat16
            output = model(torch.randn(2, 4, device="musa"))
        assert output.dtype == torch.bfloat16
    finally:
        torch.set_autocast_dtype("cuda", torch.float16)


def test_custom_fwd_and_bwd_accept_cuda_device_type():
    """custom_fwd/custom_bwd accept cuda and still run the Function on MUSA."""

    class Scale(torch.autograd.Function):
        """Double forward / triple backward with autocast-aware decorators."""

        # Only forward/backward are needed; the Function protocol fills in the rest.
        # pylint: disable=abstract-method,arguments-differ

        @staticmethod
        @torch.amp.custom_fwd(device_type="cuda")
        def forward(_ctx, value):
            return value * 2

        @staticmethod
        @torch.amp.custom_bwd(device_type="cuda")
        def backward(_ctx, gradient):
            return gradient * 3

    value = torch.ones(2, device="musa", requires_grad=True)
    with torch.amp.autocast("cuda"):
        output = Scale.apply(value)
    assert output.device.type == "musa"
    assert output.tolist() == [2.0, 2.0]

    output.sum().backward()
    assert value.grad.tolist() == [3.0, 3.0]


def test_amp_autocast_musa_unchanged():
    """Native musa autocast keeps working."""
    assert _matmul_dtype("musa") == torch.float16


def test_amp_autocast_disabled():
    """enabled=False leaves autocast disabled."""
    with torch.amp.autocast(device_type="cuda", enabled=False):
        assert torch.is_autocast_enabled() is False


def test_cuda_amp_autocast_import():
    """The legacy torch.cuda.amp.autocast import resolves to MUSA."""
    from torch.cuda.amp import autocast  # pylint: disable=import-outside-toplevel

    model = torch.nn.Linear(4, 4).to("musa")
    with autocast():
        output = model(torch.randn(2, 4, device="musa"))
    assert output.dtype == torch.float16


def test_cuda_amp_grad_scaler():
    """The legacy torch.cuda.amp.GradScaler import works on MUSA."""
    from torch.cuda.amp import GradScaler  # pylint: disable=import-outside-toplevel

    scaler = GradScaler()
    value = scaler.scale(torch.ones(2, device="musa"))
    assert float(value[0]) == scaler.get_scale()


def test_amp_grad_scaler_accepts_cuda():
    """GradScaler accepts the cuda device type and completes a step."""
    scaler = torch.amp.GradScaler("cuda")
    model = torch.nn.Linear(2, 2).to("musa")
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    with torch.amp.autocast(device_type="cuda"):
        loss = model(torch.randn(4, 2, device="musa")).sum()

    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    assert scaler.get_scale() > 0


def test_grad_scaler_training_step():
    """A full scaled training step updates the parameters."""
    model = torch.nn.Linear(4, 4).to("musa")
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scaler = torch.amp.GradScaler("cuda")

    before = model.weight.detach().clone()
    with torch.amp.autocast(device_type="cuda"):
        loss = model(torch.randn(8, 4, device="musa")).pow(2).mean()
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    assert not torch.equal(before, model.weight.detach())
