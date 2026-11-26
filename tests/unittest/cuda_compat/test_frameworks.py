"""TorchScript, FlexAttention, Triton and torch.compile compatibility."""

# pylint: disable=invalid-name

import pytest
import torch

from conftest import import_or_skip, requires_musa

pytestmark = requires_musa


# ---------------------------------------------------------------------------
# TorchScript
# ---------------------------------------------------------------------------
def _make_ones_cuda(tensor):
    return torch.ones(2, device="cuda") + tensor


def _make_ones_cpu(tensor):
    return torch.ones(2, device="cpu") + tensor


def _branchy_cuda(tensor, flag: bool):
    if flag:
        return torch.zeros(2, device="cuda") + tensor
    return torch.ones(2, device="cuda") + tensor


class _CudaConstantBlock(torch.nn.Module):
    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return torch.ones(2, device="cuda") + tensor


def test_jit_script_rewrites_device_constants():
    """TorchScript device constants are rewritten to musa."""
    scripted = torch.jit.script(_make_ones_cuda)
    result = scripted(torch.ones(2, device="musa"))
    assert result.device.type == "musa"
    assert result.tolist() == [2.0, 2.0]
    assert 'value="musa"' in str(scripted.graph)
    assert 'value="cuda"' not in str(scripted.graph)


def test_jit_script_rewrites_nested_blocks():
    """Nested TorchScript blocks are rewritten too."""
    scripted = torch.jit.script(_branchy_cuda)
    tensor = torch.ones(2, device="musa")
    assert scripted(tensor, True).tolist() == [1.0, 1.0]
    assert scripted(tensor, False).tolist() == [2.0, 2.0]
    assert 'value="cuda"' not in str(scripted.graph)


def test_jit_script_rewrites_module_methods():
    """Scripted module methods have their device constants rewritten."""
    scripted = torch.jit.script(_CudaConstantBlock())
    result = scripted(torch.zeros(2, device="musa"))
    assert result.device.type == "musa"
    assert result.tolist() == [1.0, 1.0]


def test_jit_script_keeps_cpu_constants():
    """CPU device constants are left untouched."""
    scripted = torch.jit.script(_make_ones_cpu)
    assert scripted(torch.zeros(2)).tolist() == [1.0, 1.0]
    assert 'value="cpu"' in str(scripted.graph)


# ---------------------------------------------------------------------------
# FlexAttention
# ---------------------------------------------------------------------------
def test_flex_attention_runs_on_musa_and_matches_sdpa():
    """FlexAttention runs on MUSA and matches SDPA."""
    flex_attention = import_or_skip("torch.nn.attention.flex_attention").flex_attention

    torch.manual_seed(0)
    query = torch.randn(2, 4, 8, 16, device="cuda", dtype=torch.float16)
    key = torch.randn(2, 4, 8, 16, device="cuda", dtype=torch.float16)
    value = torch.randn(2, 4, 8, 16, device="cuda", dtype=torch.float16)

    output = flex_attention(query, key, value)
    reference = torch.nn.functional.scaled_dot_product_attention(query, key, value)

    assert output.shape == reference.shape
    assert torch.isfinite(output).all()
    assert torch.allclose(output.float(), reference.float(), atol=2e-3, rtol=2e-3)


# ---------------------------------------------------------------------------
# Triton
# ---------------------------------------------------------------------------
try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - depends on the installation
    triton = None
    tl = None

if triton is not None:

    @triton.jit
    def _abs_kernel(x_ptr, out_ptr, size, BLOCK: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < size
        values = tl.load(x_ptr + offsets, mask=mask, other=0.0)
        tl.store(out_ptr + offsets, tl.extra.cuda.libdevice.abs(values), mask=mask)


def _require_triton_extras():
    if triton is None or not hasattr(tl.extra, "musa"):
        pytest.skip("Triton with MUSA extras is not installed")


def test_triton_extra_cuda_kernel_runs_on_musa():
    """A Triton kernel using tl.extra.cuda executes on MUSA."""
    _require_triton_extras()

    tensor = torch.randn(1024, device="cuda")
    output = torch.empty_like(tensor)
    _abs_kernel[(triton.cdiv(tensor.numel(), 256),)](
        tensor, output, tensor.numel(), BLOCK=256
    )
    torch.cuda.synchronize()

    assert torch.allclose(output, torch.abs(tensor), atol=1e-5)


def test_triton_cuda_gdc_stubs_fail_explicitly():
    """Unsupported tl.extra.cuda GDC helpers raise."""
    _require_triton_extras()

    with pytest.raises(NotImplementedError):
        tl.extra.cuda.gdc_wait()
    with pytest.raises(NotImplementedError):
        tl.extra.cuda.gdc_launch_dependents()


# ---------------------------------------------------------------------------
# torch.compile
# ---------------------------------------------------------------------------
def test_torch_compile_runs_cuda_authored_function():
    """torch.compile compiles a cuda-authored function."""

    def function(tensor):
        return (tensor * 2 + 1).relu()

    compiled = torch.compile(function, fullgraph=True)
    tensor = torch.randn(8, 8, device="cuda")
    assert torch.allclose(compiled(tensor), function(tensor))


def test_torch_compile_factory_with_cuda_device():
    """torch.compile handles factories with device='cuda'."""

    def function(tensor):
        return torch.zeros_like(tensor, device="cuda") + tensor

    compiled = torch.compile(function, fullgraph=True)
    tensor = torch.randn(4, device="cuda")
    assert torch.allclose(compiled(tensor), tensor)


def test_torch_compile_device_factory_constant():
    """torch.compile handles a torch.device('cuda') constant."""

    def function(tensor):
        device = torch.device("cuda")
        return torch.zeros(2, device=device) + tensor

    compiled = torch.compile(function, fullgraph=True)
    tensor = torch.ones(2, device="cuda")
    assert compiled(tensor).tolist() == [1.0, 1.0]


def test_inductor_autotune_uses_musa_visibility_variable():
    """Inductor autotune reads MUSA_VISIBLE_DEVICES."""
    autotune_process = import_or_skip("torch._inductor.autotune_process")
    assert autotune_process.CUDA_VISIBLE_DEVICES == "MUSA_VISIBLE_DEVICES"
