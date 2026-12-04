"""Regression coverage for compiled int64 cumsum feeding varlen SDPA."""

import pytest
import torch
from torch._dynamo.utils import counters
from torch._inductor import config
from torch._inductor.utils import fresh_cache

from torch_musa import testing
from torch_musa.testing.base_test_tool import _HAS_TRITON


def _cumulative_lengths(lengths):
    # Exercise the full -> cumsum replacement as well as a runtime tensor input.
    ones = torch.full(
        (lengths.numel() + 1,), 1, dtype=lengths.dtype, device=lengths.device
    )
    cuq = torch.cumsum(ones, 0, dtype=torch.int32) - 1
    padded_lengths = torch.cat((lengths.new_zeros((1,)), lengths))
    cuk = torch.cumsum(padded_lengths, 0, dtype=torch.int32)
    return cuq, cuk


def _flash_attention(query, key, value, cuq, cuk):
    return torch.ops.aten._flash_attention_forward.default(
        query, key, value, cuq, cuk, 1, 75, 0.0, False, False, scale=32**-0.5
    )[0]


@testing.skip_if_musa_unavailable
@pytest.mark.skipif(not _HAS_TRITON, reason="Triton not installed")
@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@config.patch(
    {
        "joint_graph_constant_folding": True,
        "triton.cudagraphs": False,
        "fx_graph_cache": False,
    }
)
def test_compile_int64_cumsum_returns_int32():
    """Compiled cumsum preserves the requested int32 output for int64 input."""
    lengths_cpu = torch.tensor([25, 75] * 40, dtype=torch.int64)
    lengths = lengths_cpu.to("musa")
    assert lengths.dtype == torch.int64
    expected_cuq = torch.arange(lengths.numel() + 1, dtype=torch.int32, device="musa")
    expected_cuk = torch.cat(
        (torch.zeros(1, dtype=torch.int32), lengths_cpu.cumsum(0, dtype=torch.int32))
    ).to("musa")

    torch._dynamo.reset()
    try:
        with torch.no_grad(), fresh_cache():
            before = counters["inductor"]["pattern_matcher_count"]
            compiled_cuq, compiled_cuk = torch.compile(
                _cumulative_lengths, backend="inductor", fullgraph=True
            )(lengths)
            assert counters["inductor"]["pattern_matcher_count"] > before
            for actual, reference in (
                (compiled_cuq, expected_cuq),
                (compiled_cuk, expected_cuk),
            ):
                assert actual.dtype == torch.int32
                torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    finally:
        torch._dynamo.reset()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("layout", ["contiguous", "gapped"])
@testing.skip_if_musa_unavailable
@pytest.mark.skipif(not _HAS_TRITON, reason="Triton not installed")
@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@config.patch(
    {
        "joint_graph_constant_folding": True,
        "triton.cudagraphs": False,
        "fx_graph_cache": False,
    }
)
def test_compile_int64_cumsum_sdpa(dtype, layout):
    """Feed compiled cumsum directly to SDPA and check only the SDPA output."""
    if testing.get_musa_arch() < 31:
        pytest.skip("Flash Attention varlen requires MUSA arch >= 31")

    batch, query_heads, kv_heads, head_dim = 80, 28, 4, 32
    lengths_cpu = torch.tensor([25, 75] * (batch // 2), dtype=torch.int64)
    total_kv = int(lengths_cpu.sum())
    lengths = lengths_cpu.to("musa")
    assert lengths.dtype == torch.int64

    generator = torch.Generator().manual_seed(1234)
    query = torch.randn(batch, query_heads, head_dim, generator=generator).to(
        device="musa", dtype=dtype
    )
    key_base = torch.randn(total_kv, kv_heads * 2, head_dim, generator=generator).to(
        device="musa", dtype=dtype
    )
    value_base = torch.randn(kv_heads, total_kv, head_dim * 2, generator=generator).to(
        device="musa", dtype=dtype
    )
    key = key_base[:, :kv_heads, :]
    value = value_base.transpose(0, 1)[:, :, :head_dim]
    if layout == "contiguous":
        key, value = key.contiguous(), value.contiguous()
    else:
        assert not key.is_contiguous() and not value.is_contiguous()

    # Build the reference offsets independently of the compiled function.
    expected_cuq = torch.arange(batch + 1, dtype=torch.int32, device="musa")
    expected_cuk = torch.cat(
        (torch.zeros(1, dtype=torch.int32), lengths_cpu.cumsum(0, dtype=torch.int32))
    ).to("musa")

    def model(query, key, value, lengths):
        cuq, cuk = _cumulative_lengths(lengths)
        return _flash_attention(query, key, value, cuq, cuk)

    torch._dynamo.reset()
    try:
        with torch.no_grad(), fresh_cache():
            expected = _flash_attention(query, key, value, expected_cuq, expected_cuk)
            actual = torch.compile(model, backend="inductor", fullgraph=True)(
                query, key, value, lengths
            )
            torch.musa.synchronize()
            assert torch.isfinite(actual).all().item()
            torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-2)
    finally:
        torch._dynamo.reset()
