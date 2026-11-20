"""Graphsafe RNG regression tests for checkpointed MUSA compilation."""

import pytest
import torch
import torch.nn.functional as F
from torch._functorch import config as aot_config
from torch._inductor import config as inductor_config
from torch._inductor.utils import run_and_get_code
from torch.utils.checkpoint import checkpoint

from torch_musa import testing


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
def test_default_generator():
    index = torch.musa.current_device()
    generator = torch.musa.default_generators[index]
    assert torch.musa._get_generator(torch.device("musa")) is generator
    with torch.musa.device(0):
        assert torch.musa._get_generator(torch.device("musa", index)) is generator


@pytest.mark.parametrize(
    "dtype,dropout_p", [(torch.float32, 0.1), (torch.bfloat16, 0.0)]
)
@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@aot_config.patch("enable_autograd_cache", False)
@inductor_config.patch("fx_graph_cache", False)
def test_checkpoint_attention_graphsafe_rng(dtype, dropout_p):
    """Checkpoint compilation preserves RNG and emits MUSA graphsafe calls."""
    assert aot_config.graphsafe_rng_functionalization

    def attention(query, key, value):
        return F.scaled_dot_product_attention(query, key, value, dropout_p=dropout_p)

    def model(query, key, value):
        return checkpoint(attention, query, key, value, use_reentrant=False)

    inputs = [torch.randn(2, 4, 16, 32, device="musa", dtype=dtype) for _ in range(3)]

    def run(function):
        args = [x.clone().requires_grad_() for x in inputs]
        torch.musa.manual_seed(123)
        out = function(*args)
        out.float().sum().backward()
        return out.detach(), [x.grad for x in args], torch.musa.get_rng_state()

    expected = run(model)
    actual, codes = run_and_get_code(run, torch.compile(model, fullgraph=True))
    torch.testing.assert_close(actual, expected)
    assert len(codes) == 2  # Forward and backward must both use graphsafe RNG.
    device_idx = torch.musa.current_device()
    for code in codes:
        assert "torch.ops.higher_order.graphsafe_run_with_rng_state(" in code
        assert f"torch.musa.default_generators[{device_idx}]" in code
