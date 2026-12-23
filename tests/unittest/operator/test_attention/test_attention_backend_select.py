# pylint: disable=missing-module-docstring,missing-function-docstring
import pytest
import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.nn.attention import SDPBackend, sdpa_kernel

import torch_musa
from torch_musa import testing

pytestmark = pytest.mark.skipif(
    not torch_musa.is_available(), reason="MUSA device is required"
)


@pytest.mark.parametrize(
    "query_shape,key_shape,value_shape,enable_gqa,expected_backend",
    [
        ((2, 4, 3, 8), (2, 4, 5, 8), (2, 4, 5, 8), False, SDPBackend.FLASH_ATTENTION),
        ((4, 3, 8), (4, 5, 8), (4, 5, 8), False, SDPBackend.FLASH_ATTENTION),
        ((2, 4, 3, 8), (2, 2, 5, 8), (2, 2, 5, 8), True, SDPBackend.FLASH_ATTENTION),
        ((2, 4, 3, 8), (1, 4, 5, 8), (1, 4, 5, 8), False, SDPBackend.MATH),
        ((2, 4, 3, 8), (2, 4, 5, 8), (1, 4, 5, 8), False, SDPBackend.MATH),
        ((2, 4, 3, 8), (2, 1, 5, 8), (2, 1, 5, 8), False, SDPBackend.MATH),
        ((2, 4, 3, 8), (2, 4, 5, 8), (2, 1, 5, 8), False, SDPBackend.MATH),
        ((2, 4, 3, 8), (2, 2, 5, 8), (2, 1, 5, 8), True, SDPBackend.MATH),
    ],
)
def test_sdpa_backend_shapes(
    query_shape, key_shape, value_shape, enable_gqa, expected_backend
):
    inputs = [
        torch.randn(shape, device="musa", dtype=torch.float16)
        for shape in (query_shape, key_shape, value_shape)
    ]
    with sdpa_kernel([SDPBackend.MATH, SDPBackend.FLASH_ATTENTION]):
        backend = torch.ops.aten._fused_sdp_choice(*inputs, enable_gqa=enable_gqa)
        assert backend == expected_backend.value


@pytest.mark.parametrize("shared_batch", [False, True])
def test_sdpa_data_dependent_batch_backend(shared_batch):
    inputs = tuple(
        torch.empty(shape, device="musa", dtype=torch.float16)
        for shape in ((4, 4, 5, 32), (4, 4, 7, 32), (4, 4, 7, 32))
    )
    selector = torch.ones(4, device="musa", dtype=torch.bool)
    mode = FakeTensorMode(shape_env=ShapeEnv())
    query, key, value, selector = (
        mode.from_tensor(tensor, static_shapes=True) for tensor in (*inputs, selector)
    )
    with mode, sdpa_kernel([SDPBackend.MATH, SDPBackend.FLASH_ATTENTION]):
        indices = selector.nonzero().flatten()
        query = query[indices]
        assert isinstance(query.shape[0], torch.SymInt)
        if shared_batch:
            key, value = key[indices], value[indices]
        expected = SDPBackend.FLASH_ATTENTION if shared_batch else SDPBackend.MATH
        musa_dispatch = torch._C.DispatchKeySet(torch._C.DispatchKey.PrivateUse1)
        backend = torch.ops.aten._fused_sdp_choice.default.redispatch(
            musa_dispatch, query, key, value
        )
        assert backend == expected.value


@pytest.mark.parametrize("dynamic_dim,shared_dim", [(0, False), (1, False), (1, True)])
def test_sdpa_export_data_dependent_shapes(dynamic_dim, shared_dim):
    class Attention(torch.nn.Module):
        def forward(self, query, key, value, selector):
            indices = selector.nonzero().flatten()
            query = query.index_select(dynamic_dim, indices)
            if shared_dim:
                key = key.index_select(dynamic_dim, indices)
                value = value.index_select(dynamic_dim, indices)
            return F.scaled_dot_product_attention(query, key, value)

    inputs = tuple(
        torch.randn(shape, device="musa", dtype=torch.float16)
        for shape in ((4, 4, 5, 32), (4, 4, 7, 32), (4, 4, 7, 32))
    )
    positions = torch.arange(4, device="musa")
    full = positions < 4
    selector = positions < (2 if shared_dim else 1)
    attention = Attention()
    with sdpa_kernel([SDPBackend.MATH, SDPBackend.FLASH_ATTENTION]):
        exported = torch.export.export(attention, (*inputs, full)).module()
        for mask in (full, selector):
            torch.testing.assert_close(
                exported(*inputs, mask), attention(*inputs, mask)
            )
        if not shared_dim:
            with pytest.raises(RuntimeError, match="Runtime assertion failed"):
                exported(*inputs, positions < 2)


@pytest.mark.skipif(
    not torch_musa.is_available() or testing.get_musa_arch() < 22,
    reason="FlashAttention requires MUSA arch >= 22",
)
@pytest.mark.parametrize("head_dim", [64, 65, 78, 90, 100, 128])
@pytest.mark.parametrize("requires_grad", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_sdpa_non_aligned_head_dim_fallback(head_dim, requires_grad, dtype):
    """Non-8-aligned head_dims must fall back to MATH to avoid #162."""
    query, key, value = [
        torch.randn(
            2, 4, 64, head_dim, device="musa", dtype=dtype, requires_grad=requires_grad
        )
        for _ in range(3)
    ]
    expected = SDPBackend.FLASH_ATTENTION if head_dim % 8 == 0 else SDPBackend.MATH
    with sdpa_kernel([SDPBackend.MATH, SDPBackend.FLASH_ATTENTION]):
        backend = torch.ops.aten._fused_sdp_choice(query, key, value)
        assert backend == expected.value


@pytest.mark.skipif(
    not torch_musa.is_available() or testing.get_musa_arch() < 22,
    reason="FlashAttention requires MUSA arch >= 22",
)
@pytest.mark.parametrize("head_dim", [65, 78, 90, 100])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_sdpa_non_aligned_head_dim_backward_accuracy(head_dim, dtype):
    """Regression test for #162: non-8-aligned head_dim SDPA fwd+bwd accuracy."""
    torch.manual_seed(42)
    q_base = torch.randn(2, 4, 128, head_dim, device="musa", dtype=dtype) * 2.0
    k_base = torch.randn(2, 4, 128, head_dim, device="musa", dtype=dtype) * 2.0
    v_base = torch.randn(2, 4, 128, head_dim, device="musa", dtype=dtype)
    grad_out = torch.randn(2, 4, 128, head_dim, device="musa", dtype=dtype)

    q_ref = q_base.float().detach().requires_grad_(True)
    k_ref = k_base.float().detach().requires_grad_(True)
    v_ref = v_base.float().detach().requires_grad_(True)
    with sdpa_kernel([SDPBackend.MATH]):
        out_ref = F.scaled_dot_product_attention(q_ref, k_ref, v_ref)
        out_ref.backward(grad_out.float())

    query = q_base.clone().detach().requires_grad_(True)
    key = k_base.clone().detach().requires_grad_(True)
    value = v_base.clone().detach().requires_grad_(True)
    with sdpa_kernel([SDPBackend.MATH, SDPBackend.FLASH_ATTENTION]):
        out = F.scaled_dot_product_attention(query, key, value)
        out.backward(grad_out)

    tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    for name, actual, ref in [
        ("out", out, out_ref),
        ("dQ", query.grad, q_ref.grad),
        ("dK", key.grad, k_ref.grad),
        ("dV", value.grad, v_ref.grad),
    ]:
        assert torch.isfinite(actual).all(), f"{name} contains non-finite values"
        rel_l2 = (actual.float() - ref).norm().item() / (ref.norm().item() + 1e-12)
        assert (
            rel_l2 < tol
        ), f"head_dim={head_dim} dtype={dtype} {name} rel_l2={rel_l2:.4f} >= {tol}"
