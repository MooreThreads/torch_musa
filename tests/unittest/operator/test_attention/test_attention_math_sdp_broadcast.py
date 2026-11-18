# pylint: disable=missing-module-docstring,missing-function-docstring
import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

import torch_musa

pytestmark = pytest.mark.skipif(
    not torch_musa.is_available(), reason="MUSA device is required"
)


def _check_math_sdpa(
    query_shape,
    key_shape,
    value_shape,
    dtype,
    enable_gqa=False,
    mask_shape=None,
    binary_mask=False,
    noncontiguous=False,
    is_causal=False,
    explicit_scale=False,
    padding_mask=False,
):
    generator = torch.Generator().manual_seed(162)

    def make_tensor(shape):
        if noncontiguous and len(shape) >= 2:
            tensor = torch.randn(
                *shape[:-2], shape[-1], shape[-2], generator=generator
            ).transpose(-1, -2)
        else:
            tensor = torch.randn(shape, generator=generator)
        return tensor.to(dtype).double().requires_grad_()

    reference_inputs = [
        make_tensor(shape) for shape in [query_shape, key_shape, value_shape]
    ]
    device_inputs = [
        tensor.detach().to(device="musa", dtype=dtype).requires_grad_()
        for tensor in reference_inputs
    ]
    reference_mask = None
    device_mask = None
    if mask_shape is not None:
        if binary_mask:
            reference_mask = torch.rand(mask_shape, generator=generator) > 0.2
            reference_mask[..., -1] = True
            device_mask = reference_mask.to("musa")
        else:
            reference_mask = make_tensor(mask_shape)
            device_mask = (
                reference_mask.detach().to(device="musa", dtype=dtype).requires_grad_()
            )

    reference_mask_for_math = reference_mask
    if padding_mask:
        reference_mask_for_math = reference_mask.reshape(
            *query_shape[:-3], 1, 1, key_shape[-2]
        )

    scale = 0.25 if explicit_scale else None
    with sdpa_kernel(SDPBackend.MATH):
        reference = F.scaled_dot_product_attention(
            *reference_inputs,
            attn_mask=reference_mask_for_math,
            enable_gqa=enable_gqa,
            is_causal=is_causal,
            scale=scale,
        )
        result = F.scaled_dot_product_attention(
            *device_inputs,
            attn_mask=device_mask,
            enable_gqa=enable_gqa,
            is_causal=is_causal,
            scale=scale,
        )

    reference_grad = (
        torch.randn(reference.shape, generator=generator).to(dtype).double()
    )
    device_grad = reference_grad.to(device="musa", dtype=dtype)
    if reference_mask is not None and reference_mask.requires_grad:
        reference_inputs.append(reference_mask)
        device_inputs.append(device_mask)
    reference_grads = torch.autograd.grad(reference, reference_inputs, reference_grad)
    device_grads = torch.autograd.grad(result, device_inputs, device_grad)

    tolerances = {
        torch.float32: (2e-4, 2e-5),
        torch.float16: (8e-3, 3e-3),
        torch.bfloat16: (5e-2, 2e-2),
    }
    rtol, atol = tolerances[dtype]
    for actual, expected in zip([result, *device_grads], [reference, *reference_grads]):
        assert actual.shape == expected.shape
        torch.testing.assert_close(
            actual.detach().cpu().double(), expected.detach(), rtol=rtol, atol=atol
        )


@pytest.mark.parametrize(
    "query_shape,key_shape,value_shape",
    [
        ((2, 4, 3, 8), (2, 5, 8), (2, 5, 8)),
        ((2, 1, 4, 3, 8), (3, 2, 5, 8), (3, 2, 5, 8)),
    ],
)
def test_math_sdpa_mixed_rank_gqa(query_shape, key_shape, value_shape):
    _check_math_sdpa(
        query_shape,
        key_shape,
        value_shape,
        torch.float16,
        enable_gqa=True,
    )


@pytest.mark.parametrize(
    "query_shape,key_shape,value_shape",
    [
        ((2, 4, 3, 8), (4, 5, 8), (4, 5, 8)),
        ((4, 3, 8), (2, 4, 5, 8), (2, 4, 5, 8)),
        ((2, 1, 4, 3, 8), (2, 1, 4, 5, 8), (1, 2, 1, 4, 5, 8)),
        ((2, 1, 4, 3, 8), (2, 1, 4, 5, 8), (2, 1, 1, 5, 8)),
    ],
)
def test_math_sdpa_broadcast_inputs(query_shape, key_shape, value_shape):
    _check_math_sdpa(
        query_shape,
        key_shape,
        value_shape,
        torch.float16,
        noncontiguous=True,
    )


@pytest.mark.parametrize(
    "query_shape,key_shape,value_shape,mask_shape,enable_gqa,binary_mask,noncontiguous",
    [
        (
            (2, 3, 4, 5, 8),
            (2, 3, 4, 6, 8),
            (2, 3, 4, 6, 8),
            (3, 1, 5, 6),
            False,
            False,
            True,
        ),
        (
            (2, 3, 4, 5, 8),
            (2, 3, 4, 6, 8),
            (2, 3, 4, 6, 8),
            (3, 1, 5, 6),
            False,
            True,
            True,
        ),
        (
            (2, 1, 4, 5, 8),
            (2, 1, 4, 6, 8),
            (1, 2, 1, 4, 6, 8),
            (2, 1, 1, 5, 6),
            False,
            False,
            False,
        ),
        (
            (2, 1, 4, 5, 8),
            (3, 2, 6, 8),
            (3, 2, 6, 8),
            (3, 1, 5, 6),
            True,
            False,
            False,
        ),
    ],
)
def test_math_sdpa_mask_broadcast(
    query_shape,
    key_shape,
    value_shape,
    mask_shape,
    enable_gqa,
    binary_mask,
    noncontiguous,
):
    _check_math_sdpa(
        query_shape,
        key_shape,
        value_shape,
        torch.float16,
        enable_gqa=enable_gqa,
        mask_shape=mask_shape,
        binary_mask=binary_mask,
        noncontiguous=noncontiguous,
    )


def test_math_sdpa_padding_mask_grad():
    _check_math_sdpa(
        (2, 3, 4, 5, 8),
        (2, 3, 4, 6, 8),
        (2, 3, 4, 6, 8),
        torch.float16,
        mask_shape=(6, 6),
        noncontiguous=True,
        padding_mask=True,
    )


def test_math_sdpa_broadcast_dropout():
    generator = torch.Generator().manual_seed(162)
    query = torch.randn((2, 1, 4, 5, 8), generator=generator).to("musa", torch.float16)
    key = torch.randn((3, 1, 6, 8), generator=generator).to("musa", torch.float16)
    value = torch.randn((3, 1, 6, 8), generator=generator).to("musa", torch.float16)
    for tensor in (query, key, value):
        tensor.requires_grad_()

    output, weights, dropout_mask = (
        torch.ops.aten._scaled_dot_product_attention_math_musa(
            query, key, value, dropout_p=0.25
        )
    )
    assert output.shape == (2, 3, 4, 5, 8)
    assert weights.shape == (2, 3, 4, 5, 6)
    assert dropout_mask.shape == weights.shape

    gradients = torch.autograd.grad(output.sum(), (query, key, value))
    assert tuple(gradient.shape for gradient in gradients) == (
        query.shape,
        key.shape,
        value.shape,
    )


def test_math_sdpa_value_batch_leading_broadcast():
    generator = torch.Generator().manual_seed(162)
    query = torch.randn((2, 1, 4, 3, 8), generator=generator).to("musa", torch.float16)
    key = torch.randn((2, 1, 4, 5, 8), generator=generator).to("musa", torch.float16)
    value = torch.randn((1, 2, 1, 4, 5, 8), generator=generator).to(
        "musa", torch.float16
    )
    for tensor in (query, key, value):
        tensor.requires_grad_()

    output, weights, dropout_mask = (
        torch.ops.aten._scaled_dot_product_attention_math_musa(
            query, key, value, dropout_p=0.25
        )
    )
    assert output.shape == (1, 2, 1, 4, 3, 8)
    assert weights.shape == (2, 1, 4, 3, 5)
    assert dropout_mask.shape == weights.shape

    gradients = torch.autograd.grad(output.sum(), (query, key, value))
    assert tuple(gradient.shape for gradient in gradients) == (
        query.shape,
        key.shape,
        value.shape,
    )
