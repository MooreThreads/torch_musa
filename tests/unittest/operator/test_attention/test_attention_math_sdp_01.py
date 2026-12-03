"""
Op Unittest for Attention OP.
"""

# pylint: disable=W0246,E1130,E1102
import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from test_attention_base import (
    RawSDP,
    gen_input_data,
    MASK_TYPES,
    sdp_cases,
    sdp_func,
    explicit_scales,
)

from torch_musa import testing
from torch_musa.testing.base_test_tool import DefaultComparator


def function(input_data, func, train=False):
    """
    Test function
    """
    assert isinstance(input_data, dict)
    assert "query" in input_data
    assert "key" in input_data
    assert "value" in input_data

    # FIXME(lms):  mudnn SDP numerical untability, have to set abs_diff=5e-2, rel_diff=1e-3
    # mudnn has: abs_diff=2e-3, rel_diff=2e-3
    comparator = DefaultComparator(abs_diff=5e-2, rel_diff=1e-3)
    refer_func = None
    is_half_or_fp16 = input_data["query"].dtype in {torch.half, torch.bfloat16}
    if is_half_or_fp16:
        refer_func = RawSDP()
    test = testing.OpTest(
        func=func, refer_func=refer_func, input_args=input_data, comparators=comparator
    )
    if train:
        input_data["query"].requires_grad = True
        input_data["key"].requires_grad = True
        input_data["value"].requires_grad = True

    if is_half_or_fp16:
        # CPU doesn't support half.
        test.check_musafp16_vs_musafp16(train=train)
    else:
        # Our reference should use fp32 cpu result
        test.check_result(train=train)


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.skipif(
    testing.get_musa_arch() < 22, reason="SKIP this test if in GPU with arch below 22."
)
@pytest.mark.parametrize("case", sdp_cases(1))
# FIXME:(lms) dtype bfloat16 tensor not supported now
@pytest.mark.parametrize("dtype", [torch.half])
@pytest.mark.parametrize("func", [sdp_func])
@pytest.mark.parametrize("mask_type", MASK_TYPES)
@pytest.mark.parametrize("explicit_scale", explicit_scales)
def test_math_sdp(case, dtype, func, mask_type, explicit_scale):
    """
    Math SDP test.
    """
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        input_data = gen_input_data(
            case, mask_type, dtype, explicit_scale=explicit_scale
        )
        function(input_data, func)


@pytest.mark.parametrize("is_causal", [True, False], ids=["causal", "broadcast"])
def test_math_sdp_fake(is_causal):
    """Compare Math SDPA FakeTensor metadata with the eager muDNN kernel."""
    if is_causal:
        input_shapes = ((4, 16, 32), (4, 24, 32), (4, 24, 32))
        dtype, dropout_p = torch.float32, 0.0
    else:
        input_shapes = ((2, 1, 1, 16, 32), (3, 4, 24, 32), (1, 2, 1, 1, 24, 32))
        dtype, dropout_p = torch.float16, 0.25

    parameters = tuple(
        torch.randn(shape, device="musa", dtype=dtype, requires_grad=True)
        for shape in input_shapes
    )
    if not is_causal:
        parameters = (
            *parameters,
            torch.randn(6, 24, device="musa", dtype=dtype, requires_grad=True),
        )

    forward = torch.ops.aten._scaled_dot_product_attention_math_musa.default
    expected = forward(*parameters, dropout_p=dropout_p, is_causal=is_causal)
    expected_grads = torch.autograd.grad(expected[0].sum(), parameters)
    with FakeTensorMode() as mode:
        fake_parameters = tuple(mode.from_tensor(tensor) for tensor in parameters)
        actual = forward(*fake_parameters, dropout_p=dropout_p, is_causal=is_causal)
        actual_grads = torch.autograd.grad(actual[0].sum(), fake_parameters)

    for actual_tensor, expected_tensor in zip(
        (*actual, *actual_grads), (*expected, *expected_grads)
    ):
        assert actual_tensor.shape == expected_tensor.shape
        assert actual_tensor.stride() == expected_tensor.stride()
        assert actual_tensor.dtype == expected_tensor.dtype
        assert actual_tensor.device == expected_tensor.device


@pytest.mark.parametrize(
    "value_shape,mask_shape,error",
    [
        ((2, 1, 1, 24, 32), None, "batch"),
        ((1, 4, 24, 32), None, "head"),
        ((1, 1, 1, 24, 32), (1, 1, 1, 16, 24), "attention mask"),
    ],
)
def test_math_sdp_fake_rejects_invalid_shapes(value_shape, mask_shape, error):
    """Check that FakeTensor and eager reject the same invalid shapes."""
    inputs = (
        torch.empty(1, 1, 16, 32, device="musa"),
        torch.empty(1, 1, 24, 32, device="musa"),
        torch.empty(value_shape, device="musa"),
    )
    if mask_shape is not None:
        inputs = (*inputs, torch.empty(mask_shape, device="musa"))
    forward = torch.ops.aten._scaled_dot_product_attention_math_musa.default
    with pytest.raises(RuntimeError, match=error):
        forward(*inputs)
    with FakeTensorMode() as mode, pytest.raises(RuntimeError, match=error):
        forward(*(mode.from_tensor(tensor) for tensor in inputs))


def test_math_sdp_export_data_dependent_value_batch():
    """Accept value batches of 1 or the attention batch size in an exported graph."""

    class Attention(torch.nn.Module):
        def forward(self, query, key, value, selector):
            value = value.index_select(0, selector.nonzero().flatten())
            return torch.ops.aten._scaled_dot_product_attention_math_musa(
                query, key, value
            )[0]

    tensors = (
        torch.randn(4, 4, 16, 32, device="musa"),
        torch.randn(4, 4, 24, 32, device="musa"),
        torch.randn(4, 1, 24, 32, device="musa"),
    )
    positions = torch.arange(4, device="musa")
    attention = Attention()
    exported = torch.export.export(attention, (*tensors, positions < 4)).module()
    for size in (1, 4):
        inputs = (*tensors, positions < size)
        torch.testing.assert_close(exported(*inputs), attention(*inputs))
    with pytest.raises(RuntimeError, match="Runtime assertion failed"):
        exported(*tensors, positions < 2)


def test_math_sdp_fake_mixed_precision_mask():
    """Check the raw backward mask dtype with FP16 reduction enabled."""
    forward = torch.ops.aten._scaled_dot_product_attention_math_musa.default
    backward = torch.ops.aten._scaled_dot_product_attention_math_musa_backward.default
    previous = torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed()
    torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(True)
    try:
        with FakeTensorMode():
            query = torch.empty(2, 4, 16, 32, device="musa", dtype=torch.float16)
            key = torch.empty(2, 4, 24, 32, device="musa", dtype=torch.float16)
            value = torch.empty_like(key)
            attn_mask = torch.empty(
                (1, 1, 16, 24), device="musa", dtype=torch.float32, requires_grad=True
            )
            output, weights, dropout_mask = forward(query, key, value, attn_mask)
            grad_mask = backward(
                torch.empty_like(output),
                query,
                key,
                value,
                output,
                weights,
                dropout_mask,
                False,
                attn_mask,
            )[-1]
    finally:
        torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(previous)
    assert weights.dtype == torch.float16
    assert grad_mask is not None
    assert grad_mask.dtype == torch.float32
    assert grad_mask.shape == attn_mask.shape
    assert grad_mask.stride() == attn_mask.stride()


def test_math_sdp_fake_causal_backward_mask():
    """Match eager mask gradient metadata in a direct causal backward call."""
    query = torch.randn(2, 4, 5, 32, device="musa", dtype=torch.float32)
    key = torch.randn(2, 4, 7, 32, device="musa", dtype=query.dtype)
    value = torch.randn_like(key)
    attn_mask = torch.ones(5, 7, device="musa", dtype=query.dtype, requires_grad=True)
    forward = torch.ops.aten._scaled_dot_product_attention_math_musa.default
    backward = torch.ops.aten._scaled_dot_product_attention_math_musa_backward.default
    outputs = forward(query, key, value, is_causal=True)
    inputs = (torch.ones_like(outputs[0]), query, key, value, *outputs)
    expected = backward(*inputs, True, attn_mask)[-1]

    with FakeTensorMode() as mode:
        fake_inputs = tuple(mode.from_tensor(tensor) for tensor in inputs)
        actual = backward(*fake_inputs, True, mode.from_tensor(attn_mask))[-1]

    assert actual is not None
    assert actual.shape == expected.shape == attn_mask.shape
    assert actual.dtype == expected.dtype == attn_mask.dtype
