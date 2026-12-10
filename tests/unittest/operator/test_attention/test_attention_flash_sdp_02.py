"""
Op Unittest for Attention OP.
"""

# pylint: disable=W0246,E1130,E1102
import math
from itertools import accumulate

import pytest
import torch
from torch.nn.attention.varlen import varlen_attn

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
@pytest.mark.parametrize("case", sdp_cases(0))
# FIXME:(lms) dtype bfloat16 tensor not supported now
@pytest.mark.parametrize("dtype", [torch.half])
@pytest.mark.parametrize("func", [sdp_func])
@pytest.mark.parametrize("mask_type", MASK_TYPES)
@pytest.mark.parametrize("is_causal", [True, False])
@pytest.mark.parametrize("explicit_scale", explicit_scales)
def test_flash_sdp(case, dtype, func, mask_type, is_causal, explicit_scale):
    # mask shape flash supports: [B, L], [L,L], [B,1,L,L], [B*Hn, L, L]
    """
    Flash SDP test.
    """
    head_dim = case[-3] // case[-2]
    if testing.get_musa_arch() < 31 and head_dim > 128:
        pytest.skip(
            reason="Flash SDP with head dim > 128 is only supported on arch 31."
        )
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
        input_data = gen_input_data(case, mask_type, dtype, is_causal, explicit_scale)
        function(input_data, func)


def _make_varlen_inputs(dtype, used=None, gqa=False):
    gen = torch.Generator().manual_seed(737)
    q_lens, k_lens = (41, 23), (32, 53)
    query_heads, kv_heads, dim = (8 if gqa else 2), 2, 64
    query, key, value = [
        [torch.randn((n, h, dim), generator=gen).to(dtype) for n in ls]
        for ls, h in ((q_lens, query_heads), (k_lens, kv_heads), (k_lens, kv_heads))
    ]
    if used is not None:
        for i, n in enumerate(k_lens):
            active = max(0, min(used[i], n))
            key[i][active:] = float("nan")
            value[i][active:] = float("nan")

    cu_q = torch.tensor([0, *accumulate(q_lens)], dtype=torch.int32)
    cu_k = torch.tensor([0, *accumulate(k_lens)], dtype=torch.int32)
    used_t = torch.tensor(used, dtype=torch.int32) if used is not None else None
    return (
        (torch.cat(query), torch.cat(key), torch.cat(value), cu_q, cu_k, used_t),
        (query, key, value),
        max(q_lens),
        max(k_lens),
    )


def _varlen_reference(qkv, used, window, scale):
    query, key, value = qkv
    heads = query[0].size(1)
    out = []
    left, right = window
    for b, (query_batch, key_batch, value_batch) in enumerate(zip(query, key, value)):
        q_len, k_len = query_batch.size(0), key_batch.size(0)
        active_k = k_len if used is None else max(0, min(k_len, used[b]))
        ratio = heads // key_batch.size(1)
        query_batch = query_batch.float().transpose(0, 1)
        key_batch = (
            key_batch[:active_k].float().transpose(0, 1).repeat_interleave(ratio, 0)
        )
        value_batch = (
            value_batch[:active_k].float().transpose(0, 1).repeat_interleave(ratio, 0)
        )
        center = torch.arange(q_len)[:, None] + active_k - q_len
        keys = torch.arange(active_k)
        keep = torch.ones((q_len, active_k), dtype=torch.bool)
        if left >= 0:
            keep &= keys >= center - left
        if right >= 0:
            keep &= keys <= center + right
        scores = ((query_batch @ key_batch.transpose(1, 2)) * scale).masked_fill(
            ~keep, -torch.inf
        )
        out.append((scores.softmax(-1).nan_to_num() @ value_batch).transpose(0, 1))
    return torch.cat(out)


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.skipif(testing.get_musa_arch() < 31, reason="requires MP31 FlashAttention")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "window,used,gqa,scale",
    [
        ((-1, 0), None, False, None),  # causal
        ((16, 0), None, False, None),  # left window
        ((16, 8), None, False, None),  # both window
        ((0, 8), None, False, None),  # right window
        ((-1, -1), (24, 47), False, None),  # seqused_k only
        ((16, 8), (24, 39), True, 0.17),  # window + seqused_k + gqa
        ((16, 8), (0, 19), True, 0.17),  # empty active keys
        ((8, 0), (-3, 100), False, 0.0),  # clamp seqused_k + scale=0
    ],
)
def test_flash_attention_window_seqused(dtype, window, used, gqa, scale):
    """Check varlen FlashAttention with sliding windows and used key lengths."""
    inputs, qkv, max_q, max_k = _make_varlen_inputs(dtype, used, gqa)
    query, key, value, cu_q, cu_k, used_t = (
        None if t is None else t.musa() for t in inputs
    )
    actual = varlen_attn(
        query,
        key,
        value,
        cu_q,
        cu_k,
        max_q,
        max_k,
        scale=scale,
        window_size=window,
        enable_gqa=gqa,
        seqused_k=used_t,
    )
    eff_scale = 1 / math.sqrt(64) if scale is None else scale
    ref_out = _varlen_reference(qkv, used, window, eff_scale)

    out = actual.float().cpu()
    atol = 0.012 if dtype == torch.bfloat16 else 0.003
    torch.testing.assert_close(out, ref_out, atol=atol, rtol=0)
    assert not out.isnan().any()


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.skipif(testing.get_musa_arch() < 31, reason="requires MP31 FlashAttention")
@pytest.mark.parametrize("window_right", [None, 0])
def test_flash_attention_varlen_aten_compile(window_right):
    """Match eager output and auxiliary metadata for direct ATen calls."""
    inputs, _, max_q, max_k = _make_varlen_inputs(torch.float16)
    args = tuple(tensor.musa() for tensor in inputs[:5])

    def run_flash(*args):
        output, lse, rng_state, unused, debug_mask = (
            torch.ops.aten._flash_attention_forward(
                *args,
                max_q,
                max_k,
                0.0,
                window_right is not None,
                False,
                window_size_right=window_right,
            )
        )
        return (
            output,
            lse,
            (rng_state.shape, rng_state.dtype, rng_state.device.type),
            (unused.shape, unused.dtype, unused.device.type),
            debug_mask.dtype,
        )

    eager = run_flash(*args)
    query = args[0]
    assert eager[1].shape == (query.size(1), query.size(0))
    assert eager[2:] == (
        ((2,), torch.uint64, "cpu"),
        ((), torch.uint64, "cpu"),
        torch.bool,
    )
    compiled = torch.compile(run_flash, backend="eager", fullgraph=True)(*args)
    torch.testing.assert_close(compiled[:2], eager[:2])
    assert compiled[2:] == eager[2:]


@testing.test_on_nonzero_card_if_multiple_musa_device(1)
@pytest.mark.skipif(testing.get_musa_arch() < 31, reason="requires MP31 FlashAttention")
def test_flash_attention_compile_time_guards():
    """Reject unsupported FlashAttention options before invoking the backend."""
    flash = torch.ops.aten._flash_attention_forward.default
    query = torch.randn(16, 2, 64, device="musa", dtype=torch.float16)
    key = torch.randn_like(query)
    value = torch.randn_like(query)
    cu_seqlens = torch.tensor([0, 8, 16], device="musa", dtype=torch.int32)
    used = torch.tensor([6, 8], device="musa", dtype=torch.int32)
    alibi = torch.ones(2, device="musa", dtype=torch.float32)
    block_table = torch.zeros(2, 1, device="musa", dtype=torch.int32)
    inputs = (query, key, value, cu_seqlens, cu_seqlens)
    grad_inputs = (query.clone().requires_grad_(True), *inputs[1:])

    def run_flash(*args, dropout=0.0, **options):
        return flash(*args, 8, 8, dropout, False, False, **options)[0]

    def run_varlen(*args, **options):
        return varlen_attn(*args, 8, 8, **options)

    def unexpected_backend(_graph, _example_inputs):
        pytest.fail("Invalid FlashAttention options reached the compile backend")

    with torch.no_grad():
        compiled_flash = torch.compile(run_flash, backend="eager", fullgraph=True)
        torch.testing.assert_close(
            compiled_flash(*grad_inputs, window_size_left=4),
            run_flash(*grad_inputs, window_size_left=4),
        )

    cases = [
        (run_flash, inputs, {"alibi_slopes": alibi}, "alibi_slopes"),
        (run_flash, inputs, {"block_table": block_table}, "block_table"),
        (run_flash, inputs, {"num_splits": 2}, "num_splits"),
        (run_flash, inputs, {"window_size_left": -2}, "window sizes must be >= -1"),
        (
            run_flash,
            inputs,
            {"dropout": 0.1, "window_size_left": 4},
            "do not support dropout",
        ),
        (run_flash, grad_inputs, {"window_size_left": 4}, "inference only"),
        (run_varlen, inputs, {"num_splits": 2}, "num_splits"),
        (run_varlen, (*inputs[:-1], None), {}, "must be both set or both not set"),
    ]
    for func, args, options, pattern in cases:
        compiled = torch.compile(func, backend=unexpected_backend, fullgraph=True)
        with pytest.raises(RuntimeError, match=pattern):
            compiled(*args, **options)

    compiled = torch.compile(run_varlen, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(*inputs), run_varlen(*inputs))
    with torch.no_grad():
        options = {"window_size": (4, 0), "seqused_k": used}
        torch.testing.assert_close(
            compiled(*grad_inputs, **options), run_varlen(*grad_inputs, **options)
        )

    window = (4, 0)
    torch.testing.assert_close(
        compiled(*grad_inputs, window_size=window),
        run_varlen(*grad_inputs, window_size=window),
    )
    compiled_training = torch.compile(run_varlen, backend="aot_eager", fullgraph=True)
    with pytest.raises(RuntimeError, match="inference only"):
        compiled_training(*grad_inputs, window_size=window).sum().backward()
