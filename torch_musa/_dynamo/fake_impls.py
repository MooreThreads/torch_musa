"""FakeTensor guards and packed output metadata for MUSA FlashAttention."""

import torch
from torch._subclasses.fake_impls import register_op_impl


@register_op_impl(torch.ops.aten._flash_attention_forward.default)
def _flash_attention_forward(
    fake_mode,
    _func,
    query,
    key,
    value,
    cum_seq_q,
    cum_seq_k,
    max_q,  # pylint: disable=unused-argument
    max_k,  # pylint: disable=unused-argument
    dropout_p,
    is_causal,  # pylint: disable=unused-argument
    return_debug_mask,
    *,
    window_size_left=None,
    window_size_right=None,
    seqused_k=None,
    alibi_slopes=None,
    block_table=None,
    num_splits=None,
    **_kwargs,
):
    if query.device.type != "musa":
        return NotImplemented
    if alibi_slopes is not None:
        raise RuntimeError(
            "_flash_attention_forward doesn't support alibi_slopes for MUSA backend"
        )
    if block_table is not None:
        raise RuntimeError(
            "_flash_attention_forward doesn't support block_table for MUSA backend"
        )
    if num_splits is not None:
        raise RuntimeError(
            "_flash_attention_forward doesn't support num_splits for MUSA backend"
        )
    if (cum_seq_q is not None) != (cum_seq_k is not None):
        raise RuntimeError(
            "cumulative_sequence_length_q and cumulative_sequence_length_k "
            "must be both set or both not set"
        )
    for bound in (window_size_left, window_size_right):
        if bound is not None:
            torch._check(
                bound >= -1,
                lambda: "_flash_attention_forward: window sizes must be >= -1",
            )

    if dropout_p != 0.0 or return_debug_mask:
        error = (
            "_flash_attention_forward: window and seqused_k do not support "
            "dropout or return_debug_mask"
        )
    elif torch.is_grad_enabled() and (
        query.requires_grad or key.requires_grad or value.requires_grad
    ):
        error = (
            "_flash_attention_forward: window and seqused_k are supported "
            "for inference only"
        )
    else:
        error = None
    if error is not None:
        torch._check(seqused_k is None, lambda: error)
        for bound in (window_size_left, window_size_right):
            if bound is not None:
                torch._check(bound < 0, lambda: error)

    if cum_seq_q is None:
        torch._check(
            query.dim() == 4 and key.dim() == 4 and value.dim() == 4,
            lambda: "_flash_attention_forward: expected 4-D Q/K/V tensors",
        )
        batch_size, seq_q, heads, _ = query.shape
        debug_shape = (
            (batch_size, heads, seq_q, key.size(1))
            if dropout_p > 0.0 and return_debug_mask
            else (0,)
        )
        with fake_mode:
            output = query.new_empty((batch_size, seq_q, heads, value.size(-1)))
            lse = query.new_empty((batch_size, heads, seq_q), dtype=torch.float32)
            rng_state = torch.empty((2,), dtype=torch.uint64, device="cpu")
            unused = torch.empty((), dtype=torch.uint64, device="cpu")
            debug_mask = query.new_empty(debug_shape, dtype=torch.float32)
        return output, lse, rng_state, unused, debug_mask

    total_q, heads, head_dim = query.shape
    debug_shape = (
        (cum_seq_q.numel() - 1, total_q, heads, head_dim) if dropout_p > 0.0 else (0,)
    )
    with fake_mode:
        output = query.new_empty((total_q, heads, value.size(-1)))
        lse = query.new_empty((heads, total_q), dtype=torch.float32)
        rng_state = torch.empty((2,), dtype=torch.uint64, device="cpu")
        unused = torch.empty((), dtype=torch.uint64, device="cpu")
        debug_mask = query.new_empty(debug_shape, dtype=torch.bool)
    return output, lse, rng_state, unused, debug_mask
