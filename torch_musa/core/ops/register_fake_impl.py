"""For operators that lack of FakeTensor implementation,
use torch.library.register_fake to complete registration
"""

import math
from typing import Tuple
import torch


@torch.library.register_fake("aten::_fused_rope_forward")
def fused_rope_forward(
    input: torch.Tensor,
    freq_cis: torch.Tensor,
    rotary_interleaved: bool,
    batch_first: bool,
    multi_latent_attention: bool = False,
) -> torch.Tensor:
    return torch.empty_like(input, memory_format=torch.contiguous_format)


@torch.library.register_fake("aten::_fused_rope_backward")
def fused_rope_backward(
    grad: torch.Tensor,
    freq_cis: torch.Tensor,
    rotary_interleaved: bool,
    batch_first: bool,
    multi_latent_attention: bool = False,
) -> torch.Tensor:
    return torch.empty_like(grad, memory_format=torch.contiguous_format)


def _math_sdp_batch_shape(*shapes: torch.Size) -> list[int | torch.SymInt]:
    rank = max(map(len, shapes))
    batch_shape: list[int | torch.SymInt] = [1] * rank
    for shape in shapes:
        for dim, size in enumerate(shape, rank - len(shape)):
            current = batch_shape[dim]
            torch._check(
                (current == 1) | (size == 1) | (current == size),
                lambda: "MUSA Math SDPA requires broadcastable batch dimensions.",
            )
            if isinstance(current, int):
                batch_shape[dim] = size if current == 1 else current
            elif isinstance(size, int):
                if size != 1:
                    batch_shape[dim] = size
            else:
                nonempty = torch.sym_min(1, torch.sym_min(current, size))
                batch_shape[dim] = nonempty * torch.sym_max(current, size)
    return batch_shape


def _check_math_sdp_mask(
    attn_mask: torch.Tensor, weights_shape: tuple[int | torch.SymInt, ...]
) -> None:
    torch._check(
        attn_mask.ndim <= len(weights_shape),
        lambda: "MUSA Math SDPA attention mask rank exceeds the attention weights rank.",
    )
    broadcastable = True
    for mask_size, weight_size in zip(
        reversed(attn_mask.shape), reversed(weights_shape)
    ):
        broadcastable = broadcastable & ((mask_size == 1) | (mask_size == weight_size))
    if attn_mask.ndim == 2:
        is_padding_mask = (attn_mask.shape[0] == math.prod(weights_shape[:-3])) & (
            attn_mask.shape[1] == weights_shape[-1]
        )
        broadcastable = broadcastable | is_padding_mask
    torch._check(
        broadcastable,
        lambda: "MUSA Math SDPA attention mask must be broadcastable to the attention weights or have padding shape [N, S].",
    )


# pylint: disable-all
@torch.library.register_fake("aten::_scaled_dot_product_attention_math_musa")
def scaled_dot_product_attention_math_musa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    *,
    scale: float | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    torch._check(
        query.dtype in (torch.float16, torch.bfloat16, torch.float32),
        lambda: f"MUSA Math SDPA requires query dtype to be float16, bfloat16 or float32, but got {query.dtype}.",
    )
    torch._check(
        not (dropout_p > 1.0),
        lambda: f"MUSA Math SDPA requires dropout_p to be at most 1.0, but got {dropout_p}.",
    )
    torch._check(
        query.ndim >= 3 and key.ndim >= 3 and value.ndim >= 3,
        lambda: "MUSA Math SDPA requires query, key and value to have at least 3 dimensions.",
    )
    torch._check(
        not is_causal or attn_mask is None,
        lambda: "MUSA Math SDPA does not accept an explicit mask when is_causal=True.",
    )
    torch._check(
        query.shape[-1] == key.shape[-1],
        lambda: "MUSA Math SDPA requires matching query and key embedding dimensions.",
    )
    torch._check(
        key.shape[-2] == value.shape[-2],
        lambda: "MUSA Math SDPA requires matching key and value sequence lengths.",
    )
    attention_batch_shape = _math_sdp_batch_shape(query.shape[:-3], key.shape[:-3])
    value_batch_shape = value.shape[:-3]
    leading_dims = max(0, len(value_batch_shape) - len(attention_batch_shape))
    output_batch_shape = (1,) * leading_dims + tuple(attention_batch_shape)
    for value_size, output_size in zip(
        reversed(value_batch_shape), reversed(output_batch_shape)
    ):
        torch._check(
            (value_size == 1) | (value_size == output_size),
            lambda: "MUSA Math SDPA value batch dimensions must not expand the attention batch shape.",
        )

    query_heads, key_heads, value_heads = (
        query.shape[-3],
        key.shape[-3],
        value.shape[-3],
    )
    attention_heads = torch.sym_max(query_heads, key_heads)
    for input_heads in (query_heads, key_heads, value_heads):
        torch._check(
            (input_heads == 1) | (input_heads == attention_heads),
            lambda: "MUSA Math SDPA requires broadcastable head dimensions after GQA expansion.",
        )

    weights_dtype = query.dtype
    if (
        weights_dtype in (torch.float16, torch.bfloat16)
        and not torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed()
    ):
        weights_dtype = torch.float32

    query_length = query.shape[-2]
    output_shape = (*output_batch_shape, attention_heads, query_length, value.shape[-1])
    weights_shape = (
        *attention_batch_shape,
        attention_heads,
        query_length,
        key.shape[-2],
    )
    if attn_mask is not None:
        _check_math_sdp_mask(attn_mask, weights_shape)
    dropout_mask_shape = weights_shape if dropout_p > 0.0 else (0,)
    return (
        query.new_empty(output_shape),
        query.new_empty(weights_shape, dtype=weights_dtype),
        query.new_empty(dropout_mask_shape, dtype=torch.bool),
    )


@torch.library.register_fake("aten::_scaled_dot_product_attention_math_musa_backward")
def scaled_dot_product_attention_math_musa_backward(
    grad_out: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    attn_weights: torch.Tensor,
    dropout_mask: torch.Tensor,
    is_causal: bool,
    attn_mask: torch.Tensor | None = None,
    *,
    scale: float | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    grad_attn_mask = None
    if (
        attn_mask is not None
        and attn_mask.is_floating_point()
        and attn_mask.requires_grad
    ):
        grad_attn_mask = attn_mask.new_empty(attn_mask.shape)

    return (
        query.new_empty(query.shape),
        key.new_empty(key.shape),
        value.new_empty(value.shape),
        grad_attn_mask,
    )


@torch.library.register_fake("aten::_scaled_dot_product_attention_flash_musa")
def scaled_dot_product_attention_flash_musa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    return_debug_mask: bool = False,
    *,
    scale: float | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Register FakeTensor impl for aten::_scaled_dot_product_attention_flash_musa"""

    dropout_mask_shape = (0,)

    if query.dim() == 3:
        num_heads, query_seq_len, _ = query.shape
        logsumexp_shape = (num_heads, query_seq_len)
        key_seq_len = key.shape[1]

        if dropout_p > 0.0 and return_debug_mask:
            dropout_mask_shape = (num_heads, query_seq_len, key_seq_len)

    else:
        batch_size, num_heads, query_seq_len, _ = query.shape
        logsumexp_shape = (batch_size, num_heads, query_seq_len)
        key_seq_len = key.shape[2]

        if dropout_p > 0.0 and return_debug_mask:
            dropout_mask_shape = (batch_size, num_heads, query_seq_len, key_seq_len)

    output = query.new_empty(
        (*query.shape[:-3], query.shape[-2], query.shape[-3], value.shape[-1])
    ).transpose(-3, -2)
    logsumexp = query.new_empty(logsumexp_shape, dtype=torch.float32)
    dropout_mask = query.new_empty(dropout_mask_shape, dtype=torch.float32)
    rng_state = torch.empty((2,), dtype=torch.int64, device="cpu")

    return output, logsumexp, dropout_mask, rng_state


@torch.library.register_fake("aten::_scaled_dot_product_attention_flash_musa_backward")
def scaled_dot_product_attention_flash_musa_backward(
    grad_out: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    logsumexp: torch.Tensor,
    dropout_mask: torch.Tensor,
    rng_state: torch.Tensor,
    dropout_p: float,
    is_causal: bool = False,
    attn_mask: torch.Tensor | None = None,
    *,
    scale: float | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Register FakeTensor impl for aten::_scaled_dot_product_attention_flash_musa_backward"""

    grad_attn_mask_shape = (0,)
    grad_attn_mask_dtype = torch.float32

    if attn_mask is not None:
        grad_attn_mask_shape = attn_mask.shape
        grad_attn_mask_dtype = attn_mask.dtype

    grad_query = torch.empty_like(query)
    grad_key = torch.empty_like(key)
    grad_value = torch.empty_like(value)
    if attn_mask is not None:
        grad_attn_mask = torch.empty_like(attn_mask)
    else:
        grad_attn_mask = query.new_empty(
            grad_attn_mask_shape,
            dtype=grad_attn_mask_dtype,
        )

    return grad_query, grad_key, grad_value, grad_attn_mask
