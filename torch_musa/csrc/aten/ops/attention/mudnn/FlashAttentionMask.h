#pragma once

#include <ATen/core/Tensor.h>

namespace at::musa {

// Packed offsets are contiguous int32, nondecreasing from zero to the
// token count, with each segment bounded by its declared maximum length.
// An undefined offsets tensor denotes dense BSHD. Used lengths are clamped
// to [0, segment length]. Call on the input device with nonempty Q and K.
Tensor PrepareFlashAttention(
    const Tensor& input,
    const Tensor& offsets,
    const Tensor& used_lengths,
    int64_t batch,
    int64_t max_length);

Tensor PackFlashAttention(
    const Tensor& padded,
    const Tensor& offsets,
    int64_t total_length);

Tensor MakeFlashAttentionMask(
    const Tensor& query,
    const Tensor& key,
    const Tensor& query_offsets,
    const Tensor& key_offsets,
    const Tensor& used_key_lengths,
    int64_t batch,
    int64_t max_q,
    int64_t max_k,
    int64_t window_left,
    int64_t window_right);

} // namespace at::musa
