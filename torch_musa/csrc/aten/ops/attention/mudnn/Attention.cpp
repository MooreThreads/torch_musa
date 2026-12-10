#include <ATen/ExpandUtils.h>
#include <ATen/TensorOperators.h>
#include <ATen/core/grad_mode.h>
#include <c10/core/Scalar.h>

#include <cstdint>
#include <limits>
#include <vector>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#include <ATen/NativeFunctions.h>
#else
#include <ATen/ops/_flash_attention_backward_native.h>
#include <ATen/ops/_flash_attention_forward_native.h>
#include <ATen/ops/_native_multi_head_attention_cpu_dispatch.h>
#include <ATen/ops/_native_multi_head_attention_native.h>
#include <ATen/ops/_transform_bias_rescale_qkv_native.h>
#include <ATen/ops/arange.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/full.h>
#include <ATen/ops/index.h>
#include <ATen/ops/index_put.h>
#include <ATen/ops/linear.h>
#include <ATen/ops/scaled_dot_product_attention.h>
#include <ATen/ops/searchsorted.h>
#include <ATen/ops/zeros.h>
#include <ATen/ops/zeros_like.h>
#endif

#include "torch_musa/csrc/aten/musa/MUSAContext.h"
#include "torch_musa/csrc/aten/ops/attention/mudnn/FlashAttentionMask.h"
#include "torch_musa/csrc/aten/ops/attention/mudnn/SDPUtils.h"
#include "torch_musa/csrc/aten/utils/Context.h"
#include "torch_musa/csrc/aten/utils/Numeric.h"
#include "torch_musa/csrc/core/MUSAGuard.h"

namespace at::musa {

namespace {

c10::List<std::optional<Tensor>> PackedLSEIndices(
    const Tensor& offsets,
    int64_t total_q) {
  const auto tokens = at::arange(total_q, offsets.options());
  // The right bound skips empty segments with repeated offsets.
  const auto batch = at::searchsorted(offsets, tokens, false, true) - 1;
  const auto positions = (tokens - offsets.index_select(0, batch)).to(kLong);
  return {std::nullopt, batch, positions};
}

Tensor PackVarlenLSE(
    const Tensor& lse,
    const Tensor& offsets,
    int64_t total_q) {
  // muDNN stores [batch, heads, max_q]. ATen returns [heads, total_q].
  return at::index(lse.transpose(0, 1), PackedLSEIndices(offsets, total_q));
}

Tensor UnpackVarlenLSE(
    const Tensor& lse,
    const Tensor& offsets,
    int64_t max_q) {
  auto padded = at::full(
      {offsets.numel() - 1, lse.size(0), max_q},
      -std::numeric_limits<float>::infinity(),
      lse.options());
  auto head_first = padded.transpose(0, 1);
  at::index_put_(head_first, PackedLSEIndices(offsets, lse.size(1)), lse);
  return padded;
}

Tensor MakeEmptyRngState() {
  return at::zeros(
      {2},
      at::TensorOptions()
          .dtype(c10::CppTypeToScalarType<std::uintptr_t>::value)
          .device(kCPU));
}

Tensor MakeUnusedState() {
  return at::empty(
      {},
      at::TensorOptions()
          .dtype(c10::CppTypeToScalarType<std::uintptr_t>::value)
          .device(kCPU));
}

void CheckFlashLengths(
    const Tensor& lengths,
    const Tensor& query,
    int64_t expected,
    const char* name) {
  TORCH_CHECK(
      lengths.defined() && lengths.device() == query.device() &&
          lengths.scalar_type() == kInt && lengths.dim() == 1 &&
          lengths.numel() == expected,
      "_flash_attention_forward: ",
      name,
      " must be a 1-D int32 tensor of length ",
      expected,
      " on ",
      query.device());
}

std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor> RunMaskedFlashAttention(
    const Tensor& query,
    const Tensor& key,
    const Tensor& value,
    const std::optional<Tensor>& cu_q,
    const std::optional<Tensor>& cu_k,
    const std::optional<Tensor>& seqused_k,
    int64_t max_q,
    int64_t max_k,
    int64_t window_left,
    int64_t window_right,
    double scale) {
#if defined(MUDNN_VERSION) && MUDNN_VERSION >= 3400
  const bool packed = cu_q.has_value();
  const auto rank = packed ? 3 : 4;
  TORCH_CHECK(
      query.dim() == rank && key.dim() == rank && value.dim() == rank,
      "_flash_attention_forward: expected ",
      rank,
      "-D Q/K/V tensors");
  TORCH_CHECK(
      query.device() == key.device() && query.device() == value.device() &&
          query.scalar_type() == key.scalar_type() &&
          query.scalar_type() == value.scalar_type() &&
          (query.scalar_type() == kHalf || query.scalar_type() == kBFloat16),
      "_flash_attention_forward: window and seqused_k require Q/K/V on the same device "
      "with the same float16 or bfloat16 dtype");

  const auto batch = packed ? cu_q->numel() - 1 : query.size(0);
  const auto hq = query.size(-2);
  const auto hk = key.size(-2);
  TORCH_CHECK(
      hk > 0 && hq > 0 && hq % hk == 0 && hk == value.size(-2) &&
          query.size(-1) == key.size(-1) && query.size(-1) > 0 &&
          value.size(-1) > 0 && key.size(-3) == value.size(-3) &&
          (packed || (key.size(0) == batch && value.size(0) == batch)),
      "_flash_attention_forward: incompatible Q/K/V shapes; query heads must be "
      "a positive multiple of key/value heads");
  constexpr auto max_dimension = std::numeric_limits<int>::max();
  TORCH_CHECK(
      value.size(-1) <= max_dimension / hq,
      "_flash_attention_forward: query heads times value head dimension must fit in int32");

  if (!packed) {
    max_q = query.size(1);
    max_k = key.size(1);
  }
  TORCH_CHECK(
      batch >= 0 && batch <= max_dimension && max_q >= 0 &&
          max_q <= max_dimension && max_k >= 0 && max_k <= max_dimension,
      "_flash_attention_forward: invalid batch size or maximum sequence length");
  if (packed) {
    CheckFlashLengths(*cu_q, query, batch + 1, "cu_seqlens_q");
    CheckFlashLengths(*cu_k, query, batch + 1, "cu_seqlens_k");
    // Validate the host-visible bounds without reading back device offsets.
    TORCH_CHECK(
        query.size(0) <= max_dimension && key.size(0) <= max_dimension,
        "_flash_attention_forward: packed token counts must fit in int32 offsets");
    TORCH_CHECK(
        query.size(0) <= batch * max_q && key.size(0) <= batch * max_k,
        "_flash_attention_forward: packed token counts exceed the declared batch and maximum lengths");
  }
  if (seqused_k) {
    CheckFlashLengths(*seqused_k, query, batch, "seqused_k");
  }

  const c10::musa::MUSAGuard guard(query.device());
  if (query.numel() == 0 || key.numel() == 0) {
    auto shape = query.sizes().vec();
    shape.back() = value.size(-1);
    const auto lse_shape = packed ? std::vector<int64_t>{hq, query.size(0)}
                                  : std::vector<int64_t>{batch, hq, max_q};
    return {
        at::zeros(shape, query.options()),
        at::full(
            lse_shape,
            std::numeric_limits<float>::infinity(),
            query.options().dtype(kFloat)),
        MakeEmptyRngState(),
        MakeUnusedState(),
        at::empty({0}, query.options().dtype(packed ? kBool : kFloat))};
  }

  const auto offsets_q = packed ? cu_q->contiguous() : Tensor();
  const auto offsets_k = packed ? cu_k->contiguous() : Tensor();
  const auto used_lengths = seqused_k ? seqused_k->contiguous() : Tensor();
  const auto q =
      PrepareFlashAttention(query, offsets_q, Tensor(), batch, max_q);
  const auto k =
      PrepareFlashAttention(key, offsets_k, used_lengths, batch, max_k);
  const auto v =
      PrepareFlashAttention(value, offsets_k, used_lengths, batch, max_k);
  const auto mask = MakeFlashAttentionMask(
      query,
      key,
      offsets_q,
      offsets_k,
      used_lengths,
      batch,
      max_q,
      max_k,
      window_left,
      window_right);
  // muDNN reserves scale zero for its default. Zero Q gives uniform logits.
  const auto scaled_q = scale == 0.0 ? at::zeros_like(q) : q;
  const std::optional<double> mudnn_scale =
      scale == 0.0 ? std::nullopt : std::optional<double>(scale);
  // The low-level ATen interface is BSHD; the muDNN helper uses BHSD.
  auto result = MuDNNFlashSDPAFwd(
      scaled_q.transpose(1, 2),
      k.transpose(1, 2),
      v.transpose(1, 2),
      mask,
      /*dropout_p=*/0.0,
      /*is_causal=*/false,
      /*return_debug_mask=*/false,
      mudnn_scale);
  auto output = std::get<0>(result).transpose(1, 2);
  auto lse = std::move(std::get<1>(result));
  if (packed) {
    output = PackFlashAttention(output, offsets_q, query.size(0));
    lse = PackVarlenLSE(lse, offsets_q, query.size(0));
  }
  return {
      std::move(output),
      std::move(lse),
      std::move(std::get<3>(result)),
      MakeUnusedState(),
      packed ? at::empty({0}, query.options().dtype(kBool))
             : std::move(std::get<2>(result))};
#else
  TORCH_CHECK(
      false,
      "_flash_attention_forward: window and seqused_k require muDNN 3.4 or newer");
#endif
}

} // namespace

std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor> _FlashAttnForward(
    const Tensor& query,
    const Tensor& key,
    const Tensor& value,
    const std::optional<Tensor>& cumulative_sequence_length_q,
    const std::optional<Tensor>& cumulative_sequence_length_k,
    int64_t max_seqlen_batch_q,
    int64_t max_seqlen_batch_k,
    double dropout_p,
    bool is_causal,
    bool return_debug_mask,
    std::optional<double> scale,
    std::optional<int64_t> window_size_left,
    std::optional<int64_t> window_size_right,
    const std::optional<Tensor>& seqused_k,
    const std::optional<Tensor>& _alibi_slopes,
    const std::optional<Tensor>& _block_table,
    std::optional<int64_t> num_splits) {
#if defined(MUDNN_VERSION) && (MUDNN_VERSION >= 3000)
  const auto softmax_scale = sdp::calculate_scale(query, scale).expect_float();

  TORCH_CHECK(
      !_alibi_slopes.has_value(),
      "_flash_attention_forward doesn't support alibi_slopes for MUSA backend");
  TORCH_CHECK(
      cumulative_sequence_length_q.has_value() ==
          cumulative_sequence_length_k.has_value(),
      "cumulative_sequence_length_q and cumulative_sequence_length_k must be both set or both not set");
  TORCH_CHECK(
      !_block_table.has_value(),
      "_flash_attention_forward doesn't support block_table for MUSA backend");
  TORCH_CHECK(
      !num_splits.has_value(),
      "_flash_attention_forward doesn't support num_splits for MUSA backend");

  const int64_t left = window_size_left.value_or(-1);
  const int64_t right = window_size_right.value_or(-1);
  TORCH_CHECK(
      left >= -1 && right >= -1,
      "_flash_attention_forward: window sizes must be >= -1");
  // Explicit window (including right-aligned causal) and seqused_k use a bool
  // mask.
  if (left >= 0 || right >= 0 || seqused_k.has_value()) {
    TORCH_CHECK(
        dropout_p == 0.0 && !return_debug_mask,
        "_flash_attention_forward: window and seqused_k do not support dropout or return_debug_mask");
    TORCH_CHECK(
        !GradMode::is_enabled() ||
            !(query.requires_grad() || key.requires_grad() ||
              value.requires_grad()),
        "_flash_attention_forward: window and seqused_k are supported for inference only");
    return RunMaskedFlashAttention(
        query,
        key,
        value,
        cumulative_sequence_length_q,
        cumulative_sequence_length_k,
        seqused_k,
        max_seqlen_batch_q,
        max_seqlen_batch_k,
        left,
        is_causal ? 0 : right,
        softmax_scale);
  }

  Tensor output, logsumexp, rng_state, debug_attn_mask;
  if (cumulative_sequence_length_q.has_value()) {
    std::tie(output, logsumexp, debug_attn_mask) = MuDNNFlashVarlenFwd(
        query,
        key,
        value,
        cumulative_sequence_length_q.value(),
        cumulative_sequence_length_k.value(),
        max_seqlen_batch_q,
        max_seqlen_batch_k,
        dropout_p,
        softmax_scale,
        is_causal);
    logsumexp = PackVarlenLSE(
        logsumexp, cumulative_sequence_length_q.value(), query.size(0));
    rng_state = MakeEmptyRngState();
  } else {
    TORCH_CHECK(
        query.dim() == 4 && key.dim() == 4 && value.dim() == 4,
        "_flash_attention_forward: expected 4-D Q/K/V tensors");
    // The low-level ATen interface is BSHD; the muDNN helper uses BHSD.
    std::tie(output, logsumexp, debug_attn_mask, rng_state) = MuDNNFlashSDPAFwd(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        /*attn_mask=*/std::nullopt,
        dropout_p,
        is_causal,
        return_debug_mask,
        softmax_scale);
    output = output.transpose(1, 2);
  }
  return std::make_tuple(
      std::move(output),
      std::move(logsumexp),
      std::move(rng_state),
      MakeUnusedState(),
      std::move(debug_attn_mask));

#else
  TORCH_CHECK(false, "_flash_attention_forward was not enabled for build.")
  return std::make_tuple(Tensor(), Tensor(), Tensor(), Tensor(), Tensor());
#endif
}

std::tuple<Tensor, Tensor, Tensor> _FlashAttnBackward(
    const Tensor& grad_out,
    const Tensor& query,
    const Tensor& key,
    const Tensor& value,
    const Tensor& out,
    const Tensor& logsumexp,
    const Tensor& cumulative_sequence_length_q,
    const Tensor& cumulative_sequence_length_k,
    int64_t max_seqlen_batch_q,
    int64_t max_seqlen_batch_k,
    double dropout_p,
    bool is_causal,
    const Tensor& rng_state,
    const Tensor& unused,
    std::optional<double> scale,
    std::optional<int64_t> window_size_left,
    std::optional<int64_t> window_size_right) {
#if defined(MUDNN_VERSION) && (MUDNN_VERSION >= 3000)
  const auto softmax_scale = sdp::calculate_scale(query, scale).expect_float();
  //  CUDA code assumes that dout is contiguous
  auto contiguous_grad_out = grad_out.contiguous();
  auto contiguous_out = out.contiguous();

  TORCH_CHECK(
      window_size_left.value_or(-1) == -1,
      "_flash_attention_backward doesn't support window_size_left for MUSA backend");
  TORCH_CHECK(
      window_size_right.value_or(-1) == -1,
      "_flash_attention_backward doesn't support window_size_right for MUSA backend");

  // We check the whether the cumulative_sequence_length_q is defined
  // in order to determine whether we are using varlen or dense backward
  if (cumulative_sequence_length_q.defined()) {
    auto dq = at::empty_like(query);
    auto dk = at::empty_like(key);
    auto dv = at::empty_like(value);
    // Also accept padded LSE saved by earlier MUSA versions.
    const auto padded_lse = logsumexp.dim() == 2
        ? UnpackVarlenLSE(
              logsumexp, cumulative_sequence_length_q, max_seqlen_batch_q)
        : logsumexp;
    // Varlen backward
    auto [dQuery, dKey, dValue, dSoftmax] = MuDNNFlashVarlenBwd(
        contiguous_grad_out,
        query,
        key,
        value,
        contiguous_out,
        padded_lse,
        dq,
        dk,
        dv,
        cumulative_sequence_length_q,
        cumulative_sequence_length_k,
        max_seqlen_batch_q,
        max_seqlen_batch_k,
        dropout_p,
        softmax_scale,
        is_causal);
    return std::make_tuple(
        std::move(dQuery), std::move(dKey), std::move(dValue));
  } else {
    TORCH_CHECK(
        query.dim() == 4 && key.dim() == 4 && value.dim() == 4,
        "_flash_attention_backward: expected 4-D Q/K/V tensors");
    // Dense backward: ATen interface is BSHD; the muDNN helper uses BHSD.
    auto [dQuery, dKey, dValue, dSoftmax] = MuDNNFlashSDPABwd(
        contiguous_grad_out.transpose(1, 2),
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        contiguous_out.transpose(1, 2),
        logsumexp,
        /*dropout_mask=*/Tensor(),
        rng_state,
        dropout_p,
        is_causal,
        /*attn_mask=*/std::nullopt,
        softmax_scale);
    return std::make_tuple(
        dQuery.transpose(1, 2), dKey.transpose(1, 2), dValue.transpose(1, 2));
  }
#else
  TORCH_CHECK(false, "USE_FLASH_ATTENTION was not enabled for build.");
  return std::make_tuple(Tensor(), Tensor(), Tensor());
#endif
}

// clang-format off
std::tuple<Tensor, Tensor> _NativeMultiHeadAttention(
    const Tensor& query,
    const Tensor& key,
    const Tensor& value,
    const int64_t embed_dim,
    const int64_t num_head,
    const Tensor& qkv_weight,
    const Tensor& qkv_bias,
    const Tensor& proj_weight,
    const Tensor& proj_bias,
    const std::optional<Tensor>& mask,
    bool need_weights,
    bool average_attn_weights,
    const std::optional<int64_t> mask_type) {
  // query shape: [B, T, D]
  // qkv_weight shape: [3 * D, D]

  TORCH_CHECK(
      !mask || !query.is_nested(),
      "NestedTensor with mask is not supported yet");
  const auto D = embed_dim;
  TORCH_CHECK(
      query.dim() == 3,
      "expected 3-D `query`, got ",
      query.dim(),
      "-D tensor");
  TORCH_CHECK(
      query.is_nested() || query.sizes()[2] == embed_dim,
      "passed-in embed_dim ",
      embed_dim,
      " didn't match last dim of query ",
      query.sizes()[2]);
  TORCH_CHECK(
      key.dim() == 3,
      "expected 3-D `key`, got ",
      key.dim(),
      "-D tensor");
  TORCH_CHECK(
      value.dim() == 3,
      "expected 3-D `value`, got ",
      value.dim(),
      "-D tensor");
  TORCH_CHECK(
      query.is_nested() || key.is_nested() || value.is_nested() ||
          (query.sizes() == key.sizes() && key.sizes() == value.sizes()),
      "expected `query`/`key`/`value` shapes to match");
  TORCH_CHECK(
      qkv_weight.dim() == 2,
      "expected 2-D `qkv_weight`, got ",
      qkv_weight.dim(),
      "-D tensor");
  TORCH_CHECK(
      D * 3 == qkv_weight.sizes()[0],
      "expected `qkv_weight` first dim to be 3x embed_dim");
  TORCH_CHECK(
      D == qkv_weight.sizes()[1],
      "expected `qkv_weight` second dim to be embed_Dim");
  TORCH_CHECK(
      qkv_bias.dim() == 1,
      "expected 1-D `qkv_bias`, got ",
      qkv_bias.dim(),
      "-D tensor");
  TORCH_CHECK(
      qkv_bias.sizes()[0] == 3 * D,
      "expected `qkv_bias` first dim and first dim of query to be equal");
  TORCH_CHECK(D % num_head == 0, "`embed_dim` must divide evenly by `num_heads`");

  const auto dim_per_head = D / num_head;
  const bool dispatch_common = (query.is_nested() || key.is_nested() || value.is_nested());

  if ((!dispatch_common) && (query.is_same(key) && key.is_same(value)) && !need_weights) {
    auto q = query.view({query.size(0), -1, num_head, dim_per_head}).transpose(1, 2);
    auto k = key.view({key.size(0), -1, num_head, dim_per_head}).transpose(1, 2);
    auto v = value.view({value.size(0), -1, num_head, dim_per_head}).transpose(1, 2);

    sdp::sdp_params kernel_params{q, k, v, mask, 0.0, false, false};
    auto backend = sdp::select_backend(kernel_params);
    // strides from packed projection for nested tensors when seq_len is 1 will be
    // and will trigger a contiguous call in the kernel, so we prevent this
    // bool no_seq_len_1_nested = query.is_nested() ? check_for_seq_len_1_nested_tensor(kernel_params, false) : true;
    // The API for transformer_encoder is a mask of shape (Batch_Size, Seq_len_q)
    // For mem-eff attention this will cause the expand call to error
    // For now I am going to turn of that path not have to deal with all the annoying
    // Mask type shape grossness
    if (!mask.has_value() && (backend == sdp::SDPBackend::flash_attention)) {
      auto x = at::linear(query, qkv_weight, qkv_bias);
      auto chunks = x.chunk(3, -1);
      auto x_size_0 = x.size(0);

      chunks[0] = (chunks[0].view({x_size_0, -1, num_head, dim_per_head}))
                      .transpose(1, 2);
      chunks[1] = (chunks[1].view({x_size_0, -1, num_head, dim_per_head}))
                      .transpose(1, 2);
      chunks[2] = (chunks[2].view({x_size_0, -1, num_head, dim_per_head}))
                      .transpose(1, 2);
      auto y = at::scaled_dot_product_attention(
          chunks[0], chunks[1], chunks[2], mask, 0.0, false, std::nullopt);

      auto past_sdp = y.transpose(1, 2).reshape({x_size_0, -1, embed_dim});
      return std::make_tuple(
          at::linear(past_sdp, proj_weight, proj_bias), Tensor());
    }
    // Returned math or error lets not use it
  }

  return at::cpu::_native_multi_head_attention(
      query,
      key,
      value,
      embed_dim,
      num_head,
      qkv_weight,
      qkv_bias,
      proj_weight,
      proj_bias,
      mask,
      need_weights,
      average_attn_weights,
      mask_type);
}
// clang-format on

// compute q = (q + q_bias) / sqrt(dim_per_head), k = k + k_bias, v = v + v_bias
// [B, T, 3 * D]
// [3 * D]
// [3, B, NH, T, DH]
std::tuple<Tensor, Tensor, Tensor> _TransformBiasRescaleQKV(
    const Tensor& qkv_,
    const Tensor& qkv_bias,
    const int64_t num_head) {
  // TORCH_CHECK(!qkv.is_nested(), "Not support nested q/k/v tensors.");
  auto qkv_proxy = qkv_.is_nested()
      ? c10::MaybeOwned<Tensor>::owned(qkv_.to_padded_tensor(0))
      : c10::MaybeOwned<Tensor>::borrowed(qkv_);
  const auto& qkv = *qkv_proxy;

  auto B = qkv.size(0);
  auto T = qkv.size(1);
  auto _3D = qkv_bias.size(0);
  auto D = _3D / 3;
  TORCH_CHECK(D % num_head == 0);
  const auto dim_per_head = D / num_head;

  auto temp = qkv + qkv_bias;
  temp = temp.view({B, T, 3, D});
  temp = temp.view({B, T, 3, num_head, dim_per_head});
  temp = temp.permute({2, 0, 3, 1, 4}).contiguous();
  auto chunks = temp.chunk(3, 0);

  const auto inv =
      c10::Scalar(1.0 / std::sqrt(static_cast<double>(dim_per_head)));
  chunks[0] = chunks[0].squeeze(0);
  chunks[0].mul_(inv);

  chunks[1] = chunks[1].squeeze(0);
  chunks[2] = chunks[2].squeeze(0);

  return std::make_tuple(
      std::move(chunks[0]), std::move(chunks[1]), std::move(chunks[2]));
}

} // namespace at::musa
