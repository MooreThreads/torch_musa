#ifndef TORCH_MUSA_CSRC_ATEN_OPS_ATTENTION_MUDNN_SDPUTILS_H_
#define TORCH_MUSA_CSRC_ATEN_OPS_ATTENTION_MUDNN_SDPUTILS_H_

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/NativeFunctions.h>
#else
#include <ATen/ops/_fused_sdp_choice_native.h>
#endif
#include <ATen/native/transformers/attention.h>
#include <ATen/native/transformers/musa/sdp_utils.h>
#include <ATen/native/transformers/sdp_utils_cpp.h>
#include <c10/core/SymBool.h>

#include "torch_musa/csrc/aten/musa/MUSAContext.h"

namespace at::musa {
std::tuple<at::Tensor, at::Tensor, at::Tensor> MuDNNFlashVarlenFwd(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& cu_seqlens_q,
    const at::Tensor& cu_seqlens_k,
    const int max_seqlen_q,
    const int max_seqlen_k,
    double dropout_p,
    std::optional<double> scale,
    bool is_causal);

std::tuple<at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor>
MuDNNFlashVarlenBwd(
    at::Tensor& grad_output,
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& output,
    const at::Tensor& logsumexp,
    at::Tensor& grad_q,
    at::Tensor& grad_k,
    at::Tensor& grad_v,
    const at::Tensor& cu_seqlens_q,
    const at::Tensor& cu_seqlens_k,
    const int max_seqlen_q,
    const int max_seqlen_k,
    double dropout_p,
    std::optional<double> scale,
    bool is_causal);

std::tuple<Tensor, Tensor, Tensor> MuDNNMathSDPAFwd(
    const Tensor& _query,
    const Tensor& _key,
    const Tensor& _value,
    const std::optional<Tensor>& attn_mask,
    double dropout_p,
    bool is_causal,
    std::optional<double> scale);

std::tuple<Tensor, Tensor, Tensor, Tensor> MuDNNMathSDPABwd(
    const Tensor& _grad_output,
    const Tensor& _query,
    const Tensor& _key,
    const Tensor& _value,
    const Tensor& _output,
    const Tensor& _attn_weights,
    const Tensor& _dropout_mask,
    bool is_causal,
    const std::optional<Tensor>& attn_mask,
    std::optional<double> scale);

std::tuple<Tensor, Tensor, Tensor, Tensor> MuDNNFlashSDPAFwd(
    const Tensor& _query,
    const Tensor& _key,
    const Tensor& _value,
    const std::optional<Tensor>& attn_mask,
    double dropout_p,
    bool is_causal,
    bool return_debug_mask,
    std::optional<double> scale);

std::tuple<Tensor, Tensor, Tensor, Tensor> MuDNNFlashSDPABwd(
    const Tensor& _grad_output,
    const Tensor& _query,
    const Tensor& _key,
    const Tensor& _value,
    const Tensor& _output,
    const Tensor& _logsumexp,
    const Tensor& _dropout_mask,
    const Tensor& rng_state,
    double dropout_p,
    bool is_causal,
    const std::optional<Tensor>& attn_mask,
    std::optional<double> scale);

} // namespace at::musa

namespace sdp {

inline bool check_musa_arch(const sdp_params& params, bool is_debug) {
  // Check that the gpu is capable of running flash attention
  const auto device_prop = at::musa::getCurrentDeviceProperties();
  const auto arch_major = device_prop->major;
  const auto arch_minor = device_prop->minor;
  const bool enable_flash_attn =
      (arch_major > 2) || (arch_major == 2 && arch_minor > 1);

  if (!enable_flash_attn) {
    if (is_debug) {
      TORCH_WARN(
          "Flash attention only supports architecture with mp version >= 2.2, "
          "but now attempts to run on a mp ",
          arch_major,
          ".",
          arch_minor,
          " gpu.");
    }
    return false;
  }
  return true;
}

inline bool check_musa_varlen_input(const sdp_params& params, bool is_debug) {
  const auto arch = at::musa::getMUSAArch();
  if (arch < 310) {
    if (is_debug) {
      TORCH_WARN("MUSA varlen flash attention requires arch >= 310");
    }
    return false;
  }

  const int64_t qk_head_dim = params.query.size(-1);
  const int64_t v_head_dim = params.value.size(-1);
  const bool head_ok = (qk_head_dim <= 128 && v_head_dim <= 128) ||
      (qk_head_dim == 192 && v_head_dim == 128);
  const bool even = (v_head_dim % 2 == 0);
  if (!head_ok || !even) {
    if (is_debug) {
      TORCH_WARN(
          "Current headdim is not support in current varlen flash attention");
    }
    return false;
  }
  if (params.dropout > 0.0) {
    if (is_debug) {
      TORCH_WARN(
          "Dropout > 0.0 is not supported in current varlen flash attention");
    }
    return false;
  }
  if (params.attn_mask.has_value()) {
    if (is_debug) {
      TORCH_WARN(
          "Attn_mask is not supported in current varlen flash attention");
    }
    return false;
  }
  return true;
}

inline bool check_musa_attention_input(
    const sdp_params& params,
    bool is_debug) {
  const auto qk_head_dim = params.query.sym_size(-1);
  const auto v_head_dim = params.value.sym_size(-1);

  const auto arch = at::musa::getMUSAArch();
  const bool fwd_only = (!input_requires_grad(params));
  const bool has_mask = params.attn_mask.has_value();
  const bool has_dropout = (params.dropout > 0.0);
  const bool sym = (qk_head_dim == v_head_dim);

  const bool less_equal_128 = (qk_head_dim <= 128 && v_head_dim <= 128);
  const bool is_160 = (qk_head_dim == 160 && v_head_dim == 160);
  const bool is_192_128 = (qk_head_dim == 192 && v_head_dim == 128);

  bool enable = false;
  if (arch == 220) {
    const bool is_160_ok = is_160 && !params.is_causal && !has_mask;
    enable = sym && !has_dropout &&
        (fwd_only ? (less_equal_128 || is_160_ok)
                  : (less_equal_128 && qk_head_dim >= 64));
  } else if (arch >= 310) {
    if (fwd_only) {
      enable = (qk_head_dim <= 512 && v_head_dim <= 512);
    } else {
      const bool bwd_256 = sym && qk_head_dim > 192 && qk_head_dim <= 256;
      const bool bwd_512 = qk_head_dim > 256 && qk_head_dim <= 512 &&
          v_head_dim > 256 && v_head_dim <= 512 && !has_mask && !has_dropout;
      enable = less_equal_128 || is_160 || is_192_128 || bwd_256 || bwd_512;
    }
  }

  // muDNN / mutlass FlashAttention requires head_dim % 8 == 0 even without
  // dropout: odd head_dim (e.g. 65) raises inside the kernel, and even
  // non-8-aligned head_dims (e.g. 78, 90, 100) silently corrupt dQ/dK
  // gradients in MuDNNFlashSDPABwd (see #162).
  if (enable && !(qk_head_dim % 8 == 0 && v_head_dim % 8 == 0)) {
    enable = false;
  }

  if (!enable) {
    if (is_debug) {
      TORCH_WARN(
          "Unsupported qk_head_dim: ",
          qk_head_dim,
          " v_head_dim: ",
          v_head_dim,
          " for FlashAttention in MUSA backend");
    }
    return false;
  }
  return true;
}

inline bool check_musa_tensor_shapes(const sdp_params& params, bool is_debug) {
  const auto query_dim = params.query.dim();
  const auto qkv_same_dim =
      (query_dim == params.key.dim() && query_dim == params.value.dim());
  const auto valid_dim = (query_dim == 4 || query_dim == 3);

  if (!(qkv_same_dim && valid_dim)) {
    if (is_debug) {
      TORCH_WARN(
          "All fused kernels requires query, key and value to be 3(no batch) ",
          "or 4(with batch) dimensional, but got Query dim: ",
          query_dim,
          ", Key dim: ",
          params.key.dim(),
          ", Value dim: ",
          params.value.dim(),
          " instead.");
    }
    return false;
  }

  if (query_dim == 4) {
    const auto query_batch = params.query.sym_size(0);
    if (!TORCH_GUARD_OR_FALSE(query_batch.sym_eq(params.key.sym_size(0))) ||
        !TORCH_GUARD_OR_FALSE(query_batch.sym_eq(params.value.sym_size(0)))) {
      if (is_debug) {
        TORCH_WARN(
            "MUSA Flash SDPA requires matching query, key and value batch sizes.");
      }
      return false;
    }
  }

  const auto query_heads = params.query.sym_size(-3);
  const auto key_heads = params.key.sym_size(-3);
  const auto value_heads = params.value.sym_size(-3);
  if (!TORCH_GUARD_OR_FALSE(query_heads.sym_ne(0)) ||
      !TORCH_GUARD_OR_FALSE(key_heads.sym_ne(0)) ||
      !TORCH_GUARD_OR_FALSE(value_heads.sym_ne(0))) {
    if (is_debug) {
      TORCH_WARN("MUSA Flash SDPA requires nonzero head counts.");
    }
    return false;
  }
  if (params.enable_gqa) {
    if (!TORCH_GUARD_OR_FALSE(key_heads.sym_eq(value_heads)) ||
        !TORCH_GUARD_OR_FALSE((query_heads % key_heads).sym_eq(0))) {
      if (is_debug) {
        TORCH_WARN(
            "MUSA Flash SDPA requires matching key and value head counts "
            "that divide the query head count when enable_gqa is true.");
      }
      return false;
    }
  } else if (
      !TORCH_GUARD_OR_FALSE(query_heads.sym_eq(key_heads)) ||
      !TORCH_GUARD_OR_FALSE(query_heads.sym_eq(value_heads))) {
    if (is_debug) {
      TORCH_WARN(
          "MUSA Flash SDPA requires matching query, key and value head counts "
          "when enable_gqa is false.");
    }
    return false;
  }
  return true;
}

inline bool check_musa_attn_mask(const sdp_params& params, bool is_debug) {
  auto attn_mask = params.attn_mask;
  if (!attn_mask.has_value()) {
    return true;
  }
  if (attn_mask.value().requires_grad()) {
    if (is_debug) {
      TORCH_WARN(
          "MUSA Flash SDPA does not support calculate attn_mask gradient.");
    }
    return false;
  }
  return true;
}

inline bool use_flash_attention(const sdp_params& params) {
  static const std::array<at::ScalarType, 2> musa_allowed_dtypes{
      at::kHalf, at::kBFloat16};
  const bool is_nested = params.query.is_nested() || params.key.is_nested() ||
      params.value.is_nested();
  if (is_nested) {
    return check_runtime_disabled_flash(params, true) &&
        check_musa_varlen_input(params, true) &&
        check_tensor_dtype(params, musa_allowed_dtypes, true);
  }

  using SDPParamsCheckFunc = bool (*)(const sdp_params&, bool);
  constexpr int conditions_num = 5;
  constexpr std::array<SDPParamsCheckFunc, conditions_num> conditions{
      {check_runtime_disabled_flash,
       check_musa_tensor_shapes,
       check_musa_attention_input,
       check_musa_attn_mask,
       check_musa_arch}};
  auto res = std::all_of(
      conditions.begin(), conditions.end(), [&params](SDPParamsCheckFunc func) {
        return func(params, true);
      });
  if (!res) {
    return false;
  }
  return check_tensor_dtype(params, musa_allowed_dtypes, true);
}

inline SDPBackend select_backend(const sdp_params& params) {
  const auto& ctx = at::globalContext();
  if (!ctx.userEnabledMathSDP() && !ctx.userEnabledFlashSDP() &&
      !ctx.userEnabledMemEfficientSDP()) {
    return SDPBackend::error;
  }
  if (use_flash_attention(params)) {
    return SDPBackend::flash_attention;
  } else if (ctx.userEnabledMathSDP()) {
    return SDPBackend::math;
  } else {
    TORCH_CHECK(false, "Invalid backend configuration for musa!")
  }
}

} // namespace sdp

#endif // TORCH_MUSA_CSRC_ATEN_OPS_ATTENTION_MUDNN_SDPUTILS_H_
