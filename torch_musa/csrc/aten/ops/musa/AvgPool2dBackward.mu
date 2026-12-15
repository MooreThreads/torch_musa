#include <ATen/core/Tensor.h>
#include <c10/util/Exception.h>
#include <musa_bf16.h>
#include <musa_fp16.h>
#include <musa_runtime.h>
#include <stdint.h>

#include "torch_musa/csrc/aten/musa/MUSAContext.h"
#include "torch_musa/csrc/core/MUSAException.h"
#include "torch_musa/csrc/core/MUSAStream.h"

namespace at {
namespace musa {

namespace {

template <int DT>
struct AvgPoolElem;

template <>
struct AvgPoolElem<0> {
  static __device__ __forceinline__ float load(const float* p, int i) {
    return p[i];
  }
  static __device__ __forceinline__ void store(float* p, int i, float v) {
    p[i] = v;
  }
};

template <>
struct AvgPoolElem<1> {
  static __device__ __forceinline__ float load(const __half* p, int i) {
    return __half2float(p[i]);
  }
  static __device__ __forceinline__ void store(__half* p, int i, float v) {
    p[i] = __float2half(v);
  }
};

template <>
struct AvgPoolElem<2> {
  static __device__ __forceinline__ float load(const __mt_bfloat16* p, int i) {
    return __bfloat162float(p[i]);
  }
  static __device__ __forceinline__ void store(
      __mt_bfloat16* p,
      int i,
      float v) {
    p[i] = __float2bfloat16(v);
  }
};

template <int DT>
struct GoPtr;
template <>
struct GoPtr<0> {
  using type = const float*;
};
template <>
struct GoPtr<1> {
  using type = const __half*;
};
template <>
struct GoPtr<2> {
  using type = const __mt_bfloat16*;
};

template <int DT>
struct GiPtr;
template <>
struct GiPtr<0> {
  using type = float*;
};
template <>
struct GiPtr<1> {
  using type = __half*;
};
template <>
struct GiPtr<2> {
  using type = __mt_bfloat16*;
};

// Fast path A: exact non-overlapping pooling backward
// (sH == kH, sW == kW, pH == 0, pW == 0, iH == oH * sH, iW == oW * sW).
// Every input element receives gradient from exactly one output element.
template <int DT, int SH, int SW>
__global__ void avgpool2d_bwd_nolap_kernel(
    const void* __restrict__ grad_output,
    void* __restrict__ grad_input,
    unsigned iH,
    unsigned iW,
    unsigned oH,
    unsigned oW,
    float inv_pool) {
  unsigned w = blockIdx.x * blockDim.x + threadIdx.x;
  if (w >= iW) {
    return;
  }
  unsigned h = blockIdx.y * blockDim.y + threadIdx.y;
  if (h >= iH) {
    return;
  }
  unsigned nc = blockIdx.z;

  const int go_base = static_cast<int>(nc) * static_cast<int>(oH * oW);
  float g = AvgPoolElem<DT>::load(
      static_cast<typename GoPtr<DT>::type>(grad_output),
      go_base + static_cast<int>(h / SH) * static_cast<int>(oW) +
          static_cast<int>(w / SW));
  int gi = (static_cast<int>(nc) * static_cast<int>(iH) + static_cast<int>(h)) *
          static_cast<int>(iW) +
      static_cast<int>(w);
  AvgPoolElem<DT>::store(
      static_cast<typename GiPtr<DT>::type>(grad_input), gi, g * inv_pool);
}

// Fast path B: general overlapping pooling backward with compile-time strides.
template <int DT, int SH, int SW>
__global__ void avgpool2d_bwd_kernel(
    const void* __restrict__ grad_output,
    void* __restrict__ grad_input,
    unsigned iH,
    unsigned iW,
    unsigned oH,
    unsigned oW,
    int kH,
    int kW,
    int pH,
    int pW,
    int count_include_pad,
    int64_t divisor_override) {
  unsigned w = blockIdx.x * blockDim.x + threadIdx.x;
  if (w >= iW) {
    return;
  }
  unsigned h = blockIdx.y * blockDim.y + threadIdx.y;
  if (h >= iH) {
    return;
  }
  unsigned nc = blockIdx.z;

  const int ih = static_cast<int>(iH);
  const int iw = static_cast<int>(iW);
  const int oh = static_cast<int>(oH);
  const int ow = static_cast<int>(oW);
  const int hi = static_cast<int>(h);
  const int wi = static_cast<int>(w);

  int phstart = (hi + pH < kH) ? 0 : (hi + pH - kH) / SH + 1;
  int phend = (hi + pH) / SH + 1;
  if (phend > oh) {
    phend = oh;
  }
  int pwstart = (wi + pW < kW) ? 0 : (wi + pW - kW) / SW + 1;
  int pwend = (wi + pW) / SW + 1;
  if (pwend > ow) {
    pwend = ow;
  }

  const int go_base = static_cast<int>(nc) * (oh * ow);
  const auto go = static_cast<typename GoPtr<DT>::type>(grad_output);
  float acc = 0.0f;

  if (divisor_override != 0) {
    const float inv = 1.0f / static_cast<float>(divisor_override);
    for (int ph = phstart; ph < phend; ++ph) {
      const int row = go_base + ph * ow;
      for (int pw = pwstart; pw < pwend; ++pw) {
        acc += AvgPoolElem<DT>::load(go, row + pw) * inv;
      }
    }
  } else {
    for (int ph = phstart; ph < phend; ++ph) {
      int hstart_raw = ph * SH - pH;
      int hend_raw = hstart_raw + kH;
      if (hend_raw > ih + pH) {
        hend_raw = ih + pH;
      }
      int hstart = hstart_raw < 0 ? 0 : hstart_raw;
      int hend = hend_raw > ih ? ih : hend_raw;
      int h_span = count_include_pad ? (hend_raw - hstart_raw) : (hend - hstart);
      if (h_span <= 0) {
        continue;
      }
      const float inv_h = 1.0f / static_cast<float>(h_span);

      const int row = go_base + ph * ow;
      for (int pw = pwstart; pw < pwend; ++pw) {
        int wstart_raw = pw * SW - pW;
        int wend_raw = wstart_raw + kW;
        if (wend_raw > iw + pW) {
          wend_raw = iw + pW;
        }
        int wstart = wstart_raw < 0 ? 0 : wstart_raw;
        int wend = wend_raw > iw ? iw : wend_raw;
        int w_span =
            count_include_pad ? (wend_raw - wstart_raw) : (wend - wstart);
        if (w_span <= 0) {
          continue;
        }
        const float inv_w = 1.0f / static_cast<float>(w_span);
        float g = AvgPoolElem<DT>::load(go, row + pw);
        acc += g * inv_h * inv_w;
      }
    }
  }

  int gi = (static_cast<int>(nc) * ih + hi) * iw + wi;
  AvgPoolElem<DT>::store(
      static_cast<typename GiPtr<DT>::type>(grad_input), gi, acc);
}

// Flat 1D overlapping variant for narrow-row shapes (iW <= 128).
template <int DT, int SH, int SW>
__global__ void avgpool2d_bwd_kernel_flat(
    const void* __restrict__ grad_output,
    void* __restrict__ grad_input,
    unsigned total_nc,
    unsigned iH,
    unsigned iW,
    unsigned oH,
    unsigned oW,
    int kH,
    int kW,
    int pH,
    int pW,
    int count_include_pad,
    int64_t divisor_override) {
  unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned total = total_nc * iH * iW;
  if (idx >= total) {
    return;
  }

  const int ih = static_cast<int>(iH);
  const int iw = static_cast<int>(iW);
  const int oh = static_cast<int>(oH);
  const int ow = static_cast<int>(oW);

  unsigned w = idx % iW;
  unsigned t = idx / iW;
  unsigned h = t % iH;
  unsigned nc = t / iH;
  const int hi = static_cast<int>(h);
  const int wi = static_cast<int>(w);

  int phstart = (hi + pH < kH) ? 0 : (hi + pH - kH) / SH + 1;
  int phend = (hi + pH) / SH + 1;
  if (phend > oh) {
    phend = oh;
  }
  int pwstart = (wi + pW < kW) ? 0 : (wi + pW - kW) / SW + 1;
  int pwend = (wi + pW) / SW + 1;
  if (pwend > ow) {
    pwend = ow;
  }

  const int go_base = static_cast<int>(nc) * (oh * ow);
  const auto go = static_cast<typename GoPtr<DT>::type>(grad_output);
  float acc = 0.0f;

  if (divisor_override != 0) {
    const float inv = 1.0f / static_cast<float>(divisor_override);
    for (int ph = phstart; ph < phend; ++ph) {
      const int row = go_base + ph * ow;
      for (int pw = pwstart; pw < pwend; ++pw) {
        acc += AvgPoolElem<DT>::load(go, row + pw) * inv;
      }
    }
  } else {
    for (int ph = phstart; ph < phend; ++ph) {
      int hstart_raw = ph * SH - pH;
      int hend_raw = hstart_raw + kH;
      if (hend_raw > ih + pH) {
        hend_raw = ih + pH;
      }
      int hstart = hstart_raw < 0 ? 0 : hstart_raw;
      int hend = hend_raw > ih ? ih : hend_raw;
      int h_span = count_include_pad ? (hend_raw - hstart_raw) : (hend - hstart);
      if (h_span <= 0) {
        continue;
      }
      const float inv_h = 1.0f / static_cast<float>(h_span);

      const int row = go_base + ph * ow;
      for (int pw = pwstart; pw < pwend; ++pw) {
        int wstart_raw = pw * SW - pW;
        int wend_raw = wstart_raw + kW;
        if (wend_raw > iw + pW) {
          wend_raw = iw + pW;
        }
        int wstart = wstart_raw < 0 ? 0 : wstart_raw;
        int wend = wend_raw > iw ? iw : wend_raw;
        int w_span =
            count_include_pad ? (wend_raw - wstart_raw) : (wend - wstart);
        if (w_span <= 0) {
          continue;
        }
        const float inv_w = 1.0f / static_cast<float>(w_span);
        float g = AvgPoolElem<DT>::load(go, row + pw);
        acc += g * inv_h * inv_w;
      }
    }
  }

  AvgPoolElem<DT>::store(
      static_cast<typename GiPtr<DT>::type>(grad_input),
      static_cast<int>(idx),
      acc);
}

// 4-way register-blocked flat 1D kernel along width (SW in {1, 2}, kW >= 3).
// Each thread loads every output tap once and scatters to 4 input columns.
template <int DT, int SH, int SW>
__global__ void avgpool2d_bwd_kernel_flat_w4(
    const void* __restrict__ grad_output,
    void* __restrict__ grad_input,
    unsigned total_nc,
    unsigned iH,
    unsigned iW,
    unsigned oH,
    unsigned oW,
    int kH,
    int kW,
    int pH,
    int pW,
    int count_include_pad) {
  unsigned nwt = (iW + 3u) / 4u;
  unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned total = total_nc * iH * nwt;
  if (idx >= total) {
    return;
  }

  const int ih = static_cast<int>(iH);
  const int iw = static_cast<int>(iW);
  const int oh = static_cast<int>(oH);
  const int ow = static_cast<int>(oW);

  unsigned wt = idx % nwt;
  unsigned t = idx / nwt;
  unsigned h = t % iH;
  unsigned nc = t / iH;
  const int hi = static_cast<int>(h);
  int w0 = static_cast<int>(wt * 4u);
  int wlast = w0 + 3;
  if (wlast > iw - 1) {
    wlast = iw - 1;
  }

  int pwlo = (w0 + pW < kW) ? 0 : (w0 + pW - kW) / SW + 1;
  int pwhi = (wlast + pW) / SW + 1;
  if (pwhi > ow) {
    pwhi = ow;
  }

  const int go_base = static_cast<int>(nc) * (oh * ow);
  const auto go = static_cast<typename GoPtr<DT>::type>(grad_output);
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

  int phstart = (hi + pH < kH) ? 0 : (hi + pH - kH) / SH + 1;
  int phend = (hi + pH) / SH + 1;
  if (phend > oh) {
    phend = oh;
  }

  for (int ph = phstart; ph < phend; ++ph) {
    int hstart_raw = ph * SH - pH;
    int hend_raw = hstart_raw + kH;
    if (hend_raw > ih + pH) {
      hend_raw = ih + pH;
    }
    int hstart = hstart_raw < 0 ? 0 : hstart_raw;
    int hend = hend_raw > ih ? ih : hend_raw;
    int h_span = count_include_pad ? (hend_raw - hstart_raw) : (hend - hstart);
    if (h_span <= 0) {
      continue;
    }
    const float inv_h = 1.0f / static_cast<float>(h_span);

    const int row = go_base + ph * ow;
    for (int pw = pwlo; pw < pwhi; ++pw) {
      int wstart_raw = pw * SW - pW;
      int wend_raw = wstart_raw + kW;
      if (wend_raw > iw + pW) {
        wend_raw = iw + pW;
      }
      int wstart = wstart_raw < 0 ? 0 : wstart_raw;
      int wend = wend_raw > iw ? iw : wend_raw;
      int w_span =
          count_include_pad ? (wend_raw - wstart_raw) : (wend - wstart);
      if (w_span <= 0) {
        continue;
      }
      float g = AvgPoolElem<DT>::load(go, row + pw);
      float c = g * inv_h * (1.0f / static_cast<float>(w_span));

      int jlo = pw * SW - pW - w0;
      if (jlo < 0) {
        jlo = 0;
      }
      int jhi = pw * SW - pW - w0 + kW;
      if (jhi > 4) {
        jhi = 4;
      }
      int jhiw = iw - w0;
      if (jhiw < jhi) {
        jhi = jhiw;
      }
      if (jlo < 1 && jhi > 0) a0 += c;
      if (jlo < 2 && jhi > 1) a1 += c;
      if (jlo < 3 && jhi > 2) a2 += c;
      if (jlo < 4 && jhi > 3) a3 += c;
    }
  }

  int gi = (static_cast<int>(nc) * ih + hi) * iw + w0;
  auto gp = static_cast<typename GiPtr<DT>::type>(grad_input);
  AvgPoolElem<DT>::store(gp, gi, a0);
  if (w0 + 1 < iw) AvgPoolElem<DT>::store(gp, gi + 1, a1);
  if (w0 + 2 < iw) AvgPoolElem<DT>::store(gp, gi + 2, a2);
  if (w0 + 3 < iw) AvgPoolElem<DT>::store(gp, gi + 3, a3);
}

// 8-way register-blocked flat 1D kernel along width (SW == 1, kW >= 5).
template <int DT, int SH, int SW>
__global__ void avgpool2d_bwd_kernel_flat_w8(
    const void* __restrict__ grad_output,
    void* __restrict__ grad_input,
    unsigned total_nc,
    unsigned iH,
    unsigned iW,
    unsigned oH,
    unsigned oW,
    int kH,
    int kW,
    int pH,
    int pW,
    int count_include_pad) {
  unsigned nwt = (iW + 7u) / 8u;
  unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned total = total_nc * iH * nwt;
  if (idx >= total) {
    return;
  }

  const int ih = static_cast<int>(iH);
  const int iw = static_cast<int>(iW);
  const int oh = static_cast<int>(oH);
  const int ow = static_cast<int>(oW);

  unsigned wt = idx % nwt;
  unsigned t = idx / nwt;
  unsigned h = t % iH;
  unsigned nc = t / iH;
  const int hi = static_cast<int>(h);
  int w0 = static_cast<int>(wt * 8u);
  int wlast = w0 + 7;
  if (wlast > iw - 1) {
    wlast = iw - 1;
  }

  int pwlo = (w0 + pW < kW) ? 0 : (w0 + pW - kW) / SW + 1;
  int pwhi = (wlast + pW) / SW + 1;
  if (pwhi > ow) {
    pwhi = ow;
  }

  const int go_base = static_cast<int>(nc) * (oh * ow);
  const auto go = static_cast<typename GoPtr<DT>::type>(grad_output);
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

  int phstart = (hi + pH < kH) ? 0 : (hi + pH - kH) / SH + 1;
  int phend = (hi + pH) / SH + 1;
  if (phend > oh) {
    phend = oh;
  }

  for (int ph = phstart; ph < phend; ++ph) {
    int hstart_raw = ph * SH - pH;
    int hend_raw = hstart_raw + kH;
    if (hend_raw > ih + pH) {
      hend_raw = ih + pH;
    }
    int hstart = hstart_raw < 0 ? 0 : hstart_raw;
    int hend = hend_raw > ih ? ih : hend_raw;
    int h_span = count_include_pad ? (hend_raw - hstart_raw) : (hend - hstart);
    if (h_span <= 0) {
      continue;
    }
    const float inv_h = 1.0f / static_cast<float>(h_span);

    const int row = go_base + ph * ow;
    for (int pw = pwlo; pw < pwhi; ++pw) {
      int wstart_raw = pw * SW - pW;
      int wend_raw = wstart_raw + kW;
      if (wend_raw > iw + pW) {
        wend_raw = iw + pW;
      }
      int wstart = wstart_raw < 0 ? 0 : wstart_raw;
      int wend = wend_raw > iw ? iw : wend_raw;
      int w_span =
          count_include_pad ? (wend_raw - wstart_raw) : (wend - wstart);
      if (w_span <= 0) {
        continue;
      }
      float g = AvgPoolElem<DT>::load(go, row + pw);
      float c = g * inv_h * (1.0f / static_cast<float>(w_span));

      int jlo = pw * SW - pW - w0;
      if (jlo < 0) {
        jlo = 0;
      }
      int jhi = pw * SW - pW - w0 + kW;
      if (jhi > 8) {
        jhi = 8;
      }
      int jhiw = iw - w0;
      if (jhiw < jhi) {
        jhi = jhiw;
      }
      if (jlo < 1 && jhi > 0) a0 += c;
      if (jlo < 2 && jhi > 1) a1 += c;
      if (jlo < 3 && jhi > 2) a2 += c;
      if (jlo < 4 && jhi > 3) a3 += c;
      if (jlo < 5 && jhi > 4) a4 += c;
      if (jlo < 6 && jhi > 5) a5 += c;
      if (jlo < 7 && jhi > 6) a6 += c;
      if (jlo < 8 && jhi > 7) a7 += c;
    }
  }

  int gi = (static_cast<int>(nc) * ih + hi) * iw + w0;
  auto gp = static_cast<typename GiPtr<DT>::type>(grad_input);
  AvgPoolElem<DT>::store(gp, gi, a0);
  if (w0 + 1 < iw) AvgPoolElem<DT>::store(gp, gi + 1, a1);
  if (w0 + 2 < iw) AvgPoolElem<DT>::store(gp, gi + 2, a2);
  if (w0 + 3 < iw) AvgPoolElem<DT>::store(gp, gi + 3, a3);
  if (w0 + 4 < iw) AvgPoolElem<DT>::store(gp, gi + 4, a4);
  if (w0 + 5 < iw) AvgPoolElem<DT>::store(gp, gi + 5, a5);
  if (w0 + 6 < iw) AvgPoolElem<DT>::store(gp, gi + 6, a6);
  if (w0 + 7 < iw) AvgPoolElem<DT>::store(gp, gi + 7, a7);
}

// Generic runtime-stride kernel (3D grid).
template <int DT>
__global__ void avgpool2d_bwd_kernel_rt(
    const void* __restrict__ grad_output,
    void* __restrict__ grad_input,
    unsigned iH,
    unsigned iW,
    unsigned oH,
    unsigned oW,
    int kH,
    int kW,
    int sH,
    int sW,
    int pH,
    int pW,
    int count_include_pad,
    int64_t divisor_override) {
  unsigned w = blockIdx.x * blockDim.x + threadIdx.x;
  if (w >= iW) {
    return;
  }
  unsigned h = blockIdx.y * blockDim.y + threadIdx.y;
  if (h >= iH) {
    return;
  }
  unsigned nc = blockIdx.z;

  const int ih = static_cast<int>(iH);
  const int iw = static_cast<int>(iW);
  const int oh = static_cast<int>(oH);
  const int ow = static_cast<int>(oW);
  const int hi = static_cast<int>(h);
  const int wi = static_cast<int>(w);

  int phstart = (hi + pH < kH) ? 0 : (hi + pH - kH) / sH + 1;
  int phend = (hi + pH) / sH + 1;
  if (phend > oh) {
    phend = oh;
  }
  int pwstart = (wi + pW < kW) ? 0 : (wi + pW - kW) / sW + 1;
  int pwend = (wi + pW) / sW + 1;
  if (pwend > ow) {
    pwend = ow;
  }

  const int go_base = static_cast<int>(nc) * (oh * ow);
  const auto go = static_cast<typename GoPtr<DT>::type>(grad_output);
  float acc = 0.0f;

  if (divisor_override != 0) {
    const float inv = 1.0f / static_cast<float>(divisor_override);
    for (int ph = phstart; ph < phend; ++ph) {
      const int row = go_base + ph * ow;
      for (int pw = pwstart; pw < pwend; ++pw) {
        acc += AvgPoolElem<DT>::load(go, row + pw) * inv;
      }
    }
  } else {
    for (int ph = phstart; ph < phend; ++ph) {
      int hstart_raw = ph * sH - pH;
      int hend_raw = hstart_raw + kH;
      if (hend_raw > ih + pH) {
        hend_raw = ih + pH;
      }
      int hstart = hstart_raw < 0 ? 0 : hstart_raw;
      int hend = hend_raw > ih ? ih : hend_raw;
      int h_span = count_include_pad ? (hend_raw - hstart_raw) : (hend - hstart);
      if (h_span <= 0) {
        continue;
      }
      const float inv_h = 1.0f / static_cast<float>(h_span);

      const int row = go_base + ph * ow;
      for (int pw = pwstart; pw < pwend; ++pw) {
        int wstart_raw = pw * sW - pW;
        int wend_raw = wstart_raw + kW;
        if (wend_raw > iw + pW) {
          wend_raw = iw + pW;
        }
        int wstart = wstart_raw < 0 ? 0 : wstart_raw;
        int wend = wend_raw > iw ? iw : wend_raw;
        int w_span =
            count_include_pad ? (wend_raw - wstart_raw) : (wend - wstart);
        if (w_span <= 0) {
          continue;
        }
        const float inv_w = 1.0f / static_cast<float>(w_span);
        float g = AvgPoolElem<DT>::load(go, row + pw);
        acc += g * inv_h * inv_w;
      }
    }
  }

  int gi = (static_cast<int>(nc) * ih + hi) * iw + wi;
  AvgPoolElem<DT>::store(
      static_cast<typename GiPtr<DT>::type>(grad_input), gi, acc);
}

// Flat 1D variant with runtime strides.
template <int DT>
__global__ void avgpool2d_bwd_kernel_flat_rt(
    const void* __restrict__ grad_output,
    void* __restrict__ grad_input,
    unsigned total_nc,
    unsigned iH,
    unsigned iW,
    unsigned oH,
    unsigned oW,
    int kH,
    int kW,
    int sH,
    int sW,
    int pH,
    int pW,
    int count_include_pad,
    int64_t divisor_override) {
  unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned total = total_nc * iH * iW;
  if (idx >= total) {
    return;
  }

  const int ih = static_cast<int>(iH);
  const int iw = static_cast<int>(iW);
  const int oh = static_cast<int>(oH);
  const int ow = static_cast<int>(oW);

  unsigned w = idx % iW;
  unsigned t = idx / iW;
  unsigned h = t % iH;
  unsigned nc = t / iH;
  const int hi = static_cast<int>(h);
  const int wi = static_cast<int>(w);

  int phstart = (hi + pH < kH) ? 0 : (hi + pH - kH) / sH + 1;
  int phend = (hi + pH) / sH + 1;
  if (phend > oh) {
    phend = oh;
  }
  int pwstart = (wi + pW < kW) ? 0 : (wi + pW - kW) / sW + 1;
  int pwend = (wi + pW) / sW + 1;
  if (pwend > ow) {
    pwend = ow;
  }

  const int go_base = static_cast<int>(nc) * (oh * ow);
  const auto go = static_cast<typename GoPtr<DT>::type>(grad_output);
  float acc = 0.0f;

  if (divisor_override != 0) {
    const float inv = 1.0f / static_cast<float>(divisor_override);
    for (int ph = phstart; ph < phend; ++ph) {
      const int row = go_base + ph * ow;
      for (int pw = pwstart; pw < pwend; ++pw) {
        acc += AvgPoolElem<DT>::load(go, row + pw) * inv;
      }
    }
  } else {
    for (int ph = phstart; ph < phend; ++ph) {
      int hstart_raw = ph * sH - pH;
      int hend_raw = hstart_raw + kH;
      if (hend_raw > ih + pH) {
        hend_raw = ih + pH;
      }
      int hstart = hstart_raw < 0 ? 0 : hstart_raw;
      int hend = hend_raw > ih ? ih : hend_raw;
      int h_span = count_include_pad ? (hend_raw - hstart_raw) : (hend - hstart);
      if (h_span <= 0) {
        continue;
      }
      const float inv_h = 1.0f / static_cast<float>(h_span);

      const int row = go_base + ph * ow;
      for (int pw = pwstart; pw < pwend; ++pw) {
        int wstart_raw = pw * sW - pW;
        int wend_raw = wstart_raw + kW;
        if (wend_raw > iw + pW) {
          wend_raw = iw + pW;
        }
        int wstart = wstart_raw < 0 ? 0 : wstart_raw;
        int wend = wend_raw > iw ? iw : wend_raw;
        int w_span =
            count_include_pad ? (wend_raw - wstart_raw) : (wend - wstart);
        if (w_span <= 0) {
          continue;
        }
        const float inv_w = 1.0f / static_cast<float>(w_span);
        float g = AvgPoolElem<DT>::load(go, row + pw);
        acc += g * inv_h * inv_w;
      }
    }
  }

  AvgPoolElem<DT>::store(
      static_cast<typename GiPtr<DT>::type>(grad_input),
      static_cast<int>(idx),
      acc);
}

// 64-bit grid-stride fallback for very large tensors or oversized grids.
__device__ __forceinline__ float load_elem_rt(
    const void* ptr,
    int64_t idx,
    int dtype_code) {
  if (dtype_code == 1) {
    return __half2float(static_cast<const __half*>(ptr)[idx]);
  }
  if (dtype_code == 2) {
    return __bfloat162float(static_cast<const __mt_bfloat16*>(ptr)[idx]);
  }
  return static_cast<const float*>(ptr)[idx];
}

__device__ __forceinline__ void store_elem_rt(
    void* ptr,
    int64_t idx,
    float val,
    int dtype_code) {
  if (dtype_code == 1) {
    static_cast<__half*>(ptr)[idx] = __float2half(val);
  } else if (dtype_code == 2) {
    static_cast<__mt_bfloat16*>(ptr)[idx] = __float2bfloat16(val);
  } else {
    static_cast<float*>(ptr)[idx] = val;
  }
}

__global__ void avgpool2d_bwd_fallback_kernel(
    const void* __restrict__ grad_output,
    void* __restrict__ grad_input,
    int64_t total_elems,
    int64_t iH,
    int64_t iW,
    int64_t oH,
    int64_t oW,
    int kH,
    int kW,
    int sH,
    int sW,
    int pH,
    int pW,
    int count_include_pad,
    int64_t divisor_override,
    int dtype_code) {
  int64_t stride =
      static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_elems;
       idx += stride) {
    int64_t w = idx % iW;
    int64_t tmp = idx / iW;
    int64_t h = tmp % iH;
    int64_t nc = tmp / iH;

    int64_t phstart = (h + pH < kH) ? 0 : (h + pH - kH) / sH + 1;
    int64_t phend = (h + pH) / sH + 1;
    if (phend > oH) {
      phend = oH;
    }
    int64_t pwstart = (w + pW < kW) ? 0 : (w + pW - kW) / sW + 1;
    int64_t pwend = (w + pW) / sW + 1;
    if (pwend > oW) {
      pwend = oW;
    }

    const int64_t go_base = nc * oH * oW;
    float acc = 0.0f;

    for (int64_t ph = phstart; ph < phend; ++ph) {
      int64_t hstart_raw = ph * sH - pH;
      int64_t hend_raw = hstart_raw + kH;
      if (hend_raw > iH + pH) {
        hend_raw = iH + pH;
      }
      int64_t hstart = hstart_raw < 0 ? 0 : hstart_raw;
      int64_t hend = hend_raw > iH ? iH : hend_raw;
      int64_t h_span_pad = hend_raw - hstart_raw;
      int64_t h_span_valid = hend - hstart;

      for (int64_t pw = pwstart; pw < pwend; ++pw) {
        int64_t wstart_raw = pw * sW - pW;
        int64_t wend_raw = wstart_raw + kW;
        if (wend_raw > iW + pW) {
          wend_raw = iW + pW;
        }
        int64_t wstart = wstart_raw < 0 ? 0 : wstart_raw;
        int64_t wend = wend_raw > iW ? iW : wend_raw;

        int64_t pool_size;
        if (divisor_override != 0) {
          pool_size = divisor_override;
        } else if (count_include_pad) {
          pool_size = h_span_pad * (wend_raw - wstart_raw);
        } else {
          pool_size = h_span_valid * (wend - wstart);
        }
        if (pool_size != 0) {
          float g = load_elem_rt(grad_output, go_base + ph * oW + pw, dtype_code);
          acc += g / static_cast<float>(pool_size);
        }
      }
    }

    store_elem_rt(grad_input, idx, acc, dtype_code);
  }
}

template <int DT>
void launch_typed(
    const void* grad_output,
    void* grad_input,
    int iH,
    int iW,
    int oH,
    int oW,
    int kH,
    int kW,
    int sH,
    int sW,
    int pH,
    int pW,
    int count_include_pad,
    int64_t divisor_override,
    bool no_lap,
    float inv_pool,
    int bx,
    int by,
    unsigned int blocks_x,
    unsigned int blocks_y,
    unsigned int total_nc,
    unsigned int total_elems,
    musaStream_t stream) {
  dim3 grid(blocks_x, blocks_y, total_nc);
  dim3 block(static_cast<unsigned>(bx), static_cast<unsigned>(by));
  bool flat = (!no_lap && iW <= 128);
  int key = (sH < 16 && sW < 16) ? (sH * 16 + sW) : -1;

  switch (key) {
#define CASE_STRIDE(SH, SW)                                                   \
  case (SH) * 16 + (SW):                                                      \
    if (no_lap) {                                                             \
      avgpool2d_bwd_nolap_kernel<DT, SH, SW><<<grid, block, 0, stream>>>(     \
          grad_output,                                                        \
          grad_input,                                                         \
          static_cast<unsigned>(iH),                                          \
          static_cast<unsigned>(iW),                                          \
          static_cast<unsigned>(oH),                                          \
          static_cast<unsigned>(oW),                                          \
          inv_pool);                                                          \
    } else if (                                                               \
        divisor_override == 0 && kW >= 5 && SW == 1 && iW <= 128) {           \
      unsigned int nwt = (static_cast<unsigned>(iW) + 7u) / 8u;               \
      unsigned int tot8 = total_nc * static_cast<unsigned>(iH) * nwt;         \
      unsigned int fb = (tot8 + 255u) / 256u;                                 \
      avgpool2d_bwd_kernel_flat_w8<DT, SH, SW><<<fb, 256, 0, stream>>>(       \
          grad_output,                                                        \
          grad_input,                                                         \
          total_nc,                                                           \
          static_cast<unsigned>(iH),                                          \
          static_cast<unsigned>(iW),                                          \
          static_cast<unsigned>(oH),                                          \
          static_cast<unsigned>(oW),                                          \
          kH,                                                                 \
          kW,                                                                 \
          pH,                                                                 \
          pW,                                                                 \
          count_include_pad);                                                 \
    } else if (                                                               \
        divisor_override == 0 && kW >= 3 && (SW == 1 || SW == 2) &&           \
        iW <= 128) {                                                          \
      unsigned int nwt = (static_cast<unsigned>(iW) + 3u) / 4u;               \
      unsigned int tot4 = total_nc * static_cast<unsigned>(iH) * nwt;         \
      unsigned int fb = (tot4 + 255u) / 256u;                                 \
      avgpool2d_bwd_kernel_flat_w4<DT, SH, SW><<<fb, 256, 0, stream>>>(       \
          grad_output,                                                        \
          grad_input,                                                         \
          total_nc,                                                           \
          static_cast<unsigned>(iH),                                          \
          static_cast<unsigned>(iW),                                          \
          static_cast<unsigned>(oH),                                          \
          static_cast<unsigned>(oW),                                          \
          kH,                                                                 \
          kW,                                                                 \
          pH,                                                                 \
          pW,                                                                 \
          count_include_pad);                                                 \
    } else if (flat) {                                                        \
      unsigned int fb = (total_elems + 255u) / 256u;                          \
      avgpool2d_bwd_kernel_flat<DT, SH, SW><<<fb, 256, 0, stream>>>(          \
          grad_output,                                                        \
          grad_input,                                                         \
          total_nc,                                                           \
          static_cast<unsigned>(iH),                                          \
          static_cast<unsigned>(iW),                                          \
          static_cast<unsigned>(oH),                                          \
          static_cast<unsigned>(oW),                                          \
          kH,                                                                 \
          kW,                                                                 \
          pH,                                                                 \
          pW,                                                                 \
          count_include_pad,                                                  \
          divisor_override);                                                  \
    } else {                                                                  \
      avgpool2d_bwd_kernel<DT, SH, SW><<<grid, block, 0, stream>>>(           \
          grad_output,                                                        \
          grad_input,                                                         \
          static_cast<unsigned>(iH),                                          \
          static_cast<unsigned>(iW),                                          \
          static_cast<unsigned>(oH),                                          \
          static_cast<unsigned>(oW),                                          \
          kH,                                                                 \
          kW,                                                                 \
          pH,                                                                 \
          pW,                                                                 \
          count_include_pad,                                                  \
          divisor_override);                                                  \
    }                                                                         \
    break;
    CASE_STRIDE(1, 1)
    CASE_STRIDE(1, 2)
    CASE_STRIDE(2, 1)
    CASE_STRIDE(2, 2)
    CASE_STRIDE(1, 3)
    CASE_STRIDE(3, 1)
    CASE_STRIDE(1, 4)
    CASE_STRIDE(4, 1)
    CASE_STRIDE(1, 7)
    CASE_STRIDE(7, 1)
    CASE_STRIDE(3, 3)
    CASE_STRIDE(2, 3)
    CASE_STRIDE(3, 2)
#undef CASE_STRIDE
    default:
      if (flat) {
        unsigned int fb = (total_elems + 255u) / 256u;
        avgpool2d_bwd_kernel_flat_rt<DT><<<fb, 256, 0, stream>>>(
            grad_output,
            grad_input,
            total_nc,
            static_cast<unsigned>(iH),
            static_cast<unsigned>(iW),
            static_cast<unsigned>(oH),
            static_cast<unsigned>(oW),
            kH,
            kW,
            sH,
            sW,
            pH,
            pW,
            count_include_pad,
            divisor_override);
      } else {
        avgpool2d_bwd_kernel_rt<DT><<<grid, block, 0, stream>>>(
            grad_output,
            grad_input,
            static_cast<unsigned>(iH),
            static_cast<unsigned>(iW),
            static_cast<unsigned>(oH),
            static_cast<unsigned>(oW),
            kH,
            kW,
            sH,
            sW,
            pH,
            pW,
            count_include_pad,
            divisor_override);
      }
      break;
  }
}

} // namespace

void AvgPool2dBackwardKernelMUSA(
    const Tensor& grad_output,
    Tensor& grad_input,
    int64_t nbatch,
    int64_t n_input_plane,
    int64_t input_height,
    int64_t input_width,
    int64_t output_height,
    int64_t output_width,
    int kH,
    int kW,
    int sH,
    int sW,
    int pH,
    int pW,
    bool count_include_pad,
    int64_t divisor_override) {
  int64_t total_nc = nbatch * n_input_plane;
  int64_t total_elems = total_nc * input_height * input_width;
  if (total_elems == 0) {
    return;
  }

  int dtype_code = 0;
  if (grad_input.scalar_type() == at::ScalarType::Half) {
    dtype_code = 1;
  } else if (grad_input.scalar_type() == at::ScalarType::BFloat16) {
    dtype_code = 2;
  } else {
    TORCH_CHECK(
        grad_input.scalar_type() == at::ScalarType::Float,
        "AvgPool2dBackwardKernelMUSA only supports Float, Half, and BFloat16, "
        "got ",
        grad_input.scalar_type());
  }

  const void* go_ptr = grad_output.data_ptr();
  void* gi_ptr = grad_input.data_ptr();
  auto stream = at::musa::getCurrentMUSAStream();

  int64_t total_go_elems = total_nc * output_height * output_width;
  int64_t bx = ((input_width + 31) / 32) * 32;
  if (bx > 256) {
    bx = 256;
  }
  int64_t by = 256 / bx;
  if (by < 1) {
    by = 1;
  }
  int64_t blocks_x = (input_width + bx - 1) / bx;
  int64_t blocks_y = (input_height + by - 1) / by;

  constexpr int64_t kInt32Limit = (int64_t{1} << 31);
  if (total_elems >= kInt32Limit || total_go_elems >= kInt32Limit ||
      total_nc > 65535 || input_height > 65535 || input_width > 65535 ||
      output_height > 65535 || output_width > 65535 || blocks_x > 65535 ||
      blocks_y > 65535) {
    constexpr int kThreads = 256;
    int64_t blocks = (total_elems + kThreads - 1) / kThreads;
    if (blocks > 65535) {
      blocks = 65535;
    }
    avgpool2d_bwd_fallback_kernel<<<
        static_cast<unsigned int>(blocks),
        kThreads,
        0,
        stream>>>(
        go_ptr,
        gi_ptr,
        total_elems,
        input_height,
        input_width,
        output_height,
        output_width,
        kH,
        kW,
        sH,
        sW,
        pH,
        pW,
        count_include_pad ? 1 : 0,
        divisor_override,
        dtype_code);
    C10_MUSA_KERNEL_LAUNCH_CHECK();
    return;
  }

  bool no_lap =
      (sH == kH && sW == kW && pH == 0 && pW == 0 &&
       input_height == output_height * sH &&
       input_width == output_width * sW);
  float inv_pool = 1.0f /
      static_cast<float>(
          divisor_override != 0 ? divisor_override : int64_t{kH} * kW);

  int iH = static_cast<int>(input_height);
  int iW = static_cast<int>(input_width);
  int oH = static_cast<int>(output_height);
  int oW = static_cast<int>(output_width);
  int cip = count_include_pad ? 1 : 0;

  switch (dtype_code) {
    case 0:
      launch_typed<0>(
          go_ptr,
          gi_ptr,
          iH,
          iW,
          oH,
          oW,
          kH,
          kW,
          sH,
          sW,
          pH,
          pW,
          cip,
          divisor_override,
          no_lap,
          inv_pool,
          static_cast<int>(bx),
          static_cast<int>(by),
          static_cast<unsigned int>(blocks_x),
          static_cast<unsigned int>(blocks_y),
          static_cast<unsigned int>(total_nc),
          static_cast<unsigned int>(total_elems),
          stream);
      break;
    case 1:
      launch_typed<1>(
          go_ptr,
          gi_ptr,
          iH,
          iW,
          oH,
          oW,
          kH,
          kW,
          sH,
          sW,
          pH,
          pW,
          cip,
          divisor_override,
          no_lap,
          inv_pool,
          static_cast<int>(bx),
          static_cast<int>(by),
          static_cast<unsigned int>(blocks_x),
          static_cast<unsigned int>(blocks_y),
          static_cast<unsigned int>(total_nc),
          static_cast<unsigned int>(total_elems),
          stream);
      break;
    default:
      launch_typed<2>(
          go_ptr,
          gi_ptr,
          iH,
          iW,
          oH,
          oW,
          kH,
          kW,
          sH,
          sW,
          pH,
          pW,
          cip,
          divisor_override,
          no_lap,
          inv_pool,
          static_cast<int>(bx),
          static_cast<int>(by),
          static_cast<unsigned int>(blocks_x),
          static_cast<unsigned int>(blocks_y),
          static_cast<unsigned int>(total_nc),
          static_cast<unsigned int>(total_elems),
          stream);
      break;
  }
  C10_MUSA_KERNEL_LAUNCH_CHECK();
}

} // namespace musa
} // namespace at
