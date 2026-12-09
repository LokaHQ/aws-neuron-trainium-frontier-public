"""Write run 109's train.py: run 103's source plus the host-table code of runs 98/100/101 (int8 rows, one-byte Adam
moments, the C++ owner update and gather, fp8 checkpoint tables), OM-free. Every edit is anchored and must match once.
Usage (repository root): python3 autoresearch/runs/109-onebyte-103/support/port109.py   (support/check_109.py re-applies it)
"""
from __future__ import annotations

import hashlib
from pathlib import Path

RUN = Path("autoresearch/runs/109-onebyte-103")
PARENT = Path("autoresearch/runs/103-layouts-noom-97/train.py")
PARENT_SHA = "f10fa954"

SETTINGS = '''
# (109, from runs 98 and 100) One-byte host tables in training: run 98's compression ladder (its Codex consultation
# artifacts/consultation-onebyte-codex-20261024.md) with run 100's vectorized C++ update. Every hashed row is int8 values
# with a per-row fp32 absmax scale (replacing the fp32 master and the bf16 copy), and the Adam moments are one byte too:
# m as int8 with a per-row absmax scale, v as an 8-bit log code with a per-row maximum (code k >= 1 means
# vmax * 2**((k - 255) / MOM8_V_RES), 0 is exactly zero: 64 octaves, ~19% steps in v). The update rule is unchanged
# (global clock, betas, eps, rate and cooldown; fp32 math on the touched rows); a row is re-encoded after its update with
# stochastic rounding floor(x / s + U), and the per-coordinate step |m / den| is bounded by MOM8_STEP_CAP (it catches a v
# that underflowed to code 0; normal steps stay below ~3). 204 B per 64-dim row instead of 644: 13.7 GB of /dev/shm per
# head instead of 43.2. Run 98's matched 1,600-update probes (public BPB, 97's model with the output memory): reference
# 0.854525, int8 rows 0.854802, int8 rows and one-byte moments 0.854466.
TABLE_INT8 = _r97_flag("TABLE_INT8", True)
MOM8_V_RES = 254.0 / 64.0
MOM8_STEP_CAP = 5.0
# (109) Rounding-noise seed of update u on rank r: TABLE_NOISE_SEED * 1,000,003 + r * 100,003 + u (run 98's, from its OM_SEED).
TABLE_NOISE_SEED = 97
# (109, from 98's HOST_NATIVE and 100's HOST_FAST) The int8 tables' host work runs in C++ (_NATIVE_SRC, built with
# torch.utils.cpp_extension.load_inline under the extension's file lock, once per attempt): group_keys (a radix sort with
# torch.unique + stable sort's uniq, position order and run ends), aggregate_bf16 (the per-key sums of the bf16 gradient
# rows in index_add_'s order: the same fp32 sums), update_mom8_fast (one pass over the touched rows, AVX-512 on this host,
# counter-based rounding noise from a hash of seed, row ordinal and coordinate) and gather_dequant (bf16(q * s) straight
# into the exchange buffer). Run 101's four-hour log: ~100 ms of host compute per update (partition, aggregate and apply)
# against 103's ~440 ms. There is no torch fallback: a failed build stops the run at startup instead of training slower.
# Build directory: $HOSTMEM_NATIVE_BUILD_ROOT, by default under the attempt's TMPDIR (fresh per attempt: no stale lock).
HOSTMEM_NATIVE_BUILD_ROOT = os.environ.get("HOSTMEM_NATIVE_BUILD_ROOT", "")
# (109, from 98's TABLE_SAVE_FP8) The checkpoint stores every hashed table as float8_e4m3fn, one byte per value and no
# scale (run 97's checkpoint rescored with fp8 tables: public BPB 0.7164154 against 0.7164137 in bf16; run 99's fp8
# checkpoint scored officially). The scoring model builds its hashed tables in fp8 (GPTConfig.hostmem_table_dtype) and its
# lookup reads them as bf16, so loading keeps the memory-mapped checkpoint tensors (34.4 GB instead of 68.7 GB).
TABLE_SAVE_FP8 = _r97_flag("TABLE_SAVE_FP8", True)
'''

NATIVE = r'''
# (109) C++ kernels of the int8 host tables (runs 98 and 100; their update_mom8, update_mv, update_lite and gather_quant are
# not used here). The update thread calls them with the GIL released while the rank's training thread drives the device.
_NATIVE_SRC = r"""
#include <torch/extension.h>
#include <cmath>
#include <algorithm>
#include <cstring>

// Software prefetch of the random table rows PF iterations ahead (no arithmetic change): each row is one 64-byte line per
// table plus its per-row scales, so the loops otherwise stall on a cache miss per table per row.
#define HM_PF 8

void gather_dequant(torch::Tensor keys, torch::Tensor wq, torch::Tensor ws, torch::Tensor out) {
  const int64_t n = keys.size(0), d = wq.size(1);
  const int64_t* K = keys.data_ptr<int64_t>(); const int8_t* WQ = wq.data_ptr<int8_t>(); const float* WS = ws.data_ptr<float>();
  at::BFloat16* O = out.data_ptr<at::BFloat16>();
  for (int64_t i = 0; i < n; ++i) {
    if (i + 2 * HM_PF < n) { const int64_t p = K[i + 2 * HM_PF]; __builtin_prefetch(WQ + p * d, 0); __builtin_prefetch(WS + p, 0); }
    const int64_t r = K[i]; const int8_t* q = WQ + r * d; const float s = WS[r]; at::BFloat16* o = O + i * d;
    for (int64_t j = 0; j < d; ++j) o[j] = (at::BFloat16)((float)q[j] * s);
  }
}

static inline uint32_t mix32(uint32_t x) {   // murmur3 finalizer: a bijective 32-bit mixer
  x ^= x >> 16; x *= 0x85ebca6bu; x ^= x >> 13; x *= 0xc2b2ae35u; x ^= x >> 16; return x;
}
static inline float u01(uint32_t x) { return (float)(x >> 8) * (1.0f / 16777216.0f); }   // uniform in [0, 1)
// log2 of a positive float: exponent plus a 4-term atanh series of the mantissa (abs. error ~2e-5 in log2 units, i.e. < 1e-4 of a
// code step at 3.97 codes per octave); denormals and zero give very negative values that clamp to code 0 like the exact version.
static inline float fast_log2(float x) {
  uint32_t b; std::memcpy(&b, &x, 4);
  const int e = (int)(b >> 23) - 127;
  b = (b & 0x007fffffu) | 0x3f800000u;
  float m; std::memcpy(&m, &b, 4);
  const float t = (m - 1.0f) / (m + 1.0f), t2 = t * t;
  return (float)e + t * (2.8853900817779268f + t2 * (0.9617966939259756f + t2 * (0.5770780163555854f + t2 * 0.41219858311113243f)));
}

// One pass over the touched rows: decode int8 weights and one-byte moments, global-clock Adam, re-encode with stochastic rounding.
// EXT: the rounding noise comes from the arrays U1/U2 (to compare with a reference); otherwise from a counter-based hash of
// (seed, row ordinal, coordinate): no random tensors are materialized.
template <bool EXT>
static void upd_mom8_fast(const int64_t* R, const float* G, int8_t* WQ, float* WS, int8_t* M8, float* MS, uint8_t* V8, float* VS,
                          const float* ST, int64_t n, float b1, float b2, float b2s, float ep, float rs, float cp, uint32_t seed,
                          const float* U1, const float* U2) {
  constexpr int D = 64;
  alignas(64) float lut[256]; lut[0] = 0.f;
  for (int c = 1; c < 256; ++c) lut[c] = std::exp2((float)(c - 255) / rs);
  const float omb1 = 1.f - b1, omb2 = 1.f - b2;
  const uint32_t seed2 = seed ^ 0x9e3779b9u;
  for (int64_t i = 0; i < n; ++i) {
    if (i + HM_PF < n) {
      const int64_t p = R[i + HM_PF];
      __builtin_prefetch(WQ + p * D, 1); __builtin_prefetch(M8 + p * D, 1); __builtin_prefetch(V8 + p * D, 1);
      __builtin_prefetch(MS + p, 1); __builtin_prefetch(VS + p, 1); __builtin_prefetch(WS + p, 1);
    }
    const int64_t r = R[i]; const float* g = G + i * D;
    int8_t* wq_r = WQ + r * D; int8_t* m8_r = M8 + r * D; uint8_t* v8_r = V8 + r * D;
    const float msr = MS[r], vsr = VS[r], wsr = WS[r], st = ST[i];
    alignas(64) float m[D], v[D], w[D];
    float mmax = 0.f, vmax = 1e-38f;
    for (int j = 0; j < D; ++j) {
      float mj = (float)m8_r[j] * msr, vj = lut[v8_r[j]] * vsr;
      mj = mj + (g[j] - mj) * omb1; vj = vj * b2 + g[j] * g[j] * omb2;
      m[j] = mj; v[j] = vj;
      mmax = std::max(mmax, std::fabs(mj)); vmax = std::max(vmax, vj);
    }
    const float s_m = std::max(mmax, 1e-38f) / 127.f, inv_m = 1.f / s_m, inv_vmax = 1.f / vmax;
    const uint32_t base = (uint32_t)i * (uint32_t)D;
    for (int j = 0; j < D; ++j) {
      const float u1 = EXT ? U1[i * D + j] : u01(mix32((base + (uint32_t)j) * 0x9e3779b1u + seed));
      m8_r[j] = (int8_t)std::min(127.f, std::max(-127.f, std::floor(m[j] * inv_m + u1)));
      const float code = __builtin_roundevenf(255.f + rs * fast_log2(v[j] * inv_vmax));
      v8_r[j] = v[j] > 0.f ? (uint8_t)std::min(255.f, std::max(0.f, code)) : (uint8_t)0;
    }
    float wmax = 0.f;
    for (int j = 0; j < D; ++j) {
      const float den = std::sqrt(v[j]) / b2s + ep;
      const float upd = std::min(cp, std::max(-cp, m[j] / den));
      w[j] = (float)wq_r[j] * wsr - st * upd;
      wmax = std::max(wmax, std::fabs(w[j]));
    }
    const float sc = std::max(wmax, 1e-30f) / 127.f, inv_sc = 1.f / sc;
    for (int j = 0; j < D; ++j) {
      const float u2 = EXT ? U2[i * D + j] : u01(mix32((base + (uint32_t)j) * 0x85ebca77u + seed2));
      wq_r[j] = (int8_t)std::min(127.f, std::max(-127.f, std::floor(w[j] * inv_sc + u2)));
    }
    MS[r] = s_m; VS[r] = vmax; WS[r] = sc;
  }
}

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512DQ__) && defined(__AVX512VL__)
#include <immintrin.h>
static inline __m512i mix32_v(__m512i x) {
  x = _mm512_xor_si512(x, _mm512_srli_epi32(x, 16));
  x = _mm512_mullo_epi32(x, _mm512_set1_epi32((int)0x85ebca6bu));
  x = _mm512_xor_si512(x, _mm512_srli_epi32(x, 13));
  x = _mm512_mullo_epi32(x, _mm512_set1_epi32((int)0xc2b2ae35u));
  return _mm512_xor_si512(x, _mm512_srli_epi32(x, 16));
}
static inline __m512 u01_v(__m512i x) {
  return _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_srli_epi32(x, 8)), _mm512_set1_ps(1.0f / 16777216.0f));
}
static inline __m512 fast_log2_v(__m512 x) {
  const __m512 e = _mm512_getexp_ps(x);
  const __m512 m = _mm512_getmant_ps(x, _MM_MANT_NORM_1_2, _MM_MANT_SIGN_src);
  const __m512 one = _mm512_set1_ps(1.0f);
  const __m512 t = _mm512_div_ps(_mm512_sub_ps(m, one), _mm512_add_ps(m, one)), t2 = _mm512_mul_ps(t, t);
  __m512 p = _mm512_fmadd_ps(t2, _mm512_set1_ps(0.41219858311113243f), _mm512_set1_ps(0.5770780163555854f));
  p = _mm512_fmadd_ps(t2, p, _mm512_set1_ps(0.9617966939259756f));
  p = _mm512_fmadd_ps(t2, p, _mm512_set1_ps(2.8853900817779268f));
  return _mm512_fmadd_ps(t, p, e);
}
static inline __m512 i8x16_to_ps(const int8_t* p) { return _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)p))); }
static inline void store_q8(int8_t* p, __m512 xfloor) {   // floor(x) already applied; clamp to +-127 and narrow
  __m512i q = _mm512_cvttps_epi32(xfloor);
  q = _mm512_max_epi32(_mm512_min_epi32(q, _mm512_set1_epi32(127)), _mm512_set1_epi32(-127));
  _mm_storeu_si128((__m128i*)p, _mm512_cvtepi32_epi8(q));
}

template <bool EXT>
static void upd_mom8_avx(const int64_t* R, const float* G, int8_t* WQ, float* WS, int8_t* M8, float* MS, uint8_t* V8, float* VS,
                         const float* ST, int64_t n, float b1, float b2, float b2s, float ep, float rs, float cp, uint32_t seed,
                         const float* U1, const float* U2) {
  constexpr int D = 64;
  alignas(64) float lut[256]; lut[0] = 0.f;
  for (int c = 1; c < 256; ++c) lut[c] = std::exp2((float)(c - 255) / rs);
  const __m512 omb1 = _mm512_set1_ps(1.f - b1), omb2 = _mm512_set1_ps(1.f - b2), vb2 = _mm512_set1_ps(b2), vrs = _mm512_set1_ps(rs);
  const __m512 vb2s = _mm512_set1_ps(b2s), vep = _mm512_set1_ps(ep), vcp = _mm512_set1_ps(cp), vncp = _mm512_set1_ps(-cp);
  const __m512 zero = _mm512_setzero_ps(), c255 = _mm512_set1_ps(255.f);
  const __m512i iota = _mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
  const __m512i K1 = _mm512_set1_epi32((int)0x9e3779b1u), K2 = _mm512_set1_epi32((int)0x85ebca77u);
  const __m512i sd1 = _mm512_set1_epi32((int)seed), sd2 = _mm512_set1_epi32((int)(seed ^ 0x9e3779b9u));
  for (int64_t i = 0; i < n; ++i) {
    if (i + HM_PF < n) {
      const int64_t p = R[i + HM_PF];
      __builtin_prefetch(WQ + p * D, 1); __builtin_prefetch(M8 + p * D, 1); __builtin_prefetch(V8 + p * D, 1);
      __builtin_prefetch(MS + p, 1); __builtin_prefetch(VS + p, 1); __builtin_prefetch(WS + p, 1);
    }
    const int64_t r = R[i]; const float* g = G + i * D;
    int8_t* wq_r = WQ + r * D; int8_t* m8_r = M8 + r * D; uint8_t* v8_r = V8 + r * D;
    const __m512 vmsr = _mm512_set1_ps(MS[r]), vvsr = _mm512_set1_ps(VS[r]), vwsr = _mm512_set1_ps(WS[r]), vst = _mm512_set1_ps(ST[i]);
    __m512 m[4], v[4], mmaxv = zero, vmaxv = _mm512_set1_ps(1e-38f);
    for (int k = 0; k < 4; ++k) {
      __m512 mk = _mm512_mul_ps(i8x16_to_ps(m8_r + 16 * k), vmsr);
      const __m512i vc = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(v8_r + 16 * k)));
      __m512 vk = _mm512_mul_ps(_mm512_i32gather_ps(vc, lut, 4), vvsr);
      const __m512 gk = _mm512_loadu_ps(g + 16 * k);
      mk = _mm512_fmadd_ps(_mm512_sub_ps(gk, mk), omb1, mk);
      vk = _mm512_fmadd_ps(_mm512_mul_ps(gk, gk), omb2, _mm512_mul_ps(vk, vb2));
      m[k] = mk; v[k] = vk;
      mmaxv = _mm512_max_ps(mmaxv, _mm512_abs_ps(mk)); vmaxv = _mm512_max_ps(vmaxv, vk);
    }
    const float s_m = std::max(_mm512_reduce_max_ps(mmaxv), 1e-38f) / 127.f, vmax = _mm512_reduce_max_ps(vmaxv);
    const __m512 vinv_m = _mm512_set1_ps(1.f / s_m), vinv_vmax = _mm512_set1_ps(1.f / vmax);
    const uint32_t base = (uint32_t)i * (uint32_t)D;
    for (int k = 0; k < 4; ++k) {
      __m512 u1;
      if (EXT) u1 = _mm512_loadu_ps(U1 + i * D + 16 * k);
      else u1 = u01_v(mix32_v(_mm512_add_epi32(_mm512_mullo_epi32(_mm512_add_epi32(_mm512_set1_epi32((int)(base + 16 * k)), iota), K1), sd1)));
      store_q8(m8_r + 16 * k, _mm512_roundscale_ps(_mm512_fmadd_ps(m[k], vinv_m, u1), _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC));
      __m512 code = _mm512_roundscale_ps(_mm512_fmadd_ps(fast_log2_v(_mm512_mul_ps(v[k], vinv_vmax)), vrs, c255),
                                         _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
      code = _mm512_min_ps(_mm512_max_ps(code, zero), c255);
      const __mmask16 pos = _mm512_cmp_ps_mask(v[k], zero, _CMP_GT_OQ);
      _mm_storeu_si128((__m128i*)(v8_r + 16 * k), _mm512_cvtepi32_epi8(_mm512_maskz_cvttps_epi32(pos, code)));
    }
    __m512 w[4], wmaxv = zero;
    for (int k = 0; k < 4; ++k) {
      const __m512 den = _mm512_add_ps(_mm512_div_ps(_mm512_sqrt_ps(v[k]), vb2s), vep);
      const __m512 upd = _mm512_min_ps(vcp, _mm512_max_ps(vncp, _mm512_div_ps(m[k], den)));
      w[k] = _mm512_fnmadd_ps(vst, upd, _mm512_mul_ps(i8x16_to_ps(wq_r + 16 * k), vwsr));
      wmaxv = _mm512_max_ps(wmaxv, _mm512_abs_ps(w[k]));
    }
    const float sc = std::max(_mm512_reduce_max_ps(wmaxv), 1e-30f) / 127.f;
    const __m512 vinv_sc = _mm512_set1_ps(1.f / sc);
    for (int k = 0; k < 4; ++k) {
      __m512 u2;
      if (EXT) u2 = _mm512_loadu_ps(U2 + i * D + 16 * k);
      else u2 = u01_v(mix32_v(_mm512_add_epi32(_mm512_mullo_epi32(_mm512_add_epi32(_mm512_set1_epi32((int)(base + 16 * k)), iota), K2), sd2)));
      store_q8(wq_r + 16 * k, _mm512_roundscale_ps(_mm512_fmadd_ps(w[k], vinv_sc, u2), _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC));
    }
    MS[r] = s_m; VS[r] = vmax; WS[r] = sc;
  }
}
#define UPD_MOM8_FAST upd_mom8_avx
#else
#define UPD_MOM8_FAST upd_mom8_fast
#endif

void update_mom8_fast(torch::Tensor rows, torch::Tensor grad, torch::Tensor wq, torch::Tensor ws, torch::Tensor m8, torch::Tensor ms,
                      torch::Tensor v8, torch::Tensor vs, torch::Tensor step, int64_t seed, double beta1, double beta2,
                      double bias2_sqrt, double eps, double res, double cap) {
  TORCH_CHECK(grad.size(1) == 64, "update_mom8_fast needs 64-wide rows");
  UPD_MOM8_FAST<false>(rows.data_ptr<int64_t>(), grad.data_ptr<float>(), wq.data_ptr<int8_t>(), ws.data_ptr<float>(),
                       m8.data_ptr<int8_t>(), ms.data_ptr<float>(), v8.data_ptr<uint8_t>(), vs.data_ptr<float>(),
                       step.data_ptr<float>(), rows.size(0), (float)beta1, (float)beta2, (float)bias2_sqrt, (float)eps, (float)res,
                       (float)cap, (uint32_t)seed, nullptr, nullptr);
}

// Same arithmetic with the caller's noise arrays (comparison with a reference in support/check_109.py).
void update_mom8_fast_ext(torch::Tensor rows, torch::Tensor grad, torch::Tensor wq, torch::Tensor ws, torch::Tensor m8, torch::Tensor ms,
                          torch::Tensor v8, torch::Tensor vs, torch::Tensor step, torch::Tensor r1, torch::Tensor r2, double beta1,
                          double beta2, double bias2_sqrt, double eps, double res, double cap) {
  TORCH_CHECK(grad.size(1) == 64, "update_mom8_fast_ext needs 64-wide rows");
  UPD_MOM8_FAST<true>(rows.data_ptr<int64_t>(), grad.data_ptr<float>(), wq.data_ptr<int8_t>(), ws.data_ptr<float>(),
                      m8.data_ptr<int8_t>(), ms.data_ptr<float>(), v8.data_ptr<uint8_t>(), vs.data_ptr<float>(),
                      step.data_ptr<float>(), rows.size(0), (float)beta1, (float)beta2, (float)bias2_sqrt, (float)eps, (float)res,
                      (float)cap, 0u, r1.data_ptr<float>(), r2.data_ptr<float>());
}

// Owner aggregate in one pass: acc[k] = (sum over the contributions pos[ends[k-1] .. ends[k]) of the bf16 gradient rows) / div, in
// contribution order (the order torch.index_add_ adds in, so the fp32 sums are identical). Non-finite entries count as 0 and are
// counted (GRAD_GUARD). Returns the number of non-finite entries.
int64_t aggregate_bf16(torch::Tensor grads, torch::Tensor pos, torch::Tensor ends, torch::Tensor acc, double div) {
  constexpr int D = 64;
  TORCH_CHECK(grads.size(1) == D && acc.size(1) == D, "aggregate_bf16 needs 64-wide rows");
  const uint16_t* G = reinterpret_cast<const uint16_t*>(grads.data_ptr<at::BFloat16>());
  const int64_t* P = pos.data_ptr<int64_t>(); const int64_t* E = ends.data_ptr<int64_t>();
  float* A = acc.data_ptr<float>();
  const int64_t nk = ends.size(0), total = pos.size(0);
  const float dv = (float)div;
  int64_t bad = 0;
  int64_t c = 0;
  for (int64_t k = 0; k < nk; ++k) {
    const int64_t e = E[k];
    alignas(64) float s[D];
    for (int j = 0; j < D; ++j) s[j] = 0.f;
    for (; c < e; ++c) {
      if (c + 8 < total) { const uint16_t* q = G + P[c + 8] * D; __builtin_prefetch(q); __builtin_prefetch(q + 32); }
      const uint16_t* gp = G + P[c] * D;
      uint32_t isbad_sum = 0;
      for (int j = 0; j < D; ++j) {
        uint32_t b = (uint32_t)gp[j] << 16;
        const uint32_t isbad = ((b & 0x7f800000u) == 0x7f800000u) ? 1u : 0u;
        b &= ~(0u - isbad);
        isbad_sum += isbad;
        float x; std::memcpy(&x, &b, 4);
        s[j] += x;
      }
      bad += isbad_sum;
    }
    float* a = A + k * D;
    for (int j = 0; j < D; ++j) a[j] = s[j] / dv;
  }
  return bad;
}

// Group the owner's contributions by key: LSD radix sort (stable, 16-bit digits) of (key, position) pairs, then the unique keys and the
// running end of each key's run. Same result as torch.unique(sorted) + a stable sort of the inverse + cumsum(counts) (the order of the
// positions within a key is the original order), without the multi-pass torch sorts. Returns [uniq, pos_sorted, ends].
std::vector<torch::Tensor> group_keys(torch::Tensor keys, torch::Tensor pos) {
  const int64_t n = keys.size(0);
  const int64_t* K = keys.data_ptr<int64_t>(); const int64_t* P = pos.data_ptr<int64_t>();
  int64_t mx = 0;
  for (int64_t i = 0; i < n; ++i) mx = std::max(mx, K[i]);
  int passes = 1;
  while (passes < 4 && (mx >> (16 * passes)) > 0) ++passes;
  std::vector<int64_t> k0(K, K + n), p0(P, P + n), k1(n), p1(n);
  std::vector<uint32_t> cnt(65536);
  int64_t *ka = k0.data(), *pa = p0.data(), *kb = k1.data(), *pb = p1.data();
  for (int pass = 0; pass < passes; ++pass) {
    const int shift = 16 * pass;
    std::fill(cnt.begin(), cnt.end(), 0u);
    for (int64_t i = 0; i < n; ++i) ++cnt[(ka[i] >> shift) & 0xffff];
    uint32_t run = 0;
    for (int d = 0; d < 65536; ++d) { const uint32_t c = cnt[d]; cnt[d] = run; run += c; }
    for (int64_t i = 0; i < n; ++i) {
      const uint32_t idx = cnt[(ka[i] >> shift) & 0xffff]++;
      kb[idx] = ka[i]; pb[idx] = pa[i];
    }
    std::swap(ka, kb); std::swap(pa, pb);
  }
  int64_t nk = 0;
  for (int64_t i = 0; i < n; ++i) nk += (i == 0 || ka[i] != ka[i - 1]);
  torch::Tensor uniq = torch::empty({nk}, keys.options()), ends = torch::empty({nk}, keys.options());
  torch::Tensor sorted_pos = torch::empty({n}, pos.options());
  int64_t* U = uniq.data_ptr<int64_t>(); int64_t* E = ends.data_ptr<int64_t>(); int64_t* SP = sorted_pos.data_ptr<int64_t>();
  int64_t u = -1;
  for (int64_t i = 0; i < n; ++i) {
    if (i == 0 || ka[i] != ka[i - 1]) { ++u; U[u] = ka[i]; }
    E[u] = i + 1; SP[i] = pa[i];
  }
  return {uniq, sorted_pos, ends};
}

// The kernel's rounding noise, for tests: stream 0 is the weight-moment noise (u1), stream 1 the weight noise (u2).
void noise_u01(torch::Tensor out, int64_t seed, int64_t which) {
  float* o = out.data_ptr<float>(); const int64_t n = out.numel();
  const uint32_t sd = which ? ((uint32_t)seed ^ 0x9e3779b9u) : (uint32_t)seed, K = which ? 0x85ebca77u : 0x9e3779b1u;
  for (int64_t i = 0; i < n; ++i) o[i] = u01(mix32((uint32_t)i * K + sd));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("update_mom8_fast", &update_mom8_fast, py::call_guard<py::gil_scoped_release>());
  m.def("update_mom8_fast_ext", &update_mom8_fast_ext, py::call_guard<py::gil_scoped_release>());
  m.def("aggregate_bf16", &aggregate_bf16, py::call_guard<py::gil_scoped_release>());
  m.def("group_keys", &group_keys, py::call_guard<py::gil_scoped_release>());
  m.def("noise_u01", &noise_u01, py::call_guard<py::gil_scoped_release>());
  m.def("gather_dequant", &gather_dequant, py::call_guard<py::gil_scoped_release>());
}
"""
_NATIVE = None


def _native_ext():
    """(109) The C++ host-table kernels, built once per source hash under HOSTMEM_NATIVE_BUILD_ROOT (default: the attempt's
    TMPDIR) with the extension's file lock serializing the ranks. No fallback: a failed build raises at startup."""
    global _NATIVE
    if _NATIVE is None:
        from torch.utils.cpp_extension import load_inline
        tag = hashlib.sha256(_NATIVE_SRC.encode()).hexdigest()[:12]
        root = Path(HOSTMEM_NATIVE_BUILD_ROOT or os.path.join(tempfile.gettempdir(), "hostmem-native"))
        build = root / f"hostmem109-{tag}"
        build.mkdir(parents=True, exist_ok=True)
        _NATIVE = load_inline(name=f"hostmem109_{tag}", cpp_sources=[_NATIVE_SRC],
                              extra_cflags=["-O3", "-march=native", "-fno-math-errno", "-fno-trapping-math"],
                              build_directory=str(build), verbose=False)
    return _NATIVE


class HostMemory:
'''

EDITS: list[tuple[str, str]] = [
    # settings after the host-memory CPU thread count
    ("HOSTMEM_CPU_THREADS = 1\n", "HOSTMEM_CPU_THREADS = 1\n" + SETTINGS),
    # finalization reserve
    ("# 103: without the output memory the checkpoint is run 92's ~72 GB again, so run 93's 75 s (runs 92 and 93) applies.\n"
     "HOSTMEM_RESERVE_SECONDS = 75.0\n",
     "# 103: without the output memory the checkpoint is run 92's ~72 GB again, so run 93's 75 s (runs 92 and 93) applies.\n"
     "# 109: fp8 tables halve the write (~37.6 GB, ~24 s at 1.6 GB/s) but add rank 0's dequantize-and-convert pass over the 34.4G\n"
     "# table values (16 threads, 4M-row chunks; ~50 s estimated): 120 s until a measured finalization says otherwise.\n"
     "HOSTMEM_RESERVE_SECONDS = 120.0\n"),
    # config field
    ("    hostmem_canon: bool = False   # (97) hashed heads hash canonical token ids (CANON)\n",
     "    hostmem_canon: bool = False   # (97) hashed heads hash canonical token ids (CANON)\n"
     "    hostmem_table_dtype: str = \"bf16\"   # (109) \"fp8\": the hashed scoring tables are float8_e4m3fn (TABLE_SAVE_FP8)\n"),
    # scoring tables in the checkpoint dtype
    ("        n_count = len(config.count_orders)\n"
     "        self.hostmem = nn.ModuleList(\n"
     "            [HostEmbedding(rows, config.hostmem_dim, _weight=torch.zeros(\n"
     "                rows, config.hostmem_dim, dtype=torch.bfloat16, device=_HOSTMEM_BUILD_DEVICE))\n"
     "             for rows in [config.hostmem_rows] * (config.hostmem_heads - n_count) + [COUNT_KEYS] * n_count]\n"
     "            if not HOSTMEM_EXTERNAL else [])\n",
     "        n_count = len(config.count_orders)\n"
     "        # (109) the hashed tables in the checkpoint's dtype (float8_e4m3fn with TABLE_SAVE_FP8; the lookup reads bf16); the\n"
     "        # count heads' tables stay bf16\n"
     "        hashed_dtype = torch.float8_e4m3fn if config.hostmem_table_dtype == \"fp8\" else torch.bfloat16\n"
     "        self.hostmem = nn.ModuleList(\n"
     "            [HostEmbedding(rows, config.hostmem_dim, _weight=torch.zeros(\n"
     "                rows, config.hostmem_dim, dtype=dtype, device=_HOSTMEM_BUILD_DEVICE))\n"
     "             for rows, dtype in [(config.hostmem_rows, hashed_dtype)] * (config.hostmem_heads - n_count)\n"
     "             + [(COUNT_KEYS, torch.bfloat16)] * n_count]\n"
     "            if not HOSTMEM_EXTERNAL else [])\n"),
    # lookup reads bf16
    ("        parts = [table(rows[k]) for k, table in enumerate(self.hostmem[:rows.shape[0]])]\n",
     "        # (109) fp8 tables read as bf16 (exact)\n"
     "        parts = [table(rows[k]).to(torch.bfloat16) for k, table in enumerate(self.hostmem[:rows.shape[0]])]\n"),
    # config builder
    ("        hostmem_canon=CANON and bool(HOSTMEM_HEADS),\n",
     "        hostmem_canon=CANON and bool(HOSTMEM_HEADS),\n"
     "        hostmem_table_dtype=\"fp8\" if TABLE_SAVE_FP8 and HOSTMEM_HEADS else \"bf16\",\n"),
    # the native kernels before the class
    ("\n\nclass HostMemory:\n", "\n" + NATIVE),
    # docstring: the int8 layout
    ("    S = HOSTMEM_SLOTS, cycled by step. Rank r owns rows [r*R//W, (r+1)*R//W) of every head.\n",
     "    S = HOSTMEM_SLOTS, cycled by step. Rank r owns rows [r*R//W, (r+1)*R//W) of every head.\n"
     "    (109) With TABLE_INT8, state.i32 and shadow.bf16 are replaced by wq.i8 [K*R, d] int8 rows, wscale.f32 [K*R] their\n"
     "    scales, m8.i8 / ms.f32 the first moments and their row scales, v8.u8 / vs.f32 the log-coded second moments and their\n"
     "    row maxima; the gathers dequantize the rows, and the owner update decodes, steps and re-encodes them in place.\n"),
    # layout
    ("        # (97) state.i32 (fp32 master + bf16 moments) covers the hashed heads only; OM rows keep bf16 moments in omstate.bf16\n"
     "        # and the bf16 shadow as their master\n"
     "        layout = {\"state.i32\": ((self.om_start, 2 * d_), torch.int32),\n"
     "                  \"shadow.bf16\": ((self.total_rows, d_), torch.bfloat16),\n"
     "                  \"visits.f32\": ((self.total_rows,), torch.float32),     # (93) per-row update count (row optimizer)\n"
     "                  \"grads.bf16\": ((s_, world, e_, d_), torch.bfloat16),\n"
     "                  \"index.i64\": ((s_, world, world + 1 + 2 * e_), torch.int64)}\n",
     "        # (109) TABLE_INT8: int8 rows, row scales and one-byte Adam moments for the hashed heads, on the global row\n"
     "        # optimizer, without count heads or output memory (neither is ported to the int8 layout)\n"
     "        self.int8 = TABLE_INT8\n"
     "        if self.int8 and (HOSTMEM_ROWOPT != \"global\" or self.count_heads or self.n_om):\n"
     "            raise ValueError(\"(109) int8 tables need the global row optimizer, no count heads and no output memory\")\n"
     "        if self.int8:\n"
     "            layout = {\"wq.i8\": ((self.total_rows, d_), torch.int8),\n"
     "                      \"wscale.f32\": ((self.total_rows,), torch.float32),\n"
     "                      \"m8.i8\": ((self.total_rows, d_), torch.int8),\n"
     "                      \"ms.f32\": ((self.total_rows,), torch.float32),\n"
     "                      \"v8.u8\": ((self.total_rows, d_), torch.uint8),\n"
     "                      \"vs.f32\": ((self.total_rows,), torch.float32),\n"
     "                      \"grads.bf16\": ((s_, world, e_, d_), torch.bfloat16),\n"
     "                      \"index.i64\": ((s_, world, world + 1 + 2 * e_), torch.int64)}\n"
     "        else:\n"
     "            # (97) state.i32 (fp32 master + bf16 moments) covers the hashed heads only; OM rows keep bf16 moments in\n"
     "            # omstate.bf16 and the bf16 shadow as their master\n"
     "            layout = {\"state.i32\": ((self.om_start, 2 * d_), torch.int32),\n"
     "                      \"shadow.bf16\": ((self.total_rows, d_), torch.bfloat16),\n"
     "                      \"visits.f32\": ((self.total_rows,), torch.float32),     # (93) per-row update count (row optimizer)\n"
     "                      \"grads.bf16\": ((s_, world, e_, d_), torch.bfloat16),\n"
     "                      \"index.i64\": ((s_, world, world + 1 + 2 * e_), torch.int64)}\n"),
    # maps
    ("        self._state, self._shadow, self._grads = maps[\"state.i32\"], maps[\"shadow.bf16\"], maps[\"grads.bf16\"]\n"
     "        self._visits = maps[\"visits.f32\"]\n",
     "        self._state, self._shadow, self._grads = maps.get(\"state.i32\"), maps.get(\"shadow.bf16\"), maps[\"grads.bf16\"]\n"
     "        self._visits = maps.get(\"visits.f32\")\n"
     "        self._wq, self._ws = maps.get(\"wq.i8\"), maps.get(\"wscale.f32\")   # (109) int8 rows and their scales\n"
     "        self._m8, self._ms, self._v8, self._vs = (maps.get(k) for k in (\"m8.i8\", \"ms.f32\", \"v8.u8\", \"vs.f32\"))\n"),
    # first touch and page mapping
    ("        for k in range(self.n_hashed):   # the sparse count-head regions are touched only where they are used\n"
     "            self._state[k * r_ + lo:k * r_ + hi].zero_()\n"
     "            self._shadow[k * r_ + lo:k * r_ + hi].zero_()\n"
     "            self._visits[k * r_ + lo:k * r_ + hi].zero_()\n"
     "        self._grads[:, rank].zero_()\n"
     "        index[:, rank].zero_()\n"
     "        self._barrier()\n"
     "        for shared in (self._shadow[:self.n_hashed * r_], self._grads, index):\n",
     "        tables = ((self._wq, self._ws, self._m8, self._ms, self._v8, self._vs) if self.int8\n"
     "                  else (self._state, self._shadow, self._visits))\n"
     "        for k in range(self.n_hashed):   # the sparse count-head regions are touched only where they are used\n"
     "            for table in tables:\n"
     "                table[k * r_ + lo:k * r_ + hi].zero_()\n"
     "        self._grads[:, rank].zero_()\n"
     "        index[:, rank].zero_()\n"
     "        self._barrier()\n"
     "        for shared in ((self._wq if self.int8 else self._shadow)[:self.n_hashed * r_], self._grads, index):\n"),
    # the extension
    ("        self._g32 = torch.zeros((4 * c, d_))\n",
     "        self._g32 = torch.zeros((4 * c, d_))\n"
     "        self.native = _native_ext() if self.int8 else None   # (109) the C++ owner update and gather (required)\n"),
    # timing detail
    ("        return {\"jobs\": 0, \"aggregate\": 0.0, \"apply\": 0.0, \"busy_max\": 0.0, \"gathers\": 0, \"gather\": 0.0,\n"
     "                \"wait\": 0.0, \"rows\": 0, \"hits\": None, \"om_use\": None, \"om_claim\": None}\n",
     "        return {\"jobs\": 0, \"aggregate\": 0.0, \"apply\": 0.0, \"busy_max\": 0.0, \"gathers\": 0, \"gather\": 0.0,\n"
     "                \"wait\": 0.0, \"rows\": 0, \"hits\": None, \"om_use\": None, \"om_claim\": None,\n"
     "                # (109, 98's HOST_TIMING) detail sums in seconds: gather side per gather, update side per job\n"
     "                \"g_addr\": 0.0, \"g_read\": 0.0, \"g_h2d\": 0.0, \"push\": 0.0, \"u_part\": 0.0, \"u_barA\": 0.0,\n"
     "                \"u_agg\": 0.0, \"u_waitB\": 0.0, \"u_barB\": 0.0, \"u_apply\": 0.0, \"u_barC\": 0.0}\n"),
    # gather: addressing before the wait
    ("        j, lag = self._published, HOSTMEM_STALENESS + 1\n"
     "        t0 = time.perf_counter()\n"
     "        with self._cond:\n",
     "        j, lag = self._published, HOSTMEM_STALENESS + 1\n"
     "        tp = time.perf_counter()\n"
     "        # (109, from 98) pure addressing first (tokens and fixed constants only), overlapping the wait for update j-1-L\n"
     "        keys = hostmem_rows(cpu_inputs, self.spec, self.prime, self.rows, self.canon)\n"
     "        t0 = time.perf_counter()\n"
     "        with self._cond:\n"),
    ("        t1 = time.perf_counter()\n"
     "        keys = hostmem_rows(cpu_inputs, self.spec, self.prime, self.rows, self.canon)\n"
     "        if self.count_heads:\n",
     "        t1 = time.perf_counter()\n"
     "        if self.count_heads:\n"),
    # gather: the read
    ("        keys = keys.add_(self._head_offsets).view(-1)\n"
     "        torch.index_select(self._shadow, 0, keys, out=self._host_rows)\n",
     "        keys = keys.add_(self._head_offsets).view(-1)\n"
     "        t_addr = time.perf_counter()\n"
     "        if self.int8:   # (109) C++: the int8 rows times their scales, rounded to bf16, into the exchange buffer\n"
     "            self.native.gather_dequant(keys, self._wq, self._ws, self._host_rows)\n"
     "        else:\n"
     "            torch.index_select(self._shadow, 0, keys, out=self._host_rows)\n"),
    # gather: early snapshot and timers
    ("        self.mem = self._mems[j % 2]\n"
     "        self.mem.copy_(self._host_rows.view(self.mem.shape))\n"
     "        self._pending.append(keys if excluded is None else (keys, excluded))\n"
     "        with self._cond:\n"
     "            self._gathered = j\n"
     "            self._cond.notify_all()\n"
     "        self._published += 1\n"
     "        st = self._stats\n"
     "        st[\"gathers\"] += 1\n"
     "        st[\"wait\"] += t1 - t0\n"
     "        st[\"gather\"] += time.perf_counter() - t1\n"
     "        return self.mem\n",
     "        t_read = time.perf_counter()\n"
     "        # (109, 98's EARLY_SNAPSHOT) batch j's table reads are complete (its rows sit in the private buffer _host_rows,\n"
     "        # which only the next gather on this thread rewrites): update j-L may start while the host-to-device copy below\n"
     "        # waits for queued device work\n"
     "        with self._cond:\n"
     "            self._gathered = j\n"
     "            self._cond.notify_all()\n"
     "        self.mem = self._mems[j % 2]\n"
     "        self.mem.copy_(self._host_rows.view(self.mem.shape))\n"
     "        self._pending.append(keys if excluded is None else (keys, excluded))\n"
     "        self._published += 1\n"
     "        t_h2d = time.perf_counter()\n"
     "        st = self._stats\n"
     "        st[\"gathers\"] += 1\n"
     "        st[\"wait\"] += t1 - t0\n"
     "        st[\"gather\"] += t_h2d - t1\n"
     "        st[\"g_addr\"] += (t_addr - t1) + (t0 - tp)\n"
     "        st[\"g_read\"] += t_read - t_addr\n"
     "        st[\"g_h2d\"] += t_h2d - t_read\n"
     "        return self.mem\n"),
    # push timer
    ("            raise RuntimeError(\"host-memory push needs the rows of batches step and step+1\")\n"
     "        target = self._grads[step % HOSTMEM_SLOTS, self.rank]\n",
     "            raise RuntimeError(\"host-memory push needs the rows of batches step and step+1\")\n"
     "        t0 = time.perf_counter()\n"
     "        target = self._grads[step % HOSTMEM_SLOTS, self.rank]\n"),
    ("        leaf.grad = None\n"
     "        self._jobs.put((step, self._pending.popleft(), float(lrm)))\n",
     "        leaf.grad = None\n"
     "        self._jobs.put((step, self._pending.popleft(), float(lrm)))\n"
     "        self._stats[\"push\"] += time.perf_counter() - t0\n"),
    # report detail
    ("                     f\" claim {'/'.join(f'{h:.4f}' for h in (st['om_claim'] / gathers).tolist())}\")\n"
     "        self._stats = self._fresh_stats()\n"
     "        return line\n",
     "                     f\" claim {'/'.join(f'{h:.4f}' for h in (st['om_claim'] / gathers).tolist())}\")\n"
     "        # (109, 98's HOST_TIMING) where the host time goes, ms per gather / per update job (rank 0)\n"
     "        g = {k: 1e3 * st[k] / gathers for k in (\"g_addr\", \"g_read\", \"g_h2d\", \"push\")}\n"
     "        u = {k: 1e3 * st[k] / jobs for k in (\"u_part\", \"u_barA\", \"u_agg\", \"u_waitB\", \"u_barB\", \"u_apply\", \"u_barC\")}\n"
     "        line += (f\" | detail gather: addr {g['g_addr']:.1f} read {g['g_read']:.1f} h2d {g['g_h2d']:.1f} push \"\n"
     "                 f\"{g['push']:.1f}; update: part {u['u_part']:.1f} barA {u['u_barA']:.1f} agg {u['u_agg']:.1f} \"\n"
     "                 f\"waitB {u['u_waitB']:.1f} barB {u['u_barB']:.1f} apply {u['u_apply']:.1f} barC {u['u_barC']:.1f}\")\n"
     "        self._stats = self._fresh_stats()\n"
     "        return line\n"),
    # export through _table
    ("            tables = {f\"hostmem.{k}.weight\": self._shadow[k * self.rows:(k + 1) * self.rows].clone()\n"
     "                      for k in range(self.n_hashed)}\n",
     "            tables = {f\"hostmem.{k}.weight\": self._table(k * self.rows, self.rows) for k in range(self.n_hashed)}\n"),
    ("    def compact_counts(self) -> dict:\n",
     "    def _table(self, off: int, rows: int) -> torch.Tensor:\n"
     "        \"\"\"(109, from 98) Rows [off, off + rows) of the hashed tables in the checkpoint dtype: bf16, or float8_e4m3fn with\n"
     "        TABLE_SAVE_FP8 (clamped to its +-448 range), converted in 4M-row chunks (dequantized first when int8).\"\"\"\n"
     "        dtype = torch.float8_e4m3fn if TABLE_SAVE_FP8 else torch.bfloat16\n"
     "        if not self.int8 and dtype == torch.bfloat16:\n"
     "            return self._shadow[off:off + rows].clone()\n"
     "        out = torch.empty((rows, self.dim), dtype=dtype)\n"
     "        for i in range(0, rows, 1 << 22):\n"
     "            j = min(rows, i + (1 << 22))\n"
     "            src = (self._wq[off + i:off + j].float().mul_(self._ws[off + i:off + j].unsqueeze(1)) if self.int8\n"
     "                   else self._shadow[off + i:off + j].float())\n"
     "            out[i:j] = src.clamp_(-448.0, 448.0)\n"
     "        return out\n"
     "\n"
     "    def compact_counts(self) -> dict:\n"),
    # close
    ("        self._tags = self._omstate = self.seen = None\n",
     "        self._tags = self._omstate = self.seen = None\n"
     "        self._wq = self._ws = self._m8 = self._ms = self._v8 = self._vs = None\n"),
    # update: barrier A timers, native grouping and aggregation
    ("        torch.add(order, r * e_, out=self._pos[p, r])\n"
     "        self._barrier()                                                   # A: every slot p is written\n",
     "        torch.add(order, r * e_, out=self._pos[p, r])\n"
     "        ta0 = time.perf_counter()\n"
     "        self._barrier()                                                   # A: every slot p is written\n"
     "        ta1 = time.perf_counter()\n"),
    ("        uniq, inv, counts = torch.unique(keys_all, sorted=True, return_inverse=True, return_counts=True)\n"
     "        perm = torch.sort(inv, stable=True).indices\n"
     "        inv, pos = inv[perm], pos_all[perm]\n"
     "        ends = torch.cumsum(counts, 0).tolist()\n"
     "        n_keys, c = uniq.numel(), HOSTMEM_CHUNK\n"
     "        if n_keys > self._acc.shape[0]:\n"
     "            self._acc = torch.zeros((n_keys, d_))\n"
     "        grads = self._grads[p].view(w_ * e_, d_)\n"
     "        for u0 in range(0, n_keys, c):\n",
     "        native = self.native is not None\n"
     "        if native:   # (109, from 100) radix grouping in C++: the same uniq, position order and run ends as below\n"
     "            uniq, pos, ends_t = self.native.group_keys(keys_all.contiguous(), pos_all.contiguous())\n"
     "        else:\n"
     "            uniq, inv, counts = torch.unique(keys_all, sorted=True, return_inverse=True, return_counts=True)\n"
     "            perm = torch.sort(inv, stable=True).indices\n"
     "            inv, pos = inv[perm], pos_all[perm]\n"
     "            ends = torch.cumsum(counts, 0).tolist()\n"
     "        n_keys, c = uniq.numel(), HOSTMEM_CHUNK\n"
     "        if n_keys > self._acc.shape[0]:\n"
     "            self._acc = torch.zeros((n_keys, d_))\n"
     "        grads = self._grads[p].view(w_ * e_, d_)\n"
     "        if native:   # (109, from 100) one pass over the bf16 gradient rows in index_add_'s order (non-finite entries as 0)\n"
     "            bad = int(self.native.aggregate_bf16(grads, pos, ends_t, self._acc, float(w_)))\n"
     "            if GRAD_GUARD and bad:\n"
     "                _GUARD_BAD[\"hostmem\"] = int(_GUARD_BAD.get(\"hostmem\", 0)) + bad\n"
     "        for u0 in range(0, 0 if native else n_keys, c):\n"),
    # update: barrier B timer
    ("            while self._gathered < step + HOSTMEM_STALENESS and not self._final:\n"
     "                self._cond.wait()\n"
     "        self._barrier()                                                   # B\n",
     "            while self._gathered < step + HOSTMEM_STALENESS and not self._final:\n"
     "                self._cond.wait()\n"
     "        tb0 = time.perf_counter()\n"
     "        self._barrier()                                                   # B\n"),
    # update: the int8 apply
    ("        om_split = int(torch.searchsorted(uniq, self.om_start)) if self.n_om else n_keys\n"
     "        state = self._state\n"
     "        for u0 in range(0, om_split, c):\n",
     "        om_split = int(torch.searchsorted(uniq, self.om_start)) if self.n_om else n_keys\n"
     "        if self.int8 and n_keys:   # (109, from 100's HOST_FAST) one C++ pass: decode, global-clock Adam, re-encode\n"
     "            seed = (TABLE_NOISE_SEED * 1_000_003 + self.rank * 100_003 + self.updates) & 0xFFFFFFFF\n"
     "            self.native.update_mom8_fast(uniq, self._acc[:n_keys], self._wq, self._ws, self._m8, self._ms, self._v8,\n"
     "                                         self._vs, torch.full((n_keys,), step_size, dtype=torch.float32), seed, beta1,\n"
     "                                         beta2, bias2_sqrt, HOSTMEM_EPS, MOM8_V_RES, MOM8_STEP_CAP)\n"
     "        state = self._state\n"
     "        for u0 in range(0, 0 if self.int8 else om_split, c):\n"),
    # update: barrier C timer and the detail sums
    ("        # (5) Every owner is done: update `step` is globally complete.\n"
     "        self._barrier()                                                   # C\n"
     "        t3 = time.perf_counter()\n"
     "        st = self._stats\n",
     "        # (5) Every owner is done: update `step` is globally complete.\n"
     "        tc0 = time.perf_counter()\n"
     "        self._barrier()                                                   # C\n"
     "        t3 = time.perf_counter()\n"
     "        st = self._stats\n"
     "        for k_, v_ in ((\"u_part\", ta0 - t0), (\"u_barA\", ta1 - ta0), (\"u_agg\", t1 - ta1), (\"u_waitB\", tb0 - t1),\n"
     "                       (\"u_barB\", t2 - tb0), (\"u_apply\", tc0 - t2), (\"u_barC\", t3 - tc0)):\n"
     "            st[k_] += v_\n"),
]


def main() -> int:
    src = PARENT.read_text()
    assert hashlib.sha256(src.encode()).hexdigest().startswith(PARENT_SHA), "unexpected parent source"
    out = src
    for i, (old, new) in enumerate(EDITS):
        n = out.count(old)
        assert n == 1, f"edit {i}: anchor found {n} times: {old[:80]!r}"
        out = out.replace(old, new)
    (RUN / "train.py").write_text(out)
    print(f"{len(EDITS)} edits; train.py {hashlib.sha256(out.encode()).hexdigest()} ({out.count(chr(10))} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
