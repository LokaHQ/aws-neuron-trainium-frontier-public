#include <torch/extension.h>

#include <torch/extension.h>
#include <cmath>
#include <algorithm>
#include <cstring>
#include <c10/util/Float8_e4m3fn.h>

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


// ---- (hm8) the fp8 e4m3 grid of the int8 tables ------------------------------------------------------------------------
// e4m3fn round-to-nearest-even of y (|y| <= 240 or NaN), returned as the decoded float: the same arithmetic as c10's
// fp8e4m3fn_from_fp32_value (normals: 3 mantissa bits RNE; |y| < 2**-6: the 2**-9 subnormal grid via + 2**14 - 2**14),
// branch-free so the loops vectorize. NaN passes through.
static inline float hm8_e4m3_round(float y) {
  uint32_t b; std::memcpy(&b, &y, 4);
  const uint32_t sign = b & 0x80000000u, a = b & 0x7fffffffu;
  float af; std::memcpy(&af, &a, 4);
  const float sub = (af + 16384.0f) - 16384.0f;
  uint32_t sb; std::memcpy(&sb, &sub, 4);
  const uint32_t nb = (a + 0x7ffffu + ((a >> 20) & 1u)) & 0xfff00000u;
  uint32_t rb = (a < (121u << 23)) ? sb : nb;
  rb = (a > 0x7f800000u) ? a : rb;
  rb |= sign;
  float r; std::memcpy(&r, &rb, 4); return r;
}
static inline float hm8_clamp240(float y) { return y > 240.f ? 240.f : (y < -240.f ? -240.f : y); }   // NaN passes

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512DQ__) && defined(__AVX512VL__)
// AVX-512 form of one 64-value row: the same float operations as the scalar loop; the result (at most 4 significant bits
// times 2**E) is exact in bf16, so its bf16 bits are the float's top half (NaN -> 0x7FC0 as at::BFloat16 writes it).
static inline void hm8_row_e4m3_avx(const int8_t* q, float s, float fi, float fs, uint16_t* o) {
  const __m512 vs = _mm512_set1_ps(s), vfi = _mm512_set1_ps(fi), vfs = _mm512_set1_ps(fs);
  const __m512 v240 = _mm512_set1_ps(240.f), vm240 = _mm512_set1_ps(-240.f), c14 = _mm512_set1_ps(16384.f);
  const __m512i msign = _mm512_set1_epi32((int)0x80000000u), mabs = _mm512_set1_epi32(0x7fffffff);
  const __m512i rnd = _mm512_set1_epi32(0x7ffff), one = _mm512_set1_epi32(1), mtop = _mm512_set1_epi32((int)0xfff00000u);
  const __m512i subl = _mm512_set1_epi32(121 << 23), infb = _mm512_set1_epi32(0x7f800000), qnan = _mm512_set1_epi32(0x7fc00000);
  for (int k = 0; k < 4; ++k) {
    __m512 x = _mm512_mul_ps(_mm512_mul_ps(i8x16_to_ps(q + 16 * k), vs), vfi);
    x = _mm512_mask_mov_ps(x, _mm512_cmp_ps_mask(x, v240, _CMP_GT_OQ), v240);
    x = _mm512_mask_mov_ps(x, _mm512_cmp_ps_mask(x, vm240, _CMP_LT_OQ), vm240);
    const __m512i b = _mm512_castps_si512(x);
    const __m512i sign = _mm512_and_si512(b, msign), a = _mm512_and_si512(b, mabs);
    const __m512 sub = _mm512_sub_ps(_mm512_add_ps(_mm512_castsi512_ps(a), c14), c14);
    const __m512i nb = _mm512_and_si512(_mm512_add_epi32(_mm512_add_epi32(a, rnd), _mm512_and_si512(_mm512_srli_epi32(a, 20), one)), mtop);
    __m512i rb = _mm512_mask_mov_epi32(nb, _mm512_cmplt_epu32_mask(a, subl), _mm512_castps_si512(sub));
    rb = _mm512_mask_mov_epi32(rb, _mm512_cmpgt_epu32_mask(a, infb), a);
    rb = _mm512_or_si512(rb, sign);
    const __m512 r = _mm512_mul_ps(_mm512_castsi512_ps(rb), vfs);
    __m512i rbits = _mm512_castps_si512(r);
    rbits = _mm512_mask_mov_epi32(rbits, _mm512_cmp_ps_mask(r, r, _CMP_UNORD_Q), qnan);
    _mm256_storeu_si256((__m256i*)(o + 16 * k), _mm512_cvtepi32_epi16(_mm512_srli_epi32(rbits, 16)));
  }
}
#define HM8_AVX 1
#endif

// Gather of the int8 rows as bf16(e4m3(clamp(q * s * 2**-E, +-240)) * 2**E): the values the fp8 export decodes to.
void gather_e4m3(torch::Tensor keys, torch::Tensor wq, torch::Tensor ws, torch::Tensor out, double inv, double scale) {
  const int64_t n = keys.size(0), d = wq.size(1);
  const int64_t* K = keys.data_ptr<int64_t>(); const int8_t* WQ = wq.data_ptr<int8_t>(); const float* WS = ws.data_ptr<float>();
  at::BFloat16* O = out.data_ptr<at::BFloat16>();
  const float fi = (float)inv, fs = (float)scale;
#ifdef HM8_AVX
  if (d == 64) {
    for (int64_t i = 0; i < n; ++i) {
      if (i + 2 * HM_PF < n) { const int64_t p = K[i + 2 * HM_PF]; __builtin_prefetch(WQ + p * d, 0); __builtin_prefetch(WS + p, 0); }
      const int64_t r = K[i];
      hm8_row_e4m3_avx(WQ + r * d, WS[r], fi, fs, reinterpret_cast<uint16_t*>(O + i * d));
    }
    return;
  }
#endif
  for (int64_t i = 0; i < n; ++i) {
    if (i + 2 * HM_PF < n) { const int64_t p = K[i + 2 * HM_PF]; __builtin_prefetch(WQ + p * d, 0); __builtin_prefetch(WS + p, 0); }
    const int64_t r = K[i]; const int8_t* q = WQ + r * d; const float s = WS[r]; at::BFloat16* o = O + i * d;
    for (int64_t j = 0; j < d; ++j) o[j] = (at::BFloat16)(hm8_e4m3_round(hm8_clamp240(((float)q[j] * s) * fi)) * fs);
  }
}

// (150 speed2) R150_H2D_CODES: gather_e4m3's rows as one-byte e4m3fn codes: the same bf16 values, mapped through lut16
// (bf16 bits -> code byte of value * 2**-E, exact for every value the gather produces).
void gather_e4m3_codes(torch::Tensor keys, torch::Tensor wq, torch::Tensor ws, torch::Tensor lut16, torch::Tensor out,
                       double inv, double scale) {
  const int64_t n = keys.size(0), d = wq.size(1);
  const int64_t* K = keys.data_ptr<int64_t>(); const int8_t* WQ = wq.data_ptr<int8_t>(); const float* WS = ws.data_ptr<float>();
  const uint8_t* L = lut16.data_ptr<uint8_t>(); uint8_t* O = out.data_ptr<uint8_t>();
  const float fi = (float)inv, fs = (float)scale;
  std::vector<uint16_t> tmp(d);
  for (int64_t i = 0; i < n; ++i) {
    if (i + 2 * HM_PF < n) { const int64_t p = K[i + 2 * HM_PF]; __builtin_prefetch(WQ + p * d, 0); __builtin_prefetch(WS + p, 0); }
    const int64_t r = K[i]; const int8_t* q = WQ + r * d; const float s = WS[r]; uint8_t* o = O + i * d;
#ifdef HM8_AVX
    if (d == 64) {
      hm8_row_e4m3_avx(q, s, fi, fs, tmp.data());
      for (int64_t j = 0; j < d; ++j) o[j] = L[tmp[j]];
      continue;
    }
#endif
    for (int64_t j = 0; j < d; ++j) {
      const at::BFloat16 v = (at::BFloat16)(hm8_e4m3_round(hm8_clamp240(((float)q[j] * s) * fi)) * fs);
      o[j] = L[v.x];
    }
  }
}

// The portable loop of gather_e4m3 (tests compare it with the AVX-512 path).
void gather_e4m3_scalar(torch::Tensor keys, torch::Tensor wq, torch::Tensor ws, torch::Tensor out, double inv, double scale) {
  const int64_t n = keys.size(0), d = wq.size(1);
  const int64_t* K = keys.data_ptr<int64_t>(); const int8_t* WQ = wq.data_ptr<int8_t>(); const float* WS = ws.data_ptr<float>();
  at::BFloat16* O = out.data_ptr<at::BFloat16>();
  const float fi = (float)inv, fs = (float)scale;
  for (int64_t i = 0; i < n; ++i) {
    const int64_t r = K[i]; const int8_t* q = WQ + r * d; const float s = WS[r]; at::BFloat16* o = O + i * d;
    for (int64_t j = 0; j < d; ++j) o[j] = (at::BFloat16)(hm8_e4m3_round(hm8_clamp240(((float)q[j] * s) * fi)) * fs);
  }
}

// In-place encode of rows [lo, hi): wq's int8 values become the e4m3fn codes of clamp(q * s * 2**-E, +-240) (c10's
// conversion of the already-rounded value, which is exact). Returns the number of values beyond +-240 (saturated).
int64_t encode_e4m3_rows(torch::Tensor wq, torch::Tensor ws, int64_t lo, int64_t hi, double inv) {
  const int64_t d = wq.size(1);
  int8_t* WQ = wq.data_ptr<int8_t>(); const float* WS = ws.data_ptr<float>();
  const float fi = (float)inv;
  int64_t sat = 0;
  for (int64_t r = lo; r < hi; ++r) {
    int8_t* q = WQ + r * d; const float s = WS[r];
    for (int64_t j = 0; j < d; ++j) {
      const float y = ((float)q[j] * s) * fi;
      sat += (y > 240.f || y < -240.f);
      const c10::Float8_e4m3fn code(hm8_e4m3_round(hm8_clamp240(y)));
      q[j] = (int8_t)code.x;
    }
  }
  return sat;
}

// Self-test: hm8_e4m3_round(y) against c10's encode-then-decode for every float bit pattern with |y| <= 240 (both signs).
// Returns the number of mismatching bit patterns (0 expected).
int64_t e4m3_selftest() {
  int64_t bad = 0;
  const uint32_t top = 0x43700000u;   // 240.0f
  for (uint32_t a = 0; a <= top; ++a) {
    for (uint32_t sgn = 0; sgn < 2; ++sgn) {
      const uint32_t b = a | (sgn << 31);
      float y; std::memcpy(&y, &b, 4);
      const float mine = hm8_e4m3_round(y);
      const float ref = (float)c10::Float8_e4m3fn(y);
      uint32_t mb, rb; std::memcpy(&mb, &mine, 4); std::memcpy(&rb, &ref, 4);
      bad += (mb != rb);
    }
  }
  return bad;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("update_mom8_fast", &update_mom8_fast, py::call_guard<py::gil_scoped_release>());
  m.def("update_mom8_fast_ext", &update_mom8_fast_ext, py::call_guard<py::gil_scoped_release>());
  m.def("aggregate_bf16", &aggregate_bf16, py::call_guard<py::gil_scoped_release>());
  m.def("group_keys", &group_keys, py::call_guard<py::gil_scoped_release>());
  m.def("noise_u01", &noise_u01, py::call_guard<py::gil_scoped_release>());
  m.def("gather_dequant", &gather_dequant, py::call_guard<py::gil_scoped_release>());
  m.def("gather_e4m3", &gather_e4m3, py::call_guard<py::gil_scoped_release>());
  m.def("gather_e4m3_scalar", &gather_e4m3_scalar, py::call_guard<py::gil_scoped_release>());
  m.def("gather_e4m3_codes", &gather_e4m3_codes, py::call_guard<py::gil_scoped_release>());
  m.def("encode_e4m3_rows", &encode_e4m3_rows, py::call_guard<py::gil_scoped_release>());
  m.def("e4m3_selftest", &e4m3_selftest, py::call_guard<py::gil_scoped_release>());
}
