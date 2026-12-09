"""119 hm8: one-byte host tables for 2-4x table size on train_fp8n.py (06efdf34). Writes train_hm8.py.

Every change sits behind a new switch that defaults off; unset, every changed line takes train_fp8n's branch (CPU check:
test_hm8.py, bitwise off-identity). Anchors are local to HostMemory, the fp8host settings block and one line after
hostmem.drain() in main, so the patch can stack with other train_fp8n patches (e.g. xolt2) that leave those lines alone.

Switches (read after the package freeze anchor, next to the fp8host switches):
  R119_HOSTMEM_INT8=1        (needs R119_HOSTMEM_FP8=1, refuses FP8_H2D / count heads / output memory / row optimizers)
                             run 109's one-byte training state for the hashed heads: int8 rows with an fp32 absmax row scale
                             (the master, stochastic rounding), int8 first moment with a row scale, 8-bit log second moment with
                             a row max (3.19 B/param instead of fp8h's 11); run 109's C++ kernels (group_keys, aggregate_bf16,
                             update_mom8_fast; same global-clock Adam, betas, eps, lr, cooldown; noise seed 97*1,000,003 +
                             r*100,003 + u). The gathers read e4m3(q*s*2**-E)*2**E through a C++ gather_e4m3 (the fp8 grid of
                             fp8h: training reads exactly the values scoring reads). After the drain every owner re-encodes its
                             rows in place into fp8 e4m3 codes (encode_fp8, collective, charged), and the export is one
                             file-backed view per head of those codes: no clone, final.pt identical in layout to fp8h's.
  R119_HOSTMEM_PRIVATE_MOM=1 the owner-only state lives in per-rank private anonymous memory (MAP_PRIVATE|MAP_NORESERVE,
                             MADV_HUGEPAGE; full-size virtual, only the owned rows are touched) instead of /dev/shm: the int8
                             moments m8/ms/v8/vs (with INT8), or state.i32 (fp32 master + bf16 moments, without INT8). /dev/shm
                             then holds only what other ranks read (int8 rows + scales, or the bf16 shadow + fp8 mirror).
                             Bitwise the same tables as the shared layout.
  R119_HOSTMEM_NOCLONE=1     (fp8h path without INT8) export the fp8 mirror as file-backed per-head views instead of clones.
  R119_HOSTMEM_NHEADS=N      8..24 hashed heads: heads 8.. take run 111's extra orders 5,5,2,2,3,3,3,3,4,4,4,4,5,5,6,6 (through
                             R119_HOSTMEM_EXTRA_ORDERS, which it sets; giving both is refused). 12 -> +5,5,2,2; 16 -> +..,3,3,3,3.
                             DEVICE-UNTESTED widths on the d22 lineage (the memory vector is padded to n_embd as before).
  R119_HOSTMEM_ROWS_MULT     with INT8 the bound rises from 4 to 8 (8 = 2**29 rows per head); above 4 without INT8 refused.
  R119_HOSTMEM_RESERVE_RULE=runner  (implied by INT8) finalization reserve = max(75, 1.25 * checkpoint GB / 0.85 + 30) s
                             (organizer disk ~0.85 GB/s, run 80); R119_HOSTMEM_RESERVE=<s> still overrides it.
  R119_HOSTMEM_MEMLOG=1      each hostmem report line (rank 0) appends MemAvailable, Shmem, AnonPages, /dev/shm used and RSS.
Usage: python3 patch_hm8.py [SRC] [DST]   (prints the output's sha256)
"""
from __future__ import annotations

import hashlib
import importlib.util
import py_compile
import sys
from pathlib import Path

TASKMIX = Path("/mnt/frontier-data/autodata-analysis/taskmix")
RUNS = Path("/home/ubuntu/aws-neuron-trainium-frontier/autoresearch/runs")
BASE_SHA = "06efdf34"
PORT109, PORT109_SHA = RUNS / "109-onebyte-103/support/port109.py", "3ed07d50"


def _load(path: Path, sha: str):
    assert hashlib.sha256(path.read_bytes()).hexdigest().startswith(sha), f"unexpected {path}"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------------------------------------------- settings
SETTINGS = '''HOSTMEM_EXTRA_SEED = 1198
# (hm8) one-byte host tables, private owner state, head count, reserve rule, memory log (patch_hm8.py; all off by default)
HOSTMEM_INT8 = os.environ.get("R119_HOSTMEM_INT8", "0") == "1"
HOSTMEM_PRIVATE_MOM = os.environ.get("R119_HOSTMEM_PRIVATE_MOM", "0") == "1"
HOSTMEM_NOCLONE = os.environ.get("R119_HOSTMEM_NOCLONE", "0") == "1"
HOSTMEM_NHEADS = int(os.environ.get("R119_HOSTMEM_NHEADS", "0") or 0)
HOSTMEM_RESERVE_RULE = os.environ.get("R119_HOSTMEM_RESERVE_RULE", "runner" if HOSTMEM_INT8 else "").strip().lower()
HOSTMEM_MEMLOG = os.environ.get("R119_HOSTMEM_MEMLOG", "0") == "1"
# (hm8, run 109) one-byte state constants: v code k >= 1 means vmax * 2**((k - 255) / MOM8_V_RES); |m / den| capped at
# MOM8_STEP_CAP; rounding-noise seed of update u on rank r: TABLE_NOISE_SEED * 1,000,003 + r * 100,003 + u
MOM8_V_RES = 254.0 / 64.0
MOM8_STEP_CAP = 5.0
TABLE_NOISE_SEED = 97
HOSTMEM_NATIVE_BUILD_ROOT = os.environ.get("HOSTMEM_NATIVE_BUILD_ROOT", "")
# (hm8) run 111's extra head orders (heads 8-23 of its 24)
_HM8_EXTRA_ORDERS = (5, 5, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 6, 6)
if HOSTMEM_INT8 and (not HOSTMEM_FP8 or HOSTMEM_FP8_H2D):
    raise ValueError("(hm8) R119_HOSTMEM_INT8 needs R119_HOSTMEM_FP8=1 and refuses R119_HOSTMEM_FP8_H2D")
if HOSTMEM_RESERVE_RULE not in ("", "runner"):
    raise ValueError(f"(hm8) unknown R119_HOSTMEM_RESERVE_RULE {HOSTMEM_RESERVE_RULE!r}")
if HOSTMEM_NHEADS:
    if not 8 <= HOSTMEM_NHEADS <= 8 + len(_HM8_EXTRA_ORDERS) or len(HOSTMEM_HEADS) != 8:
        raise ValueError(f"(hm8) R119_HOSTMEM_NHEADS={HOSTMEM_NHEADS}: 8..24 on the 8-head base")
    if HOSTMEM_EXTRA_ORDERS:
        raise ValueError("(hm8) give R119_HOSTMEM_NHEADS or R119_HOSTMEM_EXTRA_ORDERS, not both")
    HOSTMEM_EXTRA_ORDERS = _HM8_EXTRA_ORDERS[:HOSTMEM_NHEADS - 8]
if HOSTMEM_ROWS_MULT > 4.0 and not HOSTMEM_INT8:
    raise ValueError("(hm8) R119_HOSTMEM_ROWS_MULT above 4 needs R119_HOSTMEM_INT8=1 (11 B/param would not fit)")
'''

ROWS_BOUND = ("    if not 0.0625 <= HOSTMEM_ROWS_MULT <= 4.0:\n",
              "    if not 0.0625 <= HOSTMEM_ROWS_MULT <= (8.0 if HOSTMEM_INT8 else 4.0):   # (hm8) 8 with the int8 tables\n")

RESERVE_OLD = "                                    or 75.0 * max(1.0, _fp8h_table_bytes / (8 * (1 << 26) * 64 * 2)))\n"
RESERVE_NEW = RESERVE_OLD + '''if HOSTMEM_RESERVE_RULE == "runner" and not os.environ.get("R119_HOSTMEM_RESERVE"):
    # (hm8) the organizers' disk wrote run 80's 278 GB at ~0.85 GB/s: 1.25 x the checkpoint's write time plus 30 s for the
    # drain, the in-place fp8 encode and the EMA finalization (75 s floor)
    _hm8_ckpt_gb = (len(HOSTMEM_HEADS) * HOSTMEM_ROWS * HOSTMEM_DIM * (1 if HOSTMEM_FP8 else 2) + (2 << 30)) / 1e9
    HOSTMEM_RESERVE_SECONDS = max(75.0, 1.25 * _hm8_ckpt_gb / 0.85 + 30.0)
'''

# ---------------------------------------------------------------------------------------------------------------- C++
EXTRA_CPP = r'''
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
'''

EXTRA_DEFS = '''  m.def("gather_e4m3", &gather_e4m3, py::call_guard<py::gil_scoped_release>());
  m.def("gather_e4m3_scalar", &gather_e4m3_scalar, py::call_guard<py::gil_scoped_release>());
  m.def("encode_e4m3_rows", &encode_e4m3_rows, py::call_guard<py::gil_scoped_release>());
  m.def("e4m3_selftest", &e4m3_selftest, py::call_guard<py::gil_scoped_release>());
'''


def native_block(port) -> str:
    """Run 109's NATIVE block (the C++ source and _native_ext) with hm8's kernels added and its own build name."""
    block = port.NATIVE
    assert block.count('m.def("gather_dequant", &gather_dequant, py::call_guard<py::gil_scoped_release>());\n') == 1
    block = block.replace('m.def("gather_dequant", &gather_dequant, py::call_guard<py::gil_scoped_release>());\n',
                          'm.def("gather_dequant", &gather_dequant, py::call_guard<py::gil_scoped_release>());\n' + EXTRA_DEFS)
    assert block.count("PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {") == 1
    block = block.replace("PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {", EXTRA_CPP + "\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {")
    assert block.count("#include <cstring>\n") == 1
    block = block.replace("#include <cstring>\n", "#include <cstring>\n#include <c10/util/Float8_e4m3fn.h>\n")
    for old, new in (("(109) C++ kernels of the int8 host tables", "(hm8, from 109) C++ kernels of the int8 host tables"),
                     ('build = root / f"hostmem109-{tag}"', 'build = root / f"hostmemhm8-{tag}"'),
                     ('_NATIVE = load_inline(name=f"hostmem109_{tag}"', '_NATIVE = load_inline(name=f"hostmemhm8_{tag}"')):
        assert block.count(old) == 1, old
        block = block.replace(old, new)
    # ninja from the interpreter's environment when it is not on PATH (load_inline needs it)
    old = "        from torch.utils.cpp_extension import load_inline\n"
    assert block.count(old) == 1
    block = block.replace(old, old + "        _bin = os.path.dirname(__import__(\"sys\").executable)   # (hm8) the venv's ninja\n"
                                     "        if _bin not in os.environ.get(\"PATH\", \"\").split(os.pathsep):\n"
                                     "            os.environ[\"PATH\"] = _bin + os.pathsep + os.environ.get(\"PATH\", \"\")\n")
    assert block.startswith("\n# (109) C++ kernels") or "C++ kernels" in block[:200]
    assert block.endswith("\n\nclass HostMemory:\n")
    return block


PRIVATE_HELPER = '''

def _hm8_private(shape, dtype: torch.dtype, keep: list) -> torch.Tensor:
    """(hm8) A zero tensor in this process's private anonymous memory (MAP_PRIVATE | MAP_NORESERVE, huge pages advised):
    full-size virtual, only the pages a rank touches (its owned rows) take memory. The mapping is kept alive in `keep`."""
    import mmap as _mmap
    n = max(1, math.prod(shape) * torch.empty((), dtype=dtype).element_size())
    flags = _mmap.MAP_PRIVATE | getattr(_mmap, "MAP_ANONYMOUS", 0x20) | getattr(_mmap, "MAP_NORESERVE", 0x4000)
    mm = _mmap.mmap(-1, n, flags=flags)
    try:
        mm.madvise(_mmap.MADV_HUGEPAGE)
    except (AttributeError, OSError):
        pass
    keep.append(mm)
    return torch.frombuffer(mm, dtype=torch.uint8, count=n).view(dtype).view(shape)


class HostMemory:
'''


def build(src: str) -> str:
    port = _load(PORT109, PORT109_SHA)
    s = src

    def sub(old: str, new: str, what: str):
        nonlocal s
        n = s.count(old)
        assert n == 1, f"{what}: anchor found {n} times: {old[:100]!r}"
        s = s.replace(old, new)

    # settings, rows bound, reserve rule
    sub("HOSTMEM_EXTRA_SEED = 1198\n", SETTINGS, "settings")
    sub(*ROWS_BOUND, "rows bound")
    sub(RESERVE_OLD, RESERVE_NEW, "reserve rule")
    # C++ kernels + private-memory helper before HostMemory
    native = native_block(port)
    assert native.endswith("\n\nclass HostMemory:\n")
    sub("\n\nclass HostMemory:\n", native[:-len("\n\nclass HostMemory:\n")] + PRIVATE_HELPER, "native block")
    # docstring
    sub("    S = HOSTMEM_SLOTS, cycled by step. Rank r owns rows [r*R//W, (r+1)*R//W) of every head.\n",
        "    S = HOSTMEM_SLOTS, cycled by step. Rank r owns rows [r*R//W, (r+1)*R//W) of every head.\n"
        "    (hm8) With HOSTMEM_INT8 the hashed heads' state.i32 / shadow.bf16 / shadow.f8 are replaced by wq.i8 [K*R, d] int8 rows\n"
        "    and wscale.f32 [K*R] their scales (shared: the gathers read them) plus the one-byte moments m8.i8 / ms.f32 / v8.u8 /\n"
        "    vs.f32 (shared files, or per-rank private memory with HOSTMEM_PRIVATE_MOM); after the drain encode_fp8 turns every\n"
        "    owner's int8 rows into fp8 e4m3 codes in place, which the export hands out as per-head file-backed views.\n",
        "docstring")
    # layout
    sub("        if self.fp8:   # (fp8h) the codes of the hashed rows; with FP8_H2D the gathers read them and there is no bf16 copy\n"
        "            layout[\"shadow.f8\"] = ((self.n_hashed * r_, d_), torch.uint8)\n"
        "            if self.fp8_h2d:\n"
        "                del layout[\"shadow.bf16\"]\n",
        "        if self.fp8:   # (fp8h) the codes of the hashed rows; with FP8_H2D the gathers read them and there is no bf16 copy\n"
        "            layout[\"shadow.f8\"] = ((self.n_hashed * r_, d_), torch.uint8)\n"
        "            if self.fp8_h2d:\n"
        "                del layout[\"shadow.bf16\"]\n"
        "        # (hm8) int8 rows + one-byte moments for the hashed heads (run 109's layout); owner-only files may go private\n"
        "        self.int8, self._encoded, self._private_maps = HOSTMEM_INT8, False, []\n"
        "        private = {}\n"
        "        if self.int8:\n"
        "            if not self.fp8 or self.fp8_h2d or HOSTMEM_ROWOPT != \"global\" or self.count_heads or self.n_om:\n"
        "                raise ValueError(\"(hm8) int8 tables need the fp8 tables without FP8_H2D, the global row optimizer, \"\n"
        "                                 \"no count heads and no output memory\")\n"
        "            nh = self.n_hashed * r_\n"
        "            moments = {\"m8.i8\": ((nh, d_), torch.int8), \"ms.f32\": ((nh,), torch.float32),\n"
        "                       \"v8.u8\": ((nh, d_), torch.uint8), \"vs.f32\": ((nh,), torch.float32)}\n"
        "            layout = {\"wq.i8\": ((nh, d_), torch.int8), \"wscale.f32\": ((nh,), torch.float32),\n"
        "                      \"grads.bf16\": layout[\"grads.bf16\"], \"index.i64\": layout[\"index.i64\"]}\n"
        "            if HOSTMEM_PRIVATE_MOM:\n"
        "                private = moments\n"
        "            else:\n"
        "                layout.update(moments)\n"
        "        elif HOSTMEM_PRIVATE_MOM:   # the fp32 master + bf16 moments: only their owner reads or writes them\n"
        "            private = {\"state.i32\": layout.pop(\"state.i32\")}\n",
        "layout")
    # maps
    sub("        self._state, self._shadow, self._grads = maps[\"state.i32\"], maps.get(\"shadow.bf16\"), maps[\"grads.bf16\"]\n"
        "        self._mirror = maps.get(\"shadow.f8\")   # (fp8h)\n"
        "        self._visits = maps[\"visits.f32\"]\n",
        "        maps.update({fname: _hm8_private(shape, dtype, self._private_maps)   # (hm8) per-rank private owner state\n"
        "                     for fname, (shape, dtype) in private.items()})\n"
        "        self._state, self._shadow, self._grads = maps.get(\"state.i32\"), maps.get(\"shadow.bf16\"), maps[\"grads.bf16\"]\n"
        "        self._mirror = maps.get(\"shadow.f8\")   # (fp8h)\n"
        "        self._visits = maps.get(\"visits.f32\")\n"
        "        self._wq, self._ws = maps.get(\"wq.i8\"), maps.get(\"wscale.f32\")   # (hm8) int8 rows and their scales\n"
        "        self._m8, self._ms, self._v8, self._vs = (maps.get(k) for k in (\"m8.i8\", \"ms.f32\", \"v8.u8\", \"vs.f32\"))\n",
        "maps")
    # first touch
    sub("        for k in range(self.n_hashed):   # the sparse count-head regions are touched only where they are used\n"
        "            self._state[k * r_ + lo:k * r_ + hi].zero_()\n",
        "        for k in range(self.n_hashed):   # the sparse count-head regions are touched only where they are used\n"
        "            for table in ((self._wq, self._ws, self._m8, self._ms, self._v8, self._vs) if self.int8 else ()):   # (hm8)\n"
        "                table[k * r_ + lo:k * r_ + hi].zero_()\n"
        "            if self._state is not None:   # (hm8) no fp32 state with the int8 tables\n"
        "                self._state[k * r_ + lo:k * r_ + hi].zero_()\n",
        "first touch")
    sub("                       + ((self._mirror,) if self._mirror is not None else ()) + (self._grads, index)):\n",
        "                       + ((self._mirror,) if self._mirror is not None else ()) + (self._grads, index)\n"
        "                       + ((self._wq, self._ws) if self.int8 else ())):   # (hm8) the int8 rows every gather reads\n",
        "page mapping")
    # the extension and a startup line
    sub("        self._g32 = torch.zeros((4 * c, d_))\n",
        "        self._g32 = torch.zeros((4 * c, d_))\n"
        "        self.native = _native_ext() if self.int8 else None   # (hm8) run 109's C++ owner update + hm8's gather (required)\n"
        "        if self.int8 or HOSTMEM_PRIVATE_MOM:\n"
        "            print0(f\"hostmem hm8: {'int8 rows + one-byte moments (C++), gathers on the fp8 grid' if self.int8 else 'fp8h state'}\"\n"
        "                   f\", owner state {'private' if private else 'in ' + str(self.dir)} ({', '.join(private) or '-'}), \"\n"
        "                   f\"{self.n_hashed} heads x {r_:,} rows, reserve {HOSTMEM_RESERVE_SECONDS:.0f} s\")\n",
        "extension")
    # gather
    sub("        if self.fp8_h2d:   # (fp8h)\n"
        "            torch.index_select(self._mirror, 0, keys, out=self._codes)\n"
        "        else:\n"
        "            torch.index_select(self._shadow, 0, keys, out=self._host_rows)\n",
        "        if self.int8:   # (hm8) C++: bf16(e4m3(clamp(q * s * 2**-E)) * 2**E), the fp8 export's decoded values\n"
        "            if self._encoded:\n"
        "                raise RuntimeError(\"(hm8) the int8 rows were encoded to fp8: no gather after encode_fp8\")\n"
        "            self.native.gather_e4m3(keys, self._wq, self._ws, self._host_rows, 2.0 ** -self.fp8_exp, 2.0 ** self.fp8_exp)\n"
        "        elif self.fp8_h2d:   # (fp8h)\n"
        "            torch.index_select(self._mirror, 0, keys, out=self._codes)\n"
        "        else:\n"
        "            torch.index_select(self._shadow, 0, keys, out=self._host_rows)\n",
        "gather")
    # update: native grouping and aggregation
    sub("        uniq, inv, counts = torch.unique(keys_all, sorted=True, return_inverse=True, return_counts=True)\n"
        "        perm = torch.sort(inv, stable=True).indices\n"
        "        inv, pos = inv[perm], pos_all[perm]\n"
        "        ends = torch.cumsum(counts, 0).tolist()\n"
        "        n_keys, c = uniq.numel(), HOSTMEM_CHUNK\n"
        "        if n_keys > self._acc.shape[0]:\n"
        "            self._acc = torch.zeros((n_keys, d_))\n"
        "        grads = self._grads[p].view(w_ * e_, d_)\n"
        "        for u0 in range(0, n_keys, c):\n",
        "        native = self.native is not None\n"
        "        if native:   # (hm8, 109) radix grouping in C++: the same uniq, position order and run ends as below\n"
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
        "        if native:   # (hm8, 109) one pass over the bf16 gradient rows in index_add_'s order (non-finite entries as 0)\n"
        "            bad = int(self.native.aggregate_bf16(grads, pos, ends_t, self._acc, float(w_)))\n"
        "            if GRAD_GUARD and bad:\n"
        "                _GUARD_BAD[\"hostmem\"] = int(_GUARD_BAD.get(\"hostmem\", 0)) + bad\n"
        "        for u0 in range(0, 0 if native else n_keys, c):\n",
        "aggregate")
    # update: the int8 apply
    sub("        state = self._state\n"
        "        for u0 in range(0, om_split, c):\n",
        "        if self.int8 and n_keys:   # (hm8, 109) one C++ pass: decode, global-clock Adam, re-encode (stochastic rounding)\n"
        "            seed = (TABLE_NOISE_SEED * 1_000_003 + self.rank * 100_003 + self.updates) & 0xFFFFFFFF\n"
        "            self.native.update_mom8_fast(uniq, self._acc[:n_keys], self._wq, self._ws, self._m8, self._ms, self._v8,\n"
        "                                         self._vs, torch.full((n_keys,), step_size, dtype=torch.float32), seed, beta1,\n"
        "                                         beta2, bias2_sqrt, HOSTMEM_EPS, MOM8_V_RES, MOM8_STEP_CAP)\n"
        "            # rows whose largest value is beyond the fp8 range (clamped by the gathers and the export)\n"
        "            sat = int((self._ws.index_select(0, uniq) * (127.0 * 2.0 ** -self.fp8_exp) > HOSTMEM_FP8_LIMIT).sum())\n"
        "            if sat:\n"
        "                self._stats[\"fp8_sat_rows\"] = self._stats.get(\"fp8_sat_rows\", 0) + sat\n"
        "        state = self._state\n"
        "        for u0 in range(0, 0 if self.int8 else om_split, c):\n",
        "apply")
    # export
    sub("            if self.fp8:   # (fp8h) the codes the gathers' values decode from, as float8_e4m3fn [rows, d] parameters\n",
        "            if self.int8:   # (hm8) the in-place fp8 codes of encode_fp8, one file-backed view per head: no copy\n"
        "                if not self._encoded:\n"
        "                    raise RuntimeError(\"(hm8) export before encode_fp8\")\n"
        "                return self._head_views(\"wq.i8\")\n"
        "            if self.fp8 and HOSTMEM_NOCLONE:   # (hm8) the mirror's codes as file-backed per-head views\n"
        "                return self._head_views(\"shadow.f8\")\n"
        "            if self.fp8:   # (fp8h) the codes the gathers' values decode from, as float8_e4m3fn [rows, d] parameters\n",
        "export")
    # new methods
    sub("    def compact_counts(self) -> dict:\n",
        "    @torch.no_grad()\n"
        "    def encode_fp8(self) -> int:\n"
        "        \"\"\"(hm8) Collective, after drain: every owner turns its int8 rows into the fp8 e4m3 codes of\n"
        "        clamp(q * s * 2**-E, +-240) in place (the values every gather read). Returns this rank's saturated values.\"\"\"\n"
        "        if not self.int8 or self._encoded:\n"
        "            return 0\n"
        "        self._barrier()   # every rank is past its last read of the int8 rows\n"
        "        t0 = time.perf_counter()\n"
        "        lo, hi = self.rank * self.rows // self.world, (self.rank + 1) * self.rows // self.world\n"
        "        sat = sum(int(self.native.encode_e4m3_rows(self._wq, self._ws, k * self.rows + lo, k * self.rows + hi,\n"
        "                                                   2.0 ** -self.fp8_exp)) for k in range(self.n_hashed))\n"
        "        self._encoded = True\n"
        "        self._barrier()\n"
        "        print0(f\"hostmem hm8: rows encoded to fp8 in place in {time.perf_counter() - t0:.1f} s (rank 0: {sat} saturated values)\")\n"
        "        return sat\n"
        "\n"
        "    def _head_views(self, fname: str) -> dict:\n"
        "        \"\"\"(hm8) hostmem.{k}.weight as float8_e4m3fn [rows, d] views of the shared file `fname` (own storage per head).\"\"\"\n"
        "        import numpy as _np\n"
        "        nbytes = self.rows * self.dim\n"
        "        return {f\"hostmem.{k}.weight\": torch.from_numpy(_np.memmap(self.dir / fname, dtype=_np.uint8, mode=\"r+\",\n"
        "                                                                    offset=k * nbytes, shape=(self.rows, self.dim)))\n"
        "                .view(torch.float8_e4m3fn) for k in range(self.n_hashed)}\n"
        "\n"
        "    def compact_counts(self) -> dict:\n",
        "methods")
    # close
    sub("        self._mirror = None   # (fp8h)\n"
        "        self._tags = self._omstate = self.seen = None\n",
        "        self._mirror = None   # (fp8h)\n"
        "        self._tags = self._omstate = self.seen = None\n"
        "        self._wq = self._ws = self._m8 = self._ms = self._v8 = self._vs = None   # (hm8)\n"
        "        self._private_maps = []\n",
        "close")
    # report: int8 saturation and the memory log
    sub("        if st.get(\"fp8_sat\") is not None:   # (fp8h) master values beyond the fp8 range (clamped in the codes)\n"
        "            line += f\" | fp8 saturated {st['fp8_sat'] / jobs:.1f}/update\"\n",
        "        if st.get(\"fp8_sat\") is not None:   # (fp8h) master values beyond the fp8 range (clamped in the codes)\n"
        "            line += f\" | fp8 saturated {st['fp8_sat'] / jobs:.1f}/update\"\n"
        "        if st.get(\"fp8_sat_rows\") is not None:   # (hm8) touched rows with a value beyond the fp8 range\n"
        "            line += f\" | fp8 saturated rows {st['fp8_sat_rows'] / jobs:.1f}/update\"\n"
        "        if HOSTMEM_MEMLOG:   # (hm8) host memory: available, shmem, anonymous, the table root's tmpfs use, this rank's RSS\n"
        "            line += \" | \" + _hm8_memline(self.dir)\n",
        "report")
    # memline helper next to the private helper
    sub("\n\nclass HostMemory:\n",
        "\n\ndef _hm8_memline(root) -> str:\n"
        "    \"\"\"(hm8) 'mem avail A shmem S anon N | shm used U | rss R' in GB from /proc/meminfo, statvfs(root) and /proc/self.\"\"\"\n"
        "    try:\n"
        "        info = {}\n"
        "        with open(\"/proc/meminfo\") as fh:\n"
        "            for ln in fh:\n"
        "                k, v = ln.split(\":\", 1)\n"
        "                info[k] = int(v.split()[0]) * 1024 / 1e9\n"
        "        st = os.statvfs(str(Path(root).parent))\n"
        "        used = (st.f_blocks - st.f_bfree) * st.f_frsize / 1e9\n"
        "        with open(\"/proc/self/statm\") as fh:\n"
        "            rss = int(fh.read().split()[1]) * os.sysconf(\"SC_PAGE_SIZE\") / 1e9\n"
        "        return (f\"mem avail {info.get('MemAvailable', 0):.0f} shmem {info.get('Shmem', 0):.0f} anon \"\n"
        "                f\"{info.get('AnonPages', 0):.0f} GB | shm used {used:.0f} GB | rss {rss:.1f} GB\")\n"
        "    except (OSError, ValueError) as exc:\n"
        "        return f\"mem n/a ({exc})\"\n"
        "\n\nclass HostMemory:\n",
        "memline helper")
    # main: encode after the drain (charged, collective)
    sub("        hostmem.drain()\n"
        "        # 81: the count scratch tables are compacted",
        "        hostmem.drain()\n"
        "        hostmem.encode_fp8()   # (hm8) collective: the int8 rows become their fp8 codes in place (no-op otherwise)\n"
        "        # 81: the count scratch tables are compacted",
        "main encode")
    return s


def main() -> int:
    src_path = Path(sys.argv[1]) if len(sys.argv) > 1 else TASKMIX / "train_fp8n.py"
    dst_path = Path(sys.argv[2]) if len(sys.argv) > 2 else TASKMIX / "train_hm8.py"
    src = src_path.read_text()
    if len(sys.argv) <= 1:
        assert hashlib.sha256(src.encode()).hexdigest().startswith(BASE_SHA), "base is not train_fp8n.py 06efdf34"
    out = build(src)
    dst_path.write_text(out)
    py_compile.compile(str(dst_path), doraise=True)
    print(f"{dst_path} {hashlib.sha256(out.encode()).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
