"""CPU checks and micro-benchmarks of run 100's HOST_FAST kernels against the run 98 kernels (needs a C++ toolchain; server).

update: update_mom8_fast_ext (the caller's noise) against update_mom8 on cloned tables: scales, int8 codes and dequantized values.
noise: the kernel's counter-based uniform noise: mean/variance, stream independence, unbiased stochastic rounding.
aggregate: aggregate_bf16 against the torch path (index_select, fp32, index_add_, div), bitwise, with injected NaN/Inf.
speed: milliseconds per call at the training shape (93k touched rows per owner; 196k contributions).

Usage: source ~/frontier-env.sh; python autoresearch/runs/100-nativelay-backout-99/support/check_host100.py
"""
import importlib.util
import sys
import time
from pathlib import Path

import torch

sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUN.parents[2]))
spec = importlib.util.spec_from_file_location("train100_host", RUN / "train.py")
t = importlib.util.module_from_spec(spec)
sys.modules["train100_host"] = t
spec.loader.exec_module(t)
nat = t._native_ext()
assert nat is not None and hasattr(nat, "update_mom8_fast"), "native extension did not build"
FAIL = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (": " + detail if detail else ""), flush=True)
    if not ok:
        FAIL.append(name)


torch.set_num_threads(1)   # one intra-op thread per rank, as in the run (log: "threads 1/96")
torch.manual_seed(0)
D, TOTAL, N = 64, 3_000_000, 93_000
def tables():
    g = torch.Generator().manual_seed(1)
    return dict(wq=torch.randint(-127, 128, (TOTAL, D), dtype=torch.int8, generator=g), ws=torch.rand(TOTAL, generator=g) * 0.02 + 1e-4,
                m8=torch.randint(-127, 128, (TOTAL, D), dtype=torch.int8, generator=g), ms=torch.rand(TOTAL, generator=g) * 1e-3 + 1e-6,
                v8=torch.randint(0, 256, (TOTAL, D), dtype=torch.uint8, generator=g), vs=torch.rand(TOTAL, generator=g) * 1e-6 + 1e-9)
base = tables()
rows = torch.unique(torch.randint(0, TOTAL, (N,)))
n = rows.numel()
grad = torch.randn(n, D) * 1e-3
step = torch.full((n,), 3e-4)
r1, r2 = torch.rand(n, D), torch.rand(n, D)
args = (0.9, 0.95, 0.97, 1e-10, t.MOM8_V_RES, t.MOM8_STEP_CAP)
a = {k: v.clone() for k, v in base.items()}
b = {k: v.clone() for k, v in base.items()}
nat.update_mom8(rows, grad, a["wq"], a["ws"], a["m8"], a["ms"], a["v8"], a["vs"], step, r1, r2, *args)
nat.update_mom8_fast_ext(rows, grad, b["wq"], b["ws"], b["m8"], b["ms"], b["v8"], b["vs"], step, r1, r2, *args)
for key in ("ws", "ms", "vs"):
    rel = ((a[key][rows] - b[key][rows]).abs() / a[key][rows].abs().clamp_min(1e-30)).max().item()
    check(f"update: {key} agrees", rel < 1e-5, f"max relative difference {rel:.2e}")
for key in ("wq", "m8", "v8"):
    diff = (a[key][rows].int() - b[key][rows].int())
    frac = (diff != 0).float().mean().item()
    check(f"update: {key} codes", frac < 2e-3 and diff.abs().max().item() <= 1, f"{100 * frac:.4f}% of codes differ, max |diff| {diff.abs().max().item()}")
untouched = torch.ones(TOTAL, dtype=torch.bool); untouched[rows] = False
check("update: untouched rows unchanged", torch.equal(b["wq"][untouched][:100000], base["wq"][untouched][:100000]) and torch.equal(b["ws"][untouched], base["ws"][untouched]))

# the kernel's internal noise equals the reference generator (the vector hash matches the scalar hash), bitwise
seed_t = 987654321
nz1, nz2 = torch.empty(n * D), torch.empty(n * D)
nat.noise_u01(nz1, seed_t, 0); nat.noise_u01(nz2, seed_t, 1)
e_ = {k: v.clone() for k, v in base.items()}
i_ = {k: v.clone() for k, v in base.items()}
nat.update_mom8_fast_ext(rows, grad, e_["wq"], e_["ws"], e_["m8"], e_["ms"], e_["v8"], e_["vs"], step, nz1.view(n, D), nz2.view(n, D), *args)
nat.update_mom8_fast(rows, grad, i_["wq"], i_["ws"], i_["m8"], i_["ms"], i_["v8"], i_["vs"], step, seed_t, *args)
check("update: internal noise == reference noise (bitwise tables)", all(torch.equal(e_[k], i_[k]) for k in e_))
u1, u2 = torch.empty(4_000_000), torch.empty(4_000_000)
nat.noise_u01(u1, 12345, 0); nat.noise_u01(u2, 12345, 1)
corr = torch.corrcoef(torch.stack((u1, u2)))[0, 1].item()
lag = torch.corrcoef(torch.stack((u1[:-1], u1[1:])))[0, 1].item()
check("noise: uniform [0,1), mean 0.5, variance 1/12", 0 <= u1.min() and u1.max() < 1 and abs(u1.mean().item() - 0.5) < 1e-3 and abs(u1.var().item() - 1 / 12) < 1e-3,
      f"mean {u1.mean().item():.5f} var {u1.var().item():.5f}")
check("noise: streams and neighbours uncorrelated", abs(corr) < 2e-3 and abs(lag) < 2e-3, f"stream corr {corr:+.5f}, lag-1 corr {lag:+.5f}")
x = torch.rand(4_000_000) * 7.0
sr = torch.floor(x + u1)
check("noise: stochastic rounding is unbiased", abs((sr - x).mean().item()) < 1e-3, f"mean error {(sr - x).mean().item():+.5f}")
s1 = torch.empty(1000); s2 = torch.empty(1000); nat.noise_u01(s1, 1, 0); nat.noise_u01(s2, 2, 0)
check("noise: different seeds differ", not torch.equal(s1, s2))

E, nk = 196_608, 93_000
gb = (torch.randn(64 * 8192, D) * 1e-3).to(torch.bfloat16)
gb[5, 3] = float("nan"); gb[777, 10] = float("inf"); gb[9000, 63] = -float("inf")
pos = torch.randint(0, gb.shape[0], (E,))
pos[:3] = torch.tensor([5, 777, 9000])
inv = torch.sort(torch.randint(0, nk, (E,))).values
counts = torch.bincount(inv, minlength=nk)
ends = torch.cumsum(counts, 0)
g32 = gb[pos].float()
nonfinite = int((~torch.isfinite(g32)).sum())
g32 = torch.nan_to_num(g32, nan=0.0, posinf=0.0, neginf=0.0)
ref = torch.zeros(nk, D); ref.index_add_(0, inv, g32); ref.div_(64.0)
out = torch.zeros(nk, D)
bad = int(nat.aggregate_bf16(gb, pos, ends, out, 64.0))
check("aggregate: bitwise equal to index_add_, non-finite entries counted", torch.equal(ref, out) and bad == nonfinite, f"bad {bad} vs {nonfinite}, max diff {(ref - out).abs().max().item():.2e}")


# group_keys against torch.unique + stable sort of the inverse + cumsum, exactly
keys_all = torch.randint(0, 1_500_000_000, (E,))
keys_all[::7] = keys_all[3::7][: keys_all[::7].numel()]   # force many duplicates
pos_all = torch.randint(0, 64 * 8192, (E,))
u_ref, inv_ref, cnt_ref = torch.unique(keys_all, sorted=True, return_inverse=True, return_counts=True)
perm = torch.sort(inv_ref, stable=True).indices
u_new, pos_new, ends_new = nat.group_keys(keys_all, pos_all)
check("group_keys: uniq, stable position order and run ends equal the torch passes",
      torch.equal(u_ref, u_new) and torch.equal(pos_all[perm], pos_new) and torch.equal(torch.cumsum(cnt_ref, 0), ends_new),
      f"{u_ref.numel()} unique keys of {E}")
small = torch.tensor([5, 3, 5, 0, 3, 5]); sp = torch.arange(6)
us, ps, es = nat.group_keys(small, sp)
check("group_keys: tiny case", us.tolist() == [0, 3, 5] and ps.tolist() == [3, 1, 4, 0, 2, 5] and es.tolist() == [1, 3, 6])


def bench(fn, reps=7):
    fn()
    ts = []
    for _ in range(reps):
        a0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - a0)
    return 1e3 * sorted(ts)[len(ts) // 2]
c = {k: v.clone() for k, v in base.items()}
t_old = bench(lambda: nat.update_mom8(rows, grad, c["wq"], c["ws"], c["m8"], c["ms"], c["v8"], c["vs"], step, torch.rand(n, D), torch.rand(n, D), *args))
t_new = bench(lambda: nat.update_mom8_fast(rows, grad, c["wq"], c["ws"], c["m8"], c["ms"], c["v8"], c["vs"], step, 7, *args))
def ref_agg():
    gg = gb[pos].float(); gg = torch.nan_to_num(gg, nan=0.0, posinf=0.0, neginf=0.0)
    acc = torch.zeros(nk, D); acc.index_add_(0, inv, gg); acc.div_(64.0)
def ref_group():
    u, i_, c_ = torch.unique(keys_all, sorted=True, return_inverse=True, return_counts=True)
    pm = torch.sort(i_, stable=True).indices
    return u, pos_all[pm], torch.cumsum(c_, 0)
t_grp_old = bench(ref_group)
t_grp_new = bench(lambda: nat.group_keys(keys_all, pos_all))
print(f"speed: group (unique + sort + gather + cumsum) old {t_grp_old:.1f} ms -> new {t_grp_new:.1f} ms ({t_grp_old / t_grp_new:.1f}x)")
t_agg_old = bench(ref_agg)
t_agg_new = bench(lambda: nat.aggregate_bf16(gb, pos, ends, out, 64.0))
print(f"speed (ms per call, {n} rows / {E} contributions): update old {t_old:.1f} (incl. torch.rand) -> new {t_new:.1f} ({t_old / t_new:.1f}x); "
      f"aggregate old {t_agg_old:.1f} -> new {t_agg_new:.1f} ({t_agg_old / t_agg_new:.1f}x)")
print("ALL CHECKS PASSED" if not FAIL else f"FAILED: {FAIL}")
sys.exit(1 if FAIL else 0)
