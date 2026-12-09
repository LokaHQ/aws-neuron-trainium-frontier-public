"""CPU check of run 98's HOST_NATIVE C++ kernels against the torch chunk functions (same inputs and rounding noise):
update_mom8 vs _int8_mom8_core, update_mv vs _int8_mv_core, update_lite vs _int8_lite_core, gather_dequant vs index_select
+ scale; plus a timing of each at the measured load (94K rows per owner).

Usage: HOSTMEM_NATIVE_BUILD_ROOT=/tmp/... uv run --locked python autoresearch/runs/98-relaid2-97/support/check_native98.py
"""
from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

import torch

RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUN.parents[2]))


def main() -> int:
    spec = importlib.util.spec_from_file_location("t98n", RUN / "train.py")
    t = importlib.util.module_from_spec(spec)
    sys.modules["t98n"] = t
    spec.loader.exec_module(t)
    ext = t._native_ext()
    if ext is None:
        print("FAIL: no native kernel")
        return 1
    torch.set_num_threads(1)
    g0 = torch.Generator().manual_seed(0)
    T, d, n = 2_000_000, 64, 94_000
    rows = torch.sort(torch.randperm(T, generator=g0)[:n]).values
    grad = torch.randn(n, d, generator=g0) * 1e-6
    step = torch.full((n,), 0.13)
    step[: n // 2] = 0.05
    r1, r2 = torch.rand(n, d, generator=g0), torch.rand(n, d, generator=g0)

    def tables():
        g = torch.Generator().manual_seed(1)
        return dict(wq=torch.randint(-127, 128, (T, d), dtype=torch.int8, generator=g), ws=torch.rand(T, generator=g) * 0.02,
                    m8=torch.randint(-127, 128, (T, d), dtype=torch.int8, generator=g), ms=torch.rand(T, generator=g) * 1e-6,
                    v8=torch.randint(0, 256, (T, d), dtype=torch.uint8, generator=g), vs=torch.rand(T, generator=g) * 1e-12,
                    mv=(torch.randn(T, 2 * d, generator=g) * 1e-6).abs().to(torch.bfloat16))

    ok = True
    a, b = tables(), tables()
    b2s = torch.tensor(0.07)
    t0 = time.perf_counter()
    ext.update_mom8(rows, grad, a["wq"], a["ws"], a["m8"], a["ms"], a["v8"], a["vs"], step, r1, r2, 0.8, 0.995, 0.07, 1e-10,
                    t.MOM8_V_RES, t.MOM8_STEP_CAP)
    t_nat = time.perf_counter() - t0
    t0 = time.perf_counter()
    q, sc, mq, s_m, vc, vmax = t._int8_mom8_core(b["wq"][rows], b["ws"][rows], b["m8"][rows], b["ms"][rows], b["v8"][rows],
                                                b["vs"][rows], grad, step, r1, r2, 0.8, 0.995, b2s, 1e-10, t.MOM8_V_RES,
                                                t.MOM8_STEP_CAP)
    t_tor = time.perf_counter() - t0
    for name, got, want in (("wq", a["wq"][rows], q), ("m8", a["m8"][rows], mq), ("v8", a["v8"][rows], vc)):
        frac = float((got.int() - want.int()).abs().le(1).float().mean())
        exact = float((got == want).float().mean())
        print(f"mom8 {name}: within 1 code {frac:.6f}, exact {exact:.6f}")
        ok &= frac > 0.9999 and exact > 0.99
    for name, got, want in (("ws", a["ws"][rows], sc), ("ms", a["ms"][rows], s_m), ("vs", a["vs"][rows], vmax)):
        rel = float(((got - want).abs() / want.abs().clamp_min(1e-38)).max())
        print(f"mom8 {name}: max rel {rel:.2e}")
        ok &= rel < 1e-4
    print(f"mom8 timing: native {t_nat * 1e3:.0f} ms, torch {t_tor * 1e3:.0f} ms (94K rows, 1 thread)")

    a, b = tables(), tables()
    ext.update_mv(rows, grad, a["wq"], a["ws"], a["mv"], step, r2, 0.8, 0.995, 0.07, 1e-10)
    q, sc, mv = t._int8_mv_core(b["wq"][rows], b["ws"][rows], b["mv"][rows], grad, step, r2, 0.8, 0.995, b2s, 1e-10)
    mv_ok = float((a["mv"][rows].float() - mv.float()).abs().max()) <= float(mv.float().abs().max()) * 1e-2
    wq_ok = float((a["wq"][rows].int() - q.int()).abs().le(1).float().mean()) > 0.9999
    print(f"mv: moments match {mv_ok}, weights within 1 code {wq_ok}")
    ok &= mv_ok and wq_ok

    a, b = tables(), tables()
    ext.update_lite(rows, grad, a["wq"], a["ws"], r2, 1.0, 4.0)
    q, sc = t._int8_lite_core(b["wq"][rows], b["ws"][rows], grad, r2, 1.0, 4.0)
    lite_ok = float((a["wq"][rows].int() - q.int()).abs().le(1).float().mean()) > 0.9999
    print(f"lite: weights within 1 code {lite_ok}")
    ok &= lite_ok

    keys = torch.randint(0, T, (16 * 1024 * 16,), generator=g0)
    out = torch.empty(len(keys), d, dtype=torch.bfloat16)
    t0 = time.perf_counter()
    ext.gather_dequant(keys, a["wq"], a["ws"], out)
    t_g = time.perf_counter() - t0
    ref = (a["wq"][keys].float() * a["ws"][keys].unsqueeze(1)).to(torch.bfloat16)
    g_ok = torch.equal(out, ref)
    print(f"gather_dequant == index_select * scale {g_ok} ({t_g * 1e3:.0f} ms for {len(keys)} rows)")
    ok &= g_ok
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
