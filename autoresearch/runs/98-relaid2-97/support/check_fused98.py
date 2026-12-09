"""Single-core device check of the fused Engram gate kernels against the unfused pair they replace, at run 98's head counts
with the output memory in the values (OM_VALUES): 12 (8 hashed + 4 OM heads, 768 columns), 14 and 16 (with tier heads).

Usage (repository root, native venv, runtime-deps on PYTHONPATH, one visible LNC2 core, device otherwise idle):
    NEURON_RT_VISIBLE_CORES=0 python3 autoresearch/runs/98-relaid2-97/support/check_fused98.py OUT.json [KH ...]
Training shapes (16 x 1024 tokens, width 1536, 12 heads, 8 or 11 memory heads x 64).
forward: lin8rope_gate_fwd_pm(h, ...) against memgate_fwd(h, mem, ve) followed by lin8rope_fwd_pm(h, ..., ve', (1, 1)),
         with and without a value embedding: q and k must be equal, v within bf16 rounding (relative L2 < 5e-3).
x-query: with a separate gate query (qsrc) against memgate_fwd(qsrc) + lin8rope_fwd_pm.
backward: memgate_bwd_g3(h, mem, g3) against memgate_bwd(h, mem, contiguous V rows of g3): dmem and the partial sums equal.
Times per call (pipelined medians). Unscored diagnostic.
"""
from __future__ import annotations

import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path

import torch

RUN = Path(__file__).resolve().parents[1]
B, T, C, D = 16, 1024, 1536, 64
N = B * T


def load():
    spec = importlib.util.spec_from_file_location("t98f", RUN / "train.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["t98f"] = m
    spec.loader.exec_module(m)
    return m


def rel(a, b):
    a, b = a.float().cpu(), b.float().cpu()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def timed(fn, sync, n=10, warm=2, reps=3):
    for _ in range(warm):
        fn()
    sync()
    out = []
    for _ in range(reps):
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        sync()
        out.append((time.perf_counter() - t0) / n)
    return statistics.median(out) * 1e3


def main() -> int:
    import torch_neuronx  # noqa: F401
    dev = torch.device("neuron")
    t = load()
    sync = lambda: t.synchronize(dev)  # noqa: E731
    bf = torch.bfloat16
    g0 = torch.Generator().manual_seed(0)
    h = t.norm(torch.randn(N, C, generator=g0)).to(bf).to(dev)
    ve = torch.randn(N, C, generator=g0).to(bf).to(dev)
    w = (torch.randn(3 * C, C, generator=g0) * 0.02).to(dev)
    lam = torch.ones(2).to(dev)
    wb, sc = t._fp8_lin_prep(w)
    ang = torch.outer(torch.arange(T, dtype=torch.float32), 1.0 / (100000 ** (torch.arange(0, 128, 2) / 128)))
    cos2d = torch.cat([ang.cos(), ang.cos()], 1).to(bf).to(dev)      # the model's rope tables [T, head_dim]
    sin2d = torch.cat([ang.sin(), -ang.sin()], 1).to(bf).to(dev)
    res = {}
    ok = True
    xq = torch.randn(N, C, generator=g0).to(bf).to(dev)
    for KH in [int(a) for a in sys.argv[2:]] or [12, 14, 16]:
        mem = (torch.randn(N, KH * D, generator=g0) * 0.3).to(bf).to(dev)
        g = (torch.randn(KH, generator=g0) * 2.0).to(dev)
        cd = torch.randn(2, KH, generator=g0).to(dev)
        for with_ve in (False, True):
            v_in = ve if with_ve else None
            vg = t.memgate_fwd[2](h, mem, v_in, g, cd)
            q0, k0, v0, r0 = t.lin8rope_fwd_pm[2](h, wb, sc, cos2d, sin2d, vg, lam)
            q1, k1, v1, r1 = t.lin8rope_gate_fwd_pm[2](h, wb, sc, cos2d, sin2d, v_in, lam if with_ve else None, mem, g, cd)
            r = {"q_equal": bool(torch.equal(q0.cpu(), q1.cpu())), "k_equal": bool(torch.equal(k0.cpu(), k1.cpu())),
                 "v_rel": rel(v1, v0), "rstd_equal": bool(torch.equal(r0.cpu(), r1.cpu()))}
            res[f"kh{KH}_fwd_{'ve' if with_ve else 'no_ve'}"] = r
            ok &= r["q_equal"] and r["k_equal"] and r["rstd_equal"] and r["v_rel"] < 5e-3
            print(json.dumps(res), flush=True)
        # separate gate query (run 92's raw block input): fused with qsrc against memgate_fwd(qsrc) + lin8rope_fwd_pm
        vg = t.memgate_fwd[2](xq, mem, None, g, cd)
        q0, k0, v0, r0 = t.lin8rope_fwd_pm[2](h, wb, sc, cos2d, sin2d, vg, lam)
        q1, k1, v1, r1 = t.lin8rope_gate_fwd_pm[2](h, wb, sc, cos2d, sin2d, None, None, mem, g, cd, xq)
        r = {"q_equal": bool(torch.equal(q0.cpu(), q1.cpu())), "k_equal": bool(torch.equal(k0.cpu(), k1.cpu())),
             "v_rel": rel(v1, v0)}
        res[f"kh{KH}_fwd_xquery"] = r
        ok &= r["q_equal"] and r["k_equal"] and r["v_rel"] < 5e-3
        g3 = (torch.randn(N, 3 * C, generator=g0) * 1e-3).to(bf).to(dev)
        dm0, p0 = t.memgate_bwd[2](h, mem, g3[:, 2 * C:].contiguous(), g, cd)
        dm1, p1 = t.memgate_bwd_g3[2](h, mem, g3, g, cd)
        res[f"kh{KH}_bwd"] = {"dmem_equal": bool(torch.equal(dm0.cpu(), dm1.cpu())), "part_equal": bool(torch.equal(p0.cpu(), p1.cpu()))}
        ok &= res[f"kh{KH}_bwd"]["dmem_equal"] and res[f"kh{KH}_bwd"]["part_equal"]
        res[f"kh{KH}_ms"] = {
            "unfused_fwd (memgate_fwd + lin8rope_fwd_pm)": timed(
                lambda: t.lin8rope_fwd_pm[2](h, wb, sc, cos2d, sin2d, t.memgate_fwd[2](h, mem, None, g, cd), lam), sync),
            "fused_fwd (lin8rope_gate_fwd_pm)": timed(
                lambda: t.lin8rope_gate_fwd_pm[2](h, wb, sc, cos2d, sin2d, None, None, mem, g, cd), sync),
            "plain lin8rope_fwd_pm (no memory)": timed(lambda: t.lin8rope_fwd_pm[2](h, wb, sc, cos2d, sin2d, None, None), sync),
            "unfused_bwd (copy + memgate_bwd)": timed(lambda: t.memgate_bwd[2](h, mem, g3[:, 2 * C:].contiguous(), g, cd), sync),
            "fused_bwd (memgate_bwd_g3)": timed(lambda: t.memgate_bwd_g3[2](h, mem, g3, g, cd), sync),
        }
    res["pass"] = bool(ok)
    print(json.dumps(res, indent=1), flush=True)
    Path(sys.argv[1]).write_text(json.dumps(res, indent=2) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
