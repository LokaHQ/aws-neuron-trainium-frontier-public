"""Single-core device check of 90's mix_norm_fwd_w / mix_norm_bwd4w NKI kernels (idea B, learned U-net skip weight).

Usage (repository root, native venv, runtime-deps on PYTHONPATH, one visible LNC2 core, device otherwise idle):
    NEURON_RT_VISIBLE_CORES=0 python3 autoresearch/runs/90-depth20-memroutes/support/check_mixw.py OUT.json
Training shapes ([16,384, 1536]). At w = 1 every output must be torch.equal to mix_norm_fwd / mix_norm_bwd4 (dskip equal
to dt); at w = 1.37 outputs against an fp32 reference (relative L2 < 1e-2, ds within 1e-2). Timing: 9 decoder blocks of
forward + backward through _MixNorm and _MixNormW. Unscored diagnostic.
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
N, C = 16 * 1024, 1536


def load():
    spec = importlib.util.spec_from_file_location("t90w", RUN / "train.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["t90w"] = m
    spec.loader.exec_module(m)
    return m


def rel(a, b):
    a, b = a.float().cpu(), b.float().cpu()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def timed(fn, sync, n=3, warm=2):
    for _ in range(warm):
        fn()
    sync()
    out = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        sync()
        out.append(time.perf_counter() - t0)
    return statistics.median(out) * 1e3


def main() -> int:
    import torch_neuronx  # noqa: F401
    dev = torch.device("neuron")
    t = load()
    sync = lambda: t.synchronize(dev)  # noqa: E731
    bf = torch.bfloat16
    g0 = torch.Generator().manual_seed(0)
    x, x0, sk = (torch.randn(N, C, generator=g0).to(bf).to(dev) for _ in range(3))
    dr, dh = ((torch.randn(N, C, generator=g0) * 1e-3).to(bf).to(dev) for _ in range(2))
    s = torch.tensor([0.9, 0.4]).to(dev)
    res = {}
    # w = 1: bitwise against the existing kernels
    r0, h0, rs0 = t.mix_norm_fwd[2](x, x0, sk, s)
    r1, h1, rs1 = t.mix_norm_fwd_w[2](x, x0, sk, torch.tensor([0.9, 0.4, 1.0]).to(dev))
    dt0, dx00, ds0 = t.mix_norm_bwd4[2](dh, dr, r0, rs0, x, sk, x0, s, None, None, False)
    dt1, dsk1, dx01, ds1 = t.mix_norm_bwd4w[2](dh, dr, r0, rs0, x, sk, x0, torch.tensor([0.9, 0.4, 1.0]).to(dev), None)
    eq = {"r": torch.equal(r0.cpu(), r1.cpu()), "h": torch.equal(h0.cpu(), h1.cpu()), "rstd": torch.equal(rs0.cpu(), rs1.cpu()),
          "dt": torch.equal(dt0.cpu(), dt1.cpu()), "dskip==dt": torch.equal(dt0.cpu(), dsk1.cpu()),
          "dx0": torch.equal(dx00.cpu(), dx01.cpu()), "ds": torch.equal(ds0.cpu(), ds1.cpu()[:2])}
    res["w1_bitwise"] = eq
    print(json.dumps(res), flush=True)
    # w = 1.37 against fp32
    w = 1.37
    xf, x0f, skf = x.float().cpu(), x0.float().cpu(), sk.float().cpu()
    sf = torch.tensor([0.9, 0.4, w], requires_grad=True)
    xr, x0r, skr = (v.clone().requires_grad_(True) for v in (xf, x0f, skf))
    rr = sf[0] * (xr + sf[2] * skr) + sf[1] * x0r
    rstd = torch.rsqrt(rr.square().mean(-1, keepdim=True) + 1.1920928955078125e-07)
    hh = rr * rstd
    torch.autograd.backward([rr, hh], [dr.float().cpu(), dh.float().cpu()])
    s3 = torch.tensor([0.9, 0.4, w]).to(dev)
    r2, h2, rs2 = t.mix_norm_fwd_w[2](x, x0, sk, s3)
    dt2, dsk2, dx02, ds2 = t.mix_norm_bwd4w[2](dh, dr, r2, rs2, x, sk, x0, s3, None)
    errs = {"r": rel(r2, rr.detach()), "h": rel(h2, hh.detach()), "dx": rel(dt2, xr.grad), "dskip": rel(dsk2, skr.grad),
            "dx0": rel(dx02, x0r.grad), "ds": rel(ds2, sf.grad)}
    res["w137_rel_err"] = errs
    print(json.dumps(res), flush=True)

    xs = [v.clone().requires_grad_(True) for v in (x, x0, sk)]
    sp = torch.tensor([0.9, 0.4]).to(dev).requires_grad_(True)
    s3p = torch.tensor([0.9, 0.4, w]).to(dev).requires_grad_(True)
    t.GRAD_ACC_FUSED = True

    def run(weighted):
        def step():
            for _ in range(9):
                t._GRAD_PENDING.clear()
                if weighted:
                    r, h, _ = t._MixNormW.apply(xs[0], xs[1], xs[2], s3p)
                else:
                    r, h, _ = t._MixNorm.apply(xs[0], xs[1], xs[2], sp)
                torch.autograd.backward([r, h], [dr, dh])
            t._GRAD_PENDING.clear()
            for v in (*xs, sp, s3p):
                v.grad = None
        return step

    res["plain_9blocks_ms"] = timed(run(False), sync)
    res["weighted_9blocks_ms"] = timed(run(True), sync)
    res["pass"] = bool(all(eq.values()) and all(v < 1e-2 for v in errs.values()))
    print(json.dumps(res), flush=True)
    Path(sys.argv[1]).write_text(json.dumps(res, indent=2) + "\n")
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
