"""Single-core device check of 90's memory-route MLP kernels (mlp8m_fwd_y, mlp8m_hidden) and _mem_mlp_bwd.

Usage (repository root, native venv, runtime-deps on PYTHONPATH, one visible LNC2 core, device otherwise idle):
    NEURON_RT_VISIBLE_CORES=0 python3 autoresearch/runs/90-depth20-memroutes/support/check_mlp8m.py OUT.json
At the training shape (16 x 1024 rows, width 1536, MLP 4608, memory 512):
  zero M: mlp8m_fwd_y / mlp8m_hidden must be torch.equal to mlp8_fwd_y / mlp8_hidden (the memory blocks add exact
          zeros to the same PSUM accumulation with the same scale);
  random M: outputs against an fp32 reference relu(x W1^T + xm M^T)^2 W2^T, with the relative error of the
          unchanged kernels against their own fp32 reference as the bound (FP8 tolerance unchanged);
  bwd: _mem_mlp_bwd against fp32 dh M and dh^T xm.
Times are pipelined medians per call. Unscored diagnostic: no training, checkpoint or scorer.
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
B, T, C, H, CM = 16, 1024, 1536, 4608, 512
M = B * T


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def timed(fn, sync, n=10, warm=2, reps=3):
    for _ in range(warm):
        out = fn()
    sync()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        for _ in range(n):
            out = fn()
        sync()
        times.append((time.perf_counter() - t0) / n)
    return out, statistics.median(times) * 1e3


def rel(a, b):
    a, b = a.float().cpu(), b.float().cpu()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def main() -> int:
    import torch_neuronx  # noqa: F401
    dev = torch.device("neuron")
    t = load("candidate90", RUN / "train.py")
    sync = lambda: t.synchronize(dev)  # noqa: E731
    g = torch.Generator().manual_seed(0)
    bf = torch.bfloat16
    x = t.norm(torch.randn(M, C, generator=g)).to(bf)
    xm = t.mem_norm(torch.randn(M, CM, generator=g) * 0.1).to(bf)
    resid = torch.randn(M, C, generator=g).to(bf)
    w1 = torch.randn(H, C, generator=g) * 0.02
    w2 = torch.randn(C, H, generator=g) * 0.02
    wm = torch.randn(H, CM, generator=g) * 0.02
    xd, xmd, rd = x.to(dev), xm.to(dev), resid.to(dev)
    out = {"shape": {"rows": M, "width": C, "hidden": H, "memory": CM}}

    w1b, w2b, sc = t._fp8_mlp_prep(w1.to(dev), w2.to(dev))
    y0, t_y0 = timed(lambda: t.mlp8_fwd_y[2](xd, rd, w1b, w2b, sc), sync)
    r0, t_r0 = timed(lambda: t.mlp8_hidden[2](xd, w1b, sc), sync)
    a, mz, b, scz = t._fp8_mlpm_prep(w1.to(dev), torch.zeros(H, CM).to(dev), w2.to(dev))
    y1, t_y1 = timed(lambda: t.mlp8m_fwd_y[2](xd, xmd, rd, a, mz, b, scz), sync)
    r1, t_r1 = timed(lambda: t.mlp8m_hidden[2](xd, xmd, a, mz, scz), sync)
    out["zero_m"] = {"y_equal": bool(torch.equal(y0.cpu(), y1.cpu())), "r_equal": bool(torch.equal(r0.cpu(), r1.cpu())),
                     "ms": {"mlp8_fwd_y": t_y0, "mlp8m_fwd_y": t_y1, "mlp8_hidden": t_r0, "mlp8m_hidden": t_r1}}

    xf, xmf, rf = x.float(), xm.float(), resid.float()
    w1f, w2f, wmf = w1.to(bf).float(), w2.to(bf).float(), wm.to(bf).float()
    ref_r0 = torch.relu(xf @ w1f.t())
    ref_y0 = rf + ref_r0.square() @ w2f.t()
    ref_r = torch.relu(xf @ w1f.t() + xmf @ wmf.t())
    ref_y = rf + ref_r.square() @ w2f.t()
    a, m_, b, scm = t._fp8_mlpm_prep(w1.to(dev), wm.to(dev), w2.to(dev))
    y2 = t.mlp8m_fwd_y[2](xd, xmd, rd, a, m_, b, scm)
    r2 = t.mlp8m_hidden[2](xd, xmd, a, m_, scm)
    sync()
    base = {"y": rel(y0, ref_y0), "r": rel(r0, ref_r0)}
    new = {"y": rel(y2, ref_y), "r": rel(r2, ref_r)}
    out["random_m"] = {"rel_err_unchanged_kernels": base, "rel_err_memory_kernels": new}
    fwd_ok = all(new[k] <= 2.0 * base[k] + 1e-3 for k in new)

    dh = (torch.randn(M, H, generator=g) * 1e-3).to(bf)
    dhd = dh.to(dev)
    (dxm, dwm), t_b = timed(lambda: t._compiled("mem_mlp_bwd", t._mem_mlp_bwd)(dhd, xmd, m_), sync)
    x1d, w1d = xd, w1b
    _, t_w = timed(lambda: t._compiled("fp8_bwd_ref", t._fp8_mlp_bwd)(rd, x1d, r0, dhd), sync)
    ref_dxm = dh.float() @ wmf
    ref_dwm = dh.float().t() @ xmf
    out["bwd"] = {"rel_dxm": rel(dxm, ref_dxm), "rel_dwm": rel(dwm, ref_dwm), "ms": t_b,
                  "ms_existing_mlp_wgrad": t_w}
    bwd_ok = out["bwd"]["rel_dxm"] < 1e-2 and out["bwd"]["rel_dwm"] < 1e-2
    out["pass"] = bool(out["zero_m"]["y_equal"] and out["zero_m"]["r_equal"] and fwd_ok and bwd_ok)
    Path(sys.argv[1]).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
