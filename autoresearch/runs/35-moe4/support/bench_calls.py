"""Single-core device timing of one FP8 expert call (_Fp8Mlp forward + backward) against row count, and of its parts.

Usage (repository root, native venv, one visible LNC2 core):
    NEURON_RT_VISIBLE_CORES=0 python3 autoresearch/runs/35-moe4/support/bench_calls.py OUT.json
Unscored timing: a linear fit of milliseconds against rows separates the per-call fixed cost (weight transposes and FP8
conversion, kernel launches) from the per-row cost. 42's dense MLP is one call at 8,192 rows (device batch 8) and the MoE
runs four calls of 2,304 rows, so the fixed cost is paid four times per layer.
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import torch
import torch_neuronx  # noqa: F401

RUN = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("cand", RUN / "train.py")
t = importlib.util.module_from_spec(spec)
sys.modules["cand"] = t
spec.loader.exec_module(t)
dev = torch.device("neuron")
t.COMPUTE_DTYPE = torch.bfloat16
t._COMPILED_FP8_PREP = torch.compile(t._fp8_mlp_prep, backend="neuron", dynamic=False)
t._COMPILED_FP8_BWD = torch.compile(t._fp8_mlp_bwd, backend="neuron", dynamic=False)
C, H = t.N_EMBD, 3 * t.N_EMBD
g = torch.Generator().manual_seed(7)
w1 = (torch.randn(H, C, generator=g) / 32).to(dev)
w2 = (torch.randn(C, H, generator=g) * 0.02).to(dev)
t._FP8_PREP_CACHE[id(w1)] = t._COMPILED_FP8_PREP(w1, w2)


def timed(fn, warm=3, iters=15):
    ts = []
    for i in range(warm + iters):
        s = time.perf_counter()
        fn()
        t.synchronize(dev)
        if i >= warm:
            ts.append(time.perf_counter() - s)
    ts.sort()
    return round(1000 * ts[len(ts) // 2], 3)


out = {"rows": {}}
for rows in (256, 1024, 2304, 4608, 8192):
    x = torch.nn.functional.rms_norm(torch.randn(rows, C, generator=g), (C,)).bfloat16().to(dev)
    dy = torch.randn(rows, C, generator=g).bfloat16().to(dev)
    zero = torch.zeros(rows, C, dtype=torch.bfloat16, device=dev)
    w1_, w2_ = w1, w2

    def fwd_bwd():
        xd = x.detach().clone().requires_grad_()
        t._Fp8Mlp.apply(xd, zero, w1_, w2_).backward(dy)

    def fwd_only():
        with torch.no_grad():
            t._Fp8Mlp.apply(x, zero, w1_, w2_)

    out["rows"][rows] = {"fwd_bwd_ms": timed(fwd_bwd), "fwd_ms": timed(fwd_only)}
    print(rows, out["rows"][rows], flush=True)
xs = sorted(out["rows"])
a, b = xs[0], xs[-1]
slope = (out["rows"][b]["fwd_bwd_ms"] - out["rows"][a]["fwd_bwd_ms"]) / (b - a)
out["fit_fwd_bwd"] = {"per_row_us": round(1000 * slope, 4), "fixed_ms": round(out["rows"][a]["fwd_bwd_ms"] - slope * a, 3)}
slope = (out["rows"][b]["fwd_ms"] - out["rows"][a]["fwd_ms"]) / (b - a)
out["fit_fwd"] = {"per_row_us": round(1000 * slope, 4), "fixed_ms": round(out["rows"][a]["fwd_ms"] - slope * a, 3)}
Path(sys.argv[1]).write_text(json.dumps(out, indent=1) + "\n")
print(out["fit_fwd_bwd"], out["fit_fwd"])
