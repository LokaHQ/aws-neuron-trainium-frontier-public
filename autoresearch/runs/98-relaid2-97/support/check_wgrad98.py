"""Single-core device check of run 98's WGRAD8 (FP8 weight gradients) against the bf16 compiled wgrad graphs.

Usage (repository root, native venv, runtime-deps on PYTHONPATH, one visible LNC2 core, device otherwise idle):
    NEURON_RT_VISIBLE_CORES=0 python3 autoresearch/runs/98-relaid2-97/support/check_wgrad98.py OUT.json
At the training shapes (16,384 rows): MLP dW1 = dh^T x [6144, 1536], dW2 = dy^T r^2 [1536, 6144] and QKV dW = g^T x
[4608, 1536]. Reports the relative L2 error and cosine of the FP8 result against an fp32 CPU reference of the same bf16
inputs, next to the bf16 graph's own error, and the pipelined ms per call of each. Not bitwise by design.
Pass: FP8 relative L2 < 0.06 and cosine > 0.998 on every GEMM.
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
N, C, H, Q = 16384, 1536, 6144, 4608


def load():
    spec = importlib.util.spec_from_file_location("t98w", RUN / "train.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["t98w"] = m
    spec.loader.exec_module(m)
    return m


def err(x, ref):
    x, ref = x.float().cpu(), ref.float()
    rel = float((x - ref).norm() / ref.norm().clamp_min(1e-30))
    cos = float(torch.nn.functional.cosine_similarity(x.reshape(1, -1), ref.reshape(1, -1)))
    return {"rel_l2": rel, "cos": cos}


def timed(fn, sync, n=5, reps=3):
    for _ in range(2):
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
    g0 = torch.Generator().manual_seed(0)
    bf = torch.bfloat16
    # gradient-like operands: Student-t-ish heavy tails (randn / sqrt(chi2)), activations RMS-normed / relu
    def heavy(*shape, scale):
        z = torch.randn(*shape, generator=g0)
        return (z / (torch.rand(*shape, generator=g0) * 0.9 + 0.1).sqrt() * scale).to(bf)
    x = torch.randn(N, C, generator=g0).to(bf)                       # normed input (unit RMS)
    dh = heavy(N, H, scale=1e-6)
    dy = heavy(N, C, scale=1e-6)
    r = torch.relu(torch.randn(N, H, generator=g0) * 0.7).to(bf)
    g = heavy(N, Q, scale=1e-6)
    cases = {"mlp_dw1 (dh^T x)": (dh, x, False), "mlp_dw2 (dy^T r^2)": (dy, r, True), "qkv_dw (g^T x)": (g, x, False)}
    bf16_graph = torch.compile(lambda a, b: (a.t() @ b).float(), backend="neuron", dynamic=False)
    bf16_graph_sq = torch.compile(lambda a, b: (a.t() @ (b * b)).float(), backend="neuron", dynamic=False)
    res, ok = {}, True
    for name, (a, b, sq) in cases.items():
        ref = a.float().t() @ (b.float() * b.float() if sq else b.float())
        ad, bd = a.to(dev), b.to(dev)
        f8 = t._wgrad8(ad, bd, square_b=sq)
        gb = (bf16_graph_sq if sq else bf16_graph)(ad, bd)
        e8, eb = err(f8, ref), err(gb, ref)
        res[name] = {"fp8": e8, "bf16_graph": eb,
                     "ms_fp8": timed(lambda: t._wgrad8(ad, bd, square_b=sq), sync),
                     "ms_bf16": timed(lambda: (bf16_graph_sq if sq else bf16_graph)(ad, bd), sync)}
        ok &= e8["rel_l2"] < 0.06 and e8["cos"] > 0.998
        # quantize-once variant: amax, two quant8 passes, then the fp8-input GEMM (and the GEMM alone)
        try:
            fq = t._wgrad8q(ad, bd, square_b=sq)
            res[name]["fp8q"] = err(fq, ref)
            res[name]["ms_fp8q"] = timed(lambda: t._wgrad8q(ad, bd, square_b=sq), sync)
            sc = t._wgrad8_scales(ad, bd, sq)
            a8, b8 = t.quant8[2](ad, sc, 0), t.quant8[2](bd, sc, 1, sq)
            res[name]["ms_fp8q_gemm_only"] = timed(lambda: t.wgrad8f[2](a8, b8, sc), sync)
            res[name]["ms_quant_both"] = timed(lambda: (t.quant8[2](ad, sc, 0), t.quant8[2](bd, sc, 1, sq)), sync)
        except Exception as exc:  # report and keep the other measurements
            res[name]["fp8q_error"] = f"{type(exc).__name__}: {exc}"[:400]
        print(json.dumps({name: res[name]}), flush=True)
    res["pass"] = bool(ok)
    print(json.dumps(res, indent=1), flush=True)
    Path(sys.argv[1]).write_text(json.dumps(res, indent=2) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
