"""Single-core timing of the compiled MLP weight-gradient graph: one 16,384-row GEMM pair vs 8,192-row blocks.

Usage (repository root, native venv, runtime-deps on PYTHONPATH, one visible LNC2 core):
    NEURON_RT_VISIBLE_CORES=0 python3 autoresearch/runs/42-width1536-fast/support/bench_wgrad.py OUT.json
Times torch.compile(neuron) of 42's `_fp8_mlp_bwd` with WGRAD_ROW_BLOCK = 8192 against the same function with
blocking disabled, on identical bf16 inputs (median of 20 synchronized calls after 3 warm-ups), and reports the
blocked result's relative difference to the single GEMM (fp32 summation order only).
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
M, C, H = 16384, 1536, 4608


def main() -> None:
    import torch_neuronx  # noqa: F401
    spec = importlib.util.spec_from_file_location("candidate42", RUN / "train.py")
    t = importlib.util.module_from_spec(spec)
    sys.modules["candidate42"] = t
    spec.loader.exec_module(t)
    dev = torch.device("neuron")
    g = torch.Generator().manual_seed(0)
    dy, x = (torch.randn(M, C, generator=g) * 1e-3).bfloat16().to(dev), torch.randn(M, C, generator=g).bfloat16().to(dev)
    r, dh = torch.rand(M, H, generator=g).bfloat16().to(dev), (torch.randn(M, H, generator=g) * 1e-3).bfloat16().to(dev)
    out = {}
    results = {}
    for name, block in (("single", 10 ** 9), ("blocked", 8192)):
        t.WGRAD_ROW_BLOCK = block
        fn = torch.compile(t._fp8_mlp_bwd, backend="neuron", dynamic=False)
        for _ in range(3):
            res = fn(dy, x, r, dh)
        t.synchronize(dev)
        times = []
        for _ in range(20):
            t0 = time.perf_counter()
            res = fn(dy, x, r, dh)
            t.synchronize(dev)
            times.append(time.perf_counter() - t0)
        results[name] = [v.cpu() for v in res]
        out[f"{name}_ms"] = statistics.median(times) * 1e3
        torch._dynamo.reset()
    out["max_rel_diff"] = max(((a - b).abs().max() / a.abs().max()).item()
                              for a, b in zip(results["single"], results["blocked"]))
    Path(sys.argv[1]).write_text(json.dumps(out, indent=2) + "\n")
    print("WGRAD " + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
