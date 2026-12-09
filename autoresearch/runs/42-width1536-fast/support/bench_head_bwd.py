"""Single-core timing of the compiled head backward: one 16,384-row graph vs row blocks.

Usage (repository root, native venv, runtime-deps on PYTHONPATH, one visible LNC2 core):
    NEURON_RT_VISIBLE_CORES=0 python3 autoresearch/runs/42-width1536-fast/support/bench_head_bwd.py OUT.json
Times torch.compile(neuron) of 42's `_head_bwd` at HEAD_BWD_ROW_BLOCK in (0, 8192, 4096) on identical inputs
(median of 10 synchronized calls after 2 warm-ups) and reports each blocked result's largest relative
difference to the single graph (fp32 summation order only).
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
M, C, V = 16384, 1536, 32768


def main() -> None:
    import torch_neuronx  # noqa: F401
    spec = importlib.util.spec_from_file_location("candidate42", RUN / "train.py")
    t = importlib.util.module_from_spec(spec)
    sys.modules["candidate42"] = t
    spec.loader.exec_module(t)
    dev = torch.device("neuron")
    g = torch.Generator().manual_seed(0)
    dz = (torch.randn(M, V, generator=g) * 1e-5).bfloat16().to(dev)
    x = torch.randn(16, 1024, C, generator=g).bfloat16().to(dev)
    w = (torch.randn(V, C, generator=g) * 0.02).to(dev)
    out, ref = {}, None
    for blk in (0, 8192, 4096):
        t.HEAD_BWD_ROW_BLOCK = blk
        fn = torch.compile(t._head_bwd, backend="neuron", dynamic=False)
        for _ in range(2):
            res = fn(dz, x, w)
        t.synchronize(dev)
        times = []
        for _ in range(10):
            t0 = time.perf_counter()
            res = fn(dz, x, w)
            t.synchronize(dev)
            times.append(time.perf_counter() - t0)
        res = [v.float().cpu() for v in res]
        out[f"block_{blk}_ms"] = statistics.median(times) * 1e3
        if ref is None:
            ref = res
        else:
            out[f"block_{blk}_max_rel_diff"] = max(((a - b).abs().max() / a.abs().max()).item() for a, b in zip(ref, res))
        torch._dynamo.reset()
    Path(sys.argv[1]).write_text(json.dumps(out, indent=2) + "\n")
    print("HEADBWD " + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
