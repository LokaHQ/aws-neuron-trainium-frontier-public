"""Single-core check: which torch reconstruction of fa_attn_fwd_pm's saved Q^T/K^T/V^T is bitwise exact.

Usage (repository root, native venv, runtime-deps on PYTHONPATH, one visible LNC2 core):
    NEURON_RT_VISIBLE_CORES=0 python3 autoresearch/runs/42-width1536-fast/support/check_attn_transposes.py OUT.json
Runs the forward kernel at the training shape (192 heads x 1024 x 128) and compares its qT/kT/vT outputs with
x.transpose(1, 2) (natural row order) and with the partition-major un-permutation (row p*NT + j = token j*128 + p),
timing each reconstruction. Unscored diagnostic.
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
BH, S, D = 192, 1024, 128


def main() -> None:
    import torch_neuronx  # noqa: F401
    spec = importlib.util.spec_from_file_location("candidate42", RUN / "train.py")
    t = importlib.util.module_from_spec(spec)
    sys.modules["candidate42"] = t
    spec.loader.exec_module(t)
    dev = torch.device("neuron")
    g = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(BH, S, D, generator=g).bfloat16().to(dev) for _ in range(3))
    o, lse, qT, kT, vT = t.fa_attn_fwd_pm[2](q, k, v, 0.08838834764831845)
    nt = S // 128
    cands = {"transpose": lambda x: x.transpose(1, 2).contiguous(),
             "pm_unpermute": lambda x: x.view(BH, 128, nt, D).permute(0, 3, 2, 1).reshape(BH, D, S).contiguous()}
    out = {}
    for name, fn in cands.items():
        eq = [bool(torch.equal(fn(x).cpu(), xt.cpu())) for x, xt in ((q, qT), (k, kT), (v, vT))]
        times = []
        for _ in range(10):
            t0 = time.perf_counter()
            fn(q)
            t.synchronize(dev)
            times.append(time.perf_counter() - t0)
        out[name] = {"bitwise_equal_q_k_v": eq, "ms_per_tensor": statistics.median(times) * 1e3}
    Path(sys.argv[1]).write_text(json.dumps(out, indent=2) + "\n")
    print("ATTN-T " + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
