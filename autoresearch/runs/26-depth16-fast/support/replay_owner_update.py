"""Replay one dumped packed owner update on CPU and report where it departs from the device result.

Usage (repository root, native venv, runtime-deps on PYTHONPATH):
    python3 autoresearch/runs/26-depth16-fast/support/replay_owner_update.py <owner-dump.pt>
The dump comes from support/flag_bisect.py (BISECT_DUMP): the exact inputs of one rank's compiled
`_anvil_owner_core` call and its device output. This reruns the trainer's update eagerly in fp32 on
the CPU with the same inputs, prints per-unit intermediate quantities of `_anvil_tensor_core`
(Frobenius divisor, Newton-Schulz growth, equalizer norms) and compares both updates per unit.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import torch

RUN = Path(__file__).resolve().parents[1]


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def intermediates(t, g, velocity, rails) -> list:
    """Per-unit quantities of `_anvil_tensor_core` up to the orthogonalized direction."""
    v0 = velocity[0].clone().lerp_(g, 1.0 - rails[1])
    v1 = velocity[1].clone().lerp_(g, 1.0 - t.ANVIL_SLOW_BETA)
    blend = rails[2] * v0 + (1.0 - rails[2]) * v1
    mixed = g.lerp(blend, rails[0])
    x = mixed.bfloat16()
    tall = x.shape[-2] > x.shape[-1]
    gram = x.mT @ x if tall else x @ x.mT
    trace = gram.diagonal(dim1=-2, dim2=-1).float().sum(-1)[..., None, None]
    divisor = trace.clamp_min(0.0).sqrt() * t.ANVIL_FROBENIUS_MARGIN + t.ANVIL_FROBENIUS_EPS
    x = (x.float() / divisor).bfloat16()
    norms = [x.float().norm(dim=(-2, -1))]
    sigma = [torch.linalg.matrix_norm(x.float(), ord=2)]
    gram = (gram.float() / divisor.square()).bfloat16()
    for index, (a, b, c) in enumerate(t.ANVIL_MAPS):
        if index > 0:
            gram = x.mT @ x if tall else x @ x.mT
        polynomial = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.baddbmm(x, x, polynomial, beta=a) if tall else torch.baddbmm(x, polynomial, x, beta=a)
        norms.append(x.float().norm(dim=(-2, -1)))
    rows = []
    for u in range(x.shape[0]):
        rows.append({"unit": u, "grad_norm": g[u].norm().item(), "mixed_norm": mixed[u].norm().item(),
                     "divisor": divisor[u].item(), "sigma_max_after_normalization": sigma[0][u].item(),
                     "ns_norms": [round(n[u].item(), 4) for n in norms]})
    return rows


def main() -> None:
    t = load("candidate26", RUN / "train.py")
    d = torch.load(sys.argv[1])
    g, w = d["g"].float(), d["w"].clone()
    k = w.shape[0]
    rows = intermediates(t, g, d["velocity"], d["rails"])
    w_cpu = w.clone()
    t._anvil_tensor_core(g, w_cpu, d["velocity"].clone(), d["second"].clone(), d["lr"], d["rails"])
    device_after = d["w_after"]
    for u in range(k):
        rows[u]["cpu_update_norm"] = (w_cpu[u] - w[u]).norm().item()
        rows[u]["device_update_norm"] = (device_after[u] - w[u]).norm().item()
        rows[u]["second_min"] = d["second"][u].min().item()
        rows[u]["second_max"] = d["second"][u].max().item()
    print("REPLAY " + json.dumps({"unit_shape": list(w.shape[1:]), "lr": d["lr"].item(),
                                  "rails": d["rails"].tolist(), "units": rows}))


if __name__ == "__main__":
    main()
