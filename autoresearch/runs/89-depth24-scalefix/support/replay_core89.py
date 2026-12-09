"""Replay run 89's Anvil owner core on CPU from an NAN_OPT_FROM dump, expression by expression.

Usage (repository root, native venv): python3 autoresearch/runs/89-depth24-scalefix/support/replay_core89.py DUMP.pt
Mirrors `_anvil_tensor_core` for the dumped owner chunk (both matrices of the k-stack) and prints, per
intermediate, the non-finite count and max |value| of the dumped slot, then the first intermediate that is
non-finite. CPU matmuls differ in rounding from TensorE, so the magnitudes matter more than exact equality.
Unscored diagnostic: no training, checkpoint or scorer.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

RUN = Path(__file__).resolve().parents[1]


def main() -> int:
    spec = importlib.util.spec_from_file_location("t89core", RUN / "train.py")
    t = importlib.util.module_from_spec(spec)
    sys.modules["t89core"] = t
    spec.loader.exec_module(t)
    d = torch.load(sys.argv[1], map_location="cpu")
    slot = d["slot"]
    g, w, velocity, second = d["g"].float(), d["master"].clone(), d["velocity"].clone(), d["second"].clone()
    lr, rails = d["lr"][0], d["lr"][1:]
    first = []

    def chk(name, v):
        s = v[slot].float()
        bad = int((~torch.isfinite(s)).sum())
        top = float(torch.nan_to_num(s, 0.0, 0.0, 0.0).abs().max()) if s.numel() else 0.0
        print(f"{name:28s} shape {tuple(v.shape)} dtype {str(v.dtype):15s} nonfinite {bad:9d} absmax {top:.6g}")
        if bad and not first:
            first.append(name)

    print("step", d["step"], "slot", slot, "lr", float(lr), "rails", rails.tolist())
    chk("g", g)
    chk("w (master before)", w)
    chk("velocity[0]", velocity[0])
    chk("velocity[1]", velocity[1])
    chk("second", second)
    velocity[0].lerp_(g, 1.0 - rails[1])
    velocity[1].lerp_(g, 1.0 - t.ANVIL_SLOW_BETA)
    chk("velocity[0] after", velocity[0])
    chk("velocity[1] after", velocity[1])
    blend = rails[2] * velocity[0] + (1.0 - rails[2]) * velocity[1]
    mixed = g.lerp(blend, rails[0])
    chk("mixed", mixed)
    x = mixed.bfloat16()
    tall = x.shape[-2] > x.shape[-1]
    gram = x.mT @ x if tall else x @ x.mT
    chk("gram (raw)", gram)
    trace = gram.diagonal(dim1=-2, dim2=-1).float().sum(-1)[..., None, None]
    print("trace per matrix", trace.flatten().tolist())
    divisor = trace.clamp_min(0.0).sqrt() * t.ANVIL_FROBENIUS_MARGIN + t.ANVIL_FROBENIUS_EPS
    print("divisor per matrix", divisor.flatten().tolist(), "frobenius fp32", [float(m.norm()) for m in mixed])
    x = (x.float() / divisor).bfloat16()
    gram = (gram.float() / divisor.square()).bfloat16()
    chk("x normalized", x)
    chk("gram normalized", gram)
    for index, (a, b, c) in enumerate(t.ANVIL_MAPS):
        if index > 0:
            gram = x.mT @ x if tall else x @ x.mT
        polynomial = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        x = (torch.baddbmm(x, x, polynomial, beta=a) if tall else torch.baddbmm(x, polynomial, x, beta=a))
        chk(f"map {index} gram", gram)
        chk(f"map {index} polynomial", polynomial)
        chk(f"map {index} x", x)
    red_dim = -1 if w.shape[-2] >= w.shape[-1] else -2
    power = x.float().square().mean(dim=red_dim, keepdim=True)
    lanes = x.size(red_dim)
    chk("power", power)
    norm_before = (power.sum(dim=(-2, -1), keepdim=True) * lanes).sqrt()
    second.lerp_(power, 0.1)
    gain = second.clamp_min(1e-10).rsqrt()
    chk("second after", second)
    chk("gain", gain)
    norm_after = ((power * lanes) * gain.square()).sum(dim=(-2, -1), keepdim=True).sqrt()
    print("norm_before", norm_before.flatten().tolist(), "norm_after", norm_after.flatten().tolist())
    update = x * (gain * norm_before / norm_after.clamp_min(1e-10)).to(x.dtype)
    chk("update", update)
    effective_lr = lr * max(1.0, w.shape[-2] / w.shape[-1]) ** 0.5
    aligned = (velocity[1] * w) >= 0
    w.sub_(effective_lr * update.float() + effective_lr * t.WEIGHT_DECAY * w * aligned)
    chk("w (master after)", w)
    print("FIRST NONFINITE:", first[0] if first else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
