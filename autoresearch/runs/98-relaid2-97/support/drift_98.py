"""CPU drift check of the one-byte table modes (98 compression ladder): the same model, batches and gradients through
HostMemory in the reference (fp32/bf16), TABLE_INT8 and TABLE_INT8 + TABLE_MOM8 modes; reports per-table relative L2
difference and cosine of the trained rows against the reference after N updates.

Usage: uv run --locked python autoresearch/runs/98-relaid2-97/support/drift_98.py
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_98 as c  # noqa: E402

RUN = c.ROOT / "autoresearch/runs/98-relaid2-97/train.py"


def train_tables(env: dict, steps: int = 40):
    t = c.load(f"t98d{len(env)}", RUN, env)
    t.OM_SCRATCH_SLOTS, t.OM_MINS = (1 << 20, 1 << 20), (1, 1)
    model = c.build(t, om=True, external=True)
    g = torch.Generator().manual_seed(5)
    seqs = [torch.randint(0, 600, (2, 64), generator=g) for _ in range(4)]
    with tempfile.TemporaryDirectory() as root:
        os.environ["HOSTMEM_SHM_ROOT"] = root
        hm = t.HostMemory(model.config, 2, 64, torch.device("cpu"), None)
        batches = [seqs[i % 4] for i in range(steps + 2)]
        tg = [torch.roll(b, -1, 1) for b in batches]
        elig = [hm.observe(b, y) for b, y in zip(batches, tg)]
        hm.gather(batches[0], elig[0])
        for s in range(steps):
            hm.gather(batches[s + 1], elig[s + 1])
            model.zero_grad(set_to_none=True)
            model(batches[s], targets=tg[s], mem=hm._mems[s % 2]).backward()
            hm.push(s, 1.0)
        hm.drain()
        out = {"hashed": hm._table(0, hm.om_start).float(), "om": hm._table(hm.om_start, sum(hm.om_rows)).float()}
        hm.close()
    return out


def main() -> int:
    ref = train_tables({})
    ok = True
    for name, env in (("int8", {"R98_TABLE_INT8": "1"}), ("int8+mom8", {"R98_TABLE_INT8": "1", "R98_TABLE_MOM8": "1"})):
        got = train_tables(env)
        for k in ("hashed", "om"):
            a, b = ref[k], got[k]
            rel = float((a - b).norm() / a.norm().clamp_min(1e-30))
            cos = float(torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0))
            print(f"{name:10s} {k:6s} rel L2 {rel:.4f} cosine {cos:.5f} (norm ref {float(a.norm()):.2f})")
            ok &= cos > 0.98
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
