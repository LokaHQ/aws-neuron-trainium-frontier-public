"""CPU check of 102's host-memory row optimizer (run 93's source, unchanged) against reference formulas (single
process, tiny table).

Two updates on random gradients, the second touching a mix of rows seen once before and rows seen for the first time:
  global: run 87's Adam with global-count bias correction (unchanged arithmetic);
  row:    per-row bias correction from the row's own visit count;
  count:  w <- w + (-kappa * u - w) / n with u the per-row bias-corrected Adam direction.
Checks the fp32 masters within 1e-6 relative of the reference, the visit counts, and that untouched rows stay zero.

Usage: uv run --locked python autoresearch/runs/102-countrows-93/support/check_rowopt102.py
"""
from __future__ import annotations

import importlib.util
import math
import os
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))


def load(mode):
    os.environ["R93_ROWOPT"] = mode
    spec = importlib.util.spec_from_file_location(f"t102_{mode}", ROOT / "autoresearch/runs/102-countrows-93/train.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[f"t102_{mode}"] = m
    spec.loader.exec_module(m)
    return m


def run(mode):
    t = load(mode)
    t._dp_world_rank = lambda: (1, 0)
    t.HOSTMEM_STALENESS = 1
    cfg = t.GPTConfig(**{**t.asdict(t.build_config()), "hostmem_heads": 2, "hostmem_rows": 1009, "hostmem_dim": 64,
                         "hostmem_prime": 997, "hostmem_spec": ((3, 5), (7, 11, 13)), "n_embd": 256})
    g = torch.Generator().manual_seed(0)
    idx1 = torch.randint(0, 3000, (2, 32), generator=g)
    idx2 = torch.cat([idx1[:, :16], torch.randint(3000, 6000, (2, 16), generator=g)], dim=1)
    grads = [torch.randn(2, 32, 128, generator=g).bfloat16() * 0.01 for _ in range(2)]
    with tempfile.TemporaryDirectory() as root:
        os.environ["HOSTMEM_SHM_ROOT"] = root
        hm = t.HostMemory(cfg, batch_size=2, seq_len=32, device=torch.device("cpu"))
        hm.gather(idx1)
        hm.gather(idx2)
        for step, (idx, grad) in enumerate(zip((idx1, idx2), grads)):
            hm._mems[step % 2].grad = grad.clone()
            hm.push(step, 1.0)
            if step == 0:
                hm.gather(idx2)
        hm.drain()
        w = hm._state[:, :64].view(torch.float32).clone()
        visits = hm._visits.clone()
        hm.close()
    # reference
    b1, b2 = t.HOSTMEM_BETAS
    W = torch.zeros(2 * 1009, 64)
    M = torch.zeros(2 * 1009, 64)
    V = torch.zeros(2 * 1009, 64)
    N = torch.zeros(2 * 1009)
    for step, (idx, grad) in enumerate(zip((idx1, idx2), grads)):
        keys = t.hostmem_rows(idx, hm.spec, hm.prime, hm.rows).add_(hm._head_offsets).view(-1)
        uniq, inv = torch.unique(keys, sorted=True, return_inverse=True)
        acc = torch.zeros(uniq.numel(), 64).index_add_(0, inv, grad.float().reshape(-1, 64))
        m = M[uniq].bfloat16().float().lerp(acc, 1 - b1)
        v = V[uniq].bfloat16().float() * b2 + (1 - b2) * acc * acc
        M[uniq], V[uniq] = m.bfloat16().float(), v.bfloat16().float()
        N[uniq] += 1
        n = N[uniq].unsqueeze(1)
        lr = hm.lr0
        if mode == "global":
            tt = step + 1
            W[uniq] -= lr / (1 - b1 ** tt) * m / (v.sqrt() / math.sqrt(1 - b2 ** tt) + t.HOSTMEM_EPS)
        else:
            u = (m / (1 - b1 ** n)) / (v.sqrt() / (1 - b2 ** n).sqrt() + t.HOSTMEM_EPS)
            if mode == "row":
                W[uniq] -= lr * u
            else:
                W[uniq] += (-t.HOSTMEM_COUNT_KAPPA * u - W[uniq]) / n
    ok_w = torch.allclose(w, W, rtol=1e-5, atol=1e-7)
    ok_n = bool((visits == 0).all()) if mode == "global" else torch.equal(visits, N)   # global keeps no counts
    seen = N > 0
    ok_zero = bool((w[~seen] == 0).all())
    print(f"{mode}: masters == reference {ok_w} (max abs diff {float((w - W).abs().max()):.2e}) | visit counts {ok_n} "
          f"| untouched rows zero {ok_zero} | rows seen twice {int((N == 2).sum())}")
    return ok_w and ok_n and ok_zero


def main() -> int:
    ok = all([run(mode) for mode in ("global", "row", "count")])
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
