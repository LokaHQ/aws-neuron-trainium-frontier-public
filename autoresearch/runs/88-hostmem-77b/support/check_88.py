"""CPU check for 88: at initialization (all per-head mem_gain = 0) the model computes run 87's logits exactly
(and so run 82's), and every per-head gain receives a gradient once the memory rows are non-zero.

Usage: uv run --locked python autoresearch/runs/88-hostmem-77b/support/check_88.py
Small config (6 blocks of width 256 (layers 2-3 have no value embedding), 2 value-embedding layers, 2 host-memory heads of 64); eager CPU path.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def main() -> int:
    t_new = load("t88", ROOT / "autoresearch/runs/88-hostmem-77b/train.py")
    t_old = load("t_new", ROOT / "autoresearch/runs/87-hostmem-out/train.py")
    torch.manual_seed(0)
    cfg = dict(sequence_len=64, vocab_size=t_new.TOKENIZER_VOCAB_SIZE, n_layer=6, n_head=2, n_embd=256,
               value_embeds=2, hostmem_heads=2, hostmem_rows=1009, hostmem_dim=64, hostmem_prime=1009,
               hostmem_spec=((3, 5), (7, 11, 13)))
    out = {}
    for name, t in (("87", t_old), ("88", t_new)):
        t.COMPUTE_DTYPE = torch.float32
        config = t.GPTConfig(**{**t.asdict(t.build_config()), **cfg})
        torch.manual_seed(1)
        model = t.GPT(config)
        model.init_weights()
        with torch.no_grad():
            for p in model.parameters():          # non-zero everything trainable so the comparison is meaningful
                if p.ndim == 2 and p.abs().sum() == 0:
                    p.normal_(0, 0.02)
        idx = torch.randint(0, 1000, (2, 64), generator=torch.Generator().manual_seed(2))
        mem = torch.randn(2, 64, 128, generator=torch.Generator().manual_seed(3), requires_grad=True)
        logits = model(idx, mem=mem)
        out[name] = (model, logits, mem, idx, t)
    same = torch.equal(out["87"][1], out["88"][1])
    print("logits equal at init:", same)
    model, logits, mem, idx, t = out["88"]
    gains = [b.attn.mem_gain for b in model.transformer.h if b.attn.mem_gain is not None]
    loss = model(idx, targets=torch.roll(idx, -1, 1), mem=mem)
    loss.backward()
    grads = [None if g.grad is None else [float(x) for x in g.grad.abs()] for g in gains]
    print("gains:", len(gains), "grad magnitudes:", grads)
    ok = same and len(gains) == 4 and all(g is not None and len(g) == 2 and min(g) > 0 for g in grads)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
