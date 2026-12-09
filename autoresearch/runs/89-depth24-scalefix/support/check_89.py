"""CPU check for 89 (RESID_SCALE_FROZEN): at initialization (s0 = 1) the model computes run 88's logits exactly;
with every block's s0 moved away from 1, run 88's logits change and run 89's do not; after a backward pass
block_scales[:, 0] has an all-zero gradient while block_scales[:, 1] (the x0 mix) and every per-head memory gain
receive non-zero gradients.

Usage: uv run --locked python autoresearch/runs/89-depth24-scalefix/support/check_89.py
Small config (6 blocks of width 256, 2 value-embedding layers, 2 host-memory heads of 64); eager CPU path.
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


def build(t, cfg):
    t.COMPUTE_DTYPE = torch.float32
    config = t.GPTConfig(**{**t.asdict(t.build_config()), **cfg})
    torch.manual_seed(1)
    model = t.GPT(config)
    model.init_weights()
    with torch.no_grad():
        for p in model.parameters():          # non-zero everything trainable so the comparison is meaningful
            if p.ndim == 2 and p.abs().sum() == 0:
                p.normal_(0, 0.02)
    return model


def main() -> int:
    t89 = load("t89", ROOT / "autoresearch/runs/89-depth24-scalefix/train.py")
    t88 = load("t88", ROOT / "autoresearch/runs/88-hostmem-77b/train.py")
    cfg = dict(sequence_len=64, vocab_size=t89.TOKENIZER_VOCAB_SIZE, n_layer=6, n_head=2, n_embd=256,
               value_embeds=2, hostmem_heads=2, hostmem_rows=1009, hostmem_dim=64, hostmem_prime=1009,
               hostmem_spec=((3, 5), (7, 11, 13)))
    idx = torch.randint(0, 1000, (2, 64), generator=torch.Generator().manual_seed(2))
    mem = torch.randn(2, 64, 128, generator=torch.Generator().manual_seed(3), requires_grad=True)
    m88, m89 = build(t88, cfg), build(t89, cfg)
    with torch.no_grad():
        init88, init89 = m88(idx, mem=mem), m89(idx, mem=mem)
        same_init = torch.equal(init88, init89)
        for m in (m88, m89):
            m.block_scales[:, 0].fill_(2.5)
        moved88, moved89 = m88(idx, mem=mem), m89(idx, mem=mem)
    s0_ignored = torch.equal(moved89, init89)
    s0_used_by_88 = not torch.equal(moved88, init88)
    print("logits equal to run 88 at init:", same_init)
    print("s0 ignored by 89:", s0_ignored, "| s0 still used by 88:", s0_used_by_88)

    loss = m89(idx, targets=torch.roll(idx, -1, 1), mem=mem)
    loss.backward()
    g = m89.block_scales.grad
    s0_zero = g is not None and bool((g[:, 0] == 0).all())
    s1_live = g is not None and bool((g[:, 1] != 0).all())
    gains = [b.attn.mem_gain for b in m89.transformer.h if b.attn.mem_gain is not None]
    gains_live = len(gains) == 4 and all(p.grad is not None and bool((p.grad != 0).all()) for p in gains)
    print("block_scales grad s0 all zero:", s0_zero, "| s1 all non-zero:", s1_live, "| gains live:", gains_live)
    ok = same_init and s0_ignored and s0_used_by_88 and s0_zero and s1_live and gains_live
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
