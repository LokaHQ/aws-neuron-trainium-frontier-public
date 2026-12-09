"""CPU check that the four-hour source computes what a probe's source computed under that probe's R90 switches.

Usage (server, repository root, native venv; CPU only): python3 check_same_as_probe.py PROBE_TRAIN_PY KEY=VAL ...
Builds a small model (6 blocks of width 256, 2 host-memory heads) from each source at seed 1 and compares the logits,
the loss and every parameter gradient exactly.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import torch

RUN = Path(__file__).resolve().parents[1]
CFG = dict(sequence_len=64, n_layer=6, n_head=2, n_embd=256, value_embeds=2, hostmem_heads=2, hostmem_rows=1009,
           hostmem_dim=64, hostmem_prime=997, hostmem_spec=((3, 5), (7, 11, 13)))


def load(name, path, env):
    saved = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        spec.loader.exec_module(m)
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    return m


def run(t):
    t.COMPUTE_DTYPE = torch.float32
    cfg = {**t.asdict(t.build_config()), "vocab_size": t.TOKENIZER_VOCAB_SIZE, **CFG}
    torch.manual_seed(1)
    model = t.GPT(t.GPTConfig(**cfg))
    model.init_weights()
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim == 1 and p.abs().sum() == 0:
                p.add_(0.3)            # non-zero gains so the memory path is exercised
            if p.ndim == 2 and p.abs().sum() == 0:
                p.normal_(0, 0.02, generator=torch.Generator().manual_seed(p.numel()))
    idx = torch.randint(0, 1000, (2, 64), generator=torch.Generator().manual_seed(2))
    mem = torch.randn(2, 64, 128, generator=torch.Generator().manual_seed(3))
    loss = model(idx, targets=torch.roll(idx, -1, 1), mem=mem)
    loss.backward()
    return model, loss, {n: p.grad for n, p in model.named_parameters()}


def main() -> int:
    probe = Path(sys.argv[1])
    env = dict(a.split("=", 1) for a in sys.argv[2:])
    clean = {k: v for k, v in os.environ.items() if k.startswith("R90_")}
    assert not clean, f"R90 switches set in the environment: {clean}"
    m_probe, l_probe, g_probe = run(load("probe_src", probe, env))
    m_full, l_full, g_full = run(load("full_src", RUN / "train.py", {}))
    a, b = m_probe.config.__dict__, m_full.config.__dict__
    added = sorted(set(b) - set(a))            # fields added after the probe, at their neutral values
    same_cfg = all(a[k] == b[k] for k in a) and all(b[k] in (False, 0, (0.25, 1.6, 2.0, 50.0)) for k in added)
    same_loss = torch.equal(l_probe, l_full)
    same_grads = g_probe.keys() == g_full.keys() and all(
        (a is None and b is None) or (a is not None and b is not None and torch.equal(a, b))
        for a, b in ((g_probe[k], g_full[k]) for k in g_probe))
    print(f"shared config fields equal, added fields {added} neutral: {same_cfg} | loss {float(l_probe):.6f} vs {float(l_full):.6f} equal {same_loss} | "
          f"all parameter gradients equal {same_grads}")
    ok = same_cfg and same_loss and same_grads
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
