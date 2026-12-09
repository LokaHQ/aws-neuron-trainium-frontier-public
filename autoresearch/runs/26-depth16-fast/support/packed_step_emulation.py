"""CPU emulation of one packed owner-chunk Muon step for all 64 ranks against the unpacked optimizer.

Usage (repository root, native venv, runtime-deps on PYTHONPATH):
    python3 autoresearch/runs/26-depth16-fast/support/packed_step_emulation.py [--depth N]
The flag bisection showed that PACKED_COMM=False restores the control trajectory at 16 blocks.
This builds the trainer's own PackedAnvilAdamW as rank 0 of 64, reproduces every owner's update
from the packed reduce-scatter input with the trainer's `_pack_chunks` and `_anvil_owner_core`,
and compares each matrix's update with the trainer's AnvilAdamW (world 1) on the same gradients.
CPU only; it checks the packing logic, not device execution or collectives.
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import sys
from pathlib import Path

import torch

RUN = Path(__file__).resolve().parents[1]
WORLD = 64


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(min(32, torch.get_num_threads()))
    t = load("candidate26", RUN / "train.py")
    t.COMPUTE_DTYPE = torch.float32
    torch.manual_seed(42)
    base = t.GPT(t.build_config(depth=args.depth))
    base.init_weights()
    initial = {n: p.detach().clone() for n, p in base.named_parameters()}
    gen = torch.Generator().manual_seed(1)
    grads = {n: torch.randn(p.shape, generator=gen) * 1e-3 for n, p in base.named_parameters()}
    lrm, momentum = 0.5, t.anvil_momentum(10, 0.0)

    ref = copy.deepcopy(base)
    ref_opt = ref.setup_optimizer()
    assert isinstance(ref_opt, t.AnvilAdamW)
    for n, p in ref.named_parameters():
        p.grad = grads[n].clone()
    ref_opt.set_schedule(lrm, momentum)
    ref_opt.step()
    ref_params = dict(ref.named_parameters())

    packed_model = copy.deepcopy(base)
    real = t._dp_world_rank
    t._dp_world_rank = lambda: (WORLD, 0)
    try:
        opt = packed_model.setup_optimizer()
    finally:
        t._dp_world_rank = real
    assert isinstance(opt, t.PackedAnvilAdamW)
    opt.set_schedule(lrm, momentum)
    mu = opt._muon
    names = {id(p): n for n, p in packed_model.named_parameters()}
    unit_of = {id(p): tuple(g["unit_shape"]) for g in opt._anvil_groups for p in g["params"]}
    order, chunk, count = mu["order"], mu["chunk"], mu["count"]
    live = mu["live"]
    offsets = {id(p): (p.data_ptr() - live.data_ptr()) // live.element_size() for p in order}
    packed = t._pack_chunks([grads[names[id(p)]] for p in order], mu["tail_pad"], (WORLD - count) * chunk)
    group = opt._anvil_groups[0]
    rails = torch.tensor([group["lr"], group["momentum"], group["momentum"], 1.0], dtype=torch.float32)
    new_live = live.clone()
    for c in range(count):
        members = [p for p in order if c * chunk <= offsets[id(p)] < (c + 1) * chunk]
        unit = unit_of[id(members[0])]
        assert all(unit_of[id(p)] == unit for p in members)
        k = chunk // (unit[0] * unit[1])
        master = live[c * chunk:(c + 1) * chunk].clone().view(k, *unit)
        cols = (unit[0], 1) if unit[0] >= unit[1] else (1, unit[1])
        out = t._anvil_owner_core(packed[c * chunk:(c + 1) * chunk].view(k, *unit), master,
                                  torch.zeros(2, k, *unit), torch.zeros(k, *cols), rails[0], rails[1:])
        new_live[c * chunk:(c + 1) * chunk] = out.float()

    rows = []
    for p in order:
        n = names[id(p)]
        got = new_live[offsets[id(p)]:offsets[id(p)] + p.numel()].view(p.shape)
        want = ref_params[n].detach()
        delta_want, delta_got = want - initial[n], got - initial[n]
        rel = ((delta_got - delta_want).norm() / delta_want.norm().clamp_min(1e-30)).item()
        rows.append({"param": n, "offset_chunk": offsets[id(p)] // chunk, "update_rel_err": rel,
                     "update_norm_ratio": (delta_got.norm() / delta_want.norm().clamp_min(1e-30)).item()})
    worst = sorted(rows, key=lambda r: -r["update_rel_err"])
    result = {"depth": args.depth, "chunks": count, "chunk": chunk, "tail_pad": mu["tail_pad"],
              "matrices": len(rows), "max_update_rel_err": worst[0]["update_rel_err"],
              "bad_matrices": [r for r in rows if r["update_rel_err"] > 0.05],
              "worst5": worst[:5]}
    print("EMULATION " + json.dumps(result))


if __name__ == "__main__":
    main()
