"""CPU check that 42's gradient sync and step reproduce 41's bit for bit (4 gloo ranks, tiny model).

Run from the repository root:
    PYTHONPATH=$PWD python3 autoresearch/runs/42-width1536-fast/support/check_sync_equivalence.py
Both sources run PackedAnvilAdamW (packed Muon chunks, ZeRO tables, small all-reduce) for three updates
on identical per-rank batches at depth 2, width 256. 42 reduce-scatters each table in place, frees
gradients after packing and clears the FP8 cache before the sync; the parameters must stay bitwise
equal to 41's after every update. CPU only: no NKI kernel, compiled graph or device copy runs.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

RUN = Path(__file__).resolve().parents[1]
REPO = RUN.parents[2]
SOURCES = {"41": REPO / "autoresearch/runs/41-width1536/train.py", "42": RUN / "train.py"}
WORLD, STEPS, DEPTH, WIDTH = 4, 3, 2, 256


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def run(rank: int, tag: str, out: str) -> None:
    t = load(f"src{tag}", SOURCES[tag])
    t.COMPUTE_DTYPE = torch.float32
    torch.manual_seed(42)
    model = t.GPT(t.build_config(depth=DEPTH, n_embd=WIDTH))
    model.init_weights()
    model.float().train()
    opt = model.setup_optimizer()
    assert type(opt).__name__ == "PackedAnvilAdamW", type(opt).__name__
    gen = torch.Generator().manual_seed(1000 + rank)
    snaps = []
    for step in range(STEPS):
        x = torch.randint(0, 32768, (2, 64), generator=gen, dtype=torch.int32)
        y = torch.randint(0, 32768, (2, 64), generator=gen, dtype=torch.int32)
        opt.zero_grad(set_to_none=True)
        model(x, y).backward()
        if hasattr(model, "fp8_stale"):
            t._FP8_PREP_CACHE.clear()
            model.fp8_stale = True
        opt.sync_gradients()
        opt.set_schedule(1.0, 0.9)
        opt.step()
        snaps.append({k: v.detach().clone() for k, v in model.state_dict().items()})
    if rank == 0:
        torch.save(snaps, out)


def worker(rank: int, tag: str, out: str, port: int) -> None:
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE=str(WORLD))
    torch.set_num_threads(2)
    dist.init_process_group("gloo", rank=rank, world_size=WORLD)
    try:
        run(rank, tag, out)
    finally:
        dist.destroy_process_group()


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        outs = {}
        for i, tag in enumerate(SOURCES):
            outs[tag] = str(Path(tmp) / f"{tag}.pt")
            mp.spawn(worker, args=(tag, outs[tag], 29511 + i), nprocs=WORLD, join=True)
        a, b = torch.load(outs["41"]), torch.load(outs["42"])
    result = {"world": WORLD, "steps": STEPS, "depth": DEPTH, "width": WIDTH, "per_step": []}
    for step, (sa, sb) in enumerate(zip(a, b)):
        assert sa.keys() == sb.keys()
        diff = [k for k in sa if not torch.equal(sa[k], sb[k])]
        moved = sum(int(not torch.equal(sa[k], a[step - 1][k])) for k in sa) if step else None
        result["per_step"].append({"update": step + 1, "tensors": len(sa), "not_bitwise_equal": diff,
                                   "tensors_changed_since_previous_update": moved})
    result["passed"] = all(not s["not_bitwise_equal"] for s in result["per_step"])
    print(json.dumps(result, indent=1))
    assert result["passed"], "42's sync/step diverged from 41"
    print("42 sync equivalence: PASS")


if __name__ == "__main__":
    main()
