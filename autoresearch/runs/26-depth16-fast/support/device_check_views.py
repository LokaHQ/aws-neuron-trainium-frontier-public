"""Single-core device check: do compiled FP8 weight preps read packed-buffer views correctly at 16 blocks?

Usage (repository root, native venv, runtime-deps on PYTHONPATH, one visible LNC2 core):
    NEURON_RT_VISIBLE_CORES=0 python3 autoresearch/runs/26-depth16-fast/support/device_check_views.py
With PACKED_COMM every Muon matrix becomes a view into one live fp32 buffer: 30 chunks of
3,145,728 elements (377 MB) at 9 blocks, 54 chunks (679 MB) at 16 blocks. This rebuilds that
layout on the device with the trainer's own PackedAnvilAdamW plan (built on CPU as rank 0 of 64),
fills each matrix with known values, runs the compiled `_fp8_prep_all` and plain eager reads on
the views, and reports per-matrix errors against contiguous references with each view's byte
offset. Diagnostic only: no training, checkpoint or scorer.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import torch
import torch_neuronx  # noqa: F401  (registers the neuron device and compile backend)

RUN = Path(__file__).resolve().parents[1]
WORLD = 64


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def layout(t, depth: int):
    """(live elements, {param name: (element offset, shape)}) of the trainer's packed plan."""
    t.COMPUTE_DTYPE = torch.float32
    torch.manual_seed(42)
    model = t.GPT(t.build_config(depth=depth))
    model.init_weights()
    real = t._dp_world_rank
    t._dp_world_rank = lambda: (WORLD, 0)
    try:
        mu = model.setup_optimizer()._muon
    finally:
        t._dp_world_rank = real
    live = mu["live"]
    names = {id(p): n for n, p in model.named_parameters()}
    plan = {names[id(p)]: ((p.data_ptr() - live.data_ptr()) // live.element_size(), tuple(p.shape))
            for p in mu["order"]}
    return live.numel(), plan


def case(t, depth: int, dev, gen) -> dict:
    numel, plan = layout(t, depth)
    host = torch.zeros(numel)
    for name, (off, shape) in plan.items():
        n = 1
        for d in shape:
            n *= d
        host[off:off + n] = torch.randn(n, generator=gen) * 0.02
    live = host.to(dev)
    view = {name: live[off:off + torch.Size(shape).numel()].view(shape) for name, (off, shape) in plan.items()}
    ref = {name: host[off:off + torch.Size(shape).numel()].view(shape) for name, (off, shape) in plan.items()}

    def lists(src):
        return ([src[f"transformer.h.{i}.attn.c_qkv.weight"] for i in range(depth)],
                [src[f"transformer.h.{i}.mlp.c_fc.weight"] for i in range(depth)],
                [src[f"transformer.h.{i}.mlp.c_proj.weight"] for i in range(depth)],
                [src[f"transformer.h.{i}.attn.c_proj.weight"] for i in range(depth)])

    compiled = torch.compile(t._fp8_prep_all, backend="neuron", dynamic=False)(*lists(view))
    expected = t._fp8_prep_all(*lists(ref))
    rows = []
    families = ("c_qkv", "c_fc", "c_proj(mlp)", "c_proj(attn)")
    keys = lists({name: name for name in plan})
    # lin: [(wb, s)] per layer; mlp: [(a, b, s)]; attn: [w]
    for i in range(depth):
        pairs = [(compiled[0][i][0], expected[0][i][0], keys[0][i]), (compiled[1][i][0], expected[1][i][0], keys[1][i]),
                 (compiled[1][i][1], expected[1][i][1], keys[2][i]), (compiled[2][i], expected[2][i], keys[3][i])]
        for (got, want, name), fam in zip(pairs, families):
            got, want = got.detach().cpu().float(), want.detach().float()
            rel = ((got - want).abs().max() / want.abs().max()).item()
            eager_rel = ((view[name].detach().cpu() - ref[name]).abs().max() / ref[name].abs().max()).item()
            rows.append({"param": name, "family": fam, "byte_offset": plan[name][0] * 4,
                         "compiled_rel": rel, "eager_view_rel": eager_rel})
    bad = [r for r in rows if r["compiled_rel"] > 1e-2 or r["eager_view_rel"] > 0]
    return {"depth": depth, "live_bytes": numel * 4, "matrices": len(rows), "bad_count": len(bad),
            "max_compiled_rel": max(r["compiled_rel"] for r in rows),
            "min_bad_byte_offset": min((r["byte_offset"] for r in bad), default=None),
            "max_good_byte_offset": max((r["byte_offset"] for r in rows if r not in bad), default=None),
            "bad": bad[:20]}


def main() -> None:
    t = load("candidate26", RUN / "train.py")
    dev = torch.device("neuron")
    gen = torch.Generator().manual_seed(0)
    result = {}
    for depth in (9, 16):
        result[f"depth{depth}"] = case(t, depth, dev, gen)
        print(json.dumps({f"depth{depth}": {k: v for k, v in result[f'depth{depth}'].items() if k != 'bad'}}), flush=True)
    print("VIEWCHECK " + json.dumps(result))


if __name__ == "__main__":
    main()
