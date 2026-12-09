"""Single-core device check of the depth-dependent compiled graphs in the 23-proj-fused lineage.

Usage (repository root, native venv, runtime-deps on PYTHONPATH, one visible LNC2 core):
    NEURON_RT_VISIBLE_CORES=0 python3 autoresearch/runs/26-depth16-fast/support/device_check_depth16.py
probe-1800-01 trained the 16-block model far worse than 25-depth16 from update 5 on, while the
same kernels track 06 at 9 blocks. Two graphs on this path change with depth: `_fp8_prep_all`
(the hoisted FP8 weight preps for every layer, 20-kernel-trim) and `_pack_chunks` (the packed
reduce-scatter input, which gets a zero pad only when the last owner chunk is partial). This
compares each compiled graph with its eager result at 9 and 16 blocks on the device and prints
one JSON line. Diagnostic only: no training, checkpoint or scorer.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import torch
import torch_neuronx  # noqa: F401  (registers the neuron device and compile backend)
from torch.utils._pytree import tree_flatten

RUN = Path(__file__).resolve().parents[1]
WORLD = 64


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def compare(eager, compiled) -> dict:
    a = [x.detach().cpu().float() for x in tree_flatten(eager)[0]]
    b = [y.detach().cpu().float() for y in tree_flatten(compiled)[0]]
    assert len(a) == len(b), (len(a), len(b))
    worst, mismatched = 0.0, []
    for i, (x, y) in enumerate(zip(a, b)):
        scale = x.abs().max().item() or 1.0
        rel = (x - y).abs().max().item() / scale
        worst = max(worst, rel)
        if rel > 1e-2:
            # Which eager output does this compiled output actually match (a permutation shows here)?
            same = [j for j in range(len(a)) if a[j].shape == y.shape]
            best = min(same, key=lambda j: (a[j] - y).abs().max().item())
            mismatched.append({"output": i, "rel": rel, "closest_eager_output": best})
    return {"outputs": len(a), "max_rel": worst, "mismatched": mismatched[:12], "mismatch_count": len(mismatched)}


def segments(eager, compiled, shapes) -> list:
    """Owner-order tensors whose slice of the packed buffer differs between eager and compiled."""
    x, y = eager.detach().cpu().float(), compiled.detach().cpu().float()
    bad, off = [], 0
    for i, s in enumerate(shapes):
        n = 1
        for d in s:
            n *= d
        if not torch.equal(x[off:off + n], y[off:off + n]):
            bad.append(i)
        off += n
    return bad


def fp8_case(t, depth: int, dev, gen) -> dict:
    def mats(shape):
        return [(torch.randn(*shape, generator=gen) * 0.02 * (1 + i)).to(dev) for i in range(depth)]
    qkv, fc, proj, attn = mats((3072, 1024)), mats((3072, 1024)), mats((1024, 3072)), mats((1024, 1024))
    eager = t._fp8_prep_all(qkv, fc, proj, attn)
    compiled = torch.compile(t._fp8_prep_all, backend="neuron", dynamic=False)(qkv, fc, proj, attn)
    return compare(eager, compiled)


def pack_case(t, depth: int, dev, gen) -> dict:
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
    shapes = [tuple(p.shape) for p in mu["order"]]
    tail = (WORLD - mu["count"]) * mu["chunk"]
    grads = [(torch.randn(*s, generator=gen) * 1e-3).to(dev) for s in shapes]
    eager = t._pack_chunks(grads, mu["tail_pad"], tail)
    compiled = torch.compile(t._pack_chunks, backend="neuron", dynamic=False)(grads, mu["tail_pad"], tail)
    out = compare(eager, compiled)
    out.update(chunks=mu["count"], tail_pad=mu["tail_pad"], tail=tail, tensors=len(shapes),
               bitwise_equal=bool(torch.equal(eager.cpu(), compiled.cpu())),
               mismatched_segments=segments(eager, compiled, shapes))
    return out


def main() -> None:
    t = load("candidate26", RUN / "train.py")
    dev = torch.device("neuron")
    gen = torch.Generator().manual_seed(0)
    result = {}
    for depth in (9, 16):
        result[f"fp8_prep_all_depth{depth}"] = fp8_case(t, depth, dev, gen)
        print(json.dumps({f"fp8_prep_all_depth{depth}": result[f"fp8_prep_all_depth{depth}"]}), flush=True)
        result[f"pack_chunks_depth{depth}"] = pack_case(t, depth, dev, gen)
        print(json.dumps({f"pack_chunks_depth{depth}": result[f"pack_chunks_depth{depth}"]}), flush=True)
    print("DEVCHECK " + json.dumps(result))


if __name__ == "__main__":
    main()
