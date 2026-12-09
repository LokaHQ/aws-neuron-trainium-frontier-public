"""CPU check (4 Gloo ranks): 22's bf16 live views track the parent optimizer's weights.

Dyadic gradients make rank sums exact. After several steps, each registered bf16 live view
must equal bf16 of the run's own exact master (bitwise), Muon views must equal bf16(parent
weight) bitwise, and fp32 parameters after publish_masters must match the parent (tables differ
only by the eager-vs-NKI AdamW formula, ~5e-7 relative).
"""
import copy
import importlib.util
import json
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

ROOT = Path(__file__).resolve().parents[1]
WORLD, STEPS = 4, 4


def load():
    spec = importlib.util.spec_from_file_location("t22", ROOT / "train.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["t22"] = module
    spec.loader.exec_module(module)
    return module


def run(tm, model, packed, rank):
    tm.PACKED_COMM = packed
    tm.ANVIL_ENGAGE_STEP = 2
    tm._BF16_LIVE.clear()
    opt = model.setup_optimizer()
    sync = tm.make_gradient_sync(model, opt)
    params = list(model.parameters())
    for step in range(STEPS):
        opt.zero_grad(set_to_none=True)
        gen = torch.Generator().manual_seed(1000 * step + rank)
        for p in params:
            p.grad = torch.randint(-64, 65, p.shape, generator=gen).to(p.dtype) / 1024
        sync()
        opt.set_schedule(1.0 - 0.1 * step, tm.anvil_momentum(step, 0.0))
        opt.step()
    views = {n: tm._BF16_LIVE[id(p)].clone() for n, p in model.named_parameters() if id(p) in tm._BF16_LIVE}
    if packed:
        opt.publish_masters()
    return {n: p.detach().clone() for n, p in model.named_parameters()}, views


def worker(rank, results):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29541", RANK=str(rank), WORLD_SIZE=str(WORLD), LOCAL_RANK=str(rank))
    dist.init_process_group("gloo", rank=rank, world_size=WORLD)
    tm = load()
    torch.manual_seed(42)
    base = tm.GPT(tm.build_config(depth=1))
    base.init_weights()
    ref, _ = run(tm, copy.deepcopy(base), False, rank)
    got, views = run(tm, copy.deepcopy(base), True, rank)
    report = {"views": sorted(views)}
    per = {}
    for n, v in views.items():
        r = ref[n].to(torch.bfloat16).float()
        diff = (v.float() - r).abs()
        ulp = r.abs().clamp_min(r.abs().max() * 2 ** -20) * 2 ** -7
        per[n] = {"bitwise_vs_parent": bool(torch.equal(v.float(), r)), "max_ulps_vs_parent": float((diff / ulp).max()),
                  "bitwise_vs_own_master": bool(torch.equal(v, got[n].to(torch.bfloat16)))}
    report["per_view"] = per
    report["max_view_err_bf16_ulps"] = max(x["max_ulps_vs_parent"] for x in per.values())
    report["all_views_equal_own_master"] = all(x["bitwise_vs_own_master"] for x in per.values())
    report["max_published_rel"] = max(float((got[n] - ref[n]).abs().max() / max(ref[n].abs().max(), 1e-30)) for n in ref)
    out = [None] * WORLD
    dist.all_gather_object(out, report)
    if rank == 0:
        results["ranks"] = out
    dist.destroy_process_group()


if __name__ == "__main__":
    manager = mp.Manager()
    results = manager.dict()
    mp.spawn(worker, args=(results,), nprocs=WORLD, join=True)
    ranks = results["ranks"]
    summary = {"registered_views": ranks[0]["views"], "per_view_rank0": ranks[0]["per_view"],
               "max_view_err_bf16_ulps": max(r["max_view_err_bf16_ulps"] for r in ranks),
               "max_published_rel": max(r["max_published_rel"] for r in ranks)}
    summary["all_views_equal_own_master"] = all(r["all_views_equal_own_master"] for r in ranks)
    summary["muon_views_bitwise_vs_parent"] = all(v["bitwise_vs_parent"] for n, v in ranks[0]["per_view"].items() if ".h." in n)
    summary["passed"] = (summary["all_views_equal_own_master"] and summary["muon_views_bitwise_vs_parent"]
                         and summary["max_published_rel"] < 1e-5 and len(summary["registered_views"]) == 7)
    print(json.dumps(summary, indent=1))
    sys.exit(0 if summary["passed"] else 1)
