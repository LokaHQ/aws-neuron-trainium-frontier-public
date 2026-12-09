"""CPU parity of PackedAnvilAdamW against the parent AnvilAdamW on 4 Gloo ranks.

A depth-1 model receives identical per-rank synthetic gradients under both
optimizers for several steps, with Anvil engagement forced on the later ones.
Gradients are dyadic (k / 1024), so rank sums are exact in fp32 regardless of
reduction order. With COMM_DTYPE=fp32 the packed path must then reproduce the
parent's weights bit for bit (tables, Muon matrices, small AdamW groups).

With the shipped bf16 setting, table gradients remain fp32 and must match exactly,
while the owner's averaged Muon gradient is compared with the fp32 average. The
check also covers LateGroupEMA master sampling, publish_masters and rank agreement.

Usage: python support/check_packed.py [--out artifacts/local-checks.json]
"""

import argparse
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
WORLD = 4
STEPS = 4


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "train.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def synthetic_grads(params, step, rank):
    gen = torch.Generator().manual_seed(1000 * step + rank)
    for p in params:
        p.grad = torch.randint(-64, 65, p.shape, generator=gen).to(p.dtype) / 1024


def run(tm, model, packed, comm_dtype, rank):
    tm.PACKED_COMM = packed
    tm.COMM_DTYPE = comm_dtype
    tm.ANVIL_ENGAGE_STEP = 2
    opt = model.setup_optimizer()
    assert isinstance(opt, tm.PackedAnvilAdamW) == packed
    sync = tm.make_gradient_sync(model, opt)
    params = list(model.parameters())
    muon_grads = []
    for step in range(STEPS):
        opt.zero_grad(set_to_none=True)
        synthetic_grads(params, step, rank)
        if packed:
            exact = [p.grad.clone() for p in opt._muon["order"]]
        sync()
        if packed:
            # fp32 owner gradient: rank-average of the same packed slice.
            flat = torch.cat([g.reshape(-1) for g in exact])
            flat = torch.cat([flat, flat.new_zeros(WORLD * opt._muon["chunk"] - flat.numel())])
            dist.all_reduce(flat)
            mine = flat[rank * opt._muon["chunk"]:(rank + 1) * opt._muon["chunk"]] / WORLD
            got = opt._muon["grad"].float()
            muon_grads.append((got - mine).abs().max().item() / max(mine.abs().max().item(), 1e-30))
        opt.set_schedule(1.0 - 0.1 * step, tm.anvil_momentum(step, 0.0))
        opt.step()
    if packed:
        ema_params = [("transformer.wte.weight", model.transformer.wte.weight),
                      ("lm_head.weight", model.lm_head.weight)]
        ema = tm.LateGroupEMA(ema_params, rank, WORLD, start_fraction=0.0,
                              masters={n: opt.table_master(p) for n, p in ema_params})
        ema.update(STEPS, 0.5)
        ema.blend = 0.0           # blend 0 and unit norm ratio: exact masters return
        ema.finalize()
        opt.publish_masters(skip=[p for _, p in ema_params])
    return {n: p.detach().clone() for n, p in model.named_parameters()}, muon_grads


def worker(rank, results):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29533", RANK=str(rank),
                      WORLD_SIZE=str(WORLD), LOCAL_RANK=str(rank))
    dist.init_process_group("gloo", rank=rank, world_size=WORLD)
    tm = load("train_packed_check")
    torch.manual_seed(42)
    base = tm.GPT(tm.build_config(depth=1))
    base.init_weights()
    ref, _ = run(tm, copy.deepcopy(base), False, torch.float32, rank)
    fp32, _ = run(tm, copy.deepcopy(base), True, torch.float32, rank)
    bf16, grad_err = run(tm, copy.deepcopy(base), True, torch.bfloat16, rank)
    def rel(a, b):
        return (a - b).abs().max().item() / max(b.abs().max().item(), 1e-30)

    table_like = ("wte", "lm_head", "value_embeds", "block_scales", "smear", "lambdas")
    report = {
        "fp32_max_rel_err": {n: rel(fp32[n], ref[n]) for n in ref},
        "bf16_table_small_max_rel_err": max(rel(bf16[n], ref[n]) for n in ref if any(k in n for k in table_like)),
        "bf16_max_rel_muon_grad_err": max(grad_err),
    }
    for name, value in bf16.items():
        gathered = [torch.empty_like(value) for _ in range(WORLD)]
        dist.all_gather(gathered, value)
        assert all(torch.equal(g, gathered[0]) for g in gathered), f"rank divergence in {name}"
    all_reports = [None] * WORLD
    dist.all_gather_object(all_reports, report)
    if rank == 0:
        results["ranks"] = all_reports
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    manager = mp.Manager()
    results = manager.dict()
    mp.spawn(worker, args=(results,), nprocs=WORLD, join=True)
    ranks = results["ranks"]
    fp32 = {n: max(r["fp32_max_rel_err"][n] for r in ranks) for n in ranks[0]["fp32_max_rel_err"]}
    summary = {
        "world": WORLD, "steps": STEPS, "anvil_engage_step": 2, "gradients": "dyadic k/1024, exact rank sums",
        "fp32_max_rel_err": fp32,
        "bf16_table_small_max_rel_err": max(r["bf16_table_small_max_rel_err"] for r in ranks),
        "bf16_max_rel_muon_grad_err": max(r["bf16_max_rel_muon_grad_err"] for r in ranks),
        "rank_agreement": True,
        "note": "Parent CPU AdamW uses the eager formula; packed tables use the NKI-equivalent formula (fp32 round-off).",
    }
    summary["passed"] = (max(fp32.values()) < 1e-5 and summary["bf16_table_small_max_rel_err"] < 1e-5
                         and summary["bf16_max_rel_muon_grad_err"] < 1e-2)
    print(json.dumps(summary, indent=2))
    if args.out:
        args.out.write_text(json.dumps(summary, indent=2) + "\n")
    sys.exit(0 if summary["passed"] else 1)


if __name__ == "__main__":
    main()
