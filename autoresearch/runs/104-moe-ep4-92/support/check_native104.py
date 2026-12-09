"""Unscored native gates for run104; never launches training or writes a checkpoint.

Launch only in an agreed idle device window with the existing native environment:
  NEURON_LOGICAL_NC_CONFIG=2 torchrun --nproc_per_node=64 support/check_native104.py RECEIPT.json
All64 ranks test public EP collectives and actual MoE/FP8 autograd. Rank0 then
tests the full18432x1536 expert at the selected hidden width and the full16384x32768 chunked head; other
ranks wait on Gloo. The inherited35 and88 numerical bounds are unchanged.
Use --cpu-dry-run for harness sanity only (no Neuron import, tiny eager tensors).
This script does not establish full-model peak HBM or training throughput.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
import json
import os
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[2]
sys.path.insert(0, str(ROOT))
SAME = (.01, .05)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def errors(a, b):
    a, b = a.detach().cpu().double(), b.detach().cpu().double()
    return {"relative_l2": float((a - b).norm() / b.norm().clamp_min(1e-30)),
            "scaled_max": float((a - b).abs().max() / b.abs().max().clamp_min(1e-30)),
            "finite": bool(torch.isfinite(a).all())}


def within(e, bound=SAME):
    return e["finite"] and e["relative_l2"] <= bound[0] and e["scaled_max"] <= bound[1]


def cpu_gather(value, group):
    values = [None] * dist.get_world_size(group)
    dist.all_gather_object(values, value, group=group)
    return values


def runtime_placement(rank, world, dry):
    """Read the visibility selected by the installed backend during runtime init."""
    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", "-1"))
    visible = os.environ.get("NEURON_RT_VISIBLE_CORES")
    if not dry:
        assert world == 64 and local_world == 64, "native placement requires one64-worker host"
        assert local_rank == rank, "global/local rank mapping changed"
        assert visible == str(rank), f"rank{rank} runtime resolved unexpected visible cores {visible!r}"
        assert os.environ.get("NEURON_LOGICAL_NC_CONFIG") == "2", "runtime LNC2 changed"
    return {"rank": rank, "local_rank": local_rank, "local_world_size": local_world,
            "visible_cores": visible, "visible_core": None if dry else int(visible),
            "chip_id_from_arrival": None if dry else int(visible) // 4}


def topology_receipt(all_ranks, dry):
    """Verify resolved core ownership against the recorded LNC2 chip/core map."""
    workers = [r["worker_placement"] for r in all_ranks]
    result = {"mode": "cpu-dry-run" if dry else "native", "workers": workers,
              "mapping_source": "phase2-arrival-2026-10-21 neuron-ls LNC2: core IDs4g..4g+3 on chipg"}
    if dry:
        result.update(passed=True, native_checks_skipped=True)
        return result
    assert len(workers) == 64 and [w["rank"] for w in workers] == list(range(64)), "missing native worker placement"
    cores = [w["visible_core"] for w in workers]
    assert cores == list(range(64)), "native core IDs must be unique0..63 in rank order"
    groups = []
    for start in range(0, 64, 4):
        group = workers[start:start + 4]
        chips = {w["chip_id_from_arrival"] for w in group}
        assert chips == {start // 4}, "EP4 group spans multiple chips"
        groups.append({"ranks": [w["rank"] for w in group], "chip_id": start // 4})
    result.update(passed=True, core_ids=cores, ep_groups=groups, native_checks_skipped=False)
    return result


def public_collectives(t, dev, rank):
    group = t._MOE_CTX["ep_group"]
    local = rank % 4
    reductions = {}
    for label, subgroup, members in (
        ("ep", group, t._MOE_CTX["ep_ranks"]),
        ("replica", t._MOE_CTX["replica_group"], t._MOE_CTX["replica_ranks"]),
        ("world", None, list(range(dist.get_world_size()))),
    ):
        value = torch.tensor([float(rank), 1.], device=dev)
        dist.all_reduce(value, op=dist.ReduceOp.SUM, group=subgroup)
        expected = torch.tensor([float(sum(members)), float(len(members))])
        assert torch.equal(value.cpu(), expected), f"public {label} all_reduce SUM membership"
        reductions[label] = {"rank_sum": sum(members), "world": len(members)}
    # Use128-element blocks so this semantic test also respects normal device
    # tensor alignment; ownership labels remain exactly representable in fp32.
    base = torch.arange(512).reshape(4, 128).float()
    x = (base + 1000 * local).to(dev)
    received = torch.empty_like(x)
    dist.all_to_all_single(received, x, group=group)
    expected = torch.stack([base[local] + 1000 * source for source in range(4)])
    assert torch.equal(received.cpu(), expected), "public all_to_all_single ownership"
    gathered = t._moe_gather(torch.full((1, 128), float(local), device=dev), group)
    assert torch.equal(gathered.cpu(), torch.arange(4).float()[:, None].expand(4, 128)), "public all_gather_into_tensor"
    scattered = t._moe_scatter_sum(base.to(dev) + local, group)
    assert torch.equal(scattered.cpu(), base[local:local + 1] * 4 + 6), "public reduce_scatter_tensor SUM"
    return {"passed": True, "subgroup_reductions": reductions}


def model_layer(t, dev, rank, cpu_ep, mode, dry):
    """CPU-built dispatch around the same device expert kernels, independent maps."""
    c, h, n, capacity = (8, 12, 12, 16) if dry else (1536, t.build_config().moe_hidden_dim, 256, 512)
    cfg = dataclasses.replace(t.build_config(), n_embd=c, n_head=1, n_layer=1,
                              moe_hidden_dim=h, moe_capacity=capacity, moe_dispatch=mode)
    layer = t.MLP(cfg).to(dev)
    gen = torch.Generator().manual_seed(104 + rank % 4)
    hostx = F.rms_norm(torch.randn(n, c, generator=gen), (c,)).to(torch.float32 if dry else torch.bfloat16)
    dy = (torch.randn(n, c, generator=gen) * .01).to(hostx.dtype)
    with torch.no_grad():
        layer.router.weight.copy_((torch.randn(4, c, generator=torch.Generator().manual_seed(500)) * .05).to(dev))
        layer.routing_bias.copy_(torch.tensor([.10, 0., -.02, -.04]).to(dev))
        expert = layer.experts[str(rank % 4)]
        expert.c_fc.weight.copy_((torch.randn(h, c, generator=gen) / c ** .5).to(dev))
        expert.c_proj.weight.copy_((torch.randn(c, h, generator=gen) * .02).to(dev))
    layer.use_fp8 = not dry
    x = hostx.to(dev).detach().requires_grad_()
    out = layer(x)
    out.backward(dy.to(dev))
    routes, _ = layer.route(x.detach())
    sources = cpu_gather((hostx, dy, routes.cpu()), cpu_ep)
    flatx = torch.cat([s[0] for s in sources])
    selections, counts = [], [0] * 4
    for source, (_, _, source_routes) in enumerate(sources):
        if mode != "all_gather":
            counts = [0] * 4
        for token, e in enumerate(source_routes.tolist()):
            allowed = counts[e] < (capacity // 4 if mode != "all_gather" else capacity)
            counts[e] += 1
            if e == rank % 4 and allowed:
                selections.append(source * n + token)
    selected = torch.tensor(selections, dtype=torch.long)
    # Preserve all-to-all's source-major padded layout, including empty slots.
    slot_to_token = torch.full((capacity,), -1, dtype=torch.long)
    if mode != "all_gather":
        for source in range(4):
            tokens = selected[(selected // n) == source]
            slot_to_token[source * (capacity // 4):source * (capacity // 4) + len(tokens)] = tokens
    else:
        slot_to_token[:len(selected)] = selected
    active = slot_to_token >= 0
    packed = torch.zeros(capacity, c, dtype=hostx.dtype)
    packed[active] = flatx[slot_to_token[active]]
    xp = packed.to(dev).detach().requires_grad_()
    a = expert.c_fc.weight.detach().clone().requires_grad_()
    b = expert.c_proj.weight.detach().clone().requires_grad_()
    yp = (F.linear(F.relu(F.linear(xp, a.to(xp.dtype))).square(), b.to(xp.dtype)) if dry
          else t._Fp8Mlp.apply(xp, torch.zeros_like(xp), a, b))
    # Gate probabilities come from the native router, just as in35's reference.
    with torch.no_grad():
        _, own_gate = layer.route(x.detach())
    gate_sources = cpu_gather(own_gate.cpu().to(hostx.dtype), cpu_ep)
    all_gate = torch.cat(gate_sources)
    all_dy = torch.cat([s[1] for s in sources])
    grad = torch.zeros_like(packed)
    grad[active] = all_dy[slot_to_token[active]] * all_gate[slot_to_token[active]]
    yp.backward(grad.to(dev))
    unweighted, dx = torch.zeros_like(flatx), torch.zeros_like(flatx)
    unweighted[slot_to_token[active]] = yp.detach().cpu()[active]
    dx[slot_to_token[active]] = xp.grad.cpu()[active]
    reference_owners = cpu_gather((unweighted, dx), cpu_ep)
    local_output = sum(v[0][rank % 4 * n:(rank % 4 + 1) * n] for v in reference_owners)
    expert_dx = sum(v[1][rank % 4 * n:(rank % 4 + 1) * n] for v in reference_owners)
    route_x = hostx.to(dev).detach().requires_grad_()
    route_w = layer.router.weight.detach().clone().requires_grad_()
    gate = F.linear(route_x.float(), route_w.float()).softmax(-1).gather(1, routes.detach()[:, None])
    ref = local_output.to(dev) * gate.to(hostx.dtype)
    ref.backward(dy.to(dev))
    compared = {"out": errors(out, ref), "dx": errors(x.grad, expert_dx + route_x.grad.cpu()),
                "router": errors(layer.router.weight.grad, route_w.grad),
                "dw1": errors(expert.c_fc.weight.grad, a.grad), "dw2": errors(expert.c_proj.weight.grad, b.grad)}
    return {"passed": all(within(e) for e in compared.values()), "mode": mode,
            "shape": [n, c, h, capacity], "same_kernel_errors": compared}


def rank_zero_checks(t, dev, dry):
    if dry:
        return {"scope": "dry run skips full expert and head device checks", "passed": True}
    old35 = load("native104_reference35", ROOT / "autoresearch/runs/35-moe4/support/device_check_moe.py")
    old35.N, old35.C, old35.H, old35.E = 16384, 1536, t.build_config().moe_hidden_dim, 4
    # The inherited helper computes18432 capacity rows at factor1.125.
    full_capacity = t.build_config().moe_capacity
    t.moe_capacity = lambda *_: full_capacity
    result = {"expert_full_shape": old35.item_kernels(t, dev, torch.Generator().manual_seed(101), False)}
    result["expert_full_shape"]["emulation_note"] = "Inherited35 x7 emulation is informational;104 uses x6. The gate is the unchanged unquantizedFP8 .10/.15 bound."
    check88 = load("native104_reference88", ROOT / "autoresearch/runs/88-hostmem-77b/support/check_88_device.py")
    head = {}
    check88.head(t, torch.Generator().manual_seed(0), dev, head)
    hh = head["head"]
    hh["passed"] = (max(hh["loss_rel"], hh["dw_rel"]) < 1e-3
                    and hh["dx_err_chunked"] <= 1.25 * hh["dx_err_ref"]
                    and hh["dw_err_chunked"] <= 1.25 * hh["dw_err_ref"])
    result.update(head)
    result["passed"] = result["expert_full_shape"]["passed"] and hh["passed"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--cpu-dry-run", action="store_true")
    args = parser.parse_args()
    if args.receipt.exists():
        parser.error("receipt exists; use a fresh output identity")
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if not args.cpu_dry_run and (world != 64 or os.environ.get("NEURON_LOGICAL_NC_CONFIG") != "2"):
        parser.error("native gate requires full64 ranks and NEURON_LOGICAL_NC_CONFIG=2")
    if args.cpu_dry_run and world != 4:
        parser.error("CPU harness uses torchrun --nproc_per_node=4")
    if not args.cpu_dry_run:
        import torch_neuronx  # noqa: F401
    t = load("native104_train", RUN / "train.py")
    _, rank, _, world, dev = t.init_runtime("cpu" if args.cpu_dry_run else "neuron")
    t.COMPUTE_DTYPE = torch.float32 if args.cpu_dry_run else torch.bfloat16
    t.configure_moe_distributed(dev, rank, world)
    cpu_ep = None
    for start in range(0, world, 4):
        group = dist.new_group(ranks=list(range(start, start + 4)), backend="gloo")
        if start <= rank < start + 4:
            cpu_ep = group
    if not args.cpu_dry_run:
        t._COMPILED_FP8_PREP = torch.compile(t._fp8_mlp_prep, backend="neuron", dynamic=False)
        t._COMPILED_FP8_BWD = torch.compile(t._fp8_mlp_bwd, backend="neuron", dynamic=False)
        t.compile_moe_islands()  # the production fused layer runs its glue as compiled graphs
    receipt = {"mode": "cpu-dry-run" if args.cpu_dry_run else "native", "world": world,
               "timestamp_utc": datetime.now(timezone.utc).isoformat(), "torch": torch.__version__,
               "source_sha256": digest(RUN / "train.py"), "script_sha256": digest(__file__),
               "reference35_sha256": digest(ROOT / "autoresearch/runs/35-moe4/support/device_check_moe.py"),
               "reference88_sha256": digest(ROOT / "autoresearch/runs/88-hostmem-77b/support/check_88_device.py"),
               "bounds": {"same_kernel": SAME, "unquantized": [.10, .15]},
               "scope": "synthetic unscored fixtures; no checkpoint, training, scorer or full-model memory measurement"}
    try:
        receipt["worker_placement"] = runtime_placement(rank, world, args.cpu_dry_run)
        receipt["collectives"] = public_collectives(t, dev, rank)
        receipt["layers"] = [model_layer(t, dev, rank, cpu_ep, mode, args.cpu_dry_run)
                             for mode in ("all_to_all", "all_gather", "fused")]
        all_ranks = cpu_gather(receipt, t._MOE_CTX["cpu_group"])
    except Exception as exc:
        # Do not enter a different collective from healthy peers on this path.
        # Exit promptly so torchrun can terminate peers blocked in their phase.
        receipt.update(passed=False, error=repr(exc), traceback=traceback.format_exc(), failed_rank=rank)
        failure = args.receipt.with_name(args.receipt.stem + f".rank{rank}.failure" + args.receipt.suffix)
        failure.parent.mkdir(parents=True, exist_ok=True)
        with failure.open("x") as handle:
            handle.write(json.dumps(receipt, indent=2) + "\n")
        raise
    if rank == 0:
        receipt["rank_checks"] = [{"rank": i, "collectives": r["collectives"], "layers": r["layers"]}
                                  for i, r in enumerate(all_ranks)]
        try:
            receipt["topology"] = topology_receipt(all_ranks, args.cpu_dry_run)
            receipt["single_rank"] = rank_zero_checks(t, dev, args.cpu_dry_run)
            receipt["passed"] = receipt["topology"]["passed"] and receipt["single_rank"]["passed"] and all(
                r["collectives"]["passed"] and all(v["passed"] for v in r["layers"]) for r in all_ranks)
        except Exception as exc:
            # All other ranks are now waiting at the same Gloo broadcast below.
            receipt.update(passed=False, error=repr(exc), traceback=traceback.format_exc())
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        with args.receipt.open("x") as handle:
            handle.write(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps({"passed": receipt.get("passed"), "receipt": str(args.receipt)}), flush=True)
    # Gloo waiting avoids occupying device cores while rank0 runs references.
    final_status = [bool(receipt.get("passed")) if rank == 0 else None]
    dist.broadcast_object_list(final_status, src=0, group=t._MOE_CTX["cpu_group"])
    dist.destroy_process_group()
    return 0 if final_status[0] else 1


if __name__ == "__main__":
    raise SystemExit(main())
