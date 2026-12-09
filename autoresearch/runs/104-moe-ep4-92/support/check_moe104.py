"""CPU/Gloo checks of run104's actual EP4 source, without Neuron imports.

Usage: uv run --locked python autoresearch/runs/104-moe-ep4-92/support/check_moe104.py
Optional --receipt PATH writes immutable JSON evidence; --worlds 4,8 is default.
Tiny fixtures use synthetic tensors only. These checks do not measure Neuron
compilation, device collectives, FP8 numerical parity, HBM peak, or throughput.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[2]
sys.path.insert(0, str(ROOT))
ATOL, RTOL = 2e-6, 2e-5


def load():
    spec = importlib.util.spec_from_file_location("run104_cpu", RUN / "train.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.COMPUTE_DTYPE = torch.float32
    return module


def close(actual, expected, label):
    if not torch.allclose(actual, expected, atol=ATOL, rtol=RTOL):
        raise AssertionError(f"{label}: max absolute error {float((actual - expected).abs().max()):.8g}")


def weight(shape, seed):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed)) * 0.15


def fixture(world, case):
    x = weight((world, 6, 8), 104) + 0.1
    # Deliberately different routes by source rank and data-parallel replica.
    for rank in range(world):
        choices = ([0, 0, 0, 1, 2, 3] if rank % 2 == 0 else [0, 0, 1, 1, 1, 2])
        if rank >= 4:
            choices = [(e + 1) % 4 for e in choices]
        x[rank, :, :4] = -0.7
        for row, expert in enumerate(choices):
            x[rank, row, expert] = 0.8 + row * 0.1
    router = torch.zeros(4, 8)
    router[:, :4] = torch.eye(4)
    if case == "ties":
        router.zero_()
    experts = [(weight((12, 8), 200 + e), weight((8, 12), 300 + e)) for e in range(4)]
    readout = weight((5, 8), 400)
    targets = torch.arange(world * 6).reshape(world, 6) % 5
    return x, router, experts, readout, targets


def explicit_reference(x, router, experts, bias, capacity, dispatch):
    """Scalar token loops: evaluate all expert MLPs, then select the chosen branch.

    Independent of production dispatch, packing, slot maps, and custom autograd.
    Capacity is a training-only per-EP-group constraint in rank/token order.
    """
    logits = F.linear(x, router)
    probs = logits.softmax(-1)
    choices = (logits.detach() + bias).argmax(-1)
    all_outputs = [F.linear(F.relu(F.linear(x, a)).square(), b) for a, b in experts]
    rows, keeps = [], []
    for start in range(0, len(x), 4):
        counts = [0] * 4
        for rank in range(start, start + 4):
            if dispatch != "all_gather":
                counts = [0] * 4
            rank_rows, rank_keeps = [], []
            for token in range(x.shape[1]):
                e = int(choices[rank, token])
                keep = counts[e] < (capacity // 4 if dispatch != "all_gather" else capacity)
                counts[e] += 1
                rank_rows.append(all_outputs[e][rank, token] * probs[rank, token, e] * int(keep))
                rank_keeps.append(keep)
            rows.append(torch.stack(rank_rows))
            keeps.append(rank_keeps)
    return torch.stack(rows), choices, torch.tensor(keeps)


def distributed_case(t, rank, world, case, dispatch):
    cfg = dataclasses.replace(t.build_config(), n_embd=8, n_head=1, moe_hidden_dim=12,
                              moe_capacity=4, moe_dispatch=dispatch, n_layer=1, hostmem_heads=0)
    layer = t.MLP(cfg, 0)
    xall, rw, ew, readout, targets = fixture(world, case)
    with torch.no_grad():
        layer.router.weight.copy_(rw)
        layer.routing_bias.copy_(torch.tensor([0.03, -0.02, 0.01, -0.01]) if case != "ties" else torch.zeros(4))
        for name, expert in layer.experts.items():
            expert.c_fc.weight.copy_(ew[int(name)][0])
            expert.c_proj.weight.copy_(ew[int(name)][1])
    assert list(layer.experts) == [str(rank % 4)], "training instantiated nonlocal experts"
    x = xall[rank].clone().requires_grad_()
    head = readout.clone().requires_grad_()
    out = layer(x)
    F.cross_entropy(F.linear(x + out, head), targets[rank]).backward()
    xr, rr = xall.clone().requires_grad_(), rw.clone().requires_grad_()
    er = [(a.clone().requires_grad_(), b.clone().requires_grad_()) for a, b in ew]
    hr = readout.clone().requires_grad_()
    ref, routes, keep = explicit_reference(xr, rr, er, layer.routing_bias, cfg.moe_capacity, dispatch)
    F.cross_entropy(F.linear(xr + ref, hr).reshape(-1, 5), targets.reshape(-1)).backward()
    close(out, ref[rank], f"{case} forward rank{rank}")
    close(x.grad, xr.grad[rank] * world, f"{case} input gradient rank{rank}")
    for label, actual, expected in (("router", layer.router.weight.grad, rr.grad), ("head", head.grad, hr.grad)):
        reduced = actual.clone()
        dist.all_reduce(reduced)
        close(reduced / world, expected, f"{case} global {label} gradient")
    # Each owner receives gradients from its EP peers. Sum owner replicas, then
    # divide by global data-parallel world, not replica_world, to match global CE.
    for e in range(4):
        for key, reference_weight in (("c_fc", er[e][0]), ("c_proj", er[e][1])):
            expected = reference_weight.grad if reference_weight.grad is not None else torch.zeros_like(reference_weight)
            actual = torch.zeros_like(expected)
            if e == rank % 4:
                actual.copy_(getattr(layer.experts[str(e)], key).weight.grad)
            dist.all_reduce(actual)
            close(actual / world, expected, f"{case} global expert{e}.{key} gradient")
    assert layer.routing_bias.grad is None, "balance bias must not receive a loss gradient"
    assert bool((~keep).any()), "fixture failed to exercise overflow"
    ep_slice = slice(4 * (rank // 4), 4 * (rank // 4) + 4)
    ep_routes, ep_keeps = (routes[rank:rank + 1], keep[rank:rank + 1]) if dispatch != "all_gather" else (routes[ep_slice], keep[ep_slice])
    ep_loads = torch.bincount(ep_routes.flatten(), minlength=4).float()
    ep_overflow = torch.bincount(ep_routes[~ep_keeps], minlength=4).float()
    # The fused layer records [loads, overflow] with one op; last_* and overflow_total are
    # maintained only by the legacy paths and (overflow_total) at the optimizer boundary.
    checked = (("batch_loads", ep_loads), ("batch_overflow", ep_overflow)) if dispatch == "fused" else (
        ("last_loads", ep_loads), ("batch_loads", ep_loads), ("last_overflow", ep_overflow),
        ("batch_overflow", ep_overflow), ("overflow_total", ep_overflow))
    for name, expected in checked:
        close(getattr(layer, name), expected, "exact route statistics " + name)
    if case == "ties":
        assert bool((routes == 0).all()), "ties must choose lowest expert id"
    before = layer.routing_bias.clone()
    first = torch.tensor([9., 1., 0., 0.])
    layer.update_routing_bias(first)
    close(layer.routing_bias, before, "first balance commit must not read current-batch counts")
    layer.update_routing_bias(torch.tensor([0., 0., 1., 9.]))
    delta = cfg.moe_balance_rate * (first.mean() - first).sign()
    expected_bias = before + delta
    close(layer.routing_bias, expected_bias - expected_bias.mean(), "second commit uses previous counts only")
    return {"passed": True, "overflow_tokens": int((~keep).sum()),
            "routes": torch.bincount(routes.flatten(), minlength=4).tolist()}


def optimizer_reductions(t, rank, world):
    """Exercise production reduce/scatter and small-gradient sync with DP1/DP2."""
    results = {}
    for name, pg, peers in (("shared", None, list(range(world))),
                             ("expert", t._MOE_CTX["replica_group"], t._MOE_CTX["replica_ranks"])):
        param = torch.nn.Parameter(torch.zeros(2, 2))
        group = dict(kind="adamw", params=[param], lr=.01, initial_lr=.01,
                     betas=(.9, .99), eps=1e-8, weight_decay=0.)
        opt = t.PackedAnvilAdamW([group], process_group=pg, gradient_divisor=world)
        local = peers.index(rank)
        source = torch.arange(len(peers) * 2).float() + rank * .1
        out = torch.empty(2)
        opt._reduce_scatter(out, source)
        expected = sum(torch.arange(len(peers) * 2).float() + p * .1 for p in peers)
        close(out, expected[2 * local:2 * local + 2] / world, name + " reduce-scatter divisor")
        param.grad = torch.full_like(param, float(rank + 1))
        opt.sync_gradients()
        close(param.grad, torch.full_like(param, sum(p + 1 for p in peers) / world), name + " small gradient divisor")
        results[name] = {"passed": True, "replicas": len(peers), "divisor": world}
    return results


def small_config(t):
    return dataclasses.replace(t.build_config(), sequence_len=8, vocab_size=32, n_layer=2,
                               n_embd=32, n_head=1, moe_hidden_dim=48, moe_capacity=4,
                               value_embeds=0, ngram_tables=0, hostmem_heads=0,
                               hostmem_rows=0, hostmem_dim=0, hostmem_spec=(),
                               use_ortho_init=False, xsa_last_n=0)


def scoring_checks(model):
    """Use the full GPT score path, not a second implementation of attention."""
    model.eval()
    idx = torch.randint(0, 32, (2, 8), generator=torch.Generator().manual_seed(500))
    state = {k: v.clone() for k, v in model.state_dict().items()}
    buffers = {k: v.clone() for k, v in model.named_buffers()}
    with torch.no_grad():
        logits = model(idx)
        assert logits.dtype == torch.float32
        assert logits.shape == (2, 8, 32)
        assert torch.equal(logits, model(idx)), "score forward is nondeterministic"
        close(logits[:1], model(idx[:1]), "score batch independence")
        close(logits.flip(0), model(idx.flip(0)), "score permutation independence")
        changed = idx.clone()
        changed[:, 5:] = (changed[:, 5:] + 7) % 32
        close(logits[:, :5], model(changed)[:, :5], "score causality")
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in state.items()), "score mutated state"
    assert all(torch.equal(v, dict(model.named_buffers())[k]) for k, v in buffers.items()), "score mutated counters"
    return {"passed": True, "causal": True, "batch_independent": True,
            "deterministic": True, "state_preserving": True, "dtype": str(logits.dtype)}


def checkpoint_checks(t, rank, world, path):
    torch.manual_seed(42)
    model = t.GPT(small_config(t))
    model.init_weights()
    # Ownership must not perturb shared RNG; each expert's replicas must start
    # identical even though different expert identities start independently.
    for name, param in model.named_parameters():
        expert = ".mlp.experts." in name
        reference = param.detach().clone()
        dist.broadcast(reference, src=rank % 4 if expert else 0,
                       group=t._MOE_CTX["replica_group"] if expert else None)
        close(param, reference, "replicated initialization " + name)
    for layer_id, block in enumerate(model.blocks):
        block.mlp.batch_loads.copy_(torch.tensor([10., 3., 2., 1.]) + rank + layer_id)
        block.mlp.batch_overflow.copy_(torch.tensor([2., 1., 0., 0.]) + rank)
    model.update_routing_bias()
    expected_loads = []
    for layer_id, block in enumerate(model.blocks):
        expected = sum(torch.tensor([10., 3., 2., 1.]) + source + layer_id for source in range(world))
        expected_loads.append(expected)
        close(block.mlp.global_loads, expected, "world loads deduplicate EP4")
        close(block.mlp.previous_loads, expected, "balance previous global batch")
        close(block.mlp.global_overflow,
              sum(torch.tensor([2., 1., 0., 0.]) + source for source in range(world)),
              "world overflow deduplicate EP4")
        assert not bool(block.mlp.routing_bias.any()), "first global balance leaked current batch"
        assert not bool(block.mlp.batch_loads.any()) and not bool(block.mlp.batch_overflow.any())
        block.mlp.batch_loads.copy_(torch.tensor([1., 2., 3., 10.]) + rank // 4)
    model.update_routing_bias()
    for block, expected in zip(model.blocks, expected_loads):
        delta = block.mlp.balance_rate * (expected.mean() - expected).sign()
        close(block.mlp.routing_bias, delta - delta.mean(), "global bias uses preceding batch")
    with torch.no_grad():
        for layer_id, block in enumerate(model.transformer.h):
            for expert_id, expert in block.mlp.experts.items():
                expert.c_fc.weight.fill_(.01 * (1 + int(expert_id) + 4 * layer_id))
                expert.c_proj.weight.fill_(.02 * (1 + int(expert_id) + 4 * layer_id))
    t.save_checkpoint(Path(path), model, {"fixture": "synthetic CPU consolidation", "world": world})
    dist.barrier()
    result = {"passed": True, "global_loads_and_delayed_bias": True}
    if rank == 0:
        loaded = t.load_for_eval(path, torch.device("cpu"))
        assert not t._MOE_TRAINING
        for layer_id, block in enumerate(loaded.transformer.h):
            assert list(block.mlp.experts) == ["0", "1", "2", "3"]
            for expert_id, expert in block.mlp.experts.items():
                close(expert.c_fc.weight, torch.full_like(expert.c_fc.weight, .01 * (1 + int(expert_id) + 4 * layer_id)), "checkpoint expert fc identity")
                close(expert.c_proj.weight, torch.full_like(expert.c_proj.weight, .02 * (1 + int(expert_id) + 4 * layer_id)), "checkpoint expert proj identity")
        result.update(all_four_experts=True, fp32_reload=scoring_checks(loaded))
        for name, value in model.state_dict().items():
            close(loaded.state_dict()[name], value, "checkpoint shared/local state " + name)
    dist.barrier()
    return result


def memory_analysis(t):
    """Count actual parameter shapes on meta; give arithmetic, not a peak claim."""
    cfg = t.build_config()
    assert (cfg.n_embd, cfg.n_layer, cfg.moe_experts) == (1536, 15, 4)
    assert cfg.moe_hidden_dim in (4608, 3072, 2048)
    assert t.MLP_RECOMPUTE_HIDDEN, "budget assumes existing hidden recomputation"
    old_training, old_external = t._MOE_TRAINING, t.HOSTMEM_EXTERNAL
    counts = {}
    try:
        t.HOSTMEM_EXTERNAL = True
        for name, local in (("local_expert_training", True), ("all_expert_scoring", False)):
            t._MOE_TRAINING = local
            with torch.device("meta"):
                model = t.GPT(cfg)
            counts[name] = sum(p.numel() for p in model.parameters())
    finally:
        t._MOE_TRAINING, t.HOSTMEM_EXTERNAL = old_training, old_external
    n, c, h, layers, cap = t.DEVICE_BATCH_SIZE * cfg.sequence_len, cfg.n_embd, cfg.moe_hidden_dim, cfg.n_layer, cfg.moe_capacity
    expert_params = 2 * c * h * layers
    shared = counts["local_expert_training"] - expert_params
    mib = 1 << 20
    return {
        "scope": "analytical tensor sizes only; allocator, compiled temporaries and peak HBM unmeasured",
        "shape": {"tokens_per_rank": n, "width": c, "layers": layers, "expert_hidden": h,
                  "local_expert_capacity": cap, "source_expert_capacity": cap // 4},
        "parameters": {**counts, "one_local_expert_stack": expert_params, "shared": shared,
                       "host_memory_external": cfg.hostmem_heads * cfg.hostmem_rows * cfg.hostmem_dim},
        "resident_or_saved_mib": {
            "fp32_live_local_parameters": 4 * counts["local_expert_training"] / mib,
            "bf16_local_expert_weight_preps": 2 * expert_params / mib,
            "bf16_local_expert_saved_inputs_all_layers": 2 * cap * c * layers / mib,
            "bf16_dense_saved_inputs_same_backbone": 2 * n * c * layers / mib,
            "hidden_recompute_avoids_saved_relu_all_layers": 2 * cap * h * layers / mib,
            "one_all_to_all_activation_buffer": 2 * cap * c / mib,
            "one_all_gather_activation_buffer": 2 * 4 * n * c / mib,
            "hypothetical_fp32_full_unfused_logits": 4 * n * cfg.vocab_size / mib,
        },
        "optimizer": "Shared optimizer sharded across64; expert optimizer across16. Packed gradient padding, owner master/velocity, table state, FP8 preps and compiled scratch must be measured on device; parameter counts alone are not a peak estimate.",
        "existing_92_levers": ["MLP_RECOMPUTE_HIDDEN saves x, bf16 W1/W2 and scales, rebuilding hidden ReLU in backward",
                               "packed/direct weight gradients and shared weight-gather scratch",
                               "compiled loss tail avoids materializing the full fp32 logits"],
        "88_candidate_levers_require_port_and_parity": ["ATTN_RECOMPUTE_T", "NORM_RECOMPUTE", "HEAD_CHUNKS=4", "PREWARM_COLLECTIVES"],
        "tradeoffs": "Hidden3072 reduces expert parameters, preps and hidden work by1/3, but does not reduce width1536 dispatch/input storage. Recomputing attention/norm or checkpointing blocks trades extra compute and communication replay for saved activations; throughput impact is unmeasured.",
        "device_numerical_bounds_unchanged_from35": {"same_kernel_dispatch_relative_l2": .01,
            "same_kernel_dispatch_scaled_max": .05, "unquantized_relative_l2": .10, "unquantized_scaled_max": .15},
    }


def stacked_update_equivalence(t, rank, world):
    """The batched per-update routing bookkeeping equals the per-layer path over several updates."""
    cfg = dataclasses.replace(t.build_config(), n_embd=8, n_head=1, moe_hidden_dim=12, moe_capacity=8,
                              moe_dispatch="fused", n_layer=3, hostmem_heads=0)
    def build():
        layers = [t.MLP(cfg, i) for i in range(3)]
        return types.SimpleNamespace(blocks=[types.SimpleNamespace(mlp=m) for m in layers]), layers
    stacked, layers_a = build()
    reference, layers_b = build()
    stacked._moe_state = None
    gen = torch.Generator().manual_seed(5)
    for update in range(5):
        for a, b in zip(layers_a, layers_b):
            loads = torch.randint(0, 9, (4,), generator=gen).float()
            stat = torch.stack((loads, (loads - 2).clamp_min(0)))
            a.record_stats(stat)
            b.batch_stats.add_(stat)
        t.GPT.update_routing_bias(stacked)
        # Per-layer reference: the legacy loop (all_to_all counts are not divided).
        t.GPT._update_routing_bias_per_layer(reference)
        for a, b in zip(layers_a, layers_b):
            close(a.routing_bias, b.routing_bias, f"update {update} bias")
            close(a.global_loads, b.global_loads, f"update {update} global loads")
            close(a.global_overflow, b.global_overflow, f"update {update} global overflow")
            close(a.previous_loads, b.previous_loads, f"update {update} previous loads")
            assert float(a.batch_stats.abs().sum()) == 0.0, "update must clear the batch totals"
    return {"passed": True, "updates": 5}


def residual_fold_check(t, rank, world):
    """`train_residual(x, r)` equals `r + layer(x)` in output and in every gradient (fused dispatch)."""
    cfg = dataclasses.replace(t.build_config(), n_embd=8, n_head=1, moe_hidden_dim=12, moe_capacity=8,
                              moe_dispatch="fused", n_layer=1, hostmem_heads=0)
    xall, rw, ew, readout, targets = fixture(world, "uneven")
    layers = []
    for _ in range(2):
        layer = t.MLP(cfg, 0)
        with torch.no_grad():
            layer.router.weight.copy_(rw)
            layer.routing_bias.copy_(torch.tensor([0.03, -0.02, 0.01, -0.01]))
            for name, expert in layer.experts.items():
                expert.c_fc.weight.copy_(ew[int(name)][0])
                expert.c_proj.weight.copy_(ew[int(name)][1])
        layers.append(layer)
    residual0 = weight((6, 8), 900) + 0.2
    results = []
    for index, layer in enumerate(layers):
        x = xall[rank].clone().requires_grad_()
        res = residual0.clone().requires_grad_()
        head = readout.clone().requires_grad_()
        out = layer.train_residual(x, res) if index == 0 else res + layer(x)
        F.cross_entropy(F.linear(out, head), targets[rank]).backward()
        expert = layer.experts[str(rank % 4)]
        results.append((out, x.grad, res.grad, layer.router.weight.grad, expert.c_fc.weight.grad, expert.c_proj.weight.grad))
    for label, a, b in zip(("out", "dx", "dres", "router", "dw1", "dw2"), results[0], results[1]):
        close(a, b, "residual fold " + label)
    return {"passed": True}


def worker(rank, world, rendezvous, result_path):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank,
                            world_size=world, timeout=timedelta(seconds=90))
    try:
        t = load()
        t.configure_moe_distributed(torch.device("cpu"), rank, world)
        result = {f"{mode}/{case}": distributed_case(t, rank, world, case, mode)
                  for mode in ("all_to_all", "all_gather", "fused") for case in ("uneven", "ties")}
        result["optimizer_reductions"] = optimizer_reductions(t, rank, world)
        result["stacked_routing_update"] = stacked_update_equivalence(t, rank, world)
        result["residual_fold"] = residual_fold_check(t, rank, world)
        result["checkpoint"] = checkpoint_checks(t, rank, world, str(Path(result_path).with_suffix(".pt")))
        if rank == 0:
            Path(result_path).write_text(json.dumps(result))
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--worlds", default="4,8")
    args = parser.parse_args()
    if args.receipt and args.receipt.exists():
        parser.error("receipt exists; choose a fresh evidence identity")
    torch.set_num_threads(1)
    receipt = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "torch": torch.__version__,
               "source_sha256": hashlib.sha256((RUN / "train.py").read_bytes()).hexdigest(),
               "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "tolerances": {"atol": ATOL, "rtol": RTOL},
               "scope": "tiny synthetic CPU/Gloo only; all Neuron/device performance remains unmeasured",
               "distributed": {}}
    receipt["memory_analysis"] = memory_analysis(load())
    with tempfile.TemporaryDirectory(prefix="moe104-cpu-") as temp:
        for world in map(int, args.worlds.split(",")):
            if world not in (4, 8):
                parser.error("worlds must be 4 and/or 8")
            rendezvous, result = f"{temp}/rdzv-{world}", f"{temp}/result-{world}.json"
            mp.start_processes(worker, args=(world, rendezvous, result), nprocs=world, join=True,
                               start_method="fork")
            receipt["distributed"][str(world)] = json.loads(Path(result).read_text())
    assert "torch_neuronx" not in sys.modules
    receipt["passed"] = True
    if args.receipt:
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        with args.receipt.open("x") as handle:
            handle.write(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
