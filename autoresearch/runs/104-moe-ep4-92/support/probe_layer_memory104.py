"""Measure device memory retained by stacked run104 MoE layers at production shape.

Unscored diagnostic for the HBM failure in compile-02/03/04. Builds N MoE layers
(1536 wide, 16384 rows per rank, capacity 18432, FP8 expert kernels, all-to-all
dispatch), runs a residual chain forward with autograd, then backward, and records
public torch.neuron allocator numbers per layer. Launch only in an idle, owned
device window, wrapped in `flock -n artifacts/controller.lock` so it cannot overlap a controller stage:

  NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 \
      support/probe_layer_memory104.py OUT.json [--layers 3] [--variant base]

It reads no data, trains nothing and writes no checkpoint.
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[2]
sys.path.insert(0, str(ROOT))
MIB = 1 << 20


def load(path):
    spec = importlib.util.spec_from_file_location("probe_layer_memory104_train", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def allocated() -> float:
    torch.neuron.synchronize()
    return torch.neuron.memory_stats()["allocated_bytes.all.current"] / MIB


def peak() -> float:
    torch.neuron.synchronize()
    return torch.neuron.memory_stats()["allocated_bytes.all.peak"] / MIB


def timed(fn, repeats=5):
    """Median wall milliseconds of fn over repeats, fenced by synchronize, after one warm call."""
    fn()
    torch.neuron.synchronize()
    values = []
    for _ in range(repeats):
        torch.neuron.synchronize()
        start = time.perf_counter()
        fn()
        torch.neuron.synchronize()
        values.append((time.perf_counter() - start) * 1e3)
    return round(sorted(values)[len(values) // 2], 3)


def parts_timing(t, dev, cfg, rows, width, layer, x):
    """Time each building block of the eager all-to-all MoE path at production shapes."""
    cap, src_cap = cfg.moe_capacity, cfg.moe_capacity // 4
    group = t._MOE_CTX["ep_group"]
    routes = torch.randint(0, 4, (rows,), device=dev)
    idx = torch.randint(0, rows, (cap,), device=dev)
    mask = torch.ones(cap, device=dev, dtype=torch.bool)
    rowid = torch.arange(rows, device=dev, dtype=torch.int64)
    big = torch.randn(cap, width, device=dev).to(torch.bfloat16)
    onehot = F.one_hot(routes, 4).to(torch.int32)
    xe = torch.cat([x, torch.zeros(1, width, dtype=x.dtype, device=dev)])
    expert = layer.experts[str(dist.get_rank() % 4)]
    router = layer.router.weight
    out = {}
    out["argsort_16384_int64"] = timed(lambda: torch.argsort(rowid + (routes != 1).to(rowid.dtype) * rows))
    out["route_linear_softmax_argmax"] = timed(
        lambda: (lambda lg: (lg.softmax(-1), (lg + layer.routing_bias).argmax(-1)))(F.linear(x.float(), router.float())))
    out["cumsum_onehot_16384x4"] = timed(lambda: onehot.cumsum(0))
    out["index_select_16384to18432x1536"] = timed(lambda: x.index_select(0, idx))
    ext_idx = torch.randint(0, rows + 1, (cap,), device=dev)
    out["gather_with_zero_row_18432x1536"] = timed(lambda: xe[ext_idx])
    out["mask_mul_18432x1536"] = timed(lambda: big * mask[:, None].to(big.dtype))
    out["all_to_all_18432x1536"] = timed(lambda: dist.all_to_all_single(torch.empty_like(big), big, group=group))
    scatter_idx = torch.randint(0, rows, (rows,), device=dev)
    out["index_add_zeros_16384x1536"] = timed(lambda: torch.zeros_like(x).index_add(0, scatter_idx, big[:rows]))
    out["fp8_mlp_fwd_18432"] = timed(lambda: t._Fp8Mlp.apply(big, torch.zeros_like(big), expert.c_fc.weight, expert.c_proj.weight))
    big_g = big.detach().clone().requires_grad_()
    def fwd_bwd():
        y = t._Fp8Mlp.apply(big_g, torch.zeros_like(big_g), expert.c_fc.weight, expert.c_proj.weight)
        y.backward(big)
    out["fp8_mlp_fwd_bwd_18432"] = timed(fwd_bwd)
    if layer.dispatch == "fused":
        arange4 = torch.arange(4, device=dev)
        position = torch.randint(0, 8000, (rows,), device=dev)
        dest_t = torch.randint(0, cap, (rows,), device=dev)
        slots = torch.full((cap + 1,), rows, dtype=torch.int64, device=dev)
        rowids = torch.arange(rows, device=dev)
        pos_mat = torch.randn(rows, 4, device=dev)
        probs = torch.softmax(pos_mat, -1)
        dg = torch.randn(rows, 1, device=dev)
        wr = torch.randn(4, width, device=dev)
        out["micro_one_hot"] = timed(lambda: F.one_hot(routes, 4))
        out["micro_eq_onehot_float"] = timed(lambda: (routes[:, None] == arange4).to(torch.float32))
        out["micro_gather_rows4"] = timed(lambda: pos_mat.gather(1, routes[:, None])[:, 0])
        out["micro_to_int64"] = timed(lambda: pos_mat[:, 0].to(torch.int64))
        out["micro_where"] = timed(lambda: torch.where(position < 4608, routes * 4608 + position, torch.full_like(position, cap)))
        out["micro_scatter_"] = timed(lambda: slots.scatter_(0, dest_t, rowids))
        out["micro_index_copy_"] = timed(lambda: slots.index_copy_(0, dest_t, rowids))
        out["micro_float_x"] = timed(lambda: x.float())
        out["micro_dlogits_elementwise"] = timed(lambda: probs * (pos_mat - dg) * dg)
        out["micro_dx_router_matmul"] = timed(lambda: (probs @ wr).to(torch.bfloat16))
        xf = x.float()
        out["micro_dw_router_matmul"] = timed(lambda: probs.t() @ xf)
        out["micro_cat_zero_row"] = timed(lambda: torch.cat((x, x[:1])))
        out["micro_mul_gate_bf16"] = timed(lambda: x * dg.to(x.dtype))
        out["micro_mul_sum_dgate"] = timed(lambda: (x * x).sum(-1, keepdim=True).float())
    if layer.dispatch == "fused":
        onehot_f = onehot.to(torch.float32)
        out["fused_exclusive_counts"] = timed(lambda: t._moe_exclusive_counts(onehot_f))
        out["fused_plan"] = timed(lambda: t._moe_plan(routes, src_cap))

        def fused_forward():
            with torch.no_grad():
                return layer(x.view(1, rows, width))
        out["fused_forward_nograd"] = timed(fused_forward)
        xg = x.detach().clone().requires_grad_()
        dy_full = torch.randn(rows, width, device=dev).to(torch.bfloat16)

        def fused_fwd_bwd():
            layer(xg.view(1, rows, width)).view(rows, width).backward(dy_full)
        out["fused_fwd_bwd"] = timed(fused_fwd_bwd)
    return out


def memory_point(label):
    """Allocator view at this instant, without forcing a synchronize."""
    stats = torch.neuron.memory_stats()
    snap = torch.neuron.peak_memory_stats()
    keys = ("allocated_bytes.all.current", "reserved_bytes.all.current", "active_bytes.all.current")
    point = {"at": label, **{k.split(".")[0]: round(stats[k] / MIB, 1) for k in keys if k in stats}}
    for k in ("num_alloc_deferred", "num_alloc_drain_retry_ok", "num_alloc_retries", "num_allocator_cache_hits", "num_allocator_cache_misses"):
        if k in snap:
            point[k] = snap[k]
    return point


def runahead_check(t, dev, layers, x, rows, width, checkpointed):
    """Forward through all layers with no synchronize, like the training step, then drain and re-measure."""
    torch.neuron.synchronize()
    points = [memory_point("start")]
    h = x
    for i, layer in enumerate(layers):
        if checkpointed:
            branch = checkpoint(lambda v, layer=layer: layer(v.view(1, rows, width)).view(rows, width), h, use_reentrant=False)
        else:
            branch = layer(h.view(1, rows, width)).view(rows, width)
        h = h + branch
        if i in (0, 1, len(layers) - 1):
            points.append(memory_point(f"enqueued_layer_{i}"))
    points.append(memory_point("enqueue_done_unsynced"))
    torch.neuron.synchronize()
    points.append(memory_point("after_sync"))
    torch.neuron.empty_cache()
    torch.neuron.synchronize()
    points.append(memory_point("after_sync_empty_cache"))
    torch.neuron.reset_peak_memory_stats()
    h.float().square().mean().backward()
    points.append(memory_point("after_backward_unsynced"))
    torch.neuron.synchronize()
    points.append(memory_point("after_backward_synced"))
    torch.neuron.empty_cache()
    torch.neuron.synchronize()
    points.append(memory_point("after_backward_empty_cache"))
    return points


def rel_errors(a, b):
    a, b = a.detach().cpu().double(), b.detach().cpu().double()
    return {"relative_l2": float((a - b).norm() / b.norm().clamp_min(1e-30)),
            "scaled_max": float((a - b).abs().max() / b.abs().max().clamp_min(1e-30))}


def parity_check(t, dev, cfg, rows, width, rank):
    """Fused vs eager all-to-all layer on identical weights, input and output gradient (same FP8 kernels)."""
    layers = []
    for mode in ("all_to_all", "fused"):
        layer = t.MLP(dataclasses.replace(cfg, moe_dispatch=mode)).to(dev)
        layer.use_fp8 = True
        gen = torch.Generator().manual_seed(104 + rank % 4)
        with torch.no_grad():
            layer.router.weight.copy_((torch.randn(4, width, generator=torch.Generator().manual_seed(500)) * .05).to(dev))
            layer.routing_bias.copy_(torch.tensor([.10, 0., -.02, -.04]).to(dev))
            expert = layer.experts[str(rank % 4)]
            hidden = expert.c_fc.weight.shape[0]
            expert.c_fc.weight.copy_((torch.randn(hidden, width, generator=gen) / width ** .5).to(dev))
            expert.c_proj.weight.copy_((torch.randn(width, hidden, generator=gen) * .02).to(dev))
        layers.append(layer)
    gen = torch.Generator().manual_seed(7 + rank)
    host_x = F.rms_norm(torch.randn(rows, width, generator=gen), (width,)).to(torch.bfloat16)
    host_dy = (torch.randn(rows, width, generator=gen) * .01).to(torch.bfloat16)
    results = []
    for layer in layers:
        x = host_x.to(dev).requires_grad_()
        out = layer(x.view(1, rows, width)).view(rows, width)
        out.backward(host_dy.to(dev))
        expert = layer.experts[str(rank % 4)]
        results.append({"out": out, "dx": x.grad, "router": layer.router.weight.grad,
                        "dw1": expert.c_fc.weight.grad, "dw2": expert.c_proj.weight.grad,
                        "loads": layer.last_loads.clone(), "overflow": layer.last_overflow.clone()})
    errors = {k: rel_errors(results[1][k], results[0][k]) for k in ("out", "dx", "router", "dw1", "dw2")}
    errors["loads_equal"] = bool(torch.equal(results[0]["loads"].cpu(), results[1]["loads"].cpu()))
    errors["overflow_equal"] = bool(torch.equal(results[0]["overflow"].cpu(), results[1]["overflow"].cpu()))
    return errors


def plan_check(t, dev, rows, width, src_cap, rank):
    """Exactness and speed of the slot plan and router logits: eager vs compiled vs an exact CPU reference."""
    cap = 4 * src_cap
    gen = torch.Generator().manual_seed(11 + rank)
    routes_cpu = torch.randint(0, 4, (rows,), generator=gen)
    ref = t._moe_plan(routes_cpu, src_cap)

    def plan_cumsum(routes):
        onehot = (routes[:, None] == torch.arange(4, device=routes.device)).to(torch.int32)
        position = (onehot.cumsum(0) - onehot).gather(1, routes[:, None])[:, 0].to(torch.int64)
        dest = torch.where(position < src_cap, routes * src_cap + position, torch.full_like(position, cap))
        slots = torch.full((cap + 1,), rows, dtype=torch.int64, device=routes.device)
        slots = slots.scatter(0, dest, torch.arange(rows, device=routes.device))
        return dest, slots[:cap], onehot.sum(0).float()

    def plan_matmul(routes):
        return t._moe_plan(routes, src_cap)

    candidates = {"eager_matmul_scan": plan_matmul,
                  "compiled_matmul_scan": torch.compile(plan_matmul, backend="neuron", dynamic=False),
                  "compiled_cumsum_int32": torch.compile(plan_cumsum, backend="neuron", dynamic=False)}
    routes = routes_cpu.to(dev)
    report = {}
    for name, fn in candidates.items():
        try:
            got = [v.cpu() for v in fn(routes)]
            report[name] = {"dest_equal": bool(torch.equal(got[0], ref[0])), "slots_equal": bool(torch.equal(got[1], ref[1])),
                            "counts_equal": bool(torch.equal(got[2].float(), ref[2])), "ms": timed(lambda: fn(routes))}
        except Exception as exc:  # report compiler/runtime failures per candidate instead of aborting the probe
            report[name] = {"error": repr(exc)[:300]}
    xc = torch.randn(rows, width, generator=gen).to(torch.bfloat16)
    wc = torch.randn(4, width, generator=gen) * .05
    exact = xc.double() @ wc.double().t()
    xd, wd = xc.to(dev), wc.to(dev)
    for name, fn in (("eager", lambda a, b: F.linear(a.float(), b.float())),
                     ("compiled", torch.compile(lambda a, b: F.linear(a.float(), b.float()), backend="neuron", dynamic=False))):
        got = fn(xd, wd).cpu().double()
        report["router_logits_" + name] = {"max_abs_err": float((got - exact).abs().max()),
                                           "rel_l2": float((got - exact).norm() / exact.norm())}
    return report


def stats_timing(t, dev, cfg, layers_count):
    """Cost of the per-layer routing statistics and the per-update boundary reduction on the device."""
    from types import SimpleNamespace
    layers = [t.MLP(cfg).to(dev) for _ in range(layers_count)]
    src_cap = cfg.moe_capacity // 4
    counts = torch.tensor([4000., 4100., 4200., 4084.], device=dev)
    fake = SimpleNamespace(blocks=[SimpleNamespace(mlp=layer) for layer in layers])
    out = {}
    stat = torch.stack((counts, (counts - src_cap).clamp_min(0)))
    out["record_stats_all_layers"] = timed(lambda: [layer.record_stats(stat) for layer in layers])
    out["boundary_update_routing_bias"] = timed(lambda: t.GPT.update_routing_bias(fake))
    return out


def layer_budget(t, dev, cfg, rows, width, layer, x):
    """Per-stage wall milliseconds of the fused layer's forward and backward at production shape (compiled islands)."""
    src_cap = cfg.moe_capacity // 4
    group = t._MOE_CTX["ep_group"]
    expert = layer.experts[str(dist.get_rank() % 4)]
    w1, w2 = expert.c_fc.weight, expert.c_proj.weight
    bias = layer.routing_bias
    router_w = layer.router.weight
    islands = t._MOE_ISLANDS
    out = {}
    logits = F.linear(x.float(), router_w.float())
    probs = logits.softmax(dim=-1)
    out["fwd_router_logits_eager"] = timed(lambda: F.linear(x.float(), router_w.float()))
    out["fwd_softmax_eager"] = timed(lambda: logits.softmax(dim=-1))
    sent, probs, routes, gate, gate_c, dest, slot_idx, stat = islands["pre"](x, logits, probs, bias, src_cap)
    out["fwd_logits_island"] = timed(lambda: islands["logits"](x, layer.router_parts if layer.router_parts is not None else t._router_parts(router_w)))
    out["fwd_pre_island"] = timed(lambda: islands["pre"](x, logits, probs, bias, src_cap))
    received = torch.empty_like(sent)
    out["a2a"] = timed(lambda: dist.all_to_all_single(received, sent, group=group))
    y, saved = t._moe_expert_forward(layer, received, w1, w2)
    out["fwd_expert_fp8"] = timed(lambda: t._moe_expert_forward(layer, received, w1, w2))
    returned = torch.empty_like(y)
    dist.all_to_all_single(returned, y, group=group)
    combined, o = islands["post"](returned, dest, gate_c)
    out["fwd_post_island"] = timed(lambda: islands["post"](returned, dest, gate_c))
    out["fwd_record_stats"] = timed(lambda: layer.record_stats(stat))
    g = torch.randn(rows, width, device=dev).to(torch.bfloat16)
    g_slots, dxr, dwr = islands["bwd_pre"](g, combined, probs, routes, gate, gate_c, x, router_w, slot_idx)
    out["bwd_pre_island"] = timed(lambda: islands["bwd_pre"](g, combined, probs, routes, gate, gate_c, x, router_w, slot_idx))
    dy = torch.empty_like(g_slots)
    dist.all_to_all_single(dy, g_slots, group=group)
    out["bwd_expert_fp8"] = timed(lambda: t._moe_expert_backward(layer, received, dy, saved, w1, w2))
    dxe, _, _ = t._moe_expert_backward(layer, received, dy, saved, w1, w2)
    dx_slots = torch.empty_like(dxe)
    dist.all_to_all_single(dx_slots, dxe.contiguous(), group=group)
    out["bwd_post_island"] = timed(lambda: islands["bwd_post"](dx_slots, dest, dxr))
    return out


def overlap_check(t, dev, cfg, rows, width, layer):
    """Does an async all-to-all run concurrently with an FP8 expert kernel? Compare sequential and overlapped wall time."""
    cap = cfg.moe_capacity
    group = t._MOE_CTX["ep_group"]
    expert = layer.experts[str(dist.get_rank() % 4)]
    w1, w2 = expert.c_fc.weight, expert.c_proj.weight
    work_in = torch.randn(cap, width, device=dev).to(torch.bfloat16)
    work_out = torch.empty_like(work_in)
    compute_in = torch.randn(cap, width, device=dev).to(torch.bfloat16)

    def a2a():
        dist.all_to_all_single(work_out, work_in, group=group)

    def kernel():
        t._moe_expert_forward(layer, compute_in, w1, w2)

    def sequential():
        a2a()
        kernel()

    def overlapped():
        handle = dist.all_to_all_single(work_out, work_in, group=group, async_op=True)
        kernel()
        handle.wait()

    out = {"a2a_alone": timed(a2a), "kernel_alone": timed(kernel), "sequential": timed(sequential)}
    try:
        out["overlapped_async"] = timed(overlapped)
    except Exception as exc:  # report unsupported async collectives instead of aborting
        out["overlapped_async_error"] = repr(exc)[:200]
    return out


def gather_variants(t, dev, rows, width, cap):
    """Compiled cost of the dispatch gather: current cat+index_select vs clamp+mask vs gather alone vs plain copy."""
    x = torch.randn(rows, width, device=dev).to(torch.bfloat16)
    idx = torch.randint(0, rows + 1, (cap,), device=dev)  # `rows` is the sentinel
    big = torch.randn(cap, width, device=dev).to(torch.bfloat16)

    def cat_gather(a, i):
        return torch.cat((a, a.new_zeros((1, a.shape[1])))).index_select(0, i)

    def clamp_mask(a, i):
        valid = (i < a.shape[0]).to(a.dtype)[:, None]
        return a.index_select(0, i.clamp_max(a.shape[0] - 1)) * valid

    def gather_only(a, i):
        return a.index_select(0, i.clamp_max(a.shape[0] - 1))

    def copy(a, i):
        return a * 1.0

    out = {}
    for name, fn, args in (("cat_gather", cat_gather, (x, idx)), ("clamp_mask", clamp_mask, (x, idx)),
                           ("gather_only", gather_only, (x, idx)), ("copy_16384", copy, (x, idx)),
                           ("copy_18432", copy, (big, idx))):
        compiled = torch.compile(fn, backend="neuron", dynamic=False)
        out[name] = timed(lambda c=compiled, a=args: c(*a))
    ref = cat_gather(x, idx)
    out["clamp_mask_equal"] = bool(torch.equal(torch.compile(clamp_mask, backend="neuron", dynamic=False)(x, idx).cpu(), ref.cpu()))
    return out


def logits_variants(t, dev, rows, width):
    """Compiled cost of the router logits: three fp32 matmuls on bf16-exact parts vs one, vs bf16 matmul, vs eager."""
    x = torch.randn(rows, width, device=dev).to(torch.bfloat16)
    w = torch.randn(4, width, device=dev) * 0.05
    parts = t._router_parts(w)

    def three(a, p):
        af = a.float()
        return F.linear(af, p[0]) + F.linear(af, p[1]) + F.linear(af, p[2])

    def one(a, p):
        return F.linear(a.float(), p[0])

    def bf16_only(a, p):
        return F.linear(a, p[0].to(torch.bfloat16)).float()

    def cast_only(a, p):
        return a.float() * 1.0

    out = {}
    for name, fn in (("three_fp32_matmuls", three), ("one_fp32_matmul", one), ("bf16_matmul", bf16_only), ("cast_x_float", cast_only)):
        compiled = torch.compile(fn, backend="neuron", dynamic=False)
        out[name] = timed(lambda c=compiled: c(x, parts))
    out["eager_linear_fp32"] = timed(lambda: F.linear(x.float(), w.float()))
    return out


def island_views(t, dev, cfg, rows, width):
    """The real pre island with its router parts and bias passed as views into stacked tensors (as in the model)."""
    src_cap = cfg.moe_capacity // 4
    layers = 15
    x = torch.randn(rows, width, device=dev).to(torch.bfloat16)
    w = torch.randn(layers, 4, width, device=dev) * 0.05
    stacked_parts = t._router_parts(w)                     # [L, 3, 4, C]
    stacked_bias = torch.zeros(layers, 4, device=dev)
    compiled = t._MOE_ISLANDS["pre"]
    out = {}
    standalone_parts, standalone_bias = stacked_parts[0].clone(), stacked_bias[0].clone()
    out["standalone_inputs"] = timed(lambda: compiled(x, standalone_parts, standalone_bias, src_cap))
    out["view_inputs_layer0"] = timed(lambda: compiled(x, stacked_parts[0], stacked_bias[0], src_cap))
    # Cycle through all 15 distinct views, as consecutive layers do.
    def cycle():
        for i in range(layers):
            compiled(x, stacked_parts[i], stacked_bias[i], src_cap)
    out["view_inputs_15_layers_total"] = timed(cycle)
    out["standalone_x15_total"] = timed(lambda: [compiled(x, standalone_parts, standalone_bias, src_cap) for _ in range(layers)])
    return out


def pre_variants(t, dev, cfg, rows, width):
    """Find which combination in the pre island is slow: matmuls alone, +softmax, +argmax/gate, +plan."""
    src_cap = cfg.moe_capacity // 4
    x = torch.randn(rows, width, device=dev).to(torch.bfloat16)
    w = torch.randn(4, width, device=dev) * 0.05
    parts = t._router_parts(w)
    bias = torch.zeros(4, device=dev)

    def logits_of(x, parts):
        xf = x.float()
        return F.linear(xf, parts[0]) + F.linear(xf, parts[1]) + F.linear(xf, parts[2])

    def v_matmuls(x, parts, bias):
        return logits_of(x, parts)

    def v_softmax(x, parts, bias):
        logits = logits_of(x, parts)
        return logits, logits.softmax(dim=-1)

    def v_argmax_gate(x, parts, bias):
        logits = logits_of(x, parts)
        probs = logits.softmax(dim=-1)
        routes = (logits + bias).argmax(dim=-1)
        return logits, probs, routes, probs.gather(1, routes[:, None])

    def v_plan(x, parts, bias):
        logits = logits_of(x, parts)
        routes = (logits + bias).argmax(dim=-1)
        return t._moe_plan(routes, src_cap)

    def v_plan_from_logits(x, logits, bias):
        routes = (logits + bias).argmax(dim=-1)
        return t._moe_plan(routes, src_cap)

    logits = logits_of(x, parts)
    out = {}
    for name, fn, args in (("matmuls", v_matmuls, (x, parts, bias)), ("matmuls_softmax", v_softmax, (x, parts, bias)),
                           ("matmuls_softmax_argmax_gate", v_argmax_gate, (x, parts, bias)),
                           ("matmuls_argmax_plan", v_plan, (x, parts, bias)),
                           ("argmax_plan_from_logits", v_plan_from_logits, (x, logits, bias))):
        compiled = torch.compile(fn, backend="neuron", dynamic=False)
        out[name] = timed(lambda c=compiled, a=args: c(*a))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--variant", default="base", help="base, ckpt, parts or parity")
    parser.add_argument("--eager-islands", default="", help="comma list of islands to leave eager")
    parser.add_argument("--rows", type=int, default=16384)
    parser.add_argument("--capacity", type=int, default=0, help="override moe_capacity (default: model value)")
    parser.add_argument("--islands", default="compiled", choices=("eager", "compiled"))
    parser.add_argument("--dispatch", default="all_to_all", choices=("all_to_all", "fused"))
    args = parser.parse_args()
    if args.receipt.exists():
        parser.error("receipt exists; use a fresh output identity")
    import torch_neuronx  # noqa: F401

    t = load(RUN / "train.py")
    _, rank, _, world, dev = t.init_runtime("neuron")
    assert world == 64, "probe requires the full64-rank launch"
    t.COMPUTE_DTYPE = torch.bfloat16
    t.configure_moe_distributed(dev, rank, world)
    t._COMPILED_FP8_PREP = torch.compile(t._fp8_mlp_prep, backend="neuron", dynamic=False)
    t._COMPILED_FP8_BWD = torch.compile(t._fp8_mlp_bwd, backend="neuron", dynamic=False)
    if args.dispatch == "fused" and args.islands == "compiled":
        t.compile_moe_islands(tuple(v for v in args.eager_islands.split(',') if v))
    cfg = dataclasses.replace(t.build_config(), n_layer=1, hostmem_heads=0, moe_dispatch=args.dispatch)
    if args.capacity:
        cfg = dataclasses.replace(cfg, moe_capacity=args.capacity)
    rows, width = args.rows, cfg.n_embd
    if args.variant == "plan":
        report = plan_check(t, dev, rows, width, cfg.moe_capacity // 4, rank)
        gathered = [None] * world
        dist.all_gather_object(gathered, {"rank": rank, "plan": report}, group=t._MOE_CTX["cpu_group"])
        if rank == 0:
            with args.receipt.open("x") as handle:
                json.dump({"ranks": gathered}, handle, indent=1)
            print(json.dumps({"rank0": gathered[0]["plan"],
                              "any_rank_mismatch": {k: any(not all(v for kk, v in g["plan"][k].items() if kk.endswith("_equal"))
                                                          for g in gathered) for k in ("eager_matmul_scan", "compiled_matmul_scan", "compiled_cumsum_int32")}}),
                  flush=True)
        dist.destroy_process_group()
        return 0

    if args.variant == "stats":
        report = stats_timing(t, dev, cfg, args.layers)
        if rank == 0:
            print(json.dumps({"rank": 0, "layers": args.layers, "stats_ms": report}), flush=True)
        dist.barrier()
        dist.destroy_process_group()
        return 0

    if args.variant == "logits":
        report = logits_variants(t, dev, rows, width)
        if rank == 0:
            print(json.dumps({"rank": 0, "logits_ms": report}), flush=True)
        dist.barrier()
        dist.destroy_process_group()
        return 0

    if args.variant == "views":
        report = island_views(t, dev, cfg, rows, width)
        if rank == 0:
            print(json.dumps({"rank": 0, "views_ms": report}), flush=True)
        dist.barrier()
        dist.destroy_process_group()
        return 0

    if args.variant == "prevar":
        report = pre_variants(t, dev, cfg, rows, width)
        if rank == 0:
            print(json.dumps({"rank": 0, "prevar_ms": report}), flush=True)
        dist.barrier()
        dist.destroy_process_group()
        return 0

    if args.variant == "parity":
        report = parity_check(t, dev, cfg, rows, width, rank)
        gathered = [None] * world
        dist.all_gather_object(gathered, {"rank": rank, "parity": report}, group=t._MOE_CTX["cpu_group"])
        if rank == 0:
            with args.receipt.open("x") as handle:
                json.dump({"ranks": gathered}, handle, indent=1)
            worst = {k: max(g["parity"][k]["relative_l2"] for g in gathered)
                     for k in ("out", "dx", "router", "dw1", "dw2")}
            worst["scaled_max"] = {k: max(g["parity"][k]["scaled_max"] for g in gathered)
                                   for k in ("out", "dx", "router", "dw1", "dw2")}
            print(json.dumps({"worst_relative_l2": worst,
                              "loads_equal_all": all(g["parity"]["loads_equal"] for g in gathered),
                              "overflow_equal_all": all(g["parity"]["overflow_equal"] for g in gathered)}), flush=True)
        dist.destroy_process_group()
        return 0

    layers = []
    for _ in range(args.layers):
        layer = t.MLP(cfg).to(dev)
        layer.use_fp8 = True
        layers.append(layer)
    gen = torch.Generator().manual_seed(104 + rank)
    x = F.rms_norm(torch.randn(rows, width, generator=gen), (width,)).to(torch.bfloat16).to(dev)
    x.requires_grad_()
    # Warm each layer once outside the measured window so compile/cache allocations settle.
    with torch.no_grad():
        h = x
        for layer in layers:
            h = h + layer(h.view(1, rows, width)).view(rows, width)
    del h
    if args.variant == "parts":
        report = parts_timing(t, dev, cfg, rows, width, layers[0], x.detach())
        gathered = [None] * world
        dist.all_gather_object(gathered, {"rank": rank, "parts_ms": report}, group=t._MOE_CTX["cpu_group"])
        if rank == 0:
            with args.receipt.open("x") as handle:
                json.dump({"ranks": gathered}, handle, indent=1)
            print(json.dumps({"rank": 0, "parts_ms": report}), flush=True)
        dist.destroy_process_group()
        return 0

    if args.variant in ("runahead", "runahead-ckpt"):
        report = runahead_check(t, dev, layers, x, rows, width, args.variant == "runahead-ckpt")
        if rank in (0, 45):
            print(json.dumps({"rank": rank, "variant": args.variant, "layers": args.layers, "points": report}), flush=True)
        dist.barrier()
        dist.destroy_process_group()
        return 0

    if args.variant == "budget":
        report = layer_budget(t, dev, cfg, rows, width, layers[0], x.detach())
        if rank == 0:
            print(json.dumps({"rank": 0, "budget_ms": report}), flush=True)
        dist.barrier()
        dist.destroy_process_group()
        return 0

    if args.variant == "overlap":
        report = overlap_check(t, dev, cfg, rows, width, layers[0])
        if rank == 0:
            print(json.dumps({"rank": 0, "overlap_ms": report}), flush=True)
        dist.barrier()
        dist.destroy_process_group()
        return 0

    if args.variant == "gather":
        report = gather_variants(t, dev, rows, width, cfg.moe_capacity)
        if rank == 0:
            print(json.dumps({"rank": 0, "gather_ms": report}), flush=True)
        dist.barrier()
        dist.destroy_process_group()
        return 0

    def chain(measure):
        h = x
        retained = []
        for layer in layers:
            before = allocated() if measure else 0.0
            if args.variant == "ckpt":
                branch = checkpoint(lambda v, layer=layer: layer(v.view(1, rows, width)).view(rows, width), h,
                                    use_reentrant=False)
            else:
                branch = layer(h.view(1, rows, width)).view(rows, width)
            h = h + branch  # a bare residual add retains nothing, so the delta is the MoE layer plus its input
            if measure:
                retained.append({"retained_MiB": round(allocated() - before, 1)})
        return h, retained

    base = allocated()
    h, per_layer = chain(True)
    forward_total = allocated() - base
    torch.neuron.reset_peak_memory_stats()
    before_backward = allocated()
    h.float().square().mean().backward()
    after_backward = allocated()
    backward_peak = peak()
    # Wall time of forward+backward over the stacked layers, after the warm/measured pass above.
    times = []
    for _ in range(4):
        x.grad = None
        torch.neuron.synchronize()
        start = time.perf_counter()
        h, _ = chain(False)
        h.float().square().mean().backward()
        torch.neuron.synchronize()
        times.append((time.perf_counter() - start) * 1e3 / args.layers)
    result = {"rank": rank, "variant": args.variant, "dispatch": args.dispatch, "islands": args.islands, "layers": args.layers, "rows": rows, "width": width,
              "expert_hidden": cfg.moe_hidden_dim, "capacity": cfg.moe_capacity,
              "base_MiB": round(base, 1), "per_layer_forward": per_layer,
              "forward_total_MiB": round(forward_total, 1),
              "backward_peak_MiB": round(backward_peak, 1),
              "backward_start_MiB": round(before_backward, 1), "after_backward_MiB": round(after_backward, 1),
              "fwd_bwd_ms_per_layer": [round(v, 2) for v in times],
              "scope": "public allocator statistics, synthetic activations, no training"}
    gathered = [None] * world
    dist.all_gather_object(gathered, result, group=t._MOE_CTX["cpu_group"])
    if rank == 0:
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        with args.receipt.open("x") as handle:
            json.dump({"ranks": gathered}, handle, indent=1)
        print(json.dumps(result), flush=True)
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
