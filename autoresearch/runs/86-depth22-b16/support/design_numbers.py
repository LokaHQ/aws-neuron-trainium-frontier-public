"""CPU-only numbers and exactness harnesses for the 22-block / batch-16 memory design (read-only study).

Imports the run-75 trainer copy (pkg75/train.py) with importlib, builds the 19x1536 and 22x1536 backbones
with the trainer's own build_config/GPT, runs the trainer's own packed-Muon planner (PackedAnvilAdamW._setup_muon
through GPT.setup_optimizer, _dp_world_rank patched to a 64-rank world), runs the proposed mixed-unit planner
on the same parameter list, simulates the 64-rank packed step under both plans at a small width (bitwise
comparison), and runs torch-reference exactness harnesses for the chunked LM head, the RMS-normed-input
recompute and the FP8 weight-prep regroup.  Nothing here touches a device or writes into the repository.

Usage (from this directory, CPU venv):
  PYTHONPATH=/home/ubuntu/aws-neuron-trainium-frontier NEURON_COMPETITION_R2_CACHE_DIR=/mnt/frontier-data/neuron_competition_r2 \
      python design_b16_numbers.py
"""
from __future__ import annotations

import contextlib
import importlib
import importlib.util
import io
import json
import os
import re
import sys
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAIN_PY = HERE.parent / "pkg75" / "train.py"
OUT_JSON = HERE / "design_b16_numbers.json"

os.environ.setdefault("NEURON_COMPETITION_R2_CACHE_DIR", "/mnt/frontier-data/neuron_competition_r2")
os.environ.pop("RANK", None)

# prepare.py imports tiktoken at module level, which the CPU venv lacks; stub missing modules exactly as the
# earlier feasibility script did (nothing from them is called here).
STUBBED = []
for line in Path("/home/ubuntu/aws-neuron-trainium-frontier/prepare.py").read_text().splitlines():
    m = re.match(r"^(?:import|from)\s+([A-Za-z_][A-Za-z0-9_]*)", line)
    if not m:
        continue
    name = m.group(1)
    try:
        importlib.import_module(name)
    except ModuleNotFoundError:
        sys.modules[name] = types.ModuleType(name)
        STUBBED.append(name)
print("stubbed missing prepare.py imports:", STUBBED)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

torch.manual_seed(0)
spec = importlib.util.spec_from_file_location("train75", str(TRAIN_PY))
mod = importlib.util.module_from_spec(spec)
sys.modules["train75"] = mod
spec.loader.exec_module(mod)      # module-level definitions only; main() is never called

WORLD = 64
mod.HOSTMEM_EXTERNAL = True       # as main() sets it before GPT(): no 68.7 GB host tables
mod._dp_world_rank = lambda: (WORLD, 0)

GB = 1e9
GiB = 1024 ** 3
RESULTS: dict = {"world": WORLD}


def log(*a):
    print(*a, flush=True)


# =====================================================================================================
# 1. Trainer's own packer on the real backbones (reference numbers)
# =====================================================================================================
def trainer_plan(depth: int, width: int) -> dict:
    cfg = mod.build_config(depth, width)
    model = mod.GPT(cfg)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        opt = model.setup_optimizer()
    mu = opt._muon
    out = {
        "depth": depth, "width": width,
        "matrices": len(mu["order"]), "chunk": mu["chunk"], "count": mu["count"],
        "grads_buf_bytes": mu["grads_buf"].numel() * 4, "live_bytes": mu["live"].numel() * 4,
        "owner_state_bytes": sum(mu[k].numel() * mu[k].element_size()
                                 for k in ("master", "velocity", "second", "grad", "idle_out") if k in mu),
        "tail_pad": int(mu["tail_pad"]),
        "log": next((line for line in buf.getvalue().splitlines() if line.startswith("packed muon")), "")[:160],
    }
    # the (param, split, unit) list exactly as _setup_muon sees it (train.py:8536-8541)
    units = []
    for group in opt._anvil_groups:
        unit = tuple(group["unit_shape"])
        for param, split in zip(group["params"], group["splits"]):
            units.append((param, split, unit))
    return out, units, model, opt


# =====================================================================================================
# 2. Proposed mixed-unit planner (whole units, contiguous params, uniform chunks)
# =====================================================================================================
def plan_mixed(units, world: int = WORLD):
    """units: list of (param, split, unit_shape).  Returns (slot_elems, chunk_slots, chunks, layout) or None.

    Every Muon unit is `unit_shape`; a param with split s is s consecutive units.  The slot is the smallest unit
    (1536x1536); a (4608,1536)/(1536,4608) unit is 3 slots.  chunk = `chunk_slots` slots.  Params are placed so that
    (a) each unit lies inside one chunk, (b) each param's units are consecutive in the flat buffer (a param may
    cross a chunk boundary only at a unit boundary), (c) chunks are uniform.  Construction for chunk_slots = 4:
    [big | single] x n_single, then triples [big | q] [k v q' k'] [v' | big] for the split-3 params, then a
    homogeneous tail of leftover singles (padded).  For chunk_slots = 3 it falls back to the trainer's own
    homogeneous plan (one shape per chunk), which the caller compares against.
    """
    slot = min(u[0] * u[1] for _, _, u in units)
    big = [(p, u) for p, s, u in units if s == 1 and u[0] * u[1] == 3 * slot]
    tri = [(p, u) for p, s, u in units if s == 3 and u[0] * u[1] == slot]
    single = [(p, u) for p, s, u in units if s == 1 and u[0] * u[1] == slot]
    assert len(big) + len(tri) + len(single) == len(units), "unexpected unit mix"
    total_slots = 3 * len(big) + 3 * len(tri) + len(single)
    chunk_slots = max(3, -(-total_slots // world))
    if chunk_slots != 4:
        return None
    chunks = []       # list of [(param, slot_offset_in_chunk, k_units, unit_shape), ...]
    bigs = list(big)
    singles = list(single)
    tris = list(tri)
    # (1) [big | single]
    while bigs and singles:
        p, u = bigs.pop(0)
        q, v = singles.pop(0)
        chunks.append([(p, 0, 1, u), (q, 3, 1, v)])
    # (2) triples [big | t.q] [t.k t.v t'.q t'.k] [t'.v | big]
    while len(bigs) >= 2 and len(tris) >= 2:
        b1, u1 = bigs.pop(0)
        b2, u2 = bigs.pop(0)
        t1, v1 = tris.pop(0)
        t2, v2 = tris.pop(0)
        chunks.append([(b1, 0, 1, u1), (t1, 3, 1, v1)])            # t1 units 0 of 3 (contiguous into next chunk)
        chunks.append([(t1, 0, 2, v1), (t2, 2, 2, v2)])            # t1 units 1,2 ; t2 units 0,1
        chunks.append([(t2, 0, 1, v2), (b2, 1, 1, u2)])            # t2 unit 2 ; b2
    # (3) leftovers: remaining bigs (one per chunk + pad), remaining tris (one per chunk + pad), singles 4 per chunk
    for p, u in bigs:
        chunks.append([(p, 0, 1, u)])
    for p, u in tris:
        chunks.append([(p, 0, 3, u)])
    while singles:
        members, off = [], 0
        while singles and off < 4:
            q, v = singles.pop(0)
            members.append((q, off, 1, v))
            off += 1
        chunks.append(members)
    if len(chunks) > world:
        return None
    # flat layout: param -> (flat_slot_offset, n_slots); verify contiguity of split params
    layout = {}
    for ci, members in enumerate(chunks):
        for p, off, k, u in members:
            nslot = k * (u[0] * u[1] // slot)
            start = ci * chunk_slots + off
            if id(p) in layout:
                s0, n0 = layout[id(p)]
                assert s0 + n0 == start, "split param not contiguous"
                layout[id(p)] = (s0, n0 + nslot)
            else:
                layout[id(p)] = (start, nslot)
    for p, s, u in units:
        assert layout[id(p)][1] * slot == p.numel(), "param not fully placed"
    used = sum(n for _, n in layout.values())
    return slot, chunk_slots, chunks, layout, used


def describe_plan(units, world=WORLD):
    res = plan_mixed(units, world)
    if res is None:
        return None
    slot, cs, chunks, layout, used = res
    chunk = slot * cs
    types_ = {}
    for members in chunks:
        key = tuple((u, k) for _, _, k, u in members)
        types_[str(key)] = types_.get(str(key), 0) + 1
    pad_slots = len(chunks) * cs - used
    return {
        "slot_elems": slot, "chunk_slots": cs, "chunk_elems": chunk, "chunk_count": len(chunks),
        "idle_ranks": world - len(chunks), "pad_slots": pad_slots,
        "grads_buf_bytes": world * chunk * 4, "live_bytes": len(chunks) * chunk * 4,
        "owner_state_bytes_max": int(4.5 * chunk * 4),
        "chunk_types": types_,
        "spanning_params": sum(1 for pid, (s, n) in layout.items() if (s // cs) != ((s + n - 1) // cs)),
    }


# =====================================================================================================
# 3. Packed-step simulation (64 ranks in one process) under both plans, small width, bitwise comparison
# =====================================================================================================
def simulate_packed(depth: int, width: int, steps: int = 3):
    """Both plans applied to identical gradient streams; returns max |diff| of every live weight (expect 0)."""
    torch.manual_seed(1)
    saved_heads = mod.HOSTMEM_HEADS
    mod.HOSTMEM_HEADS = ()            # host-memory heads need 8*64 <= width (train.py:7624); irrelevant to the Muon plan
    try:
        cfg = mod.build_config(depth, width)
    finally:
        mod.HOSTMEM_HEADS = saved_heads
    model = mod.GPT(cfg)
    model.init_weights()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        opt = model.setup_optimizer()
    units = []
    for group in opt._anvil_groups:
        unit = tuple(group["unit_shape"])
        for param, split in zip(group["params"], group["splits"]):
            units.append((param, split, unit))
    base = {id(p): p.detach().clone() for p, _, _ in units}
    grads = [{id(p): torch.randn_like(p) * 1e-3 for p, _, _ in units} for _ in range(steps)]
    lr = torch.tensor(0.04375)
    rails = torch.tensor([0.95, 0.95, 1.0])

    def run(plan):
        """plan: list of chunks, each a list of (param, slot_off, k, unit) ; returns {id: weight} after `steps`."""
        slot = min(u[0] * u[1] for _, _, u in units)
        cs = max(1, max(off + k * (u[0] * u[1] // slot) for members in plan for _, off, k, u in members))
        chunk = slot * cs
        n = len(plan)
        live = torch.zeros(n * chunk)
        offsets = {}
        for ci, members in enumerate(plan):
            for p, off, k, u in members:
                start = ci * chunk + off * slot
                if id(p) in offsets:
                    offsets[id(p)] = min(offsets[id(p)], start)
                else:
                    offsets[id(p)] = start
        for p, _, _ in units:
            live[offsets[id(p)]:offsets[id(p)] + p.numel()].copy_(base[id(p)].reshape(-1))
        grads_buf = torch.zeros(WORLD * chunk)
        # owner state per chunk: flat master + per-segment velocity/second
        owners = []
        for ci, members in enumerate(plan):
            master = live[ci * chunk:(ci + 1) * chunk].clone()
            segs = []
            for p, off, k, u in members:
                a = off * slot
                b = a + k * u[0] * u[1]
                cols = (u[0], 1) if u[0] >= u[1] else (1, u[1])
                segs.append((a, b, k, u, torch.zeros(2, k, *u), torch.zeros(k, *cols)))
            owners.append((master, segs))
        for s in range(steps):
            grads_buf.zero_()
            for p, _, _ in units:
                grads_buf[offsets[id(p)]:offsets[id(p)] + p.numel()].copy_(grads[s][id(p)].reshape(-1))
            # reduce-scatter with identical inputs on every rank == the owner's slice
            gathered = torch.zeros(WORLD * chunk, dtype=torch.bfloat16)
            for ci, (master, segs) in enumerate(owners):
                g = grads_buf[ci * chunk:(ci + 1) * chunk]
                for a, b, k, u, vel, second in segs:
                    mod._anvil_tensor_core(g[a:b].view(k, *u), master[a:b].view(k, *u), vel, second, lr, rails)
                gathered[ci * chunk:(ci + 1) * chunk] = master.to(torch.bfloat16)
            live.copy_(gathered[:n * chunk].float())
        return {id(p): live[offsets[id(p)]:offsets[id(p)] + p.numel()].clone() for p, _, _ in units}

    # plan A: the trainer's homogeneous plan (one unit shape per chunk) read back from the optimizer it built
    mu = opt._muon
    chunk_a = mu["chunk"]
    plan_a = []
    live_a = mu["live"]
    slot = min(u[0] * u[1] for _, _, u in units)
    for ci in range(mu["count"]):
        members = []
        for p, s, u in units:
            off = p.data.data_ptr() - live_a.data_ptr()
            assert off % 4 == 0
            off //= 4
            if ci * chunk_a <= off < (ci + 1) * chunk_a:
                members.append((p, (off - ci * chunk_a) // slot, s, u))
        plan_a.append(members)
    res = plan_mixed(units)
    assert res is not None
    plan_b = res[2]
    wa = run(plan_a)
    wb = run(plan_b)
    diff = max((wa[k] - wb[k]).abs().max().item() for k in wa)
    moved = sum(1 for k in wa if not torch.equal(wa[k], base[k].reshape(-1)))
    return {"depth": depth, "width": width, "steps": steps, "plan_a_chunks": len(plan_a),
            "plan_b_chunks": len(plan_b), "max_abs_diff": diff, "bitwise_equal": diff == 0.0,
            "params_changed_by_update": moved, "params_total": len(units)}


# =====================================================================================================
# 4. Chunked LM head: CPU exactness harness with torch reference kernels (row-local by construction)
# =====================================================================================================
CAP = 10.0


def head_ce_fwd_ref(xn, wT, cap):
    """Stand-in for head_ce_fwd: bf16 logits and fp32 lse of cap*tanh(z/cap).  Row-local."""
    logits = (xn.double() @ wT.double()).to(torch.bfloat16)
    c = cap * torch.tanh(logits.double() / cap)
    lse = torch.logsumexp(c, dim=1, keepdim=True).float()
    return logits, lse


def softcap_ce_bwd3_ref(logits, t32, lse, gscale, cap):
    """Stand-in for softcap_ce_bwd3 (train.py:2313): bf16((softmax(c) - onehot) * (1 - t^2) * g).  Row-local."""
    t = torch.tanh(logits.float() / cap)
    p = torch.exp(cap * t - lse)
    g = gscale.reshape(1, 1)
    dz = (g - g * t * t) * p
    rows = torch.arange(logits.shape[0])
    tt = t[rows, t32.long()]
    pt = p[rows, t32.long()]
    dz[rows, t32.long()] = (g.reshape(-1) - g.reshape(-1) * tt * tt) * (pt - 1.0)
    return dz.to(torch.bfloat16)


def head_prep_ref(x, weight):
    xn = mod.norm(x).reshape(-1, x.size(-1))
    return xn, weight.to(x.dtype).t().contiguous()


def head_loss_mean(logits, lse, t32):
    z = logits.gather(1, t32.reshape(-1, 1).long()).float()
    return (lse - CAP * torch.tanh(z / CAP)).mean()


def head_loss_sum(logits, lse, t32):
    z = logits.gather(1, t32.reshape(-1, 1).long()).float()
    return (lse - CAP * torch.tanh(z / CAP)).sum()


def norm_bwd_ref(dxn, x):
    c = x.size(-1)
    x32 = x.reshape(-1, c).float()
    eps = torch.finfo(x.dtype).eps
    r = torch.rsqrt(x32.square().mean(-1, keepdim=True) + eps)
    y = x32 * r
    dx = r * (dxn - y * (dxn * y).mean(-1, keepdim=True))
    return dx.to(x.dtype).view_as(x)


def head_old(x, weight, t32):
    """Current _HeadCE (train.py:2575-2592) with reference kernels; GEMMs in fp64 (CPU stand-in)."""
    xn, wT = head_prep_ref(x, weight)
    logits, lse = head_ce_fwd_ref(xn, wT, CAP)
    loss = head_loss_mean(logits, lse, t32)
    gscale = (torch.ones(()) / logits.shape[0]).reshape(1)
    dz = softcap_ce_bwd3_ref(logits, t32, lse, gscale, CAP)
    dxn = (dz.double() @ weight.double()).float()
    dw = (dz.double().t() @ xn.double()).float()
    return loss, norm_bwd_ref(dxn, x), dw, logits, dz


def head_new(x, weight, t32, R):
    """Proposed row-blocked _HeadCE: forward never keeps the logits; backward recomputes them per row block."""
    xn, wT = head_prep_ref(x, weight)
    N = xn.shape[0]
    lse_parts, loss_parts = [], []
    for r0 in range(0, N, R):
        lg, ls = head_ce_fwd_ref(xn[r0:r0 + R], wT, CAP)
        loss_parts.append(head_loss_sum(lg, ls, t32[r0:r0 + R]))
        lse_parts.append(ls)
        del lg
    lse = torch.cat(lse_parts)
    loss = torch.stack(loss_parts).sum() / N
    # ---- backward ----
    xn2, wT2 = head_prep_ref(x, weight)          # recomputed (same graph as the forward's)
    gscale = (torch.ones(()) / N).reshape(1)
    dxn_parts, dw = [], None
    logits_blocks, dz_blocks = [], []
    for r0 in range(0, N, R):
        lg, _ = head_ce_fwd_ref(xn2[r0:r0 + R], wT2, CAP)
        dz = softcap_ce_bwd3_ref(lg, t32[r0:r0 + R], lse[r0:r0 + R], gscale, CAP)
        dxn_parts.append((dz.double() @ weight.double()).float())
        part = (dz.double().t() @ xn2[r0:r0 + R].double()).float()
        dw = part if dw is None else dw + part
        logits_blocks.append(lg)
        dz_blocks.append(dz)
    dxn = torch.cat(dxn_parts)
    return loss, norm_bwd_ref(dxn, x), dw, torch.cat(logits_blocks), torch.cat(dz_blocks)


def head_harness(N=4096, C=256, V=2048, R=1024):
    torch.manual_seed(2)
    x = (torch.randn(N // 1024, 1024, C) * 3).to(torch.bfloat16)
    weight = torch.randn(V, C) * 0.05
    t32 = torch.randint(0, V, (N,), dtype=torch.int32)
    lo, dxo, dwo, lgo, dzo = head_old(x, weight, t32)
    ln, dxn, dwn, lgn, dzn = head_new(x, weight, t32, R)
    return {
        "shape": {"N": N, "C": C, "V": V, "R": R},
        "loss_old": lo.item(), "loss_new": ln.item(), "loss_rel_diff": abs(lo.item() - ln.item()) / abs(lo.item()),
        "logits_bitwise": bool(torch.equal(lgo, lgn)), "dz_bitwise": bool(torch.equal(dzo, dzn)),
        "dx_bitwise": bool(torch.equal(dxo, dxn)),
        "dx_max_abs_diff": (dxo.float() - dxn.float()).abs().max().item(),
        "dw_max_rel_diff": ((dwo - dwn).abs().max() / dwo.abs().max()).item(),
        "dw_bitwise": bool(torch.equal(dwo, dwn)),
    }


# =====================================================================================================
# 5. h / h2 recompute: the glue kernels' arithmetic (train.py:702-715, 776-803, 947-960) in torch
# =====================================================================================================
def mix_norm_fwd_ref(x, x0, skip, s):
    """r = bf16(s0*(x [+ skip]) + s1*x0) with t in fp32; rstd from the ROUNDED r; h = bf16(r*rstd)."""
    t = x.float() + skip.float() if skip is not None else x.float()
    x0s = s[1] * x0.float()
    r = (t * s[0] + x0s).to(torch.bfloat16)
    sumsq = r.float().square().sum(-1, keepdim=True)
    eps = 1.1920928955078125e-07          # RMS_EPS, train.py:607 (torch.finfo(float32).eps)
    rstd = torch.rsqrt(sumsq / r.shape[1] + eps)
    h = (r.float() * rstd).to(torch.bfloat16)
    return r, h, rstd


def recompute_h(r, rstd):
    """Proposed backward-side recompute: one fp32 multiply per element, one bf16 rounding."""
    return (r.float() * rstd).to(torch.bfloat16)


def norm_recompute_harness(N=2048, C=1536):
    torch.manual_seed(3)
    x = torch.randn(N, C).to(torch.bfloat16)
    x0 = torch.randn(N, C).to(torch.bfloat16)
    skip = torch.randn(N, C).to(torch.bfloat16)
    s = torch.tensor([1.0, 0.05])
    r, h, rstd = mix_norm_fwd_ref(x, x0, skip, s)
    h2 = recompute_h(r, rstd)
    eager = mod.norm(r)                       # F.rms_norm on the bf16 r: the eager model's path, NOT the kernel's
    return {
        "recompute_bitwise_vs_kernel_formula": bool(torch.equal(h, h2)),
        "eager_norm_bitwise_vs_kernel_formula": bool(torch.equal(h, eager)),
        "eager_norm_mismatch_fraction": (h != eager).float().mean().item(),
    }


# =====================================================================================================
# 6. FP8 weight-prep regroup: per-layer prep vs the all-layers graph (train.py:3752-3756, 3788-3793, 4119-4122)
# =====================================================================================================
def fp8_prep_harness():
    torch.manual_seed(4)
    qkv = [torch.randn(4608, 1536) * 0.02 for _ in range(3)]
    fc = [torch.randn(4608, 1536) * 0.02 for _ in range(3)]
    proj = [torch.randn(1536, 4608) * 0.02 for _ in range(3)]
    ap = [torch.randn(1536, 1536) * 0.02 for _ in range(3)]
    lin, mlp, attn = mod._fp8_prep_all(qkv, fc, proj, ap)
    ok = True
    for i in range(3):
        wb, sc = mod._fp8_lin_prep(qkv[i])
        ok &= torch.equal(wb, lin[i][0]) and torch.equal(sc, lin[i][1])
        a, b, s4 = mod._fp8_mlp_prep(fc[i], proj[i])
        ok &= torch.equal(a, mlp[i][0]) and torch.equal(b, mlp[i][1]) and torch.equal(s4, mlp[i][2])
        ok &= torch.equal(ap[i].to(torch.bfloat16), attn[i])
    sub = mod._fp8_prep_all(qkv[1:], fc[1:], proj[1:], ap[1:])      # a group of the layers (regrouped cache)
    ok2 = all(torch.equal(sub[0][j][0], lin[j + 1][0]) and torch.equal(sub[0][j][1], lin[j + 1][1]) for j in range(2))
    return {"per_layer_prep_bitwise_vs_all": bool(ok), "subgroup_prep_bitwise_vs_all": bool(ok2)}


# =====================================================================================================
# 7. Saved-activation audit (bytes) at N = 16384, C = 1536, H = 4608, 12 heads x 128, V = 32768
# =====================================================================================================
def audit(N=16384, C=1536, heads=12, V=32768, L=22):
    act = N * C * 2
    rstd = N * 4
    rstd_qk = N * 2 * heads * 4
    lse = N * heads * 4
    per_layer = [
        # (owner Function, tensor, bytes, consumer, duplicate/recompute note)
        ("_MixNorm 1287", "x (block input, = previous block output)", act, "NKI mix_norm_bwd4 (x)", "irreducible (residual stream)"),
        ("_MixNorm 1287", "x0 / skip / s", 0, "NKI mix_norm_bwd4", "aliases of global x0 and an earlier block output; s is 8 B"),
        ("_MixNorm 1287", "r", act, "NKI mix_norm_bwd4 (r)", "recomputable in-kernel from x, skip, x0, s (kernel change)"),
        ("_MixNorm 1287", "rstd", rstd, "NKI mix_norm_bwd4", "keep"),
        ("_Fp8QkvRopePM 5946", "x (= h = bf16(r*rstd))", act, "compiled _fp8_lin_bwd / _ve_qkv_wgrad only", "CHEAP RECOMPUTE from (r, rstd) [lever iii]"),
        ("_Fp8QkvRopePM 5946", "wb, sc (weight cache)", 0, "NKI lin8_bwd_v / lin8ve_bwd_v", "counted in the weight-copy cache; recomputable exactly [lever v-a]"),
        ("_Fp8QkvRopePM 5946", "q, k (PM, post-norm)", 2 * act, "NKI ropenorm_bwd2_pm; same storage as q3/k3 in attention bwd", "keep"),
        ("_Fp8QkvRopePM 5946", "rstd [N, 2H]", rstd_qk, "NKI ropenorm_bwd2_pm", "keep"),
        ("_Fp8QkvRopePM 5946", "cos2d, sin2d", 0, "NKI", "shared tables"),
        ("_FastAttentionPM 6001", "q3, k3", 0, "NKI fa_attn_bwd_pm2 (q_nat, k_nat)", "aliases of q, k above"),
        ("_FastAttentionPM 6001", "v3", act, "NOT READ by fa_attn_bwd_pm2 (5243-5283: only vT_in is loaded)", "DEAD in non-XSA layers [lever ii-a]"),
        ("_FastAttentionPM 6001", "o", act, "NKI fa_attn_bwd_pm2 (delta = rowsum(dO*O)); alias of _ProjPM's y", "keep"),
        ("_FastAttentionPM 6001", "lse", lse, "NKI fa_attn_bwd_pm2", "keep"),
        ("_FastAttentionPM 6001", "qT, kT, vT", 3 * act, "NKI fa_attn_bwd_pm2 (DMA loads 5270-5272)", "transposes of q, k, v; recomputable in-kernel with _pm_te_transpose [lever ii-b]"),
        ("_ProjPM 5925", "y (= o), wb", 0, "NKI proj_pm_bwd", "aliases"),
        ("_AddNorm 1326", "r2", act, "NKI add_norm_bwd3 (r2)", "keep (a is not saved)"),
        ("_AddNorm 1326", "rstd", rstd, "NKI add_norm_bwd3", "keep"),
        ("_Fp8Mlp 3823", "x (= h2 = bf16(r2*rstd))", act, "NKI mlp8_hidden (x) + compiled _fp8_mlp_bwd (x)", "CHEAP RECOMPUTE from (r2, rstd) [lever iii]"),
        ("_Fp8Mlp 3823", "w1b, w2b, sc", 0, "NKI mlp8_hidden / mlp8_bwd_lean", "weight-copy cache [lever v-a]"),
    ]
    total = sum(b for _, _, b, _, _ in per_layer)
    xsa_extra = act + C * C * 2          # merged y saved by the compiled c_proj island + bf16 weight (3 layers)
    ve_extra = act                       # ve + ng sum saved by _Fp8QkvRopePM (first 3 layers)
    return per_layer, total, xsa_extra, ve_extra


def main():
    t0 = time.time()
    # ---- 1/2: planner numbers on the real backbones ----
    plans = {}
    for depth in (19, 20, 22, 24):
        ref, units, model, opt = trainer_plan(depth, 1536)
        mixed = describe_plan(units)
        plans[f"{depth}x1536"] = {"trainer": ref, "mixed": mixed}
        log(f"[{depth}x1536] trainer: {ref['count']} chunks x {ref['chunk']} -> grads_buf {ref['grads_buf_bytes']/GB:.3f} GB, "
            f"live {ref['live_bytes']/GB:.3f} GB, owner {ref['owner_state_bytes']/GB:.3f} GB")
        if mixed:
            log(f"           mixed : {mixed['chunk_count']} chunks x {mixed['chunk_elems']} (slot {mixed['slot_elems']}, {mixed['chunk_slots']} slots) -> "
                f"grads_buf {mixed['grads_buf_bytes']/GB:.3f} GB, live {mixed['live_bytes']/GB:.3f} GB, owner<= {mixed['owner_state_bytes_max']/GB:.3f} GB, "
                f"pad {mixed['pad_slots']} slots, idle {mixed['idle_ranks']}, spanning params {mixed['spanning_params']}, types {mixed['chunk_types']}")
        else:
            log("           mixed : not applicable (chunk_slots != 4) -> keep the trainer's homogeneous plan")
        del model, opt
    RESULTS["plans"] = plans

    # ---- 3: packed-step simulation at small width ----
    sim = simulate_packed(22, 256, steps=3)
    log("[sim] 22 layers x 256, 64 ranks, 3 steps:", sim)
    RESULTS["packed_step_simulation"] = sim

    # ---- 4: chunked head harness ----
    hh = head_harness()
    log("[head] ", hh)
    RESULTS["head_harness"] = hh

    # ---- 5: h/h2 recompute ----
    nh = norm_recompute_harness()
    log("[norm] ", nh)
    RESULTS["norm_recompute"] = nh

    # ---- 6: fp8 prep regroup ----
    fp = fp8_prep_harness()
    log("[fp8prep] ", fp)
    RESULTS["fp8_prep"] = fp

    # ---- 7: audit ----
    per_layer, total, xsa_extra, ve_extra = audit()
    RESULTS["audit"] = {
        "N": 16384, "C": 1536, "per_layer_items": [
            {"function": f, "tensor": t, "bytes": b, "consumer": c, "note": n} for f, t, b, c, n in per_layer],
        "per_layer_bytes": total, "xsa_layer_extra_bytes": xsa_extra, "ve_layer_extra_bytes": ve_extra,
        "layers_19_bytes": 19 * total + 3 * xsa_extra + 3 * ve_extra,
        "layers_22_bytes": 22 * total + 3 * xsa_extra + 3 * ve_extra,
    }
    act = 16384 * 1536 * 2
    levers = {
        "i_chunked_head_R4096_estimate": {"peak_bytes_saved_estimate": int(2 * 16384 * 32768 * 2 + 0.6 * GB - (2 * 4096 * 32768 * 2 + 0.65 * GB))},
        "ii_a_drop_dead_v3": {"bytes_saved_22": 19 * act, "note": "19 non-XSA layers; XSA layers keep v via _XsaMergePM"},
        "ii_b_drop_qT_kT_vT_keep_v3": {"bytes_saved_22_on_top_of_ii_a": 19 * 2 * act + 3 * 3 * act,
                                       "bytes_saved_22_standalone": 22 * 3 * act},
        "iii_recompute_h_h2": {"bytes_saved_22": 22 * 2 * act},
        "iv_mixed_muon_4slot": {"bytes_saved_22": (plans["22x1536"]["trainer"]["grads_buf_bytes"] - plans["22x1536"]["mixed"]["grads_buf_bytes"])
                                + (plans["22x1536"]["trainer"]["live_bytes"] - plans["22x1536"]["mixed"]["live_bytes"])
                                + (plans["22x1536"]["trainer"]["owner_state_bytes"] - plans["22x1536"]["mixed"]["owner_state_bytes_max"])},
        "v_a_weight_cache_regroup_4_groups": {"bytes_saved_22_at_head_peak": 22 * 20 * 1536 * 1536,
                                              "bytes_saved_22_at_layer_peak": 22 * 20 * 1536 * 1536 - 6 * 20 * 1536 * 1536},
    }
    RESULTS["levers"] = levers
    log(json.dumps(levers, indent=1))
    RESULTS["wall_seconds"] = time.time() - t0
    OUT_JSON.write_text(json.dumps(RESULTS, indent=1) + "\n")
    log(f"wrote {OUT_JSON} in {RESULTS['wall_seconds']:.1f} s")


if __name__ == "__main__":
    main()
