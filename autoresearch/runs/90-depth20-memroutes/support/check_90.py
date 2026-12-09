"""CPU checks for 90-depth20-memroutes, one section per feature (eager CPU path, small config).

bounded: with every R90 feature off the model computes run 89's logits exactly; with bounded scalars on, the
initial forward matches run 89 to float rounding (s0 = 1, s1 = 0.05, gains 0), s0/s1/gains all receive gradients,
and extreme raw values stay inside s0 in [0.25, 1.6], s1 in [-2, 2], gains in [-50, 50].
routes: with MEM_ATTN / MEM_HEAD / MEM_MLP on, the initial forward equals the bounded-only model exactly (zero
matrices and gains, other initial weights unchanged because the new modules do not draw from the RNG); every new
matrix and the head gain receive non-zero gradients; once non-zero, each route changes the logits; the eager MLP route
equals relu(x W1^T + rms_norm(mem) M^T)^2 W2^T.
checkpoint: a small model with FP8 host tables saves, reloads through load_for_eval (fp32 scoring) and returns the
same logits as the in-memory scoring model; prepare.checkpoint_size_report counts the FP8 tables as parameters and the
scales as non-parameter bytes, within the 1 GiB allowance.
ideas: with MEM_CTX_GATE (A) and SKIP_WEIGHTS (B) on, the initial forward equals the bounded-only model exactly (gate 1,
skip weight 1), the new scalars get non-zero gradients and change the logits once moved; with S1_BOUND=4, S0_LO=0.1,
S0_HI=2 (C) the scales still start at s0 = 1, s1 = 0.05 and stay inside the new bounds.
device paths of A and B on CPU: the memgate kernels' reference math (recomputing backward, x a constant) matches
autograd through the eager gate; _MixNormW with reference mix_norm_fwd_w / mix_norm_bwd4w matches autograd of s0*(x + w*skip) + s1*x0, with the
skip and x0 gradients handed on through the GRAD_ACC_FUSED pending map.
packing: the full depth-20 model's Muon matrices (with the memory matrices) pack into <= 64 owner chunks, only the
last padded.

Usage: uv run --locked python autoresearch/runs/90-depth20-memroutes/support/check_90.py
"""
from __future__ import annotations

import importlib.util
import os
import sys
import zlib
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
FEATURES = ("BOUNDED", "MEM_ATTN", "MEM_HEAD", "MEM_MLP", "FP8_CKPT")


def load(name, path, env=None):
    saved = {k: os.environ.get(k) for k in (env or {})}
    os.environ.update(env or {})
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        spec.loader.exec_module(m)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return m


CFG = dict(sequence_len=64, n_layer=6, n_head=2, n_embd=256, value_embeds=2, hostmem_heads=2, hostmem_rows=1009,
           hostmem_dim=64, hostmem_prime=1009, hostmem_spec=((3, 5), (7, 11, 13)))


def build(t, nonzero=True, seed=1):
    t.COMPUTE_DTYPE = torch.float32
    config = t.GPTConfig(**{**t.asdict(t.build_config()), "vocab_size": t.TOKENIZER_VOCAB_SIZE, **CFG})
    torch.manual_seed(seed)
    model = t.GPT(config)
    model.init_weights()
    if nonzero:
        with torch.no_grad():
            # non-zero every zero-initialized pre-89 matrix so paths are exercised (per-name draws, so models with
            # extra (90) parameters get the same values); the (90) memory matrices stay zero
            for name, p in model.named_parameters():
                if p.ndim == 2 and p.dtype != torch.float8_e4m3fn and p.abs().sum() == 0 and "mem_" not in name:
                    p.normal_(0, 0.02, generator=torch.Generator().manual_seed(zlib.crc32(name.encode())))
    return model


def inputs():
    idx = torch.randint(0, 1000, (2, 64), generator=torch.Generator().manual_seed(2))
    mem = torch.randn(2, 64, 128, generator=torch.Generator().manual_seed(3), requires_grad=True)
    return idx, mem


def check_bounded(t89, t_off, t_on) -> bool:
    idx, mem = inputs()
    m89, moff, mon = build(t89), build(t_off), build(t_on)
    with torch.no_grad():
        l89, loff, lon = m89(idx, mem=mem), moff(idx, mem=mem), mon(idx, mem=mem)
    same_off = torch.equal(l89, loff)
    close_on = torch.allclose(l89, lon, atol=1e-5, rtol=1e-5)
    s = mon.scales()
    init_ok = torch.allclose(s[:, 0], torch.ones(6), atol=1e-6) and torch.allclose(s[:, 1], torch.full((6,), 0.05),
                                                                                    atol=1e-6)
    loss = mon(idx, targets=torch.roll(idx, -1, 1), mem=mem)
    loss.backward()
    g = mon.block_scales.grad
    live = g is not None and bool((g != 0).all())
    gains = [b.attn.mem_gain for b in mon.transformer.h if b.attn.mem_gain is not None]
    gains_live = len(gains) == 4 and all(p.grad is not None and bool((p.grad != 0).all()) for p in gains)
    with torch.no_grad():
        mon.block_scales[:, 0] = torch.tensor([-1e4, -10.0, 0.0, 10.0, 1e4, 3.0])
        mon.block_scales[:, 1] = torch.tensor([-1e4, -10.0, 0.0, 10.0, 1e4, 3.0])
        s = mon.scales()
        for p in gains:
            p.fill_(1e6)
        bounds = (bool((s[:, 0] >= 0.25).all() and (s[:, 0] <= 1.6).all() and (s[:, 1].abs() <= 2.0).all())
                  and all(bool((b.attn.gain().abs() <= 50.0).all()) for b in mon.transformer.h
                          if b.attn.mem_gain is not None))
        finite = bool(torch.isfinite(mon(idx, mem=mem)).all())
    print(f"bounded: off == 89 {same_off} | on ~= 89 at init {close_on} | init s0=1,s1=0.05 {init_ok} | "
          f"s0/s1 grads live {live} | gains live {gains_live} | bounds hold {bounds} | finite at bounds {finite}")
    return same_off and close_on and init_ok and live and gains_live and bounds and finite


def check_routes(t_bnd, t_all) -> bool:
    idx, mem = inputs()
    mb, ma = build(t_bnd), build(t_all)
    with torch.no_grad():
        same_init = torch.equal(mb(idx, mem=mem), ma(idx, mem=mem))
    n_attn = sum(b.attn.mem_proj is not None for b in ma.transformer.h)
    n_mlp = sum(b.mlp.mem_fc is not None for b in ma.transformer.h)
    loss = ma(idx, targets=torch.roll(idx, -1, 1), mem=mem)
    loss.backward()
    live = {
        "attn": all(b.attn.mem_proj.weight.grad is not None and b.attn.mem_proj.weight.grad.abs().sum() > 0
                    for b in ma.transformer.h),
        "mlp": all(b.mlp.mem_fc.weight.grad is not None and b.mlp.mem_fc.weight.grad.abs().sum() > 0
                   for b in ma.transformer.h),
        "head": ma.mem_head_gain.grad is not None and bool((ma.mem_head_gain.grad != 0).all()),
    }
    changes = {}
    with torch.no_grad():
        base = ma(idx, mem=mem)
        for key, params in (("attn", [b.attn.mem_proj.weight for b in ma.transformer.h]),
                            ("mlp", [b.mlp.mem_fc.weight for b in ma.transformer.h]),
                            ("head", [ma.mem_head_gain])):
            saved = [q.clone() for q in params]
            for q in params:
                q.normal_(0, 0.05, generator=torch.Generator().manual_seed(7))
            changes[key] = not torch.equal(ma(idx, mem=mem), base)
            for q, v in zip(params, saved):
                q.copy_(v)
        mlp = ma.transformer.h[1].mlp
        mlp.mem_fc.weight.normal_(0, 0.05)
        x = torch.randn(2, 64, 256)
        mn = t_all.mem_norm(mem.detach())
        ref = torch.relu(x @ mlp.c_fc.weight.t() + mn @ mlp.mem_fc.weight.t()).square() @ mlp.c_proj.weight.t()
        eager_ok = torch.allclose(mlp(x, mn), ref, atol=1e-5, rtol=1e-5)
        bound = float(mn.abs().max()) <= (mn.shape[-1]) ** 0.5 + 1e-4
    ok = same_init and n_attn == 6 and n_mlp == 6 and all(live.values()) and all(changes.values()) and eager_ok and bound
    print(f"routes: init == bounded-only {same_init} | modules attn {n_attn} mlp {n_mlp} | grads live {live} | "
          f"route changes logits {changes} | eager MLP formula {eager_ok} | |mn| <= sqrt(512) {bound}")
    return ok


def check_ideas(t_bnd, t_ab, t_c) -> bool:
    idx, mem = inputs()
    mb, ma = build(t_bnd), build(t_ab)
    with torch.no_grad():   # non-zero memory gains, as after the first updates (the gate scales them)
        for m in (mb, ma):
            for b in m.transformer.h:
                if b.attn.mem_gain is not None:
                    b.attn.mem_gain.fill_(0.5)
        same = torch.equal(mb(idx, mem=mem), ma(idx, mem=mem))
    ctx = [b.attn.mem_ctx for b in ma.transformer.h if b.attn.mem_ctx is not None]
    loss = ma(idx, targets=torch.roll(idx, -1, 1), mem=mem)
    loss.backward()
    live = (len(ctx) == 4 and all(c.grad is not None and bool((c.grad != 0).all()) for c in ctx)
            and ma.skip_weights is not None and bool((ma.skip_weights.grad != 0).all()))
    with torch.no_grad():
        base = ma(idx, mem=mem)
        for c in ctx:
            c.fill_(0.7)
        moved_a = not torch.equal(ma(idx, mem=mem), base)
        for c in ctx:
            c.zero_()
        ma.skip_weights.fill_(0.5)
        moved_b = not torch.equal(ma(idx, mem=mem), base)
    mc = build(t_c)
    sc = mc.scales()
    init_c = (torch.allclose(sc[:, 0], torch.ones(6), atol=1e-6) and torch.allclose(sc[:, 1], torch.full((6,), 0.05),
                                                                                    atol=1e-6))
    with torch.no_grad():
        mc.block_scales.fill_(1e4)
        hi = mc.scales()
        mc.block_scales.fill_(-1e4)
        lo = mc.scales()
    bounds_c = (abs(float(hi[0, 0]) - 2.0) < 1e-5 and abs(float(lo[0, 0]) - 0.1) < 1e-5
                and abs(float(hi[0, 1]) - 4.0) < 1e-5 and mc.config.scalar_bounds[2] == 4.0)
    ok = same and live and moved_a and moved_b and init_c and bounds_c
    print(f"ideas: A+B init == bounded-only {same} | ctx/skip grads live {live} | A moves logits {moved_a} | "
          f"B moves logits {moved_b} | C init s0=1,s1=0.05 {init_c} | C bounds [0.1, 2] / 4 {bounds_c}")
    return ok


def check_device_paths(t) -> bool:
    t._compiled = lambda name, fn: fn
    g = torch.Generator().manual_seed(11)
    b, tt, c, k, d = 2, 8, 256, 2, 64
    leaves = dict(x=torch.randn(b, tt, c, generator=g), mem=torch.randn(b, tt, k * d, generator=g),
                  gain=torch.tensor([0.7, -1.3]), cd=torch.tensor([[0.9, -0.4], [0.2, 0.3]]),
                  ve=torch.randn(b, tt, c, generator=g))
    dout = torch.randn(b, tt, c, generator=g)

    def grads(fn):
        ins = {n: v.clone().requires_grad_(True) for n, v in leaves.items()}
        out = fn(ins)
        out.backward(dout)
        return out.detach(), {n: v.grad for n, v in ins.items()}

    o1, g1 = grads(lambda i: t._ctx_gated_mem(i["x"], i["mem"], i["gain"], i["cd"], c, i["ve"]))
    # the kernels' reference math (recomputing backward, x a constant) against autograd through the eager gate
    o2 = t._ctx_gate_fwd(leaves["x"], leaves["mem"], leaves["gain"], leaves["cd"], leaves["ve"], c)
    _, dm, dg, dcd = t._ctx_gate_bwd(leaves["x"], leaves["mem"], leaves["gain"], leaves["cd"], dout)
    ctx_ok = (torch.allclose(o1, o2, atol=1e-5) and g1["x"] is None and torch.allclose(g1["mem"], dm, atol=1e-4)
              and torch.allclose(g1["gain"], dg, atol=1e-4) and torch.allclose(g1["cd"], dcd, atol=1e-4)
              and torch.allclose(g1["ve"], dout))

    def ref_fwd_w(x, x0, skip, s3):
        r = s3[0] * (x + s3[2] * skip) + s3[1] * x0
        rstd = torch.rsqrt(r.square().mean(-1, keepdim=True) + 1e-6)
        return r, r * rstd, rstd.squeeze(-1)

    def ref_bwd4w(dh, dr, r, rstd, x, skip, x0, s3, acc_x0):
        with torch.enable_grad():   # custom-Function backwards run with grad mode off
            xx, x00, sk, ss = (v.detach().clone().requires_grad_(True) for v in (x, x0, skip, s3))
            rr, hh, _ = ref_fwd_w(xx, x00, sk, ss)
            torch.autograd.backward([rr, hh], [dr, dh])
        dx0 = x00.grad if acc_x0 is None else x00.grad + acc_x0
        return xx.grad, sk.grad, dx0, ss.grad

    t.mix_norm_fwd_w = {2: ref_fwd_w}
    t.mix_norm_bwd4w = {2: ref_bwd4w}
    t.GRAD_ACC_FUSED = True
    mix = {n: torch.randn(16, c, generator=g) for n in ("x", "x0", "skip")}
    sv, wv = torch.tensor([0.8, 0.3]), torch.tensor(1.37)
    dr, dh = torch.randn(16, c, generator=g), torch.randn(16, c, generator=g)
    xs = {n: v.clone().requires_grad_(True) for n, v in mix.items()}
    s_ref, w_ref = sv.clone().requires_grad_(True), wv.clone().requires_grad_(True)
    r = s_ref[0] * (xs["x"] + w_ref * xs["skip"]) + s_ref[1] * xs["x0"]
    h = r * torch.rsqrt(r.square().mean(-1, keepdim=True) + 1e-6)
    torch.autograd.backward([r, h], [dr, dh])
    t._GRAD_PENDING.clear()
    ins = {n: v.clone().requires_grad_(True) for n, v in mix.items()}
    s2, w2 = sv.clone().requires_grad_(True), wv.clone().requires_grad_(True)
    r2, h2, _ = t._MixNormW.apply(ins["x"], ins["x0"], ins["skip"], torch.cat([s2, w2.reshape(1)]))
    torch.autograd.backward([r2, h2], [dr, dh])
    dskip = t._GRAD_PENDING.pop(("x", ins["skip"].data_ptr()))
    dx0 = t._GRAD_PENDING.pop(("x0", ins["x0"].data_ptr()))
    mix_ok = (torch.allclose(r2, r.detach(), atol=1e-5) and torch.allclose(ins["x"].grad, xs["x"].grad, atol=1e-4)
              and torch.allclose(dx0, xs["x0"].grad, atol=1e-4) and torch.allclose(dskip, xs["skip"].grad, atol=1e-4)
              and torch.allclose(s2.grad, s_ref.grad, atol=1e-3) and torch.allclose(w2.grad, w_ref.grad, atol=1e-3))
    print(f"device paths: memgate reference fwd/grads == autograd {ctx_ok} | _MixNormW (pending skip/x0 grads, kernel-shaped) == "
          f"autograd {mix_ok}")
    return ctx_ok and mix_ok


def check_checkpoint(t_all) -> bool:
    import tempfile

    import prepare
    t_all.COMPUTE_DTYPE = torch.float32
    model = build(t_all)
    assert model.config.hostmem_fp8_block == 128
    with torch.no_grad():
        for k, table in enumerate(model.hostmem):
            rows = torch.randn(table.weight.shape, generator=torch.Generator().manual_seed(k)) * 0.3
            q, sc = t_all.quantize_fp8_rows(rows, table.block)
            table.weight.data = q
            table.scale.copy_(sc)
        for b in model.transformer.h:
            b.attn.mem_proj.weight.normal_(0, 0.02)
            b.mlp.mem_fc.weight.normal_(0, 0.02)
        model.mem_head_gain.fill_(0.3)
    idx = torch.randint(0, 1000, (2, 64), generator=torch.Generator().manual_seed(4))
    with torch.no_grad():
        ref = model(idx)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "final.pt"
        t_all.save_checkpoint(path, model, {"step": 0})
        loaded = t_all.load_for_eval(str(path), torch.device("cpu"))
        with torch.no_grad():
            out = loaded(idx)
        report = prepare.checkpoint_size_report(path, loaded)
    same = torch.equal(ref, out)
    params = {n for n, _ in loaded.named_parameters()}
    fp8_param = all(f"hostmem.{k}.weight" in params for k in range(2))
    scale_bytes = sum(tb.scale.numel() * 4 for tb in loaded.hostmem)
    non_param = report.get("non_param_bytes")
    ok = same and fp8_param and non_param is not None and non_param <= (1 << 30) and non_param >= scale_bytes
    print(f"checkpoint: reload logits equal {same} | fp8 tables are parameters {fp8_param} | non-param bytes "
          f"{non_param} (scales {scale_bytes}) | report {report}")
    return ok


def check_packing(t_all) -> bool:
    t_all._dp_world_rank = lambda: (64, 0)
    t_all.COMPUTE_DTYPE = torch.bfloat16
    t_all.HOSTMEM_EXTERNAL = True   # as main(): the training GPT holds no host-memory tables
    with torch.device("meta"):
        model = t_all.GPT(t_all.build_config())
    lines = []
    t_all.print0 = lambda msg: lines.append(msg)
    groups = [g for g in model.setup_optimizer().param_groups if g["kind"] == "anvil"]
    plan = next(m for m in lines if m.startswith("packed muon"))
    units = {tuple(g["unit_shape"]): len(g["params"]) for g in groups}
    print(f"packing: depth {model.config.n_layer} | anvil units {units} | {plan}")
    return model.config.n_layer == 20 and units.get((1536, 512)) == 40


def main() -> int:
    run = ROOT / "autoresearch/runs/90-depth20-memroutes/train.py"
    t89 = load("t89", ROOT / "autoresearch/runs/89-depth24-scalefix/train.py")
    off = {f"R90_{f}": "0" for f in FEATURES}
    t_off = load("t90_off", run, off)
    t_on = load("t90_bounded", run, {**off, "R90_BOUNDED": "1"})
    ok = check_bounded(t89, t_off, t_on)
    t_def = load("t90_default", run)
    c = t_def.build_config()
    defaults_ok = (c.n_layer == 20 and c.bounded_scalars and not (c.mem_attn_proj or c.mem_head_gain or c.mem_mlp
                   or c.mem_ctx_gate or c.skip_weights) and c.hostmem_fp8_block == 0 and c.hostmem_rows == 149_118_000
                   and not t_def.HOSTMEM_COMPACT and t_def.RESID_SCALE_FROZEN and t_def.GRAD_GUARD
                   and t_def.ATTN_RECOMPUTE_T and t_def.NORM_RECOMPUTE and t_def.HEAD_CHUNKS == 4
                   and not (t_def.GATED_MEM_KERNEL or t_def.GATED_MEM_COMPILED))
    print(f"full-run defaults (bounded-02: 20 blocks, bounded scalars, guards, 77B rows, fp32-master state, bf16 "
          f"checkpoint, levers on, eager gated memory): {defaults_ok}")
    ok = defaults_ok and ok
    t_all = load("t90_all", run, {"R90_MEM_ATTN": "1", "R90_MEM_HEAD": "1", "R90_MEM_MLP": "1", "R90_FP8_CKPT": "1"})
    ok = check_routes(t_on, t_all) and ok
    t_ab = load("t90_ab", run, {**off, "R90_BOUNDED": "1", "R90_MEM_CTX_GATE": "1", "R90_SKIP_WEIGHTS": "1"})
    t_c = load("t90_c", run, {**off, "R90_BOUNDED": "1", "R90_S1_BOUND": "4", "R90_S0_LO": "0.1", "R90_S0_HI": "2"})
    ok = check_ideas(t_on, t_ab, t_c) and ok
    ok = check_device_paths(load("t90_dev", run)) and ok
    ok = check_checkpoint(t_all) and ok
    ok = check_packing(t_all) and ok
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
