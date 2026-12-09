"""CPU checks for 95-countgate-94 (eager CPU path, small config).

off: with R95_ENGRAM=0, R95_SKIP_WEIGHTS=0 and R95_NORM_SCALES=0 the model computes run 87's logits exactly.
init: with the gate and skip weights on and NORM_SCALES off, the initial forward equals run 87 exactly (gate
2 sigmoid(0) = 1, skip weights 1); with NORM_SCALES on (the default) it is within 1e-2 of run 87 (s = (1, 0.05)/|.|).
norm: scaling a block's raw (s0, s1) pair by 7 leaves the logits unchanged, and the raw pair's gradient has no
component along the pair (the joint scale cannot drift through gradients).
guard: _commit_fn restores a matrix whose update turned non-finite or moved more than max_step and keeps the others;
_guarded zeroes non-finite gradient values and counts them.
grads: gate scalars (with non-zero gains, as after the first updates) and skip weights receive gradients, and moving
them changes the logits; both sit in the aux-scalar AdamW group.
kernels: the memgate reference math (recomputing backward, x a constant) matches autograd through the eager gate;
_MixNormW with reference mix_norm_fwd_w / mix_norm_bwd4w matches autograd of s0*(x + w*skip) + s1*x0, with the skip
and x0 gradients handed on through the GRAD_ACC_FUSED pending map.

Usage: uv run --locked python autoresearch/runs/95-countgate-94/support/check_95.py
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
CFG = dict(sequence_len=64, n_layer=6, n_head=2, n_embd=256, value_embeds=2, hostmem_heads=2, hostmem_rows=1009,
           hostmem_dim=64, hostmem_prime=997, hostmem_spec=((3, 5), (7, 11, 13)),
           # (94) the model-path checks run without count tables (check_count94.py tests the count path)
           count_orders=(), count_slots=(), count_keep=(), count_min=(), count_prune=False,
           count_gate=False)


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
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    return m


def build(t, gains=0.0):
    t.COMPUTE_DTYPE = torch.float32
    base = t.asdict(t.build_config())   # (94) run 87 has no count fields: pass only the fields this source knows
    config = t.GPTConfig(**{**base, "vocab_size": t.TOKENIZER_VOCAB_SIZE, **{k: v for k, v in CFG.items() if k in base}})
    torch.manual_seed(1)
    model = t.GPT(config)
    model.init_weights()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim == 2 and p.abs().sum() == 0 and "mem_ctx" not in name:
                p.normal_(0, 0.02, generator=torch.Generator().manual_seed(zlib.crc32(name.encode())))
        for b in model.transformer.h:
            if b.attn.mem_gain is not None:
                b.attn.mem_gain.fill_(gains)
    return model


def inputs():
    idx = torch.randint(0, 1000, (2, 64), generator=torch.Generator().manual_seed(2))
    mem = torch.randn(2, 64, 128, generator=torch.Generator().manual_seed(3))
    return idx, mem


def main() -> int:
    run = ROOT / "autoresearch/runs/95-countgate-94/train.py"
    t87 = load("t87", ROOT / "autoresearch/runs/87-hostmem-out/train.py")
    t_off = load("t95_off", run, {"R95_ENGRAM": "0", "R95_SKIP_WEIGHTS": "0", "R95_NORM_SCALES": "0"})
    t_x = load("t95_xq", run, {"R95_ENGRAM_FUSED": "0"})   # 92's x-query gate
    t_raw = load("t95_raw", run, {"R95_NORM_SCALES": "0"})
    t_on = load("t95_on", run, {"R95_NORM_SCALES": "1"})
    t_def = load("t95_default", run)
    dc = t_def.build_config()
    defaults_ok = (dc.n_layer == 19 and dc.engram_gate and dc.skip_weights and not dc.norm_scales and dc.engram_on_h
                   and not t_def.GRAD_GUARD and t_def.HOSTMEM_ROWOPT == "global")
    print(f"93 defaults (87c + fused Engram gate on h + skip weights, raw scales, no guard, global row optimizer): "
          f"{defaults_ok}")
    idx, mem = inputs()
    with torch.no_grad():
        l87 = build(t87, 0.4)(idx, mem=mem)
        off_ok = torch.equal(l87, build(t_off, 0.4)(idx, mem=mem))
        init_exact = torch.equal(l87, build(t_raw, 0.4)(idx, mem=mem))
        init_xq = torch.equal(l87, build(t_x, 0.4)(idx, mem=mem))
        init_exact = init_exact and init_xq
        m_on = build(t_on, 0.4)
        init_ok = torch.allclose(l87, m_on(idx, mem=mem), atol=1e-2, rtol=0)
    loss = m_on(idx, targets=torch.roll(idx, -1, 1), mem=mem)
    loss.backward()
    ctx = [b.attn.mem_ctx for b in m_on.transformer.h if b.attn.mem_ctx is not None]
    live = (len(ctx) == 4 and all(c.grad is not None and bool((c.grad != 0).all()) for c in ctx)
            and bool((m_on.skip_weights.grad != 0).all()))
    with torch.no_grad():
        base = m_on(idx, mem=mem)
        for c in ctx:
            c.fill_(0.7)
        moved_a = not torch.equal(m_on(idx, mem=mem), base)
        for c in ctx:
            c.zero_()
        m_on.skip_weights.fill_(1.3)
        moved_b = not torch.equal(m_on(idx, mem=mem), base)
    with torch.no_grad():
        before = m_on(idx, mem=mem)
        m_on.block_scales[2].mul_(7.0)
        inv_ok = torch.allclose(m_on(idx, mem=mem), before, atol=1e-5)
        m_on.block_scales[2].div_(7.0)
    m_on.zero_grad()
    m_on(idx, targets=torch.roll(idx, -1, 1), mem=mem).backward()
    bsg, bsr = m_on.block_scales.grad, m_on.block_scales.detach()
    radial = (bsg * bsr).sum(1).abs().max() / (bsg.norm(dim=1) * bsr.norm(dim=1)).max()
    norm_ok = inv_ok and float(radial) < 1e-5
    groups = m_on.setup_optimizer().param_groups
    aux = next(g for g in groups if g["lr"] == t_on.AUX_SCALAR_LR)
    aux_ids = {id(p) for p in aux["params"]}
    in_aux = all(id(c) in aux_ids for c in ctx) and id(m_on.skip_weights) in aux_ids
    print(f"off == 87 {off_ok} | on (raw scales) == 87 at init {init_exact} | on (normalized) ~= 87 {init_ok} | gate/skip grads live {live} | "
          f"gate moves logits {moved_a} | skip weights move logits {moved_b} | in aux group {in_aux}")
    print(f"norm: x7 raw pair leaves logits {inv_ok} | radial gradient share {float(radial):.2e}")
    ok = defaults_ok and off_ok and init_ok and init_exact and live and moved_a and moved_b and in_aux and norm_ok

    # guard
    t_on.COMM_DTYPE = torch.float32
    olds = (torch.zeros(3, 4, 4),)
    news = (torch.zeros(3, 4, 4),)
    news[0][0, 1, 1] = float("nan")
    news[0][1, 0, 0] = 5.0
    news[0][2, 0, 0] = 0.5
    skip = torch.zeros(())
    t_on._commit_fn(skip, olds, news, (0,), max_step=1.0)
    commit_ok = (float(skip) == 2 and bool((news[0][:2] == 0).all()) and float(news[0][2, 0, 0]) == 0.5)
    bad = torch.zeros(())
    gg = t_on._guarded(torch.tensor([1.0, float("nan"), float("inf"), -2.0]), bad)
    guard_ok = commit_ok and float(bad) == 2 and torch.equal(gg, torch.tensor([1.0, 0.0, 0.0, -2.0]))
    print(f"guard: commit restores non-finite and oversized, keeps the rest {commit_ok} | gradient guard {guard_ok}")
    ok = ok and guard_ok

    # kernel reference math
    t = t_on
    t._compiled = lambda name, fn: fn
    g = torch.Generator().manual_seed(11)
    b, tt, c, k, d = 2, 8, 256, 2, 64
    leaves = dict(x=torch.randn(b, tt, c, generator=g), mem=torch.randn(b, tt, k * d, generator=g),
                  gain=torch.tensor([0.7, -1.3]), cd=torch.tensor([[0.9, -0.4], [0.2, 0.3]]),
                  ve=torch.randn(b, tt, c, generator=g))
    dout = torch.randn(b, tt, c, generator=g)
    ins = {n: v.clone().requires_grad_(True) for n, v in leaves.items()}
    o1 = t._engram_eager(ins["x"], ins["mem"], ins["gain"], ins["cd"], c, ins["ve"])
    o1.backward(dout)
    o2 = t._engram_fwd(leaves["x"], leaves["mem"], leaves["gain"], leaves["cd"], leaves["ve"], c)
    dm, dg, dcd = t._engram_bwd(leaves["x"], leaves["mem"], leaves["gain"], leaves["cd"], dout)
    eng_ok = (torch.allclose(o1.detach(), o2, atol=1e-5) and ins["x"].grad is None
              and torch.allclose(ins["mem"].grad, dm, atol=1e-4) and torch.allclose(ins["gain"].grad, dg, atol=1e-4)
              and torch.allclose(ins["cd"].grad, dcd, atol=1e-4) and torch.allclose(ins["ve"].grad, dout))

    def ref_fwd_w(x, x0, skip, s3):
        r = s3[0] * (x + s3[2] * skip) + s3[1] * x0
        rstd = torch.rsqrt(r.square().mean(-1, keepdim=True) + 1e-6)
        return r, r * rstd, rstd.squeeze(-1)

    def ref_bwd4w(dh, dr, r, rstd, x, skip, x0, s3, acc_x0):
        with torch.enable_grad():
            xx, x00, sk, ss = (v.detach().clone().requires_grad_(True) for v in (x, x0, skip, s3))
            rr, hh, _ = ref_fwd_w(xx, x00, sk, ss)
            torch.autograd.backward([rr, hh], [dr, dh])
        return xx.grad, sk.grad, (x00.grad if acc_x0 is None else x00.grad + acc_x0), ss.grad

    t.mix_norm_fwd_w = {2: ref_fwd_w}
    t.mix_norm_bwd4w = {2: ref_bwd4w}
    mix = {n: torch.randn(16, c, generator=g) for n in ("x", "x0", "skip")}
    s3v = torch.tensor([0.8, 0.3, 1.37])
    dr, dh = torch.randn(16, c, generator=g), torch.randn(16, c, generator=g)
    xs = {n: v.clone().requires_grad_(True) for n, v in mix.items()}
    s_ref = s3v.clone().requires_grad_(True)
    r = s_ref[0] * (xs["x"] + s_ref[2] * xs["skip"]) + s_ref[1] * xs["x0"]
    h = r * torch.rsqrt(r.square().mean(-1, keepdim=True) + 1e-6)
    torch.autograd.backward([r, h], [dr, dh])
    t._GRAD_PENDING.clear()
    i2 = {n: v.clone().requires_grad_(True) for n, v in mix.items()}
    s2 = s3v.clone().requires_grad_(True)
    r2, h2 = t._MixNormW.apply(i2["x"], i2["x0"], i2["skip"], s2)
    torch.autograd.backward([r2, h2], [dr, dh])
    dskip = t._GRAD_PENDING.pop(("x", i2["skip"].data_ptr()))
    dx0 = t._GRAD_PENDING.pop(("x0", i2["x0"].data_ptr()))
    mix_ok = (torch.allclose(r2, r.detach(), atol=1e-5) and torch.allclose(i2["x"].grad, xs["x"].grad, atol=1e-4)
              and torch.allclose(dx0, xs["x0"].grad, atol=1e-4) and torch.allclose(dskip, xs["skip"].grad, atol=1e-4)
              and torch.allclose(s2.grad, s_ref.grad, atol=1e-3))
    print(f"kernels: memgate reference == autograd {eng_ok} | _MixNormW (kernel-shaped refs) == autograd {mix_ok}")
    ok = ok and eng_ok and mix_ok
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
