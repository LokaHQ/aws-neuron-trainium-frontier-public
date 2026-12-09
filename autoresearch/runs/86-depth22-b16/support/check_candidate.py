"""CPU checks of 86's rendered train.py against the exact run-75 package (parent 83-control-75).

Everything here runs on the CPU: the NKI kernels are replaced by indexable torch stand-ins where a Function's
NKI path is exercised, `_compiled` by the identity, and the 64-rank optimizer by 64 in-process instances with
mocked collectives. Nothing opens a Neuron device. Writes artifacts/local-checks.json.

Checks (each a named boolean plus its numbers):
  1  render        train.py equals support/render_candidate.py's text; inference.py equals the parent's
  2  config        build_config() equals the parent's except n_layer 22; the new switches exist
  3  muon_plans    the 19-block plan line is the parent's byte for byte; 22 blocks give 55 x 9437184
  4  muon_equiv    64 real PackedAnvilAdamW instances (mixed plan) vs the parent's (homogeneous plan): bitwise
  5  head          _HeadCE row-blocked vs the parent's _HeadCE with stubbed kernels (fp32; bf16 informational)
  6  norm          _norm_apply vs the kernel formula, and the stubbed 4-block Function chain old vs new
  7  fp8_regroup   per-group prep vs the all-layers prep, and every backward lookup finds its entry
  8  dead_v        _FastAttentionPM saves no v3; stubbed gradients bitwise vs the parent's Function
  9  eager         tiny-model CPU eager forward/backward bitwise vs the parent (switches on and off)
  10 main_cpu      two gloo ranks, real permitted shards, tiny model, ~90 s, loadable checkpoint
  11 prepare       `python3 prepare.py check ...` from the repository root
  12 selfchecks    the rank-0 startup self-checks and the memory trace exercised on the CPU with stubs

Usage (CPU venv, from anywhere):
  PYTHONPATH=<runtime-deps>:<repo> python3 check_candidate.py [--seconds 90] [--skip-main]
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import types
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F

RUN = Path(__file__).resolve().parents[1]
REPO = RUN.parents[2]
PARENT = REPO / "autoresearch/runs/83-control-75"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(RUN / "support"))
os.environ.setdefault("NEURON_COMPETITION_R2_CACHE_DIR", "/mnt/frontier-data/neuron_competition_r2")
WORLD = 64
RMS_EPS = 1.1920928955078125e-07
MAIN = dict(world=2, depth=6, n_embd=512, dim=32, batch=2, seconds=90)
SWITCHES_OFF = dict(DROP_DEAD_V=False, FP8_PREP_GROUPS=1, MUON_MIXED_PLAN=False, HEAD_ROW_BLOCK=0, NORM_RECOMPUTE=False)


# ---------------------------------------------------------------------------------------------------------
# module loading
# ---------------------------------------------------------------------------------------------------------
def load(name: str, path: Path, neutralize_device_gates: bool = False):
    """Import a trainer file as module `name`. With `neutralize_device_gates` every `device.type == "neuron"`
    gate reads True on the CPU so the NKI Function paths run (kernels must then be stubbed)."""
    source = Path(path).read_text()
    if neutralize_device_gates:
        source = source.replace('device.type == "neuron"', 'device.type != "cuda"')
    module = types.ModuleType(name)
    module.__file__ = str(path)
    sys.modules[name] = module
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


# ---------------------------------------------------------------------------------------------------------
# torch stand-ins for the NKI kernels (deterministic; shapes/dtypes as the kernels' contracts)
# ---------------------------------------------------------------------------------------------------------
class Stub:
    """Indexable stand-in: kernel[2](...) and kernel(...) both call fn; outputs are recorded when asked."""

    def __init__(self, fn, record: bool = False):
        self.fn, self.record, self.calls = fn, record, []

    def __getitem__(self, programs):
        return self

    def __call__(self, *args, **kwargs):
        out = self.fn(*args, **kwargs)
        if self.record:
            self.calls.append(out)
        return out


def rms_fwd(r):
    """The glue kernels' norm: rstd from the rounded bf16 r, h = bf16(r * rstd)."""
    rstd = torch.rsqrt(r.float().square().sum(-1, keepdim=True) / r.shape[-1] + RMS_EPS)
    return (r.float() * rstd).to(r.dtype), rstd


def rms_bwd(dh, r, rstd):
    y = r.float() * rstd
    g = dh.float()
    return rstd * (g - y * (g * y).mean(-1, keepdim=True))


def k_mix_norm_fwd(x, x0, skip, s):
    t = x.float() + skip.float() if skip is not None else x.float()
    r = (t * s[0] + s[1] * x0.float()).to(torch.bfloat16)
    h, rstd = rms_fwd(r)
    return r, h, rstd


def k_mix_norm_bwd4(dh, dr, r, rstd, x, skip, x0, s, acc_dt, acc_x0, combine=False):
    dr_tot = dr.float() + rms_bwd(dh, r, rstd)
    t = x.float() + skip.float() if skip is not None else x.float()
    ds = torch.stack([(dr_tot * t).sum(), (dr_tot * x0.float()).sum()])
    dt = dr_tot * s[0]
    dx0 = dr_tot * s[1]
    if acc_dt is not None:
        dt = dt + acc_dt.float()
    if acc_x0 is not None:
        dx0 = dx0 + acc_x0.float()
    if combine:
        dx0 = dt + dx0
    return dt.to(torch.bfloat16), dx0.to(torch.bfloat16), ds


def k_mix_norm_bwd3(dh, dr, r, rstd, x, skip, x0, s):
    return k_mix_norm_bwd4(dh, dr, r, rstd, x, skip, x0, s, None, None, False)


def k_add_norm_fwd(r, a):
    r2 = (r.float() + a.float()).to(torch.bfloat16)
    h2, rstd = rms_fwd(r2)
    return r2, h2, rstd


def k_add_norm_bwd3(dh2, dr2, r2, rstd):
    return (dr2.float() + rms_bwd(dh2, r2, rstd)).to(torch.bfloat16)


def rope(x, cos, sin):
    d = x.shape[-1] // 2
    swapped = torch.cat((x[..., d:], x[..., :d]), dim=-1)
    return x * cos + swapped * sin


def k_lin8rope_fwd_pm(x, wb, sc, cos2d, sin2d, ve, lam32):
    n, c = x.shape
    t = cos2d.shape[0]
    b, d = n // t, 128
    h = c // d
    qkv = (x.float() @ wb.float().t()).to(torch.bfloat16)
    qk = rope(qkv[:, :2 * c].view(b, t, 2 * h, d).float(), cos2d.float()[None, :, None, :], sin2d.float()[None, :, None, :])
    rstd = torch.rsqrt(qk.square().sum(-1, keepdim=True) / d + RMS_EPS)
    qk = (qk * rstd).to(torch.bfloat16).transpose(1, 2)
    q, k = qk[:, :h].contiguous(), qk[:, h:].contiguous()
    v = qkv[:, 2 * c:]
    if ve is not None:
        v = (lam32[0] * v.float() + lam32[1] * ve.float()).to(torch.bfloat16)
    v = v.view(b, t, h, d).transpose(1, 2).contiguous()
    return q, k, v, rstd.reshape(n, 2 * h).contiguous()


def k_ropenorm_bwd2_pm(dq, dk, dv, q, k, cos2d, sin2d, rstd):
    b, h, t, d = q.shape
    n, c = b * t, h * d
    rs = rstd.view(b, t, 2 * h, 1)
    dqk = torch.cat((dq, dk), dim=1).transpose(1, 2).float()
    y = torch.cat((q, k), dim=1).transpose(1, 2).float()
    dpre = rs * (dqk - y * (dqk * y).mean(-1, keepdim=True))
    cos, sin = cos2d.float()[None, :, None, :], sin2d.float()[None, :, None, :]
    ds = dpre * sin
    dd = d // 2
    dx = dpre * cos + torch.cat((ds[..., dd:], ds[..., :dd]), dim=-1)
    g = torch.cat((dx.reshape(n, 2 * c), dv.transpose(1, 2).reshape(n, c).float()), dim=1)
    return g.to(torch.bfloat16)


def k_lin8_bwd_v(g, wb, sc):
    return (g.float() @ wb.float()).to(torch.bfloat16)


def k_lin8ve_bwd_v(g, wb, sc, lam32):
    c = wb.shape[1]
    gs = torch.cat((g[:, :2 * c].float(), g[:, 2 * c:].float() * lam32[0]), dim=1)
    return (gs @ wb.float()).to(torch.bfloat16)


def k_fa_attn_fwd_pm(q, k, v, scale):
    bh, s, d = q.shape
    sc = (q.float() @ k.float().transpose(1, 2)) * scale
    sc = sc.masked_fill(~torch.ones(s, s, dtype=torch.bool).tril(), float("-inf"))
    lse = torch.logsumexp(sc, dim=-1)
    p = torch.exp(sc - lse[..., None])
    o = (p @ v.float()).to(torch.bfloat16)
    qT, kT, vT = (x.transpose(1, 2).contiguous() for x in (q, k, v))
    return o, lse.float().contiguous(), qT, kT, vT


def k_fa_attn_bwd_pm2(q, k, v, o, dy, lse, scale, qT, kT, vT):
    """Like the NKI kernel, never reads `v` (V^T is loaded instead); `v` may be None."""
    qq, kk, vv = (x.transpose(1, 2).float() for x in (qT, kT, vT))
    s = qq.shape[1]
    sc = (qq @ kk.transpose(1, 2)) * scale
    p = torch.exp(sc.masked_fill(~torch.ones(s, s, dtype=torch.bool).tril(), float("-inf")) - lse[..., None].float())
    dyf = dy.float()
    dv = p.transpose(1, 2) @ dyf
    dp = dyf @ vv.transpose(1, 2)
    delta = (dyf * o.float()).sum(-1, keepdim=True)
    ds = p * (dp - delta)
    dq = (ds @ kk) * scale
    dk = (ds.transpose(1, 2) @ qq) * scale
    return dq.to(torch.bfloat16), dk.to(torch.bfloat16), dv.to(torch.bfloat16)


def merge(y):
    b, h, t, d = y.shape
    return y.transpose(1, 2).reshape(b, t, h * d)


def unmerge(m, h):
    b, t, c = m.shape
    return m.view(b, t, h, c // h).transpose(1, 2).contiguous()


def k_proj_pm_fwd(y, wb):
    b, h, t, d = y.shape
    m = merge(y).reshape(b * t, h * d)
    return (m.float() @ wb.float().t()).to(torch.bfloat16)


def k_proj_pm_bwd(dy, y, wb):
    b, h, t, d = y.shape
    m = merge(y).reshape(b * t, h * d)
    dm = (dy.float() @ wb.float()).to(torch.bfloat16)
    dw = (dy.float().t() @ m.float()).to(torch.bfloat16).float()
    return unmerge(dm.view(b, t, h * d), h), dw


def k_xsa_merge_fwd_pm(y, v):
    yf, vf = y.float(), v.float()
    a = (yf * vf).sum(-1, keepdim=True) / (vf * vf).sum(-1, keepdim=True).clamp_min(1e-24)
    return merge((yf - a * vf).to(torch.bfloat16))


def k_xsa_merge_bwd_pm(dout, y, v):
    b, h, t, d = y.shape
    g = unmerge(dout.float().view(b, t, h * d), h).float()
    yf, vf = y.float(), v.float()
    vv = (vf * vf).sum(-1, keepdim=True).clamp_min(1e-24)
    a = (yf * vf).sum(-1, keepdim=True) / vv
    gv = (g * vf).sum(-1, keepdim=True)
    dy = g - gv * vf / vv
    dv = -a * g - gv * (yf - 2 * a * vf) / vv
    return dy.to(torch.bfloat16).contiguous(), dv.to(torch.bfloat16).contiguous()


def k_merge_fwd_pm(y):
    return merge(y).contiguous()


def k_merge_bwd_pm(dout):
    raise NotImplementedError("merge_bwd_pm is not reached: every layer uses the fused projection or XSA")


def k_mlp8_fwd_y(x, resid, w1b, w2b, sc):
    r = F.relu((x.float() @ w1b.float().t()).to(torch.bfloat16))
    hid = (r.float() * r.float()).to(torch.bfloat16)
    return (resid.float() + hid.float() @ w2b.float().t()).to(torch.bfloat16)


def k_mlp8_hidden(x, w1b, sc):
    return F.relu((x.float() @ w1b.float().t()).to(torch.bfloat16))


def k_mlp8_bwd_lean(dy, r, w1b, w2b, sc):
    da = (dy.float() @ w2b.float()).to(torch.bfloat16)
    dh = (2 * r.float() * da.float()).to(torch.bfloat16)
    dx = (dh.float() @ w1b.float()).to(torch.bfloat16)
    return dx, dh


CAP = 10.0


def k_head_ce_fwd(xn, wT, cap=CAP):
    """Stand-in for head_ce_fwd: logits in xn's dtype from an fp64 GEMM (row-local) and fp32 lse of the softcap."""
    logits = (xn.double() @ wT.double()).to(xn.dtype)
    c = cap * torch.tanh(logits.double() / cap)
    return logits, torch.logsumexp(c, dim=1, keepdim=True).float()


def k_softcap_ce_bwd3(logits, t32, lse, gscale, cap=CAP, chunk=2048, fixup="scatter"):
    """Stand-in for softcap_ce_bwd3: (softmax(c) - onehot) * (1 - t^2) * gscale, row-local, in logits' dtype."""
    t = torch.tanh(logits.float() / cap)
    p = torch.exp(cap * t - lse)
    g = gscale.reshape(1, 1)
    dz = (g - g * t * t) * p
    rows = torch.arange(logits.shape[0])
    tt, pt = t[rows, t32.long()], p[rows, t32.long()]
    dz[rows, t32.long()] = (g.reshape(-1) - g.reshape(-1) * tt * tt) * (pt - 1.0)
    return dz.to(logits.dtype)


KERNEL_STUBS = {
    "mix_norm_fwd": k_mix_norm_fwd, "mix_norm_bwd4": k_mix_norm_bwd4, "mix_norm_bwd3": k_mix_norm_bwd3,
    "add_norm_fwd": k_add_norm_fwd, "add_norm_bwd3": k_add_norm_bwd3,
    "lin8rope_fwd_pm": k_lin8rope_fwd_pm, "ropenorm_bwd2_pm": k_ropenorm_bwd2_pm,
    "lin8_bwd_v": k_lin8_bwd_v, "lin8ve_bwd_v": k_lin8ve_bwd_v,
    "fa_attn_fwd_pm": k_fa_attn_fwd_pm, "fa_attn_bwd_pm2": k_fa_attn_bwd_pm2, "fa_attn_bwd_pm": k_fa_attn_bwd_pm2,
    "proj_pm_fwd": k_proj_pm_fwd, "proj_pm_bwd": k_proj_pm_bwd,
    "xsa_merge_fwd_pm": k_xsa_merge_fwd_pm, "xsa_merge_bwd_pm": k_xsa_merge_bwd_pm,
    "merge_fwd_pm": k_merge_fwd_pm, "merge_bwd_pm": k_merge_bwd_pm,
    "mlp8_fwd_y": k_mlp8_fwd_y, "mlp8_hidden": k_mlp8_hidden, "mlp8_bwd_lean": k_mlp8_bwd_lean,
    "head_ce_fwd": k_head_ce_fwd, "softcap_ce_bwd3": k_softcap_ce_bwd3,
}


def glue_module(name: str, path: Path):
    """A gate-neutralized trainer with stubbed kernels, identity `_compiled` and eager compiled-graph slots."""
    m = load(name, path, neutralize_device_gates=True)
    m._compiled = lambda key, fn: fn
    m.synchronize = lambda device: None
    for key, fn in KERNEL_STUBS.items():
        setattr(m, key, Stub(fn))
    m._COMPILED_FP8_PREP, m._COMPILED_FP8_BWD, m._COMPILED_FP8_PREP_ALL = m._fp8_mlp_prep, m._fp8_mlp_bwd, m._fp8_prep_all
    m._COMPILED_LIN8_PREP, m._COMPILED_LIN8_BWD, m._COMPILED_VEQKV_WGRAD = m._fp8_lin_prep, m._fp8_lin_bwd, m._ve_qkv_wgrad
    if hasattr(m, "_fp8_lin_bwd_n"):
        m._COMPILED_LIN8_BWD_N, m._COMPILED_VEQKV_WGRAD_N = m._fp8_lin_bwd_n, m._ve_qkv_wgrad_n
    return m


def glue_model(m, depth: int = 4, width: int = 256, seq: int = 128, seed: int = 7, vocab: int | None = None):
    """A tiny GPT whose blocks run the NKI glue path on the CPU stubs (VE on layers 0 and 3, XSA on 3).
    `vocab` shrinks the head (CPU bf16 GEMMs with K = 32768 accumulate M-dependently; K <= 8192 is stable)."""
    saved = {k: getattr(m, k) for k in ("HOSTMEM_HEADS", "VALUE_EMBEDS", "XSA_LAST_N")}
    m.HOSTMEM_HEADS, m.VALUE_EMBEDS, m.XSA_LAST_N = (), 1, 1
    try:
        cfg = m.build_config(depth, width)
    finally:
        for k, v in saved.items():
            setattr(m, k, v)
    if vocab is not None:
        cfg.vocab_size = vocab
    torch.manual_seed(seed)
    model = m.GPT(cfg)
    model.init_weights()
    gen = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for block in model.blocks:         # init zeroes the out-projections: give the branches real gradients
            block.attn.c_proj.weight.copy_(torch.randn(block.attn.c_proj.weight.shape, generator=gen) * 0.02)
            block.mlp.c_proj.weight.copy_(torch.randn(block.mlp.c_proj.weight.shape, generator=gen) * 0.02)
    model.use_nki_glue = True
    tables = (model.cos[0, :seq, 0, :].contiguous(), model.sin[0, :seq, 0, :].contiguous())
    for block in model.blocks:
        block.attn.use_nki_merge, block.attn.use_fp8_qkv, block.attn.rope_tables = True, True, tables
        block.attn.compiled_proj, block.mlp.use_fp8 = None, True
    return model


def chain_inputs(width: int = 256, batch: int = 2, seq: int = 128, seed: int = 11) -> dict:
    gen = torch.Generator().manual_seed(seed)
    mk = lambda scale=1.0: (torch.randn(batch, seq, width, generator=gen) * scale).to(torch.bfloat16)  # noqa: E731
    return {"x0": mk(), "ve0": mk(0.5), "gout": torch.randn(batch, seq, width, generator=gen)}


def run_chain(m, model, inputs: dict):
    """Block.forward_glue over all blocks as GPT.forward sequences them (skip pairs, the U-shared VE table on
    layers 0 and 3, FP8 cache lifecycle)."""
    seq = inputs["x0"].shape[1]
    x0 = inputs["x0"].clone().requires_grad_(True)
    ves = [inputs["ve0"].clone().requires_grad_(True)]
    m._GRAD_PENDING.clear()
    m._FP8_PREP_CACHE.clear()
    model.zero_grad(set_to_none=True)
    m.refresh_fp8_preps(model.blocks)                     # the training forward's all-layers refresh
    scales = model.block_scales.unbind(0)
    cos, sin = model.cos[:, :seq], model.sin[:, :seq]
    skip_pairs = (len(model.blocks) - 1) // 2
    enc, x = [], x0
    for i, (block, scale) in enumerate(zip(model.blocks, scales)):
        skip = enc.pop() if i >= len(model.blocks) - skip_pairs else None
        vi = block.attn.ve_index
        x = block.forward_glue(x, x0, skip, scale, cos, sin, ves[vi] if vi is not None else None)
        if i < skip_pairs:
            enc.append(x)
    if getattr(m, "_fp8_prep_regroup", lambda: False)():
        m._FP8_PREP_CACHE.clear()                         # as GPT.forward does after the block loop
    cache_before_backward = len(m._FP8_PREP_CACHE)
    (x.float() * inputs["gout"]).sum().backward()
    grads = {"x0": x0.grad, "ve0": ves[0].grad}
    grads.update({n: p.grad for n, p in model.named_parameters() if p.grad is not None})
    return x.detach(), grads, cache_before_backward


def compare_tensors(a: dict, b: dict) -> dict:
    keys = sorted(set(a) | set(b))
    missing = [k for k in keys if k not in a or k not in b or a[k] is None or b[k] is None]
    diff = {}
    for k in keys:
        if k in missing:
            continue
        if not torch.equal(a[k], b[k]):
            diff[k] = (a[k].float() - b[k].float()).abs().max().item()
    return {"tensors": len(keys), "missing": missing, "not_bitwise": diff, "bitwise": not missing and not diff}


# ---------------------------------------------------------------------------------------------------------
# 1-2 render / config
# ---------------------------------------------------------------------------------------------------------
def check_render() -> dict:
    import render_candidate
    rendered = render_candidate.expected_source()
    actual = (RUN / "train.py").read_text()
    inf_same = (RUN / "inference.py").read_bytes() == (PARENT / "inference.py").read_bytes()
    return {"passed": rendered == actual and inf_same, "train_py_equals_render": rendered == actual,
            "inference_py_equals_parent": inf_same, "edits": len(render_candidate.source_edits()),
            "train_py_sha256": hashlib.sha256(actual.encode()).hexdigest(),
            "parent_sha256": render_candidate.PARENT_SHA256}


def check_config(t86, t83) -> dict:
    c86, c83 = asdict(t86.build_config()), asdict(t83.build_config())
    diff = {k: (c83.get(k), c86.get(k)) for k in sorted(set(c86) | set(c83)) if c86.get(k) != c83.get(k)}
    switches = ("DROP_DEAD_V", "ATTN_BWD_V_ARG", "FP8_PREP_GROUPS", "MUON_MIXED_PLAN", "HEAD_ROW_BLOCK",
                "HEAD_BLOCK_VIEWS", "NORM_RECOMPUTE", "STARTUP_SELF_CHECKS", "MEMORY_TRACE")
    values = {s: getattr(t86, s) for s in switches}
    absent = [s for s in switches if hasattr(t83, s)]
    same_consts = {k: getattr(t86, k) == getattr(t83, k) for k in
                   ("DEVICE_BATCH_SIZE", "TOTAL_BATCH_SIZE", "N_EMBD", "HOSTMEM_HEADS", "HOSTMEM_ROWS", "XSA_LAST_N",
                    "VALUE_EMBEDS", "NGRAM_TABLES", "MATRIX_LR", "COOLDOWN_FRACTION", "MUON_CHUNK_MAX_MULTIPLE",
                    "MUON_GRAD_DTYPE", "COMM_DTYPE", "LOGIT_SOFTCAP", "EVAL_COMPUTE_DTYPE")}
    passed = diff == {"n_layer": (19, 22)} and not absent and all(same_consts.values())
    return {"passed": passed, "config_diff": diff, "switches": values, "switches_present_in_parent": absent,
            "unchanged_constants": same_consts}


# ---------------------------------------------------------------------------------------------------------
# 3 plan lines on the real backbones (64-rank world patched)
# ---------------------------------------------------------------------------------------------------------
def plan_line(mod, depth: int, width: int = 1536) -> dict:
    saved = (mod.HOSTMEM_EXTERNAL, mod._dp_world_rank)
    mod.HOSTMEM_EXTERNAL = True
    mod._dp_world_rank = lambda: (WORLD, 0)
    try:
        model = mod.GPT(mod.build_config(depth, width))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            opt = model.setup_optimizer()
        line = next(x for x in buf.getvalue().splitlines() if x.startswith("packed muon"))
        mu = opt._muon
        views_ok = all(p.data.is_contiguous() and v.is_contiguous()
                       and p.data.data_ptr() - mu["live"].data_ptr() == v.data_ptr() - mu["grads_buf"].data_ptr()
                       for p, v in mu["grad_views"])
        out = {"line": line, "prefix": line.split(";")[0], "count": mu["count"], "chunk": mu["chunk"],
               "mixed": "segments" in mu, "tail_pad": mu["tail_pad"], "matrices": len(mu["order"]),
               "grads_buf_bytes": mu["grads_buf"].numel() * 4, "live_bytes": mu["live"].numel() * 4,
               "views_consistent": views_ok}
        if "segments" in mu:
            out["rank0_segments"] = [(a, b, k, list(u)) for a, b, k, u, _, _ in mu["segments"]]
        del model, opt
        return out
    finally:
        mod.HOSTMEM_EXTERNAL, mod._dp_world_rank = saved


def check_plans(t86, t83) -> dict:
    p19, p22, q19, q22 = plan_line(t86, 19), plan_line(t86, 22), plan_line(t83, 19), plan_line(t83, 22)
    want19 = "packed muon: 76 matrices in 64 chunks of 7077888 elements over 64 ranks"
    want22 = "88 matrices in 55 chunks of 9437184 elements over 64 ranks"
    passed = (p19["line"] == q19["line"] and p19["line"].startswith(want19) and want22 in p22["line"]
              and p22["mixed"] and p22["tail_pad"] == 0 and p22["views_consistent"] and p19["views_consistent"]
              and not p19["mixed"])
    return {"passed": passed, "19": p19, "22": p22, "parent_19": q19, "parent_22": q22,
            "19_line_identical_to_parent": p19["line"] == q19["line"],
            "22_bytes_saved_vs_parent": (q22["grads_buf_bytes"] + q22["live_bytes"]) - (p22["grads_buf_bytes"] + p22["live_bytes"])}


# ---------------------------------------------------------------------------------------------------------
# 4 64-instance optimizer equivalence (real PackedAnvilAdamW, mocked collectives)
# ---------------------------------------------------------------------------------------------------------
class _Handle:
    def wait(self):
        return None


class MockDist:
    ReduceOp = torch.distributed.ReduceOp

    def __init__(self):
        self.rs, self.ag = [], []

    def reduce_scatter_tensor(self, out, inp, op=None):
        self.rs.append((out, inp.clone()))

    def all_gather_into_tensor(self, out, inp, async_op=False):
        self.ag.append((out, inp.clone()))
        return _Handle()

    def all_reduce(self, t, op=None):
        return None

    def is_available(self):
        return True

    def is_initialized(self):
        return False


def matrix_specs(depth: int, width: int, seed: int):
    """The block matrices in setup_optimizer's order with their Muon splits, seeded."""
    gen = torch.Generator().manual_seed(seed)
    specs = []
    for _ in range(depth):
        specs.append((torch.randn(3 * width, width, generator=gen) * 0.02, 3))
        specs.append((torch.randn(width, width, generator=gen) * 0.02, 1))
        specs.append((torch.randn(3 * width, width, generator=gen) * 0.02, 1))
        specs.append((torch.randn(width, 3 * width, generator=gen) * 0.02, 1))
    return specs


def anvil_groups(mod, params, splits):
    by_unit: dict = {}
    for param, split in zip(params, splits):
        unit = (param.shape[0] // split, param.shape[1])
        by_unit.setdefault(unit, []).append((param, split))
    groups = []
    for unit in sorted(by_unit):
        entries = by_unit[unit]
        groups.append(dict(kind="anvil", params=[e[0] for e in entries], splits=[e[1] for e in entries],
                           unit_shape=unit, lr=mod.MATRIX_LR, momentum=0.95))
    for g in groups:
        g["initial_lr"] = g["lr"]
    return groups


def run_packed(mod, specs, grads, steps: int) -> dict:
    """64 PackedAnvilAdamW instances in one process, lockstep: zero_grad, gradients into the packed views,
    sync_gradients (reduce-scatter completed by the mock: rank-ordered fp32 sum / 64), set_schedule, step
    (the all-gather is completed after every owner's update and the trainer's post-wait live copy replayed)."""
    mock, saved = MockDist(), (mod.dist, mod._dp_world_rank)
    mod.dist = mock
    insts = []
    try:
        for r in range(WORLD):
            mod._dp_world_rank = lambda r=r: (WORLD, r)
            params = [torch.nn.Parameter(p.clone()) for p, _ in specs]
            with quiet():
                opt = mod.PackedAnvilAdamW(anvil_groups(mod, params, [s for _, s in specs]))
            insts.append((params, opt))
        chunk = insts[0][1]._muon["chunk"]
        for s in range(steps):
            for r, (params, opt) in enumerate(insts):
                opt.zero_grad(set_to_none=True)
                for i, p in enumerate(params):
                    p.grad.copy_(grads[s][r][i])
            mock.rs.clear()
            for _, opt in insts:
                opt.sync_gradients()
            assert len(mock.rs) == WORLD
            acc = mock.rs[0][1].clone()
            for _, inp in mock.rs[1:]:
                acc += inp
            acc /= WORLD
            for r, (out, _) in enumerate(mock.rs):
                out.copy_(acc[r * chunk:(r + 1) * chunk])
            mock.ag.clear()
            for _, opt in insts:
                opt.set_schedule(1.0, 0.95)
                opt.step()
            assert len(mock.ag) == WORLD
            full = torch.cat([inp for _, inp in mock.ag])
            for _, opt in insts:
                mu = opt._muon
                mu["gathered"].copy_(full)
                mu["live"].copy_(mu["gathered"][:mu["count"] * mu["chunk"]])
        live = [[p.detach().clone() for p in params] for params, _ in insts]
        masters = []
        mu0 = insts[0][1]._muon
        for i, p in enumerate(insts[0][0]):
            off = (p.data.data_ptr() - mu0["live"].data_ptr()) // 4
            flat = []
            pos, end = off, off + p.numel()
            while pos < end:
                ci, within = divmod(pos, chunk)
                take = min(end - pos, chunk - within)
                master = insts[ci][1]._muon["master"].reshape(-1)
                flat.append(master[within:within + take].clone())
                pos += take
            masters.append(torch.cat(flat).view_as(p))
        return {"live": live, "masters": masters, "chunk": chunk, "count": mu0["count"]}
    finally:
        mod.dist, mod._dp_world_rank = saved


def check_muon_equivalence(t86, t83, depth: int = 22, width: int = 128, steps: int = 3) -> dict:
    specs = matrix_specs(depth, width, seed=21)
    gen = torch.Generator().manual_seed(22)
    grads = [[[torch.randn(p.shape, generator=gen) * 1e-3 for p, _ in specs] for _ in range(WORLD)] for _ in range(steps)]
    t0 = time.time()
    a = run_packed(t86, specs, grads, steps)
    b = run_packed(t83, specs, grads, steps)
    live_diff = {i: (x.float() - y.float()).abs().max().item() for i, (x, y) in enumerate(zip(a["live"][0], b["live"][0])) if not torch.equal(x, y)}
    master_diff = {i: (x - y).abs().max().item() for i, (x, y) in enumerate(zip(a["masters"], b["masters"])) if not torch.equal(x, y)}
    ranks_agree = all(torch.equal(a["live"][0][i], a["live"][r][i]) for r in range(WORLD) for i in range(len(specs)))
    moved = sum(int(not torch.equal(a["live"][0][i], p)) for i, (p, _) in enumerate(specs))
    bf16_round = all(torch.equal(x, x.to(torch.bfloat16).float()) for x in a["live"][0])
    passed = not live_diff and not master_diff and ranks_agree and moved == len(specs) and a["chunk"] != b["chunk"]
    return {"passed": passed, "depth": depth, "width": width, "steps": steps, "ranks": WORLD, "matrices": len(specs),
            "chunk_86": a["chunk"], "count_86": a["count"], "chunk_parent": b["chunk"], "count_parent": b["count"],
            "live_not_bitwise": live_diff, "masters_not_bitwise": master_diff, "all_ranks_agree": ranks_agree,
            "matrices_changed_by_updates": moved, "live_is_bf16_rounded": bf16_round, "seconds": round(time.time() - t0, 1)}


# ---------------------------------------------------------------------------------------------------------
# 5 chunked head with stubbed kernels
# ---------------------------------------------------------------------------------------------------------
def head_module(name: str, path: Path):
    m = load(name, path)
    m._compiled = lambda key, fn: fn
    m.head_ce_fwd = Stub(k_head_ce_fwd, record=True)
    m.softcap_ce_bwd3 = Stub(k_softcap_ce_bwd3, record=True)
    return m


def head_run(m, x, weight, t32, row_block: int | None):
    if row_block is not None:
        m.HEAD_ROW_BLOCK = row_block
    m.head_ce_fwd.calls.clear()
    m.softcap_ce_bwd3.calls.clear()
    xi, wi = x.clone().requires_grad_(True), weight.clone().requires_grad_(True)
    loss = m._HeadCE.apply(xi, wi, t32)
    loss.backward()
    logits = torch.cat([c[0] for c in m.head_ce_fwd.calls][-max(1, len(m.softcap_ce_bwd3.calls)):])
    dz = torch.cat(m.softcap_ce_bwd3.calls)
    return loss.detach().float(), xi.grad, wi.grad, logits, dz


def check_head(t86_head, t83_head, n: int = 4096, c: int = 256, v: int = 2048, r: int = 1024) -> dict:
    out = {"shape": {"N": n, "C": c, "V": v, "row_block": r}}
    gen = torch.Generator().manual_seed(2)
    x32 = torch.randn(n // 1024, 1024, c, generator=gen) * 3
    weight = torch.randn(v, c, generator=gen) * 0.05
    t32 = torch.randint(0, v, (n,), generator=gen, dtype=torch.int32)
    for dtype in (torch.float32, torch.bfloat16):
        x = x32.to(dtype)
        lo, dxo, dwo, lgo, dzo = head_run(t83_head, x, weight, t32, None)             # the parent's head
        lu, dxu, dwu, lgu, dzu = head_run(t86_head, x, weight, t32, 0)                # 86, unblocked path
        ln, dxn, dwn, lgn, dzn = head_run(t86_head, x, weight, t32, r)                # 86, row-blocked path
        rel = ((dwo - dwn).abs().max() / dwo.abs().max()).item()
        out[str(dtype).split(".")[-1]] = {
            "unblocked_equals_parent": bool(torch.equal(dxu, dxo) and torch.equal(dwu, dwo) and torch.equal(lu, lo)),
            "blocks": n // r, "logits_bitwise": bool(torch.equal(lgo, lgn)), "dz_bitwise": bool(torch.equal(dzo, dzn)),
            "dx_bitwise": bool(torch.equal(dxo, dxn)), "dx_max_abs_diff": (dxo.float() - dxn.float()).abs().max().item(),
            "dw_max_rel_diff": rel, "dw_bitwise": bool(torch.equal(dwo, dwn)),
            "loss_old": lo.item(), "loss_new": ln.item(), "loss_abs_diff": abs(lo.item() - ln.item())}
    f = out["float32"]
    out["passed"] = (f["unblocked_equals_parent"] and f["logits_bitwise"] and f["dz_bitwise"] and f["dx_bitwise"]
                     and f["dw_max_rel_diff"] <= 1e-6 and f["loss_abs_diff"] <= 1e-6
                     and out["bfloat16"]["dx_bitwise"] and out["bfloat16"]["logits_bitwise"] and out["bfloat16"]["dz_bitwise"])
    out["note"] = ("fp32 is the pass criterion: CPU bf16 GEMMs round every row-block partial to bf16 before the "
                   ".float() (the compiled device graphs accumulate in fp32; run 42 measured 4.9e-7 for the same pattern)")
    return out


# ---------------------------------------------------------------------------------------------------------
# 6-8 norm recompute, FP8 regroup, dead v: the stubbed Function chain
# ---------------------------------------------------------------------------------------------------------
def norm_formula_harness(t86, n: int = 2048, c: int = 1536) -> dict:
    gen = torch.Generator().manual_seed(3)
    x = torch.randn(n, c, generator=gen).to(torch.bfloat16)
    x0 = torch.randn(n, c, generator=gen).to(torch.bfloat16)
    skip = torch.randn(n, c, generator=gen).to(torch.bfloat16)
    r, h, rstd = k_mix_norm_fwd(x, x0, skip, torch.tensor([1.0, 0.05]))
    r2, h2, rstd2 = k_add_norm_fwd(r, torch.randn(n, c, generator=gen).to(torch.bfloat16))
    return {"h_bitwise": bool(torch.equal(t86._norm_apply(r, rstd), h)),
            "h2_bitwise": bool(torch.equal(t86._norm_apply(r2, rstd2), h2)),
            "eager_norm_bitwise": bool(torch.equal(t86.norm(r), h))}


def set_switches(m, values: dict):
    for k, v in values.items():
        setattr(m, k, v)


def check_chain(g86, g83) -> dict:
    """The stubbed 4-block glue chain: 86 with every switch on, 86 with every switch off, the parent."""
    inputs = chain_inputs()
    results, grads, cache = {}, {}, {}
    on = {k: getattr(g86, k) for k in SWITCHES_OFF}
    for tag, m, switches in (("86_on", g86, on), ("86_off", g86, SWITCHES_OFF), ("parent", g83, {})):
        set_switches(m, switches)
        model = glue_model(m)
        y, g, cache_before = run_chain(m, model, inputs)
        results[tag], grads[tag], cache[tag] = y, g, cache_before
        set_switches(g86, on)
    norm = norm_formula_harness(g86)
    cmp_on_parent = compare_tensors(grads["86_on"], grads["parent"])
    cmp_off_parent = compare_tensors(grads["86_off"], grads["parent"])
    out_on = bool(torch.equal(results["86_on"], results["parent"]))
    out_off = bool(torch.equal(results["86_off"], results["parent"]))
    weight_keys = [k for k in grads["parent"] if k.startswith("transformer.h.")]
    passed = (norm["h_bitwise"] and norm["h2_bitwise"] and cmp_on_parent["bitwise"] and cmp_off_parent["bitwise"]
              and out_on and out_off and len(weight_keys) >= 16 and cache["86_on"] == 0 and cache["parent"] > 0)
    return {"passed": passed, "norm_formula": norm, "output_bitwise_on_vs_parent": out_on,
            "output_bitwise_off_vs_parent": out_off, "grads_on_vs_parent": cmp_on_parent,
            "grads_off_vs_parent": cmp_off_parent, "gradient_tensors": len(grads["parent"]),
            "block_weight_gradients": len(weight_keys), "fp8_cache_entries_before_backward": cache,
            "chain": {"blocks": 4, "width": 256, "batch": 2, "seq": 128, "ve_layers": [0, 3], "xsa_layers": [3]}}


def check_fp8_regroup(t86, g86) -> dict:
    gen = torch.Generator().manual_seed(4)
    qkv = [torch.randn(4608, 1536, generator=gen) * 0.02 for _ in range(5)]
    fc = [torch.randn(4608, 1536, generator=gen) * 0.02 for _ in range(5)]
    proj = [torch.randn(1536, 4608, generator=gen) * 0.02 for _ in range(5)]
    ap = [torch.randn(1536, 1536, generator=gen) * 0.02 for _ in range(5)]
    lin, mlp, attn = t86._fp8_prep_all(qkv, fc, proj, ap)
    ok_layer, ok_group = True, True
    for i in range(5):
        wb, sc = t86._fp8_lin_prep(qkv[i])
        a, b, s4 = t86._fp8_mlp_prep(fc[i], proj[i])
        ok_layer &= torch.equal(wb, lin[i][0]) and torch.equal(sc, lin[i][1]) and torch.equal(a, mlp[i][0])
        ok_layer &= torch.equal(b, mlp[i][1]) and torch.equal(s4, mlp[i][2]) and torch.equal(ap[i].to(torch.bfloat16), attn[i])
    for lo, hi in ((0, 2), (2, 4), (4, 5)):
        sub = t86._fp8_prep_all(qkv[lo:hi], fc[lo:hi], proj[lo:hi], ap[lo:hi])
        for j in range(hi - lo):
            ok_group &= all(torch.equal(x, y) for x, y in zip(sub[0][j], lin[lo + j]))
            ok_group &= all(torch.equal(x, y) for x, y in zip(sub[1][j], mlp[lo + j]))
            ok_group &= torch.equal(sub[2][j], attn[lo + j])
    # the real group builder on registered blocks, against the all-layers refresh, for each group count
    rebuild = {}
    model = glue_model(g86, depth=5)
    for groups in (1, 2, 4, 5, 7):
        g86.FP8_PREP_GROUPS = groups
        g86._FP8_PREP_CACHE.clear()
        g86.refresh_fp8_preps(model.blocks)
        full = {k: v for k, v in g86._FP8_PREP_CACHE.items()}
        layers_seen, same = [], True
        for layer in range(4, -1, -1):
            g86._FP8_PREP_CACHE.clear()
            layers = g86._fp8_prep_group_layers(layer)
            layers_seen.append(layers)
            g86._fp8_prep_build_group(layers)
            for block in (model.blocks[i] for i in layers):
                for w in (block.attn.c_qkv.weight, block.mlp.c_fc.weight, block.attn.c_proj.weight):
                    a, b = g86._FP8_PREP_CACHE[id(w)], full[id(w)]
                    same &= torch.equal(a, b) if torch.is_tensor(a) else all(torch.equal(x, y) for x, y in zip(a, b))
            same &= len(g86._FP8_PREP_CACHE) == 3 * len(layers)
        rebuild[groups] = {"bitwise": bool(same), "groups_walked": layers_seen}
    g86.FP8_PREP_GROUPS = 4
    # every backward lookup finds its entry in the stubbed chain, for 4 and 2 groups
    lookups = {}
    orig_entry, orig_build = g86._fp8_prep_entry, g86._fp8_prep_build_group
    for groups in (4, 2):
        g86.FP8_PREP_GROUPS = groups
        stats = {"lookups": 0, "none": 0, "builds": []}

        def entry(w, stats=stats, orig=orig_entry):
            out = orig(w)
            stats["lookups"] += 1
            stats["none"] += int(out is None)
            return out

        def build(layers, stats=stats, orig=orig_build):
            stats["builds"].append(list(layers))
            return orig(layers)

        g86._fp8_prep_entry, g86._fp8_prep_build_group = entry, build
        try:
            model4 = glue_model(g86)
            _, grads, cache_before = run_chain(g86, model4, chain_inputs())
        finally:
            g86._fp8_prep_entry, g86._fp8_prep_build_group = orig_entry, orig_build
        size = -(-4 // groups)
        expected = [list(range(f, min(4, f + size))) for f in range(4 - size, -1, -size)]
        # 3 lookups per fused-projection layer (_Fp8Mlp, _ProjPM, _Fp8QkvRopePM), 2 on the XSA layer (no _ProjPM)
        lookups[groups] = {**stats, "entries_before_backward": cache_before, "entries_after_backward": len(g86._FP8_PREP_CACHE),
                           "expected_builds": expected, "builds_as_expected": stats["builds"] == expected,
                           "expected_lookups": 11,
                           "all_found": stats["none"] == 0 and stats["lookups"] == 11
                           and len(g86._FP8_PREP_CACHE) == 3 * len(expected[-1])}
    g86.FP8_PREP_GROUPS = 4
    passed = ok_layer and ok_group and all(v["bitwise"] for v in rebuild.values()) and all(v["all_found"] and v["builds_as_expected"] for v in lookups.values())
    return {"passed": passed, "per_layer_prep_bitwise_vs_all": bool(ok_layer), "subgroup_prep_bitwise_vs_all": bool(ok_group),
            "group_builder_vs_refresh": rebuild, "chain_lookups": lookups}


def check_dead_v(g86, g83) -> dict:
    gen = torch.Generator().manual_seed(5)
    b, h, s, d = 2, 2, 128, 128
    scale = g86.QK_SOFTMAX_GAIN / math.sqrt(d)
    q = F.rms_norm(torch.randn(b, h, s, d, generator=gen), (d,)).to(torch.bfloat16)
    k = F.rms_norm(torch.randn(b, h, s, d, generator=gen), (d,)).to(torch.bfloat16)
    v = torch.randn(b, h, s, d, generator=gen).to(torch.bfloat16)
    dout = (torch.randn(b, h, s, d, generator=gen) * 0.1).to(torch.bfloat16)

    def run(m, drop, v_arg):
        if hasattr(m, "DROP_DEAD_V"):
            m.DROP_DEAD_V, m.ATTN_BWD_V_ARG = drop, v_arg
        qi, ki, vi = (t.clone().requires_grad_(True) for t in (q, k, v))
        o = m._FastAttentionPM.apply(qi, ki, vi, scale)
        saved = o.grad_fn.saved_tensors
        aliases_v = sum(int(t.untyped_storage().data_ptr() == vi.untyped_storage().data_ptr()) for t in saved)
        o.backward(dout)
        return {"saved": len(saved), "saved_aliasing_v": aliases_v, "grads": (qi.grad, ki.grad, vi.grad)}

    ref = run(g83, None, None)
    out = {"parent_saved": ref["saved"], "parent_saved_aliasing_v": ref["saved_aliasing_v"]}
    ok = True
    for tag, drop, arg in (("off", False, "none"), ("on_none", True, "none"), ("on_k3", True, "k3")):
        res = run(g86, drop, arg)
        same = all(torch.equal(a, b) for a, b in zip(res["grads"], ref["grads"]))
        out[tag] = {"saved": res["saved"], "saved_aliasing_v": res["saved_aliasing_v"], "grads_bitwise_vs_parent": same}
        ok &= same
    g86.DROP_DEAD_V, g86.ATTN_BWD_V_ARG = True, "none"
    passed = ok and out["off"]["saved"] == 8 and out["on_none"]["saved"] == 7 and out["on_none"]["saved_aliasing_v"] == 0 \
        and out["parent_saved_aliasing_v"] >= 1 and out["off"]["saved_aliasing_v"] >= 1
    return {"passed": passed, **out}


# ---------------------------------------------------------------------------------------------------------
# 9 eager CPU path (the scoring / CPU forward) vs the parent
# ---------------------------------------------------------------------------------------------------------
def eager_run(m, switches: dict, depth: int = 4, width: int = 512, seed: int = 9):
    saved = {k: getattr(m, k) for k in ("HOSTMEM_ROWS", "HOSTMEM_PRIME", "COMPUTE_DTYPE")}
    saved_sw = {k: getattr(m, k) for k in switches}
    set_switches(m, switches)
    m.HOSTMEM_ROWS, m.HOSTMEM_PRIME, m.COMPUTE_DTYPE = 4096, 4093, torch.float32
    try:
        torch.manual_seed(seed)
        model = m.GPT(m.build_config(depth, width))
        model.init_weights()
        gen = torch.Generator().manual_seed(seed + 1)
        with torch.no_grad():
            for block in model.blocks:
                block.attn.c_proj.weight.copy_(torch.randn(block.attn.c_proj.weight.shape, generator=gen) * 0.02)
                block.mlp.c_proj.weight.copy_(torch.randn(block.mlp.c_proj.weight.shape, generator=gen) * 0.02)
        x = torch.randint(0, 32768, (2, 64), generator=gen, dtype=torch.int32)
        y = torch.randint(0, 32768, (2, 64), generator=gen, dtype=torch.int32)
        loss = model(x, y)
        loss.backward()
        grads = {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
        with torch.no_grad():
            logits = model(x)
        return loss.detach(), grads, logits
    finally:
        for k, v in saved.items():
            setattr(m, k, v)
        set_switches(m, saved_sw)


def check_eager(t86, t83) -> dict:
    on = {k: getattr(t86, k) for k in SWITCHES_OFF}
    lp, gp, zp = eager_run(t83, {})
    out = {}
    ok = True
    for tag, sw in (("switches_on", on), ("switches_off", SWITCHES_OFF)):
        lo, go, zo = eager_run(t86, sw)
        cmp = compare_tensors(go, gp)
        same = bool(torch.equal(lo, lp)) and bool(torch.equal(zo, zp)) and cmp["bitwise"]
        out[tag] = {"loss_bitwise": bool(torch.equal(lo, lp)), "logits_bitwise": bool(torch.equal(zo, zp)),
                    "grads": cmp, "loss": lo.item()}
        ok &= same
    return {"passed": ok and len(gp) >= 20, "parent_loss": lp.item(), "gradient_tensors": len(gp), **out,
            "model": {"depth": 4, "width": 512, "hostmem_rows": 4096, "compute_dtype": "float32"}}


# ---------------------------------------------------------------------------------------------------------
# 10 two-rank CPU end-to-end main() on real permitted shards (84's pattern)
# ---------------------------------------------------------------------------------------------------------
def main_worker(out_dir: Path, seconds: int) -> None:
    t = load("cand86_main", RUN / "train.py")
    build_config = t.build_config
    t.build_config = lambda: build_config(depth=MAIN["depth"], n_embd=MAIN["n_embd"])
    t.HOSTMEM_ROWS, t.HOSTMEM_PRIME, t.HOSTMEM_DIM = 1 << 20, 1048573, MAIN["dim"]
    t.PACKED_COMM = False
    t.CHECKPOINT_RESERVE_SECONDS = t.HOSTMEM_RESERVE_SECONDS = 0.0
    t.TRAIN_STARTUP_STEPS_EXCLUDED = 1
    sys.argv = ["train.py", "--device-type", "cpu", "--expected-world-size", str(MAIN["world"]),
                "--device-batch-size", str(MAIN["batch"]), "--global-batch-tokens", str(MAIN["batch"] * 1024 * MAIN["world"]),
                "--max-train-seconds", str(seconds), "--num-steps", "100000", "--no-eval-public", "--out-dir", str(out_dir)]
    t.main()


def check_main(seconds: int) -> dict:
    import prepare
    scratch = Path(tempfile.mkdtemp(prefix="claude-86-main-"))
    out = scratch / "main86"
    shm_root = Path(tempfile.mkdtemp(prefix="claude-86-main-", dir="/dev/shm"))
    env = dict(os.environ, HOSTMEM_SHM_ROOT=str(shm_root), OMP_NUM_THREADS="4")
    cmd = ["torchrun", "--standalone", f"--nproc_per_node={MAIN['world']}", str(Path(__file__).resolve()),
           "--main-worker", str(out), "--seconds", str(seconds)]
    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        leftovers = sorted(p.name for p in shm_root.iterdir())
    finally:
        shutil.rmtree(shm_root, ignore_errors=True)
    log = proc.stdout + proc.stderr
    losses = [(int(m.group(1)), float(m.group(2))) for m in re.finditer(r"^step (\d+) \| loss ([-\d.na]+)", log, re.M)]
    result = {"returncode": proc.returncode, "ranks": MAIN["world"], "model": {k: MAIN[k] for k in ("depth", "n_embd", "dim", "batch")},
              "seconds": seconds, "logged_losses": losses, "log_tail": log[-3000:]}
    if proc.returncode or not losses:
        result["passed"] = False
        return result
    payload = torch.load(out / "final.pt", map_location="cpu", weights_only=True, mmap=True)
    meta = payload["meta"]
    inference = load("inference86", RUN / "inference.py")
    wrapper = inference.load_for_eval(str(out / "final.pt"), torch.device("cpu"))
    report = prepare.checkpoint_size_report(out / "final.pt", wrapper.model)
    finite = all(value == value and abs(value) < 1e6 for _, value in losses)
    first, last = losses[0][1], losses[-1][1]
    result.update({
        "steps": meta["step"], "hostmem_updates": meta.get("hostmem_updates"), "all_logged_losses_finite": finite,
        "first_logged_loss": first, "last_logged_loss": last, "loss_decreased": last < first - 0.5,
        "no_bad_loss_raise": "bad loss detected" not in log, "shm_directory_removed": not leftovers,
        "memory_trace_files_on_cpu": sorted(p.name for p in out.glob("memory-rank*.jsonl")),
        "non_param_bytes": report["non_param_bytes"], "within_cap": report["within_cap"],
        "checkpoint_loadable": True,
    })
    result["passed"] = all(result[k] for k in ("all_logged_losses_finite", "loss_decreased", "no_bad_loss_raise",
                                               "shm_directory_removed", "within_cap")) and meta["step"] >= 10
    shutil.rmtree(scratch, ignore_errors=True)
    return result


# ---------------------------------------------------------------------------------------------------------
# 11 prepare.py check
# ---------------------------------------------------------------------------------------------------------
def check_prepare() -> dict:
    cmd = [sys.executable, "prepare.py", "check", "--train-py", str(RUN / "train.py"), "--inference-py", str(RUN / "inference.py"),
           "--launch-command", "NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py"]
    proc = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    return {"passed": proc.returncode == 0 and "check passed" in out, "returncode": proc.returncode, "output_tail": out[-1500:]}


# ---------------------------------------------------------------------------------------------------------
# 12 the startup self-checks and the memory trace exercised on the CPU (stubs; fake allocator API)
# ---------------------------------------------------------------------------------------------------------
def parse_selfcheck_lines(text: str) -> dict:
    lines = {}
    for line in text.splitlines():
        m = re.match(r"selfcheck (\w+): (.*)", line)
        if m:
            fields = dict(re.findall(r"(\w+)=(\S+)", m.group(2)))
            lines.setdefault(m.group(1), []).append(fields)
    return lines


def check_selfchecks(g86, t86) -> dict:
    """The rank-0 startup self-checks run on the CPU stubs: 2048 rows (4 head blocks of 512, 4 attention heads of
    1024 tokens, one layer's norms, layer 0's FP8 group) with a 2048-vocabulary head (see glue_model)."""
    g86.HEAD_ROW_BLOCK = 512
    model = glue_model(g86, vocab=2048)
    buf = io.StringIO()
    t0 = time.time()
    with contextlib.redirect_stdout(buf):
        g86._startup_self_checks(model, torch.device("cpu"), 0, 2048)
    g86.HEAD_ROW_BLOCK = 4096
    lines = parse_selfcheck_lines(buf.getvalue())
    head = lines.get("head_chunked", [{}])[-1]
    attn = lines.get("attention_dead_v", [{}])[-1]
    norm = lines.get("norm_recompute", [{}])[-1]
    fp8 = lines.get("fp8_prep_regroup", [{}])[-1]
    ok = (head.get("dx_bitwise") == "True" and float(head.get("dw_max_rel_diff", 1)) <= 1e-2
          and float(head.get("loss_abs_diff", 1)) <= 1e-5 and attn.get("mismatches_v_none") == "0"
          and attn.get("mismatches_v_k3") == "0" and norm.get("h_mismatches") == "0" and norm.get("h2_mismatches") == "0"
          and fp8.get("group_vs_all_mismatches") == "0" and fp8.get("group_vs_single_mismatches") == "0"
          and not any("failed" in f for fs in lines.values() for f in fs))
    # the memory trace with a fake allocator API on a fake "neuron" device (no torch.neuron call is made)
    tmp = Path(tempfile.mkdtemp(prefix="claude-86-memtrace-"))
    calls = {"reset": 0}

    class FakeApi:
        def memory_allocated(self):
            return 1 << 30

        def memory_reserved(self):
            return 2 << 30

        def max_memory_allocated(self):
            return 3 << 30

        def reset_peak_memory_stats(self):
            calls["reset"] += 1

    trace = t86._MemoryTrace(tmp, 0, types.SimpleNamespace(type="neuron"), False)
    trace.api = FakeApi()
    with contextlib.redirect_stdout(io.StringIO()) as tbuf:
        for step in range(0, 101):
            trace.point(step, "forward")
            trace.point(step, "backward")
            trace.point(step, "step")
            trace.after_update(step)
    rows = [json.loads(line) for line in (tmp / "memory-rank00.jsonl").read_text().splitlines()]
    phases = [(r["update"], r["phase"]) for r in rows]
    printed = [line for line in tbuf.getvalue().splitlines() if line.startswith("memory: update")]
    trace_ok = (phases == [(0, "forward"), (0, "backward"), (0, "step"), (0, "peak_reset")] + [(s, "running_peak") for s in (1, 5, 20, 100)]
                and calls["reset"] == 1 and rows[0]["peak"] == 3 << 30 and len(printed) == 4 and "peak 3.00 GiB" in printed[-1])
    cpu_trace = t86._MemoryTrace(tmp, 1, torch.device("cpu"), False)
    cpu_disabled = not cpu_trace.enabled and cpu_trace.handle is None
    shutil.rmtree(tmp, ignore_errors=True)
    return {"passed": bool(ok and trace_ok and cpu_disabled), "lines": lines, "seconds": round(time.time() - t0, 1),
            "memory_trace": {"rows": phases, "printed": printed, "peak_reset_calls": calls["reset"], "ok": trace_ok,
                             "disabled_on_cpu_device": cpu_disabled}}


# ---------------------------------------------------------------------------------------------------------
def main() -> int:
    if "--main-worker" in sys.argv:
        seconds = int(sys.argv[sys.argv.index("--seconds") + 1]) if "--seconds" in sys.argv else MAIN["seconds"]
        main_worker(Path(sys.argv[sys.argv.index("--main-worker") + 1]), seconds)
        return 0
    seconds = int(sys.argv[sys.argv.index("--seconds") + 1]) if "--seconds" in sys.argv else MAIN["seconds"]
    os.environ.pop("RANK", None)          # print0 / get_dist_info read it; the torchrun workers above keep theirs
    torch.manual_seed(0)
    result = {"run_id": RUN.name, "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "scope": "CPU only: stubbed NKI kernels, identity _compiled, mocked collectives, two gloo ranks; no device numerics",
              "checks": {}}
    t86 = load("t86", RUN / "train.py")
    t83 = load("t83", PARENT / "train.py")
    g86 = glue_module("g86", RUN / "train.py")
    g83 = glue_module("g83", PARENT / "train.py")
    steps = [
        ("render", lambda: check_render()),
        ("config", lambda: check_config(t86, t83)),
        ("muon_plans", lambda: check_plans(t86, t83)),
        ("muon_equiv", lambda: check_muon_equivalence(t86, t83)),
        ("head", lambda: check_head(head_module("h86", RUN / "train.py"), head_module("h83", PARENT / "train.py"))),
        ("norm_chain", lambda: check_chain(g86, g83)),
        ("fp8_regroup", lambda: check_fp8_regroup(t86, g86)),
        ("dead_v", lambda: check_dead_v(g86, g83)),
        ("eager", lambda: check_eager(t86, t83)),
        ("selfchecks", lambda: check_selfchecks(g86, t86)),
        ("prepare", lambda: check_prepare()),
    ]
    if "--skip-main" not in sys.argv:
        steps.append(("main_cpu", lambda: check_main(seconds)))
    for name, fn in steps:
        t0 = time.time()
        try:
            res = fn()
        except Exception as exc:
            res = {"passed": False, "error": repr(exc), "traceback": traceback.format_exc()[-2000:]}
        res["seconds"] = round(time.time() - t0, 1)
        result["checks"][name] = res
        print(f"[{name}] passed={res['passed']} ({res['seconds']} s)", flush=True)
        if not res["passed"]:
            print(json.dumps({k: v for k, v in res.items() if k not in ("log_tail", "logged_losses")}, indent=1, default=str)[:4000], flush=True)
    result["status"] = "passed" if all(c["passed"] for c in result["checks"].values()) else "failed"
    result["train_py_sha256"] = hashlib.sha256((RUN / "train.py").read_bytes()).hexdigest()
    (RUN / "artifacts/local-checks.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    print("status:", result["status"])
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
