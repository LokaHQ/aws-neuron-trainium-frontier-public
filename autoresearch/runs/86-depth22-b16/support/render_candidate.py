"""Render 86's train.py from the exact submitted run-75 package (83-control-75/train.py) by anchored edits.

The parent bytes are pinned by SHA-256; every `before` anchor must occur exactly once. The edits are the
design study's five Python-level device-memory levers for 22 blocks at device batch 16
(artifacts/design-2026-10-21.md, sections 2-3): the chunked LM head (i), the dead attention `v3` (ii-a), the
normed-input recompute (iii), the mixed-unit Muon packing (iv) and the regrouped FP8 weight-copy cache (v-a),
each behind a module constant, plus rank-0 startup self-checks and a per-rank memory trace for the probe.
No NKI kernel body, data selection, host-memory, schedule, EMA, inference or checkpoint code changes.

Usage:  python3 render_candidate.py            # verify train.py equals the rendered text
        python3 render_candidate.py --write    # write train.py once (refuses to overwrite)
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
REPO = RUN.parents[2]
PARENT = REPO / "autoresearch/runs/83-control-75"
PARENT_SHA256 = "b68fea87f8a4d0a7ac4ac0950da4be0cfb64810f9c851a565f44355c3bab0648"

FLAGS = '''GRAD_ACC_FUSED = True
# 86-depth22-b16: Python-level device-memory levers for 22 blocks at device batch 16 (design study
# artifacts/design-2026-10-21.md). Each switch guards one lever so a device probe can bisect them; the
# eager (CPU / scoring) path never reads them.
# (ii-a) _FastAttentionPM no longer saves v3: fa_attn_bwd_pm2 / fa_attn_bwd_pm never read their v argument
# (they load V^T). ATTN_BWD_V_ARG is what the backward passes for it: "none" (None) or "k3" (an unread
# tensor of the right shape) if the kernel launcher rejects None.
DROP_DEAD_V = True
ATTN_BWD_V_ARG = "none"
# (v-a) FP8/bf16 weight-copy cache: > 1 regroups it into the backward in this many layer groups (the first
# backward Function of a group rebuilds it, the finished group is dropped); 1 keeps today's all-layers cache
# alive through the Functions' saved tensors.
FP8_PREP_GROUPS = 4
# (iv) Muon owner chunks of four smallest-unit slots with mixed unit shapes when whole parameters would need a
# doubled chunk (22 blocks); the 19-block plan (one matrix set per rank) is unchanged.
MUON_MIXED_PLAN = True
# (i) _HeadCE in row blocks of this size: the [N, V] logits are never kept; the backward recomputes them per
# block. 0 keeps the unblocked head. Must be a multiple of 4096 (two head_ce_fwd programs x 16 tiles).
HEAD_ROW_BLOCK = 4096
# Row blocks handed to the head kernels as views with a storage offset; False copies each block (fallback).
HEAD_BLOCK_VIEWS = True
# (iii) _Fp8QkvRopePM / _Fp8Mlp save the glue norm's (r, rstd) instead of the normed h / h2 and recompute
# bf16(r * rstd) in the backward.
NORM_RECOMPUTE = True
# One-shot exactness checks of the levers on rank 0 before update 0 (device only; printed, never raised).
STARTUP_SELF_CHECKS = True
# Per-rank device-memory JSONL (allocated / reserved / peak) at update 0 and the running peak at 1, 5, 20, 100.
MEMORY_TRACE = True
USE_SMEAR = True
'''

NORM_APPLY = '''def norm(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),))


def _norm_apply(r: torch.Tensor, rstd: torch.Tensor) -> torch.Tensor:
    """bf16(r * rstd): the glue kernels' normed output from their saved residual and rstd (86, lever iii)."""
    return (r.float() * rstd).to(r.dtype)


class Linear(nn.Linear):
'''

HEAD = '''def _head_loss_sum(logits: torch.Tensor, lse: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """sum(lse - cap*tanh(z_target/cap)) over one row block (86: the chunked head's forward)."""
    z = logits.gather(1, targets.reshape(-1, 1).long()).float()
    return (lse - LOGIT_SOFTCAP * torch.tanh(z / LOGIT_SOFTCAP)).sum()


def _head_gemms(dz: torch.Tensor, xn: torch.Tensor, weight: torch.Tensor):
    """The dgrad / wgrad GEMMs of `_head_bwd` on one row block (fp32 outputs)."""
    return (dz @ weight.to(dz.dtype)).float(), (dz.t() @ xn).float()


def _head_norm_bwd(dxn: torch.Tensor, x: torch.Tensor):
    """The weight-free fp32 RMSNorm backward of `_head_bwd`, unchanged, over the full [N, C]."""
    c = x.size(-1)
    x32 = x.reshape(-1, c).float()
    eps = torch.finfo(x.dtype).eps          # F.rms_norm's default for this input dtype
    r = torch.rsqrt(x32.square().mean(-1, keepdim=True) + eps)
    y = x32 * r
    dx = r * (dxn - y * (dxn * y).mean(-1, keepdim=True))
    return dx.to(x.dtype).view_as(x)


def _head_row_block(rows: int) -> int:
    """Rows per head block, or 0 for the unblocked head: HEAD_ROW_BLOCK when it tiles the rows."""
    blk = HEAD_ROW_BLOCK
    return blk if blk > 0 and rows % blk == 0 else 0


def _head_rows(t: torch.Tensor, r0: int, r1: int) -> torch.Tensor:
    """Row block of a kernel operand: a view with a storage offset, or a copy (HEAD_BLOCK_VIEWS False)."""
    return t[r0:r1] if HEAD_BLOCK_VIEWS else t[r0:r1].clone()


class _HeadCE(torch.autograd.Function):
    """mean softcapped CE of lm_head(norm(x)): fused NKI GEMM + log-sum-exp forward.

    86 (lever i): with HEAD_ROW_BLOCK the forward runs the fused kernel per row block and keeps only lse, t32,
    x and the weight (the [N, V] bf16 logits are never saved); the backward recomputes each block's logits,
    forms dz and the two GEMMs per block, accumulates dw in fp32 and the dxn rows, then runs the unchanged
    fp32 RMSNorm backward. logits, dz and dxn are row-local, so only the fp32 summation order of dw and of the
    loss scalar (block sums / N instead of one mean) changes."""

    @staticmethod
    def forward(ctx, x, weight, targets):
        xn, wT = _compiled("head_prep", _head_prep)(x, weight)
        t32 = targets.reshape(-1).to(torch.int32)
        rows = xn.shape[0]
        blk = _head_row_block(rows)
        ctx.row_block = blk
        if blk == 0:
            logits, lse = head_ce_fwd[2](xn, wT, LOGIT_SOFTCAP)
            ctx.save_for_backward(logits, t32, lse, x, weight)
            return _compiled("head_loss", _head_loss)(logits, lse, t32)
        loss_sum, lse_parts = None, []
        for r0 in range(0, rows, blk):
            logits_b, lse_b = head_ce_fwd[2](_head_rows(xn, r0, r0 + blk), wT, LOGIT_SOFTCAP)
            part = _compiled("head_loss_sum", _head_loss_sum)(logits_b, lse_b, t32[r0:r0 + blk])
            del logits_b
            loss_sum = part if loss_sum is None else loss_sum + part
            lse_parts.append(lse_b)
        ctx.save_for_backward(t32, torch.cat(lse_parts), x, weight)
        return loss_sum / rows

    @staticmethod
    def backward(ctx, gout):
        blk = ctx.row_block
        if blk == 0:
            logits, t32, lse, x, weight = ctx.saved_tensors
            gscale = (gout.float() / logits.shape[0]).reshape(1)
            dz = softcap_ce_bwd3[2](logits, t32, lse, gscale, LOGIT_SOFTCAP, chunk=2048)
            dx, dw = _compiled("head_bwd", _head_bwd)(dz, x, weight)
            return dx, dw, None
        t32, lse, x, weight = ctx.saved_tensors
        rows = t32.shape[0]
        xn, wT = _compiled("head_prep", _head_prep)(x, weight)
        gscale = (gout.float() / rows).reshape(1)
        dxn_parts, dw = [], None
        for r0 in range(0, rows, blk):
            xn_b = _head_rows(xn, r0, r0 + blk)
            logits_b, _ = head_ce_fwd[2](xn_b, wT, LOGIT_SOFTCAP)
            dz_b = softcap_ce_bwd3[2](logits_b, _head_rows(t32, r0, r0 + blk), _head_rows(lse, r0, r0 + blk),
                                      gscale, LOGIT_SOFTCAP, chunk=2048)
            del logits_b
            dxn_b, dw_b = _compiled("head_gemms", _head_gemms)(dz_b, xn_b, weight)
            del dz_b
            dw = dw_b if dw is None else dw + dw_b
            dxn_parts.append(dxn_b)
        del xn, wT
        dx = _compiled("head_norm_bwd", _head_norm_bwd)(torch.cat(dxn_parts), x)
        return dx, dw, None
'''

HEAD_OLD = '''class _HeadCE(torch.autograd.Function):
    """mean softcapped CE of lm_head(norm(x)): fused NKI GEMM + log-sum-exp forward."""

    @staticmethod
    def forward(ctx, x, weight, targets):
        xn, wT = _compiled("head_prep", _head_prep)(x, weight)
        logits, lse = head_ce_fwd[2](xn, wT, LOGIT_SOFTCAP)
        t32 = targets.reshape(-1).to(torch.int32)
        ctx.save_for_backward(logits, t32, lse, x, weight)
        return _compiled("head_loss", _head_loss)(logits, lse, t32)

    @staticmethod
    def backward(ctx, gout):
        logits, t32, lse, x, weight = ctx.saved_tensors
        gscale = (gout.float() / logits.shape[0]).reshape(1)
        dz = softcap_ce_bwd3[2](logits, t32, lse, gscale, LOGIT_SOFTCAP, chunk=2048)
        dx, dw = _compiled("head_bwd", _head_bwd)(dz, x, weight)
        return dx, dw, None
'''

FP8_OLD = '''@torch.no_grad()
def refresh_fp8_preps(blocks) -> None:
    """Recompute the cached FP8 weight copies/scales for the current weights."""
    if _COMPILED_FP8_PREP_ALL is None:
        return
    qkv = [b.attn.c_qkv.weight for b in blocks]
    fc = [b.mlp.c_fc.weight for b in blocks]
    proj = [b.mlp.c_proj.weight for b in blocks]
    attn_proj = [b.attn.c_proj.weight for b in blocks]
    lin, mlp, attn_bf16 = _COMPILED_FP8_PREP_ALL(qkv, fc, proj, attn_proj)
    _FP8_PREP_CACHE.clear()
    for w, out in zip(attn_proj, attn_bf16):
        _FP8_PREP_CACHE[id(w)] = out
    for w, out in zip(qkv, lin):
        _FP8_PREP_CACHE[id(w)] = out
    for w, out in zip(fc, mlp):
        _FP8_PREP_CACHE[id(w)] = out


class _Fp8Mlp(torch.autograd.Function):
    """resid + MLP(x) with the NKI FP8 forward; x, resid [N, C] bf16, weights fp32 masters."""

    @staticmethod
    def forward(ctx, x, resid, w1, w2):
        cached = _FP8_PREP_CACHE.get(id(w1))
        w1b, w2b, sc = cached if cached is not None else _COMPILED_FP8_PREP(w1, w2)
        if MLP_RECOMPUTE_HIDDEN:
            y = mlp8_fwd_y[2](x, resid, w1b, w2b, sc)
            ctx.save_for_backward(x, w1b, w2b, sc)
        else:
            y, r = mlp8_fwd[2](x, resid, w1b, w2b, sc)
            ctx.save_for_backward(x, r, w1b, w2b, sc)
        return y

    @staticmethod
    def backward(ctx, dy):
        if MLP_RECOMPUTE_HIDDEN:
            x, w1b, w2b, sc = ctx.saved_tensors
            r = mlp8_hidden[2](x, w1b, sc)
        else:
            x, r, w1b, w2b, sc = ctx.saved_tensors
        g = dy.contiguous()
        dx, dh = mlp8_bwd_lean[2](g, r, w1b, w2b, sc)
        dw1, dw2 = _COMPILED_FP8_BWD(g, x, r, dh)
        return dx, dy, dw1, dw2
'''

FP8_NEW = '''@torch.no_grad()
def refresh_fp8_preps(blocks) -> None:
    """Recompute the cached FP8 weight copies/scales for the current weights."""
    if _COMPILED_FP8_PREP_ALL is None:
        return
    _fp8_prep_register(blocks)
    qkv = [b.attn.c_qkv.weight for b in blocks]
    fc = [b.mlp.c_fc.weight for b in blocks]
    proj = [b.mlp.c_proj.weight for b in blocks]
    attn_proj = [b.attn.c_proj.weight for b in blocks]
    lin, mlp, attn_bf16 = _COMPILED_FP8_PREP_ALL(qkv, fc, proj, attn_proj)
    _FP8_PREP_CACHE.clear()
    for w, out in zip(attn_proj, attn_bf16):
        _FP8_PREP_CACHE[id(w)] = out
    for w, out in zip(qkv, lin):
        _FP8_PREP_CACHE[id(w)] = out
    for w, out in zip(fc, mlp):
        _FP8_PREP_CACHE[id(w)] = out


# 86 (lever v-a): the weight-copy cache regrouped into the backward. refresh_fp8_preps registers the blocks,
# GPT.forward clears the cache after the block loop (before the head), and the first backward Function of a
# layer whose entry is missing rebuilds its group of ceil(L / FP8_PREP_GROUPS) layers (the backward walks the
# layers in reverse, so the previously resident group is finished and dropped). The group build is the same
# `_fp8_prep_all` arithmetic as the all-layers refresh on a subset (bf16 casts and amax are order-independent).
_FP8_PREP_LAYERS: dict = {}       # id(parameter) -> layer index
_FP8_PREP_BLOCKS: list = []


def _fp8_prep_regroup() -> bool:
    return FP8_PREP_GROUPS > 1


def _fp8_prep_register(blocks) -> None:
    _FP8_PREP_BLOCKS[:] = list(blocks)
    _FP8_PREP_LAYERS.clear()
    for i, b in enumerate(blocks):
        for w in (b.attn.c_qkv.weight, b.mlp.c_fc.weight, b.attn.c_proj.weight):
            _FP8_PREP_LAYERS[id(w)] = i


def _fp8_prep_group_layers(layer: int) -> list:
    """Layer indices of the group holding `layer`: ceil(L / FP8_PREP_GROUPS) consecutive layers."""
    n = len(_FP8_PREP_BLOCKS)
    size = -(-n // max(1, FP8_PREP_GROUPS))
    first = (layer // size) * size
    return list(range(first, min(n, first + size)))


@torch.no_grad()
def _fp8_prep_build_group(layers) -> None:
    """Replace the cache by the weight copies of `layers` (one launch; refresh_fp8_preps' arithmetic)."""
    blocks = [_FP8_PREP_BLOCKS[i] for i in layers]
    qkv = [b.attn.c_qkv.weight for b in blocks]
    fc = [b.mlp.c_fc.weight for b in blocks]
    proj = [b.mlp.c_proj.weight for b in blocks]
    attn_proj = [b.attn.c_proj.weight for b in blocks]
    fn = (_compiled(f"fp8_prep_group{len(blocks)}", _fp8_prep_all) if qkv[0].device.type == "neuron"
          else _fp8_prep_all)
    lin, mlp, attn_bf16 = fn(qkv, fc, proj, attn_proj)
    _FP8_PREP_CACHE.clear()
    for ws, outs in ((attn_proj, attn_bf16), (qkv, lin), (fc, mlp)):
        for w, out in zip(ws, outs):
            _FP8_PREP_CACHE[id(w)] = out


def _fp8_prep_entry(w):
    """Cached weight copies of parameter `w` for a backward; rebuilds w's layer group when the entry is missing.
    None when no cache can be built (the callers then prep the single layer as the forward would)."""
    out = _FP8_PREP_CACHE.get(id(w))
    if out is None and _fp8_prep_regroup() and id(w) in _FP8_PREP_LAYERS:
        _fp8_prep_build_group(_fp8_prep_group_layers(_FP8_PREP_LAYERS[id(w)]))
        out = _FP8_PREP_CACHE.get(id(w))
    return out


class _Fp8Mlp(torch.autograd.Function):
    """resid + MLP(x) with the NKI FP8 forward; x, resid [N, C] bf16, weights fp32 masters.

    86: with NORM_RECOMPUTE (`rstd` given) the normed input x = bf16(resid * rstd) is not saved; the backward
    materialises it from (resid, rstd), which _AddNorm saves anyway. With FP8_PREP_GROUPS > 1 the fp32 c_fc
    parameter is saved instead of the weight copies, which the backward fetches from the regrouped cache."""

    @staticmethod
    def forward(ctx, x, resid, w1, w2, rstd=None):
        cached = _FP8_PREP_CACHE.get(id(w1))
        w1b, w2b, sc = cached if cached is not None else _COMPILED_FP8_PREP(w1, w2)
        ctx.recompute = rstd is not None
        ctx.regroup = _fp8_prep_regroup()
        normed = (resid, rstd) if ctx.recompute else (x,)
        prep = (w1, w2) if ctx.regroup else (w1b, w2b, sc)
        if MLP_RECOMPUTE_HIDDEN:
            y = mlp8_fwd_y[2](x, resid, w1b, w2b, sc)
            ctx.save_for_backward(*normed, *prep)
        else:
            y, r = mlp8_fwd[2](x, resid, w1b, w2b, sc)
            ctx.save_for_backward(*normed, r, *prep)
        return y

    @staticmethod
    def backward(ctx, dy):
        saved = list(ctx.saved_tensors)
        if ctx.recompute:
            resid, rstd = saved[0], saved[1]
            x = _compiled("norm_apply", _norm_apply)(resid, rstd) if resid.device.type == "neuron" else _norm_apply(resid, rstd)
            del saved[:2]
        else:
            x = saved.pop(0)
        r = None if MLP_RECOMPUTE_HIDDEN else saved.pop(0)
        if ctx.regroup:
            w1, w2 = saved
            prep = _fp8_prep_entry(w1)
            w1b, w2b, sc = prep if prep is not None else _COMPILED_FP8_PREP(w1, w2)
        else:
            w1b, w2b, sc = saved
        if r is None:
            r = mlp8_hidden[2](x, w1b, sc)
        g = dy.contiguous()
        dx, dh = mlp8_bwd_lean[2](g, r, w1b, w2b, sc)
        dw1, dw2 = _COMPILED_FP8_BWD(g, x, r, dh)
        return dx, dy, dw1, dw2, None
'''

PROJ_QKV_OLD = '''class _ProjPM(torch.autograd.Function):
    """Head-merge + out-projection from the PM attention output, as one NKI kernel each way."""

    @staticmethod
    def forward(ctx, y, weight):
        wb = _FP8_PREP_CACHE.get(id(weight))
        if wb is None:
            wb = weight.to(torch.bfloat16)
        ctx.save_for_backward(y, wb)
        return proj_pm_fwd[2](y, wb)

    @staticmethod
    def backward(ctx, dout):
        y, wb = ctx.saved_tensors
        dy_pm, dw = proj_pm_bwd[2](dout.reshape(-1, dout.shape[-1]).contiguous(), y, wb)
        return dy_pm, dw


class _Fp8QkvRopePM(torch.autograd.Function):
    """_Fp8QkvRope with PM outputs (q, k, v are PM [B, H, T, D] tensors)."""

    @staticmethod
    def forward(ctx, x, w, ve, lam, cos2d, sin2d):
        cached = _FP8_PREP_CACHE.get(id(w))
        wb, sc = cached if cached is not None else _COMPILED_LIN8_PREP(w)
        lam32 = lam.detach().float().contiguous() if lam is not None else None
        q, k, v, rstd = lin8rope_fwd_pm[2](x, wb, sc, cos2d, sin2d, ve, lam32)
        ctx.has_ve = ve is not None
        ctx.save_for_backward(x, wb, sc, *((ve, lam32) if ve is not None else ()), q, k, rstd, cos2d, sin2d)
        return q, k, v

    @staticmethod
    def backward(ctx, dq, dk, dv):
        saved = ctx.saved_tensors
        if ctx.has_ve:
            x, wb, sc, ve, lam32, q, k, rstd, cos2d, sin2d = saved
        else:
            x, wb, sc, q, k, rstd, cos2d, sin2d = saved
        g = ropenorm_bwd2_pm[2](dq.contiguous(), dk.contiguous(), dv.contiguous(), q, k, cos2d, sin2d, rstd)
        if ctx.has_ve:
            dx = lin8ve_bwd_v[2](g, wb, sc, lam32)
            dw, dve, dlam = _COMPILED_VEQKV_WGRAD(g, x, ve, lam32, wb)
            return dx, dw, dve, dlam, None, None
        return lin8_bwd_v[2](g, wb, sc), _COMPILED_LIN8_BWD(g, x), None, None, None, None
'''

PROJ_QKV_NEW = '''def _fp8_lin_bwd_n(dy, r, rstd):
    """`_fp8_lin_bwd` on the recomputed normed input bf16(r * rstd) (86, lever iii): one graph."""
    return (dy.t() @ _norm_apply(r, rstd)).float()


def _ve_qkv_wgrad_n(dy, r, rstd, ve, lam, wb):
    """`_ve_qkv_wgrad` on the recomputed normed input bf16(r * rstd) (86, lever iii): one graph."""
    return _ve_qkv_wgrad(dy, _norm_apply(r, rstd), ve, lam, wb)


_COMPILED_LIN8_BWD_N = None
_COMPILED_VEQKV_WGRAD_N = None


class _ProjPM(torch.autograd.Function):
    """Head-merge + out-projection from the PM attention output, as one NKI kernel each way.

    86: with FP8_PREP_GROUPS > 1 the fp32 weight is saved instead of its bf16 copy (regrouped cache)."""

    @staticmethod
    def forward(ctx, y, weight):
        wb = _FP8_PREP_CACHE.get(id(weight))
        if wb is None:
            wb = weight.to(torch.bfloat16)
        ctx.regroup = _fp8_prep_regroup()
        ctx.save_for_backward(y, weight if ctx.regroup else wb)
        return proj_pm_fwd[2](y, wb)

    @staticmethod
    def backward(ctx, dout):
        y, wb = ctx.saved_tensors
        if ctx.regroup:
            weight = wb
            wb = _fp8_prep_entry(weight)
            if wb is None:
                wb = weight.to(torch.bfloat16)
        dy_pm, dw = proj_pm_bwd[2](dout.reshape(-1, dout.shape[-1]).contiguous(), y, wb)
        return dy_pm, dw


class _Fp8QkvRopePM(torch.autograd.Function):
    """_Fp8QkvRope with PM outputs (q, k, v are PM [B, H, T, D] tensors).

    86: with NORM_RECOMPUTE (`r`, `rstd` given) the normed input x = bf16(r * rstd) is not saved; the weight
    gradient recomputes it from (r, rstd), which _MixNorm saves anyway. With FP8_PREP_GROUPS > 1 the fp32
    parameter is saved instead of its weight copies, which the backward fetches from the regrouped cache."""

    @staticmethod
    def forward(ctx, x, w, ve, lam, cos2d, sin2d, r=None, rstd=None):
        cached = _FP8_PREP_CACHE.get(id(w))
        wb, sc = cached if cached is not None else _COMPILED_LIN8_PREP(w)
        lam32 = lam.detach().float().contiguous() if lam is not None else None
        q, k, v, rstd_qk = lin8rope_fwd_pm[2](x, wb, sc, cos2d, sin2d, ve, lam32)
        ctx.has_ve = ve is not None
        ctx.recompute = rstd is not None
        ctx.regroup = _fp8_prep_regroup()
        ctx.save_for_backward(*((r, rstd) if ctx.recompute else (x,)), *((w,) if ctx.regroup else (wb, sc)),
                              *((ve, lam32) if ve is not None else ()), q, k, rstd_qk, cos2d, sin2d)
        return q, k, v

    @staticmethod
    def backward(ctx, dq, dk, dv):
        saved = list(ctx.saved_tensors)
        normed = tuple(saved[:2]) if ctx.recompute else tuple(saved[:1])
        del saved[:len(normed)]
        if ctx.regroup:
            w = saved.pop(0)
            prep = _fp8_prep_entry(w)
            wb, sc = prep if prep is not None else _COMPILED_LIN8_PREP(w)
        else:
            wb, sc = saved.pop(0), saved.pop(0)
        if ctx.has_ve:
            ve, lam32, q, k, rstd_qk, cos2d, sin2d = saved
        else:
            q, k, rstd_qk, cos2d, sin2d = saved
        g = ropenorm_bwd2_pm[2](dq.contiguous(), dk.contiguous(), dv.contiguous(), q, k, cos2d, sin2d, rstd_qk)
        if ctx.has_ve:
            dx = lin8ve_bwd_v[2](g, wb, sc, lam32)
            if ctx.recompute:
                dw, dve, dlam = _COMPILED_VEQKV_WGRAD_N(g, *normed, ve, lam32, wb)
            else:
                dw, dve, dlam = _COMPILED_VEQKV_WGRAD(g, *normed, ve, lam32, wb)
            return dx, dw, dve, dlam, None, None, None, None
        dw = _COMPILED_LIN8_BWD_N(g, *normed) if ctx.recompute else _COMPILED_LIN8_BWD(g, *normed)
        return lin8_bwd_v[2](g, wb, sc), dw, None, None, None, None, None, None
'''

ATTN_OLD = '''class _FastAttentionPM(torch.autograd.Function):
    """_FastAttention on PM q, k, v; returns PM o."""

    @staticmethod
    def forward(ctx, q, k, v, scale):
        b, h, s, d = q.shape
        assert scale * d <= 60.0, f"logit bound {scale * d} too large for max-free softmax"
        q3, k3, v3 = (t.contiguous().view(b * h, s, d) for t in (q, k, v))
        o, lse, qT, kT, vT = fa_attn_fwd_pm[2](q3, k3, v3, scale)
        ctx.scale = scale
        ctx.save_for_backward(q3, k3, v3, o, lse, qT, kT, vT)
        return o.view(b, h, s, d)

    @staticmethod
    def backward(ctx, dout):
        q3, k3, v3, o, lse, qT, kT, vT = ctx.saved_tensors
        b, h, s, d = dout.shape
        dq, dk, dv = (fa_attn_bwd_pm2 if ATTN_BWD_PSUM else fa_attn_bwd_pm)[2](q3, k3, v3, o, dout.contiguous().view(b * h, s, d), lse, ctx.scale, qT, kT, vT)
        return dq.view(b, h, s, d), dk.view(b, h, s, d), dv.view(b, h, s, d), None
'''

ATTN_NEW = '''class _FastAttentionPM(torch.autograd.Function):
    """_FastAttention on PM q, k, v; returns PM o.

    86 (lever ii-a): with DROP_DEAD_V the forward no longer saves v3 -- fa_attn_bwd_pm2 / fa_attn_bwd_pm never
    read their v argument (they load the saved V^T) -- and the backward passes None (ATTN_BWD_V_ARG "none") or
    the equally unread k3 ("k3") in its place."""

    @staticmethod
    def forward(ctx, q, k, v, scale):
        b, h, s, d = q.shape
        assert scale * d <= 60.0, f"logit bound {scale * d} too large for max-free softmax"
        q3, k3, v3 = (t.contiguous().view(b * h, s, d) for t in (q, k, v))
        o, lse, qT, kT, vT = fa_attn_fwd_pm[2](q3, k3, v3, scale)
        ctx.scale = scale
        ctx.drop_v = DROP_DEAD_V
        if ctx.drop_v:
            ctx.save_for_backward(q3, k3, o, lse, qT, kT, vT)
        else:
            ctx.save_for_backward(q3, k3, v3, o, lse, qT, kT, vT)
        return o.view(b, h, s, d)

    @staticmethod
    def backward(ctx, dout):
        if ctx.drop_v:
            q3, k3, o, lse, qT, kT, vT = ctx.saved_tensors
            v3 = None if ATTN_BWD_V_ARG == "none" else k3
        else:
            q3, k3, v3, o, lse, qT, kT, vT = ctx.saved_tensors
        b, h, s, d = dout.shape
        dq, dk, dv = (fa_attn_bwd_pm2 if ATTN_BWD_PSUM else fa_attn_bwd_pm)[2](q3, k3, v3, o, dout.contiguous().view(b * h, s, d), lse, ctx.scale, qT, kT, vT)
        return dq.view(b, h, s, d), dk.view(b, h, s, d), dv.view(b, h, s, d), None
'''

GLUE_OLD = '''        r, h = _MixNorm.apply(x.view(flat), x0.view(flat),
                              None if skip is None else skip.view(flat), scale)
        a = self.attn(h.view(b, t, c), cos, sin, ve)
        r2, h2 = _AddNorm.apply(r, a.view(flat))
        if self.mlp.use_fp8:
            return _Fp8Mlp.apply(h2, r2, self.mlp.c_fc.weight, self.mlp.c_proj.weight).view(b, t, c)
'''

GLUE_NEW = '''        r, h, rstd = _MixNorm.apply(x.view(flat), x0.view(flat),
                                    None if skip is None else skip.view(flat), scale)
        # 86 (lever iii): the FP8 Functions recompute h / h2 from (r, rstd) / (r2, rstd2) in their backward.
        a = self.attn(h.view(b, t, c), cos, sin, ve, normed_from=(r, rstd) if NORM_RECOMPUTE else None)
        r2, h2, rstd2 = _AddNorm.apply(r, a.view(flat))
        if self.mlp.use_fp8:
            return _Fp8Mlp.apply(h2, r2, self.mlp.c_fc.weight, self.mlp.c_proj.weight,
                                 rstd2 if NORM_RECOMPUTE else None).view(b, t, c)
'''

MUON_PLAN = '''def _muon_plan_mixed(units, world: int):
    """Owner chunks of four smallest-unit slots with mixed unit shapes (86, lever iv).

    `units` is _setup_muon's (group, param, split, unit) list. Every Muon unit stays whole on one owner, a
    parameter's units stay consecutive in the flat buffer (a split parameter may cross one chunk boundary at a
    unit boundary, so `param.data` / `param.grad` remain single views) and all chunks are uniform: [big | single]
    pairs, then triples [big | t.q] [t.k t.v t'.q t'.k] [t'.v | big] for the split-3 parameters, then a
    homogeneous tail of leftovers (only it may be padded). Returns (chunk_elems, chunks) with
    chunks = [[(group, param, slot_offset, k_units, unit), ...]], or None when the unit mix is not the expected
    one, the chunk is not four slots or more chunks than ranks would be needed (the caller then keeps the
    homogeneous plan)."""
    slot = min(u[0] * u[1] for _, _, _, u in units)
    big = [(g, p, u) for g, p, s, u in units if s == 1 and u[0] * u[1] == 3 * slot]
    tri = [(g, p, u) for g, p, s, u in units if s == 3 and u[0] * u[1] == slot]
    single = [(g, p, u) for g, p, s, u in units if s == 1 and u[0] * u[1] == slot]
    if len(big) + len(tri) + len(single) != len(units):
        return None
    total_slots = 3 * len(big) + 3 * len(tri) + len(single)
    chunk_slots = max(3, -(-total_slots // world))
    if chunk_slots != 4:
        return None
    chunks = []
    while big and single:
        gb, p, u = big.pop(0)
        gs, q, v = single.pop(0)
        chunks.append([(gb, p, 0, 1, u), (gs, q, 3, 1, v)])
    while len(big) >= 2 and len(tri) >= 2:
        gb1, b1, u1 = big.pop(0)
        gb2, b2, u2 = big.pop(0)
        gt1, t1, v1 = tri.pop(0)
        gt2, t2, v2 = tri.pop(0)
        chunks.append([(gb1, b1, 0, 1, u1), (gt1, t1, 3, 1, v1)])     # t1 unit 0; units 1, 2 follow in the next chunk
        chunks.append([(gt1, t1, 0, 2, v1), (gt2, t2, 2, 2, v2)])     # t1 units 1, 2; t2 units 0, 1
        chunks.append([(gt2, t2, 0, 1, v2), (gb2, b2, 1, 1, u2)])     # t2 unit 2; b2
    for g, p, u in big:
        chunks.append([(g, p, 0, 1, u)])
    for g, p, u in tri:
        chunks.append([(g, p, 0, 3, u)])
    while single:
        members, off = [], 0
        while single and off < chunk_slots:
            g, q, v = single.pop(0)
            members.append((g, q, off, 1, v))
            off += 1
        chunks.append(members)
    if len(chunks) > world:
        return None
    return slot * chunk_slots, chunks


def _muon_chunk_types(chunks) -> dict:
    """Histogram of the chunk compositions ((unit, k_units), ...) for the plan log line."""
    types: dict = {}
    for members in chunks:
        key = str(tuple((unit, k) for _, _, _, k, unit in members))
        types[key] = types.get(key, 0) + 1
    return types


class PackedAnvilAdamW(torch.optim.Optimizer):
'''

MUON_SETUP_OLD = '''            if len(chunks) <= world:
                break
        n = len(chunks)
'''

MUON_SETUP_NEW = '''            if len(chunks) <= world:
                break
        if MUON_MIXED_PLAN and multiple > 1:
            # 86 (lever iv): whole parameters need a doubled chunk here; mixed-unit four-slot chunks fit instead.
            mixed = _muon_plan_mixed(units, world)
            if mixed is not None:
                self._setup_muon_mixed(units, *mixed)
                return
        n = len(chunks)
'''

MUON_MIXED_METHOD = '''    @torch.no_grad()
    def _setup_muon_mixed(self, units, chunk, chunks):
        """86 (lever iv): the mixed-unit plan of `_muon_plan_mixed`: flat live / gradient buffers at the plan's
        slot offsets, a flat fp32 master per owner and per-segment velocity / second moments."""
        world, rank = self.world, self.rank
        n = len(chunks)
        slot = min(u[0] * u[1] for _, _, _, u in units)
        p0 = units[0][1]
        offsets: dict = {}        # id(param) -> [first flat element, end)
        order = []
        for index, members in enumerate(chunks):
            for _, param, off, k, unit in members:
                start = index * chunk + off * slot
                end = start + k * unit[0] * unit[1]
                if id(param) in offsets:
                    if offsets[id(param)][1] != start:
                        raise ValueError("split Muon parameter is not contiguous in the mixed plan")
                    offsets[id(param)][1] = end
                else:
                    offsets[id(param)] = [start, end]
                    order.append(param)
        for param in order:
            a, b = offsets[id(param)]
            if b - a != param.numel():
                raise ValueError("Muon parameter not fully placed by the mixed plan")
        live = torch.zeros(n * chunk, dtype=p0.dtype, device=p0.device)
        for param in order:
            a, b = offsets[id(param)]
            live[a:b].copy_(param.reshape(-1))
            param.data = live[a:b].view_as(param)
        grads_buf = torch.zeros(world * chunk, dtype=MUON_GRAD_DTYPE, device=p0.device)
        views = [(param, grads_buf[offsets[id(param)][0]:offsets[id(param)][1]].view_as(param)) for param in order]
        tail_used = sum(k * unit[0] * unit[1] for _, _, _, k, unit in chunks[-1])
        state = {"chunk": chunk, "count": n, "live": live, "order": order,
                 "grads_buf": grads_buf, "grad_views": views,
                 "tail_pad": chunk - tail_used,
                 "grad": torch.zeros(chunk, dtype=MUON_GRAD_DTYPE, device=p0.device),
                 "gathered": grads_buf.view(COMM_DTYPE)[: world * chunk],
                 "idle_out": torch.zeros(chunk, dtype=COMM_DTYPE, device=p0.device),
                 "lr": torch.zeros(4, dtype=torch.float32, device=p0.device),
                 "lr_host": torch.zeros(4, dtype=torch.float32),
                 "neuron": p0.device.type == "neuron"}
        if rank < n:
            members = chunks[rank]
            segments = []
            for _, _, off, k, unit in members:
                a = off * slot
                b = a + k * unit[0] * unit[1]
                cols = (unit[0], 1) if unit[0] >= unit[1] else (1, unit[1])
                segments.append((a, b, k, unit,
                                 torch.zeros(2, k, *unit, dtype=p0.dtype, device=p0.device),
                                 torch.zeros(k, *cols, dtype=torch.float32, device=p0.device)))
            state.update(master=live[rank * chunk:(rank + 1) * chunk].clone(), segments=segments,
                         group=members[0][0])
        self._muon = state
        print0(f"packed muon: {len(order)} matrices in {n} chunks of {chunk} elements over {world} ranks; "
               f"mixed units of {slot} elements, {chunk // slot} slots per chunk, {world - n} idle ranks, "
               f"tail pad {state['tail_pad']}, chunk types {_muon_chunk_types(chunks)}")

    # -- ZeRO-1 tables -----------------------------------------------------
'''

OWNER_SEG = '''    return w.reshape(-1).to(COMM_DTYPE)


def _anvil_seg_core(g, w, velocity, second, lr, rails):
    """Anvil update of one unit-shaped segment of a mixed owner chunk (86, lever iv); `w` is a view of the flat
    master, updated in place. The COMM_DTYPE cast of the whole chunk happens once after all segments."""
    _anvil_tensor_core(g.float(), w, velocity, second, lr, rails)


def _muon_owner_step_mixed(mu):
    """Owner update of a mixed-unit chunk: one Anvil core call per segment (per-unit arithmetic, so the result
    is bitwise that of the homogeneous plan); returns the chunk in COMM_DTYPE."""
    grad, master = mu["grad"], mu["master"]
    for a, b, k, unit, velocity, second in mu["segments"]:
        core = (_compiled(f"anvil_owner_{k}x{unit[0]}x{unit[1]}", _anvil_seg_core) if mu["neuron"]
                else _anvil_seg_core)
        core(grad[a:b].view(k, *unit), master[a:b].view(k, *unit), velocity, second, mu["lr"][0], mu["lr"][1:])
    return master.to(COMM_DTYPE)
'''

STEP_OLD = '''            if "master" in mu:
                core = _compiled("anvil_owner", _anvil_owner_core) if mu["neuron"] else _anvil_owner_core
'''

STEP_NEW = '''            if "segments" in mu:
                out = _muon_owner_step_mixed(mu)
            elif "master" in mu:
                core = _compiled("anvil_owner", _anvil_owner_core) if mu["neuron"] else _anvil_owner_core
'''

INSTALL_OLD = '''        _COMPILED_VEQKV_WGRAD = torch.compile(_ve_qkv_wgrad, backend="neuron", dynamic=False)
'''

INSTALL_NEW = '''        _COMPILED_VEQKV_WGRAD = torch.compile(_ve_qkv_wgrad, backend="neuron", dynamic=False)
        global _COMPILED_LIN8_BWD_N, _COMPILED_VEQKV_WGRAD_N
        _COMPILED_LIN8_BWD_N = torch.compile(_fp8_lin_bwd_n, backend="neuron", dynamic=False)
        _COMPILED_VEQKV_WGRAD_N = torch.compile(_ve_qkv_wgrad_n, backend="neuron", dynamic=False)
'''

PROBE = '''def _selfcheck_line(name: str, **fields) -> None:
    print("selfcheck " + name + ": " + " ".join(f"{k}={v}" for k, v in fields.items()), flush=True)


def _startup_self_checks(model, device, rank: int, rows: int) -> None:
    """86: one-shot exactness checks of the memory levers on rank 0 before update 0.

    Each check prints one line with its max |diff| / mismatch count and never raises: a failure is printed and
    training proceeds. Device only; one layer / one row block each. Two launch uncertainties the design could
    not settle on CPU are settled here and the module switch is flipped to the working fallback if needed:
    None for the dead attention `v` argument and row-block views with a storage offset for the head kernels."""
    global ATTN_BWD_V_ARG, HEAD_BLOCK_VIEWS, HEAD_ROW_BLOCK
    if not (STARTUP_SELF_CHECKS and device.type == "neuron" and rank == 0 and model.use_nki_glue):
        return
    gen = torch.Generator().manual_seed(86)
    c = model.config.n_embd

    def rnd(*shape, scale=1.0):
        return (torch.randn(*shape, generator=gen) * scale).to(torch.bfloat16).to(device)

    def mismatches(a, b) -> int:
        return int((a != b).sum().item())

    # (i) chunked head: the unblocked head vs the row-blocked one on the training row count of synthetic tokens
    # (the real head call, 4 row blocks) and the real head weight: dx bitwise expected; dw and the loss differ by
    # fp32 summation order only. The unblocked path compiles at the parent's shapes, the blocked one at training's.
    blk = HEAD_ROW_BLOCK
    try:
        if blk > 0 and HEAD_FUSED:
            n = rows if rows % blk == 0 and rows >= 2 * blk else 2 * blk
            x = rnd(n, c, scale=3.0)
            t32 = torch.randint(0, model.config.vocab_size, (n,), generator=gen, dtype=torch.int32).to(device)
            outs = []
            for mode in (0, blk):
                HEAD_ROW_BLOCK = mode
                try:
                    xi = x.clone().requires_grad_(True)
                    wi = model.lm_head.weight.detach().clone().requires_grad_(True)
                    loss = _HeadCE.apply(xi, wi, t32)
                    loss.backward()
                except Exception as exc:
                    if mode and HEAD_BLOCK_VIEWS:
                        HEAD_BLOCK_VIEWS = False
                        _selfcheck_line("head_chunked", note="row-block views rejected, HEAD_BLOCK_VIEWS=False",
                                        error=repr(exc)[:160])
                        xi = x.clone().requires_grad_(True)
                        wi = model.lm_head.weight.detach().clone().requires_grad_(True)
                        loss = _HeadCE.apply(xi, wi, t32)
                        loss.backward()
                    else:
                        raise
                finally:
                    HEAD_ROW_BLOCK = blk
                outs.append((float(loss.detach().float().item()), xi.grad, wi.grad))
                del xi, wi, loss
            (l0, dx0, dw0), (l1, dx1, dw1) = outs
            _selfcheck_line("head_chunked", rows=n, row_block=blk, views=HEAD_BLOCK_VIEWS,
                            dx_bitwise=bool(torch.equal(dx0, dx1)),
                            dx_max_abs_diff=(dx0.float() - dx1.float()).abs().max().item(),
                            dw_max_rel_diff=((dw0 - dw1).abs().max() / dw0.abs().max().clamp_min(1e-30)).item(),
                            dw_mismatches=mismatches(dw0, dw1), loss_abs_diff=abs(l0 - l1), loss_old=l0, loss_new=l1)
            del outs, x, t32, dx0, dx1, dw0, dw1
        else:
            _selfcheck_line("head_chunked", skipped=True, row_block=blk, head_fused=HEAD_FUSED)
    except Exception as exc:
        HEAD_ROW_BLOCK = blk
        _selfcheck_line("head_chunked", failed=repr(exc)[:200])

    # (ii-a) attention backward with v=None / v=k3 against v=v3 on one layer's shapes (bitwise expected).
    try:
        with torch.no_grad():
            heads = model.config.n_head
            d = c // heads
            bh = (rows // SEQ_LEN) * heads
            scale = QK_SOFTMAX_GAIN / math.sqrt(d)
            q3 = F.rms_norm(torch.randn(bh, SEQ_LEN, d, generator=gen), (d,)).to(torch.bfloat16).to(device)
            k3 = F.rms_norm(torch.randn(bh, SEQ_LEN, d, generator=gen), (d,)).to(torch.bfloat16).to(device)
            v3 = rnd(bh, SEQ_LEN, d)
            dy = rnd(bh, SEQ_LEN, d, scale=0.1)
            o, lse, qT, kT, vT = fa_attn_fwd_pm[2](q3, k3, v3, scale)
            bwd = (fa_attn_bwd_pm2 if ATTN_BWD_PSUM else fa_attn_bwd_pm)[2]
            ref = bwd(q3, k3, v3, o, dy, lse, scale, qT, kT, vT)
            result = {}
            for name, arg in (("none", None), ("k3", k3)):
                try:
                    out = bwd(q3, k3, arg, o, dy, lse, scale, qT, kT, vT)
                    result[name] = sum(mismatches(a, b) for a, b in zip(ref, out))
                    del out
                except Exception as exc:
                    result[name] = "error:" + repr(exc)[:120]
            if DROP_DEAD_V and isinstance(result.get(ATTN_BWD_V_ARG), str) and result.get("k3") == 0:
                ATTN_BWD_V_ARG = "k3"
                _selfcheck_line("attention_dead_v", note="None rejected by the kernel launcher, ATTN_BWD_V_ARG=k3")
            _selfcheck_line("attention_dead_v", heads=bh, drop_dead_v=DROP_DEAD_V, v_arg=ATTN_BWD_V_ARG,
                            mismatches_v_none=result["none"], mismatches_v_k3=result["k3"])
            del q3, k3, v3, dy, o, lse, qT, kT, vT, ref
    except Exception as exc:
        _selfcheck_line("attention_dead_v", failed=repr(exc)[:200])

    # (iii) _norm_apply(r, rstd) against the glue kernels' h and h2 on one layer's rows (bitwise expected).
    try:
        with torch.no_grad():
            if NORM_RECOMPUTE:
                x, x0, skip, a = rnd(rows, c), rnd(rows, c), rnd(rows, c), rnd(rows, c, scale=0.1)
                s = model.block_scales[0].detach().float().contiguous()
                r, h, rstd = mix_norm_fwd[2](x, x0, skip, s)
                h_re = _compiled("norm_apply", _norm_apply)(r, rstd)
                r2, h2, rstd2 = add_norm_fwd[2](r, a)
                h2_re = _compiled("norm_apply", _norm_apply)(r2, rstd2)
                _selfcheck_line("norm_recompute", rows=rows, h_mismatches=mismatches(h, h_re),
                                h_max_abs_diff=(h.float() - h_re.float()).abs().max().item(),
                                h2_mismatches=mismatches(h2, h2_re),
                                h2_max_abs_diff=(h2.float() - h2_re.float()).abs().max().item())
                del x, x0, skip, a, r, h, rstd, h_re, r2, h2, rstd2, h2_re
            else:
                _selfcheck_line("norm_recompute", skipped=True)
    except Exception as exc:
        _selfcheck_line("norm_recompute", failed=repr(exc)[:200])

    # (v-a) layer 0's regrouped cache entries against the all-layers refresh and the per-layer preps (bitwise).
    try:
        with torch.no_grad():
            if _fp8_prep_regroup() and _COMPILED_FP8_PREP_ALL is not None:
                refresh_fp8_preps(model.blocks)
                b0 = model.blocks[0]
                ws = (b0.attn.c_qkv.weight, b0.mlp.c_fc.weight, b0.attn.c_proj.weight)
                full = [tuple(u.clone() for u in _FP8_PREP_CACHE[id(w)]) if isinstance(_FP8_PREP_CACHE[id(w)], (tuple, list))
                        else _FP8_PREP_CACHE[id(w)].clone() for w in ws]
                _FP8_PREP_CACHE.clear()
                group = [_fp8_prep_entry(w) for w in ws]           # rebuilds layer 0's group
                single = (_COMPILED_LIN8_PREP(ws[0]), _COMPILED_FP8_PREP(ws[1], b0.mlp.c_proj.weight),
                          ws[2].to(torch.bfloat16))

                def count(a, b) -> int:
                    if torch.is_tensor(a):
                        return mismatches(a, b)
                    return sum(mismatches(u, v) for u, v in zip(a, b))

                _selfcheck_line("fp8_prep_regroup", groups=FP8_PREP_GROUPS, group_layers=_fp8_prep_group_layers(0),
                                entries=len(_FP8_PREP_CACHE),
                                group_vs_all_mismatches=sum(count(a, b) for a, b in zip(group, full)),
                                group_vs_single_mismatches=sum(count(a, b) for a, b in zip(group, single)))
                _FP8_PREP_CACHE.clear()
                model.fp8_stale = True
            else:
                _selfcheck_line("fp8_prep_regroup", skipped=True, groups=FP8_PREP_GROUPS)
    except Exception as exc:
        _FP8_PREP_CACHE.clear()
        model.fp8_stale = True
        _selfcheck_line("fp8_prep_regroup", failed=repr(exc)[:200])
    synchronize(device)


class _MemoryTrace:
    """86: per-rank device-memory JSONL for the probe (allocator bytes: allocated / reserved / peak).

    Rows at update 0 after the forward, the backward and the optimizer step, then the running peak at updates
    1, 5, 20 and 100 (the peak statistic is reset after update 0 so compile-time scratch is excluded); at those
    updates every rank joins one small MAX all-reduce and rank 0 prints the maximum over ranks. Every allocator
    call is guarded: a missing API only writes a note. Device only: CPU runs never touch torch.neuron."""

    POINTS = (1, 5, 20, 100)

    def __init__(self, out_dir, rank: int, device, distributed: bool):
        self.rank, self.device, self.distributed = rank, device, distributed
        self.enabled = bool(MEMORY_TRACE) and device.type == "neuron"
        self.api = getattr(torch, "neuron", None)
        self.handle = None
        if not self.enabled:
            return
        try:
            path = Path(out_dir) / f"memory-rank{rank:02d}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            self.handle = path.open("a")
        except Exception as exc:
            print(f"memory trace: rank {rank} cannot open its log: {exc!r}", flush=True)

    def _stats(self) -> dict:
        row: dict = {}
        for key, name in (("allocated", "memory_allocated"), ("reserved", "memory_reserved"),
                          ("peak", "max_memory_allocated")):
            try:
                row[key] = int(getattr(self.api, name)())
            except Exception as exc:
                row[key] = None
                row["note"] = f"{name} unavailable: {exc!r}"[:160]
        return row

    def _write(self, row: dict) -> None:
        if self.handle is None:
            return
        try:
            self.handle.write(json.dumps(row) + "\\n")
            self.handle.flush()
        except Exception:
            pass

    def point(self, step: int, phase: str) -> None:
        if self.enabled and step == 0:
            self._write({"rank": self.rank, "update": step, "phase": phase, "monotonic": time.monotonic(),
                         **self._stats()})

    def after_update(self, step: int) -> None:
        if not self.enabled:
            return
        if step == 0:
            try:
                self.api.reset_peak_memory_stats()
                self._write({"rank": self.rank, "update": 0, "phase": "peak_reset", "monotonic": time.monotonic()})
            except Exception as exc:
                self._write({"rank": self.rank, "update": 0, "phase": "peak_reset",
                             "note": f"reset_peak_memory_stats unavailable: {exc!r}"[:160]})
            return
        if step not in self.POINTS:
            return
        row = self._stats()
        self._write({"rank": self.rank, "update": step, "phase": "running_peak", "monotonic": time.monotonic(), **row})
        try:
            stats = torch.tensor([float(row[k] or 0) / 2**20 for k in ("allocated", "reserved", "peak")],
                                 dtype=torch.float32)
            if self.distributed:
                stats = stats.to(self.device)
                dist.all_reduce(stats, op=dist.ReduceOp.MAX)
                stats = stats.cpu()
            if self.rank == 0:
                alloc, reserved, peak = (v / 1024 for v in stats.tolist())
                print(f"memory: update {step} max over ranks allocated {alloc:.2f} GiB reserved {reserved:.2f} GiB "
                      f"peak {peak:.2f} GiB", flush=True)
        except Exception as exc:
            if self.rank == 0:
                print(f"memory: update {step} max over ranks unavailable: {exc!r}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 baseline")
'''


def source_edits():
    """Return the declared (before, after) edits in parent order."""
    return [
        ("import hashlib\nimport math\n", "import hashlib\nimport json\nimport math\n"),
        ("SEQ_LEN = 1024\nDEPTH = 19\n", "SEQ_LEN = 1024\nDEPTH = 22\n"),
        ("GRAD_ACC_FUSED = True\nUSE_SMEAR = True\n", FLAGS),
        ("def norm(x: torch.Tensor) -> torch.Tensor:\n    return F.rms_norm(x, (x.size(-1),))\n\n\nclass Linear(nn.Linear):\n",
         NORM_APPLY),
        ("    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, ve: torch.Tensor | None = None):\n"
         "        return self.eager_forward(x, cos, sin, ve)\n",
         "    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, ve: torch.Tensor | None = None,\n"
         "                normed_from=None):\n"
         "        return self.eager_forward(x, cos, sin, ve, normed_from)\n"),
        ("    def eager_forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, ve: torch.Tensor | None = None):\n"
         "        # `b, t, c` are still needed by the out-projection reshape below.\n",
         "    def eager_forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, ve: torch.Tensor | None = None,\n"
         "                      normed_from=None):\n"
         "        # `b, t, c` are still needed by the out-projection reshape below.\n"
         "        # 86: `normed_from` = (r, rstd) of the glue norm that produced x, for the FP8 QKV backward's recompute.\n"),
        ("                                   cos2d, sin2d)\n",
         "                                   cos2d, sin2d,\n"
         "                                   *(((None, None) if normed_from is None else tuple(normed_from)) if ATTN_PM else ()))\n"),
        ("        ctx.save_for_backward(x, x0, skip if skip is not None else x, s, r, rstd)\n        return r, h\n",
         "        ctx.save_for_backward(x, x0, skip if skip is not None else x, s, r, rstd)\n        return r, h, rstd\n"),
        ("    def backward(ctx, dr, dh):\n        x, x0, skip, s, r, rstd = ctx.saved_tensors\n",
         "    def backward(ctx, dr, dh, drstd):\n"
         "        # 86: rstd is also returned (for the normed-input recompute, lever iii); its gradient is unused.\n"
         "        x, x0, skip, s, r, rstd = ctx.saved_tensors\n"),
        ("        ctx.save_for_backward(r2, rstd)\n        return r2, h2\n\n    @staticmethod\n"
         "    def backward(ctx, dr2, dh2):\n        r2, rstd = ctx.saved_tensors\n",
         "        ctx.save_for_backward(r2, rstd)\n        return r2, h2, rstd\n\n    @staticmethod\n"
         "    def backward(ctx, dr2, dh2, drstd):\n        r2, rstd = ctx.saved_tensors\n"),
        (HEAD_OLD, HEAD),
        (FP8_OLD, FP8_NEW),
        (PROJ_QKV_OLD, PROJ_QKV_NEW),
        (ATTN_OLD, ATTN_NEW),
        (GLUE_OLD, GLUE_NEW),
        ("        if targets is not None and self.use_nki_glue and idx.device.type == \"neuron\" and self.fp8_stale:\n"
         "            refresh_fp8_preps(self.blocks)\n",
         "        if (targets is not None and self.use_nki_glue and idx.device.type == \"neuron\"\n"
         "                and (self.fp8_stale or _fp8_prep_regroup())):\n"
         "            refresh_fp8_preps(self.blocks)      # 86: the regrouped cache is rebuilt by every training forward\n"),
        ("            if layer_idx < skip_pairs:\n                encoder_outputs.append(x)\n\n"
         "        if targets is not None and self.use_nki_glue and x.device.type == \"neuron\" and HEAD_FUSED:\n",
         "            if layer_idx < skip_pairs:\n                encoder_outputs.append(x)\n"
         "        if use_glue and targets is not None and _fp8_prep_regroup():\n"
         "            _FP8_PREP_CACHE.clear()      # 86 (lever v-a): the backward rebuilds the copies per layer group\n\n"
         "        if targets is not None and self.use_nki_glue and x.device.type == \"neuron\" and HEAD_FUSED:\n"),
        (INSTALL_OLD, INSTALL_NEW),
        ("    return w.reshape(-1).to(COMM_DTYPE)\n", OWNER_SEG),
        ("class PackedAnvilAdamW(torch.optim.Optimizer):\n", MUON_PLAN),
        (MUON_SETUP_OLD, MUON_SETUP_NEW),
        ("    # -- ZeRO-1 tables -----------------------------------------------------\n", MUON_MIXED_METHOD),
        (STEP_OLD, STEP_NEW),
        ("def main() -> None:\n    parser = argparse.ArgumentParser(description=\"Phase 2 baseline\")\n", PROBE),
        ("    startup_allowance_est = 0.0\n\n    synchronize(device)\n    while step < num_steps:\n        t0 = time.monotonic()\n",
         "    startup_allowance_est = 0.0\n\n"
         "    _startup_self_checks(model, device, rank, args.device_batch_size * SEQ_LEN)\n"
         "    memtrace = _MemoryTrace(args.out_dir, rank, device, distributed)\n"
         "    synchronize(device)\n    while step < num_steps:\n        t0 = time.monotonic()\n"),
        ("            last_loss = loss.detach()\n            (loss if grad_accum_steps == 1 else loss / grad_accum_steps).backward()\n",
         "            memtrace.point(step, \"forward\")\n"
         "            last_loss = loss.detach()\n            (loss if grad_accum_steps == 1 else loss / grad_accum_steps).backward()\n"
         "            memtrace.point(step, \"backward\")\n"),
        ("        optimizer.step()\n        if step == 0:\n            late_ema.prime()\n",
         "        optimizer.step()\n        memtrace.point(step, \"step\")\n        if step == 0:\n            late_ema.prime()\n"),
        ("        synced_progress = progress / 1_000_000\n        if bad:\n",
         "        synced_progress = progress / 1_000_000\n        memtrace.after_update(step)\n        if bad:\n"),
    ]


def expected_source() -> str:
    """Return the parent with the declared edits applied, refusing a changed parent or a non-unique anchor."""
    source = (PARENT / "train.py").read_text()
    if hashlib.sha256(source.encode()).hexdigest() != PARENT_SHA256:
        raise ValueError("Selected parent source changed")
    for before, after in source_edits():
        if source.count(before) != 1:
            raise ValueError(f"Expected one source-edit match: {before[:100]!r}")
        source = source.replace(before, after)
    return source


if __name__ == "__main__":
    rendered = expected_source()
    path = RUN / "train.py"
    if sys.argv[1:] == ["--write"]:
        if path.exists():
            raise SystemExit("Preserve existing canonical source; renderer refuses overwrite")
        path.write_text(rendered)
    elif not path.exists() or path.read_text() != rendered:
        raise SystemExit("Canonical source differs from the declared edits")
    print(json.dumps({"run": RUN.name, "parent": PARENT.name, "parent_sha256": PARENT_SHA256,
                      "source_sha256": hashlib.sha256(rendered.encode()).hexdigest(),
                      "edits": len(source_edits())}))
