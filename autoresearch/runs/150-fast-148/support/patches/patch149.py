#!/usr/bin/env python3
"""Write run 149's candidate train.py: run 148's source 3f6ec9bd (autoresearch/runs/148-best-147/train.py) with five
switches, every one default OFF (all unset: run 148's behaviour bit for bit; every new branch is skipped).

  R149_MTP=1               early same-logits multi-token targets (modded-nanogpt PR #178 as coded: no extra head). The
                           training loss is CE(t+1) + sum_j w_j m_j (lse - s[t+1+j]) over the SAME softcapped logits and
                           lse; w decays to 0 by a charged-progress fraction (then run 148's head path runs unchanged).
                           R149_MTP_W=0.5,0.25 (w for the next-but-one, next-but-two token), R149_MTP_MID=0.15,
                           R149_MTP_END=0.35, R149_MTP_LEVELS=8 (see mtp149_weights). m_j masks the last j positions of
                           every row (no target there). Fused head: the unchanged CE backward kernel at
                           lse - log(1 + sum_j w_j m_j) gives the dense part (1 + W) p - onehot(t1); the sparse part
                           -g w_j m_j s'(z_tj) is added in the head GEMMs' graph (dxn += delta W[t_j], dw[t_j] += delta xn),
                           so no NKI change and no second [N, V] buffer. The weights are a device tensor (no recompiles).
  R149_SOFTCAP_OFFSET=b    softcap s = C tanh((z + b) / C) in training and scoring. Training kernels: generated *_sh
                           variants of head_ce_fwd, head_ce_fwd_into, softcap_ce_bwd3, softcap_ce_bwd3_ip and
                           head_ce_bwd_dx_spdd (every tanh activation gets bias = b / C, a [128, 1] constant tile); the
                           originals are untouched. Eager and scoring sites use _softcap; scoring reads
                           GPTConfig.softcap_shift (saved in final.pt only when nonzero). Refused with XOLT / GCM and with
                           the unfused device heads (_SoftcapCE, the compiled tail).
  R149_PIN=1|nrt           pinned (NeuronHostAllocator) host buffers for the hostmem H2D rows (two, by batch parity) and
                           the D2H gradient staging (one per exchange slot; the update thread copies a slot into its shm
                           exchange slot before barrier A). nrt also sets TORCH_NEURONX_USE_PINNED_MALLOC=1
                           (nrt_pinned_malloc: EXPERIMENTAL, see RESULT.md). CPU devices: no-op.
  R149_NUMA_LOCAL=1        set_mempolicy(MPOL_LOCAL) via ctypes before torch is imported (threads and forked children
                           inherit it): exempts the process from automatic NUMA balancing. Any failure is a no-op.
  R149_SCREEN_STEPS=N      step ceiling, then the existing screen exit (no late EMA / store / checkpoint).
R119_SPDD_MIX_KEEP already exists in run 148 (env only).
Usage: patch149.py [BASE_TRAIN_PY [OUT_TRAIN_PY]]   (defaults: run 148's train.py -> ./train.py); prints the sha256.
"""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = Path("/home/ubuntu/aws-neuron-trainium-frontier/autoresearch/runs/148-best-147/train.py")
BASE_SHA = "3f6ec9bdf3549c298ef8a73b74f29657fc1c1628a7350b981f53c65e82138b71"

# ------------------------------------------------------------------------------------------------ generated kernels
# (name, signature line, end marker, number of tanh activations)
SH_KERNELS = [
    ("head_ce_fwd", "    def head_ce_fwd(xn, wT, cap=10.0):\n", "        return logits, lse\n", 1),
    ("head_ce_fwd_into", "    def head_ce_fwd_into(xn, wT, logits, cap=10.0):\n", "        return lse\n", 1),
    ("softcap_ce_bwd3", "    def softcap_ce_bwd3(logits, targets, lse, gscale, cap=_ce2_DEFAULT_CAP, chunk=_ce2_DEFAULT_CHUNK,\n",
     "        return dz_out\n", 2),
    ("softcap_ce_bwd3_ip",
     "    def softcap_ce_bwd3_ip(logits, targets, lse, gscale, cap=_ce2_DEFAULT_CAP, chunk=_ce2_DEFAULT_CHUNK,\n",
     "        return done\n", 2),
    ("head_ce_bwd_dx_spdd",
     "    def head_ce_bwd_dx_spdd(logits, targets, lse, gscale, w, cap=10.0, tb=8, vb=1024, inplace=True):\n",
     "        return dz_out, dx_out, delta_out\n", 2),
]
TANH = re.compile(r"op=nl\.tanh, data=(\w+), scale=1\.0 / cap\)")


def sh_variant(src: str, name: str, sig: str, end: str, n_tanh: int) -> tuple[str, str]:
    """(original kernel text, its *_sh variant): renamed, a `shift` trace-time argument, bias shift / cap on every tanh."""
    head = "    @nki.jit\n" + sig
    assert src.count(head) == 1, f"{name}: kernel head found {src.count(head)} times"
    i = src.index(head)
    j = src.index(end, i) + len(end)
    text = src[i:j]
    out = text.replace(f"def {name}(", f"def {name}_sh(", 1)
    out, n = re.subn(r"(cap=(?:10\.0|_ce2_DEFAULT_CAP))", r"\1, shift=0.0", out, count=1)
    assert n == 1, name
    anchor = "        cap = float(cap)\n"
    assert out.count(anchor) == 1, name
    out = out.replace(anchor, anchor + "        _sh_b = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)   # (149) tanh bias\n"
                      "        nisa.memset(dst=_sh_b, value=float(shift) / cap)\n")
    out, n = TANH.subn(r"op=nl.tanh, data=\1, bias=_sh_b, scale=1.0 / cap)", out)
    assert n == n_tanh, (name, n)
    assert out.count("op=nl.tanh") == n_tanh and out.count("bias=_sh_b") == n_tanh, name
    note = (f"    # (149) R149_SOFTCAP_OFFSET: {name} with the cap C tanh((z + shift) / C): every tanh activation gets the\n"
            f"    # bias shift / C (a [128, 1] constant tile); generated by patch149.py from the kernel above.\n")
    return text, "\n" + note + out


# ------------------------------------------------------------------------------------------------ anchored edits
TOP_OLD = '''os.environ["NEURON_CC_FLAGS"] = (
    os.environ.get("NEURON_CC_FLAGS", "") + " --logical-nc-config=2"
).strip()

import torch
'''
TOP_NEW = '''os.environ["NEURON_CC_FLAGS"] = (
    os.environ.get("NEURON_CC_FLAGS", "") + " --logical-nc-config=2"
).strip()


def _r149_numa_local(nr: int | None = None) -> str:
    """(149) R149_NUMA_LOCAL=1: set_mempolicy(MPOL_LOCAL, NULL, 0) for this process via libc's syscall(). Called before
    torch is imported, so every thread started later (the Neuron runtime's, autograd's, the hostmem owner's, the loader's)
    and every forked child (n-gram workers, far-end miner) inherits it. A non-default task policy exempts the process's
    memory from automatic NUMA balancing (no scans, hinting faults or migrations); placement stays local-first with
    fallback, as the default first-touch policy. No root needed. Returns a status line; any failure is a no-op."""
    try:
        import ctypes
        if nr is None:
            nr = {"x86_64": 238, "aarch64": 237}.get(os.uname().machine)   # SYS_set_mempolicy
        if nr is None:
            return f"skipped (no set_mempolicy number for {os.uname().machine})"
        libc = ctypes.CDLL(None, use_errno=True)
        rc = libc.syscall(ctypes.c_long(nr), ctypes.c_int(4), None, ctypes.c_ulong(0))   # MPOL_LOCAL = 4
        if rc != 0:
            return f"failed (errno {ctypes.get_errno()}): no-op"
        return "MPOL_LOCAL set"
    except Exception as exc:   # noqa: BLE001  (never fatal)
        return f"failed ({type(exc).__name__}: {exc}): no-op"


_NUMA149 = _r149_numa_local() if os.environ.get("R149_NUMA_LOCAL", "0") == "1" else "off"
# (149) R149_PIN=1: pinned hostmem buffers; =nrt also routes NeuronHostAllocator to nrt_pinned_malloc (experimental). The
# allocator reads TORCH_NEURONX_USE_PINNED_MALLOC once, at the first pinned allocation; it is set here, before torch.
PIN149 = os.environ.get("R149_PIN", "0") or "0"
if PIN149 not in ("0", "1", "nrt"):
    raise ValueError(f"(149) R149_PIN={PIN149!r} (0, 1 or nrt)")
if PIN149 == "nrt":
    os.environ["TORCH_NEURONX_USE_PINNED_MALLOC"] = "1"

import torch
'''

EDITS = [
    ("top", TOP_OLD, TOP_NEW),
    ("config field", "    gcm_seed: int = 0\n\n\ndef document_ids(",
     "    gcm_seed: int = 0\n"
     "    # (149) R149_SOFTCAP_OFFSET: the logit softcap C tanh((z + b) / C) (0 = the plain cap: omitted from the saved config)\n"
     "    softcap_shift: float = 0.0\n\n\ndef document_ids("),
    ("build_config", "        gcm_seed=GCM_SEED if GCM else 0,\n    )\n",
     "        gcm_seed=GCM_SEED if GCM else 0,\n        softcap_shift=SOFTCAP_SHIFT,\n    )\n"),
    ("saved config", '''    if not out.get("gcm_orders"):   # (147) off: run 146's config exactly
        for k in ("gcm_orders", "gcm_j", "gcm_log2b", "gcm_seed"):
            out.pop(k, None)
    return out
''', '''    if not out.get("gcm_orders"):   # (147) off: run 146's config exactly
        for k in ("gcm_orders", "gcm_j", "gcm_log2b", "gcm_seed"):
            out.pop(k, None)
    if not out.get("softcap_shift"):   # (149) off: run 148's config exactly
        out.pop("softcap_shift", None)
    return out
'''),
    ("_softcap + _head_loss", '''def _head_loss(logits: torch.Tensor, lse: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """mean(lse - cap*tanh(z_target/cap)) from the fused forward's outputs."""
    z = logits.gather(1, targets.reshape(-1, 1).long()).float()
    return (lse - LOGIT_SOFTCAP * torch.tanh(z / LOGIT_SOFTCAP)).mean()
''', '''def _softcap(z: torch.Tensor, shift: float | None = None) -> torch.Tensor:
    """(149) C tanh((z + b) / C), b = shift (scoring: config.softcap_shift) or SOFTCAP_SHIFT (training). b = 0: exactly
    run 148's expression C tanh(z / C)."""
    b = SOFTCAP_SHIFT if shift is None else shift
    if b:
        return LOGIT_SOFTCAP * torch.tanh((z + b) / LOGIT_SOFTCAP)
    return LOGIT_SOFTCAP * torch.tanh(z / LOGIT_SOFTCAP)


def _head_loss(logits: torch.Tensor, lse: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """mean(lse - cap*tanh(z_target/cap)) from the fused forward's outputs."""
    z = logits.gather(1, targets.reshape(-1, 1).long()).float()
    return (lse - _softcap(z)).mean()
'''),
    ("_hbm_head_logits", '''        logits = buf[:n * v].view(n, v)
        lse = head_ce_fwd_into[2](xn, wT, logits, LOGIT_SOFTCAP)
        return logits, lse, True
    logits, lse = head_ce_fwd[2](xn, wT, LOGIT_SOFTCAP)
    return logits, lse, False
''', '''        logits = buf[:n * v].view(n, v)
        if SOFTCAP_SHIFT:   # (149) the offset cap's kernel variant
            lse = head_ce_fwd_into_sh[2](xn, wT, logits, LOGIT_SOFTCAP, shift=SOFTCAP_SHIFT)
        else:
            lse = head_ce_fwd_into[2](xn, wT, logits, LOGIT_SOFTCAP)
        return logits, lse, True
    if SOFTCAP_SHIFT:   # (149)
        logits, lse = head_ce_fwd_sh[2](xn, wT, LOGIT_SOFTCAP, shift=SOFTCAP_SHIFT)
        return logits, lse, False
    logits, lse = head_ce_fwd[2](xn, wT, LOGIT_SOFTCAP)
    return logits, lse, False
'''),
    ("_hbm_head_dz", '''    if HBM_CE_INPLACE:
        softcap_ce_bwd3_ip[2](logits, t32, lse, gscale, LOGIT_SOFTCAP, chunk=2048)
        return logits
    return softcap_ce_bwd3[2](logits, t32, lse, gscale, LOGIT_SOFTCAP, chunk=2048)
''', '''    if SOFTCAP_SHIFT:   # (149) the offset cap's kernel variants
        if HBM_CE_INPLACE:
            softcap_ce_bwd3_ip_sh[2](logits, t32, lse, gscale, LOGIT_SOFTCAP, shift=SOFTCAP_SHIFT, chunk=2048)
            return logits
        return softcap_ce_bwd3_sh[2](logits, t32, lse, gscale, LOGIT_SOFTCAP, shift=SOFTCAP_SHIFT, chunk=2048)
    if HBM_CE_INPLACE:
        softcap_ce_bwd3_ip[2](logits, t32, lse, gscale, LOGIT_SOFTCAP, chunk=2048)
        return logits
    return softcap_ce_bwd3[2](logits, t32, lse, gscale, LOGIT_SOFTCAP, chunk=2048)
'''),
    ("_spdd_head_dz_dx", '''    if HBM_CE_INPLACE:
        dxn, delta = head_ce_bwd_dx_spdd[2](logits, t32, lse, gscale, wb, LOGIT_SOFTCAP,
                                            tb=SPDD_TB, vb=SPDD_VB, inplace=True)
        return logits, dxn, delta
    return head_ce_bwd_dx_spdd[2](logits, t32, lse, gscale, wb, LOGIT_SOFTCAP, tb=SPDD_TB, vb=SPDD_VB, inplace=False)
''', '''    if SOFTCAP_SHIFT:   # (149) the offset cap's kernel variant
        if HBM_CE_INPLACE:
            dxn, delta = head_ce_bwd_dx_spdd_sh[2](logits, t32, lse, gscale, wb, LOGIT_SOFTCAP, shift=SOFTCAP_SHIFT,
                                                   tb=SPDD_TB, vb=SPDD_VB, inplace=True)
            return logits, dxn, delta
        return head_ce_bwd_dx_spdd_sh[2](logits, t32, lse, gscale, wb, LOGIT_SOFTCAP, shift=SOFTCAP_SHIFT,
                                         tb=SPDD_TB, vb=SPDD_VB, inplace=False)
    if HBM_CE_INPLACE:
        dxn, delta = head_ce_bwd_dx_spdd[2](logits, t32, lse, gscale, wb, LOGIT_SOFTCAP,
                                            tb=SPDD_TB, vb=SPDD_VB, inplace=True)
        return logits, dxn, delta
    return head_ce_bwd_dx_spdd[2](logits, t32, lse, gscale, wb, LOGIT_SOFTCAP, tb=SPDD_TB, vb=SPDD_VB, inplace=False)
'''),
    ("MTP helpers", '''class _HeadCE(torch.autograd.Function):
    """mean softcapped CE of lm_head(norm(x)): fused NKI GEMM + log-sum-exp forward."""
''', '''# (149) R149_MTP: early same-logits multi-token targets (modded-nanogpt PR #178 / record #53 as coded: the extra targets
# use the SAME softmax, no extra head). Loss per position n: CE(t1) + sum_j w_j m_j (lse - s[t_{1+j}]), s the softcapped
# logits; t_{1+j}[b, i] = targets[b, i + j], m_j = 0 at the last j positions of each row (no target there).
_MTP = {"w": None, "ce": None}   # w: fp32 device tensor [K] of this update's weights (None: off); ce: last plain CE
_MTP_DEV: dict = {}              # (149) one device tensor per distinct snapped weight vector


def _mtp_targets(targets: torch.Tensor, k: int):
    """(149) [B, T] targets -> (t [K, N] int64, m [K, N] fp32): t_j[b, i] = targets[b, i + j] for j = 1..K (a rolled id
    stands in at the last j positions of every row, where m_j = 0; ignored ids (< 0) also get m = 0)."""
    b, t = targets.shape
    pos = torch.arange(t, device=targets.device)
    ts, ms = [], []
    for j in range(1, k + 1):
        tj = torch.cat((targets[:, j:], targets[:, :j]), dim=1).long()
        mj = (pos < t - j).unsqueeze(0).expand(b, t) & (tj >= 0)
        ts.append(tj.clamp_min(0).reshape(-1))
        ms.append(mj.reshape(-1).float())
    return torch.stack(ts), torch.stack(ms)


def _mtp_fwd(logits: torch.Tensor, lse: torch.Tensor, targets: torch.Tensor, w: torch.Tensor):
    """(149) (term, zk, tk, wm): term = mean_n sum_j w_j m_j (lse_n - s(z[n, t_j])) on the fused head's raw bf16 logits
    and fp32 lse; zk [K, N] the raw logits at the extra targets, gathered here, before the backward overwrites them."""
    tk, mk = _mtp_targets(targets, w.shape[0])
    wm = w.reshape(-1, 1).float() * mk
    zk = logits.gather(1, tk.t()).t()
    term = (wm * (lse.reshape(1, -1) - _softcap(zk.float()))).sum(0).mean()
    return term, zk, tk, wm


def _mtp_lse(lse: torch.Tensor, wm: torch.Tensor) -> torch.Tensor:
    """(149) The lse the unchanged CE backward kernel reads: its p = exp(s - lse) becomes (1 + sum_j w_j m_j) p, so it
    returns g ((1 + W) p - onehot(t1)) s' (W = 0: lse itself, bit for bit)."""
    return lse - torch.log1p(wm.sum(0)).reshape(-1, 1)


def _head_bwd_mtp(dz, x, weight, zk, tk, wm, gscale):
    """(149) _head_bwd with the sparse part of the MTP gradient: delta[j, n] = -g w_j m_j s'(z[n, t_j]) at (n, t_j) of
    dlogits, applied in this graph as dxn[n] += delta W[t_j] (bf16 W, as the GEMM reads it) and dw[t_j] += delta xn[n]
    instead of being written into the 1 GiB dz (no second [N, V] buffer, no in-place scatter)."""
    c = x.size(-1)
    xf = x.reshape(-1, c)
    xn = norm(xf)
    rows, blk = dz.shape[0], HEAD_BWD_ROW_BLOCK
    if blk and rows > blk and rows % blk == 0:
        w = weight.to(dz.dtype)
        dxn = torch.cat([(dz[i:i + blk] @ w).float() for i in range(0, rows, blk)])
        dw = None
        for i in range(0, rows, blk):
            part = (dz[i:i + blk].t() @ xn[i:i + blk]).float()
            dw = part if dw is None else dw + part
    else:
        dxn = (dz @ weight.to(dz.dtype)).float()
        dw = (dz.t() @ xn).float()
    t = _softcap(zk.float()) / LOGIT_SOFTCAP
    delta = -(gscale.reshape(1, 1).float() * wm) * (1.0 - t * t)          # [K, N]
    xnf = xn.float()
    for j in range(tk.shape[0]):
        dxn = dxn + delta[j].unsqueeze(1) * weight.index_select(0, tk[j]).to(dz.dtype).float()
        dw = dw.index_add(0, tk[j], delta[j].unsqueeze(1) * xnf)
    x32 = xf.float()
    eps = torch.finfo(x.dtype).eps          # F.rms_norm's default for this input dtype
    r = torch.rsqrt(x32.square().mean(-1, keepdim=True) + eps)
    y = x32 * r
    dx = r * (dxn - y * (dxn * y).mean(-1, keepdim=True))
    return dx.to(x.dtype).view_as(x), dw


def _mtp_eager(logits: torch.Tensor, targets: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """(149) The MTP term on already softcapped logits [..., V] (eager / CPU path; the dense reference of the fused one)."""
    lf = logits.reshape(-1, logits.size(-1)).float()
    tk, mk = _mtp_targets(targets.reshape(-1, targets.shape[-1]), w.shape[0])
    lse = torch.logsumexp(lf, dim=-1)
    sk = lf.gather(1, tk.t()).t()
    return (w.reshape(-1, 1).float() * mk * (lse.reshape(1, -1) - sk)).sum(0).mean()


def mtp149_weights(progress: float) -> tuple:
    """(149) The weights at charged progress p (agreed across ranks): w_1 = W_1 until MID, then linear to 0 at END;
    w_j (j >= 2) linear from W_j at p = 0 to 0 at MID. Each is snapped up to W_j * ceil(f * LEVELS) / LEVELS of its linear
    fraction f, so a weight reaches 0 exactly at its end point and takes at most LEVELS + 1 values."""
    out = []
    for j, w in enumerate(MTP149_W):
        if j == 0:
            if progress < MTP149_MID:
                f = 1.0
            elif progress >= MTP149_END:
                f = 0.0
            else:
                f = (MTP149_END - progress) / (MTP149_END - MTP149_MID)
        else:
            f = max(0.0, 1.0 - progress / MTP149_MID) if MTP149_MID > 0 else 0.0
        f = min(1.0, max(0.0, f))
        out.append(w * math.ceil(f * MTP149_LEVELS - 1e-9) / MTP149_LEVELS if f > 0 else 0.0)
    return tuple(out)


def _mtp149_device(weights: tuple, device) -> torch.Tensor:
    """(149) The cached fp32 device tensor of a snapped weight vector (one host-to-device copy per distinct value)."""
    key = (str(device), tuple(weights))
    if key not in _MTP_DEV:
        _MTP_DEV[key] = torch.tensor(weights, dtype=torch.float32).to(device)
    return _MTP_DEV[key]


class _HeadCE(torch.autograd.Function):
    """mean softcapped CE of lm_head(norm(x)): fused NKI GEMM + log-sum-exp forward."""
'''),
    ("_HeadCE forward", '''        ctx.save_for_backward(logits, t32, lse, x, weight)
        if _NGRAM_CAP["on"]:   # (ngram1) rank 0 fit batches only
            _ngram_capture(lambda: (_compiled("head_tok_nll2", _head_tok_nll2) if NGRAM_V2 and NGRAM_GATE == "full" else
                                    _compiled("head_tok_nll", _head_tok_nll))(logits, lse, t32))
        return _compiled("head_loss", _head_loss)(logits, lse, t32)
''', '''        ctx.save_for_backward(logits, t32, lse, x, weight)
        if _NGRAM_CAP["on"]:   # (ngram1) rank 0 fit batches only
            _ngram_capture(lambda: (_compiled("head_tok_nll2", _head_tok_nll2) if NGRAM_V2 and NGRAM_GATE == "full" else
                                    _compiled("head_tok_nll", _head_tok_nll))(logits, lse, t32))
        ctx.mtp = None
        if _MTP["w"] is not None and any(ctx.needs_input_grad):   # (149) R149_MTP
            if targets.dim() != 2:
                raise RuntimeError("(149) R149_MTP needs [B, T] targets")
            ce = _compiled("head_loss", _head_loss)(logits, lse, t32)
            term, zk, tk, wm = _compiled("mtp_fwd", _mtp_fwd)(logits, lse, targets, _MTP["w"])
            ctx.mtp = (zk, tk, wm)
            _MTP["ce"] = ce.detach()
            return ce + term
        return _compiled("head_loss", _head_loss)(logits, lse, t32)
'''),
    ("_HeadCE backward", '''        gscale = (gout.float() / logits.shape[0]).reshape(1)
        if SPDD_HEAD_DX:   # (spdD) R119_SPDD_HEAD_DX
            wb = _compiled("head_wb_spdd", _spdd_head_wb)(weight)
            dz, dxn, delta = _spdd_head_dz_dx(logits, t32, lse, gscale, wb)
            del wb
            dx, dw = _compiled("head_bwd_spdd", _head_bwd_spdd)(dz, dxn, delta, t32, x, weight)
            del dxn, delta
        else:
            dz = _hbm_head_dz(logits, t32, lse, gscale)
            dx, dw = _compiled("head_bwd", _head_bwd)(dz, x, weight)
        if ctx.scratch:
            del logits, dz
            _hbm_rezero()
        return dx, dw, None
''', '''        gscale = (gout.float() / logits.shape[0]).reshape(1)
        mtp, ctx.mtp = ctx.mtp, None
        if mtp is not None:   # (149) R149_MTP (also with R119_SPDD_HEAD_DX: this path while the weights are on)
            zk, tk, wm = mtp
            dz = _hbm_head_dz(logits, t32, _compiled("mtp_lse", _mtp_lse)(lse, wm), gscale)
            dx, dw = _compiled("head_bwd_mtp", _head_bwd_mtp)(dz, x, weight, zk, tk, wm, gscale)
            del mtp, zk, tk, wm
        elif SPDD_HEAD_DX:   # (spdD) R119_SPDD_HEAD_DX
            wb = _compiled("head_wb_spdd", _spdd_head_wb)(weight)
            dz, dxn, delta = _spdd_head_dz_dx(logits, t32, lse, gscale, wb)
            del wb
            dx, dw = _compiled("head_bwd_spdd", _head_bwd_spdd)(dz, dxn, delta, t32, x, weight)
            del dxn, delta
        else:
            dz = _hbm_head_dz(logits, t32, lse, gscale)
            dx, dw = _compiled("head_bwd", _head_bwd)(dz, x, weight)
        if ctx.scratch:
            del logits, dz
            _hbm_rezero()
        return dx, dw, None
'''),
    ("_HeadCEOM refuses MTP", '''        ctx.save_for_backward(logits, t32, lse, x, weight, code)
        ctx.om_shape = om.shape
        return _compiled("head_loss", _head_loss)(logits, lse, t32)
''', '''        ctx.save_for_backward(logits, t32, lse, x, weight, code)
        ctx.om_shape = om.shape
        if _MTP["w"] is not None and any(ctx.needs_input_grad):
            raise RuntimeError("(149) R149_MTP is not implemented for the output-memory head")
        return _compiled("head_loss", _head_loss)(logits, lse, t32)
'''),
    ("ngram capture v2", '''    nll = (lse.reshape(-1, 1) - LOGIT_SOFTCAP * torch.tanh(z / LOGIT_SOFTCAP)).reshape(-1)
    zm, am = logits.max(dim=1)
    lmax = LOGIT_SOFTCAP * torch.tanh(zm.float() / LOGIT_SOFTCAP) - lse.reshape(-1)
''', '''    nll = (lse.reshape(-1, 1) - _softcap(z)).reshape(-1)
    zm, am = logits.max(dim=1)
    lmax = _softcap(zm.float()) - lse.reshape(-1)
'''),
    ("ngram capture v1", '''    """(ngram1) per-token softcapped CE (lse - cap*tanh(z_target/cap)), the terms _head_loss averages."""
    z = logits.gather(1, targets.reshape(-1, 1).long()).float()
    return (lse.reshape(-1, 1) - LOGIT_SOFTCAP * torch.tanh(z / LOGIT_SOFTCAP)).reshape(-1)
''', '''    """(ngram1) per-token softcapped CE (lse - cap*tanh(z_target/cap)), the terms _head_loss averages."""
    z = logits.gather(1, targets.reshape(-1, 1).long()).float()
    return (lse.reshape(-1, 1) - _softcap(z)).reshape(-1)
'''),
    ("scoring xolt tail", "            logits = LOGIT_SOFTCAP * torch.tanh(logits / LOGIT_SOFTCAP)\n            if targets is None:\n",
     "            logits = _softcap(logits, self.config.softcap_shift)   # (149) the config's cap offset (0: run 148's)\n"
     "            if targets is None:\n"),
    ("training head guards", "        if targets is not None and _GCM_TRAIN is not None:   # (147) training with the GCM\n",
     '''        if targets is not None and (SOFTCAP_SHIFT or self.config.softcap_shift) and torch.is_grad_enabled():   # (149)
            if self.config.softcap_shift != SOFTCAP_SHIFT:
                raise RuntimeError(f"(149) training config.softcap_shift {self.config.softcap_shift} != "
                                   f"R149_SOFTCAP_OFFSET {SOFTCAP_SHIFT}")
            if _GCM_TRAIN is not None or _XOLT_TRAIN is not None:
                raise RuntimeError("(149) R149_SOFTCAP_OFFSET is not implemented with the GCM / XOLT training heads")
        if targets is not None and _MTP["w"] is not None and torch.is_grad_enabled() and (
                _GCM_TRAIN is not None or _XOLT_TRAIN is not None):
            raise RuntimeError("(149) R149_MTP is not implemented with the GCM / XOLT training heads")
        if targets is not None and _GCM_TRAIN is not None:   # (147) training with the GCM
'''),
    ("unfused device heads refuse", '        if om is not None and targets is not None and x.device.type == "neuron":\n',
     '''        if (targets is not None and x.device.type == "neuron" and torch.is_grad_enabled()
                and (SOFTCAP_SHIFT or _MTP["w"] is not None)):
            raise RuntimeError("(149) R149_SOFTCAP_OFFSET / R149_MTP need the fused training head (HEAD_FUSED, NKI)")
        if om is not None and targets is not None and x.device.type == "neuron":
'''),
    ("scoring tail", "        logits = LOGIT_SOFTCAP * torch.tanh(logits / LOGIT_SOFTCAP)\n        if self.gcm_host is not None",
     "        logits = _softcap(logits, self.config.softcap_shift)   # (149) the config's cap offset (0: run 148's)\n"
     "        if self.gcm_host is not None"),
    ("eager tail MTP", '''            _ngram_capture(lambda: _ngram_cap_eager(logits, targets))
        return _loss_tail_eager(logits, targets)


@torch.no_grad()
def health_report''', '''            _ngram_capture(lambda: _ngram_cap_eager(logits, targets))
        if _MTP["w"] is not None and torch.is_grad_enabled():   # (149) R149_MTP on the eager path (CPU, the reference)
            ce = _loss_tail_eager(logits, targets)
            _MTP["ce"] = ce.detach()
            return ce + _mtp_eager(logits, targets, _MTP["w"])
        return _loss_tail_eager(logits, targets)


@torch.no_grad()
def health_report'''),
    ("compiled tail", "    logits = F.linear(norm(x), head_weight.to(x.dtype))\n    logits = LOGIT_SOFTCAP * torch.tanh(logits / LOGIT_SOFTCAP)\n",
     "    logits = F.linear(norm(x), head_weight.to(x.dtype))\n    logits = _softcap(logits)\n"),
    ("switches", 'HBM_REPORT = os.environ.get("R119_HBM_REPORT", "0") == "1"\n',
     '''HBM_REPORT = os.environ.get("R119_HBM_REPORT", "0") == "1"
# (149) run 149's switches, all default off (run 148's behaviour when unset); see patch149.py / RESULT.md.
#   R149_SOFTCAP_OFFSET=b   softcap C tanh((z + b) / C) in training (the *_sh head kernels) and scoring (GPTConfig)
#   R149_MTP=1              early same-logits multi-token targets; R149_MTP_W (weights of t+2, t+3, ...), R149_MTP_MID,
#                           R149_MTP_END (charged-progress fractions), R149_MTP_LEVELS (snapping grid); mtp149_weights
#   R149_PIN, R149_NUMA_LOCAL  read before torch is imported (top of the file); R149_SCREEN_STEPS after the GCM block
SOFTCAP_SHIFT = float(os.environ.get("R149_SOFTCAP_OFFSET", "0") or 0)
MTP149 = os.environ.get("R149_MTP", "0") == "1"
MTP149_W = tuple(float(v) for v in (os.environ.get("R149_MTP_W", "0.5,0.25") or "0.5,0.25").split(",") if v.strip())
MTP149_MID = float(os.environ.get("R149_MTP_MID", "0.15"))
MTP149_END = float(os.environ.get("R149_MTP_END", "0.35"))
MTP149_LEVELS = int(os.environ.get("R149_MTP_LEVELS", "8"))
if MTP149 and not (1 <= len(MTP149_W) <= 3 and all(w > 0 for w in MTP149_W) and 0.0 < MTP149_END <= 1.0
                   and (0.0 < MTP149_MID <= MTP149_END if len(MTP149_W) > 1 else 0.0 <= MTP149_MID <= MTP149_END)
                   and MTP149_LEVELS >= 1):
    raise ValueError(f"(149) bad R149_MTP_W {MTP149_W} / MID {MTP149_MID} / END {MTP149_END} / LEVELS {MTP149_LEVELS}")
if not math.isfinite(SOFTCAP_SHIFT) or abs(SOFTCAP_SHIFT) > 4 * LOGIT_SOFTCAP:
    raise ValueError(f"(149) R149_SOFTCAP_OFFSET={SOFTCAP_SHIFT} out of range")


def _r149_check(config, device, args) -> None:
    """(149) Refuse the switch combinations this patch does not implement; print the switches' startup lines."""
    neuron = device.type == "neuron"
    if SOFTCAP_SHIFT:
        if config.xolt_rows or GCM:
            raise ValueError("(149) R149_SOFTCAP_OFFSET is not implemented with R119_XOLT / R147_GCM")
        if neuron and (args.compile or not HEAD_FUSED):
            raise ValueError("(149) R149_SOFTCAP_OFFSET needs the fused training head (HEAD_FUSED, no --compile)")
        print0(f"(149) softcap offset: {LOGIT_SOFTCAP:g} tanh((z + {SOFTCAP_SHIFT:g}) / {LOGIT_SOFTCAP:g}) "
               f"(training: the *_sh head kernels; scoring: config.softcap_shift)")
    if MTP149:
        if config.xolt_rows or GCM or config.om_orders:
            raise ValueError("(149) R149_MTP is not implemented with R119_XOLT / R147_GCM / the output memory")
        if neuron and (args.compile or not HEAD_FUSED):
            raise ValueError("(149) R149_MTP needs the fused training head (HEAD_FUSED, no --compile)")
        print0(f"(149) mtp: weights {list(MTP149_W)} for targets t+2..t+{len(MTP149_W) + 1}; w1 constant to progress "
               f"{MTP149_MID:g}, 0 at {MTP149_END:g}; later weights 0 at {MTP149_MID:g}; {MTP149_LEVELS} levels"
               f"{'; R119_SPDD_HEAD_DX waits until the weights are 0' if SPDD_HEAD_DX else ''}")
    if _NUMA149 != "off":
        if _NUMA149 == "MPOL_LOCAL set":
            print0(f"(149) numa: {_NUMA149} (automatic NUMA balancing off for this process and its children)")
        else:
            print(f"(149) rank {dist.get_rank() if dist.is_initialized() else 0} numa: {_NUMA149}", flush=True)
    if PIN149 != "0":
        print0(f"(149) pinned hostmem buffers: R149_PIN={PIN149}"
               f"{' (TORCH_NEURONX_USE_PINNED_MALLOC=1, experimental)' if PIN149 == 'nrt' else ''}")
'''),
    ("screen ceiling", "# (xolt3) R119_XOLT_V3=1 (with R119_XOLT=1): the multi-table stack (see patch_xolt3.py). Read only when on.\n",
     '''# (149) R149_SCREEN_STEPS=N: a step ceiling on any configuration, then the screen exit below (no late EMA, store, export
# or checkpoint): matched-update screens on the 14400 s schedule (the hm8 agent's R148_SCREEN_STEPS, made generic).
_R149_SCREEN_STEPS = int(os.environ.get("R149_SCREEN_STEPS", "0") or 0)
if _R149_SCREEN_STEPS:
    if XOLT_SCREEN_STEPS:
        raise ValueError("(149) R149_SCREEN_STEPS and another screen ceiling are exclusive")
    XOLT_SCREEN_STEPS = _R149_SCREEN_STEPS
# (xolt3) R119_XOLT_V3=1 (with R119_XOLT=1): the multi-table stack (see patch_xolt3.py). Read only when on.
'''),
    ("main check", '    print0(f"model_config={_fp8h_config_dict(config)}")\n',
     '    print0(f"model_config={_fp8h_config_dict(config)}")\n    _r149_check(config, device, args)   # (149)\n'),
    ("compile-only MTP", "        for micro_step in range(grad_accum_steps):\n            start = micro_step * args.device_batch_size\n",
     '''        if MTP149:   # (149) the MTP graphs are compiled by the warmup too
            _MTP["w"] = _mtp149_device(mtp149_weights(0.0), device)
        for micro_step in range(grad_accum_steps):
            start = micro_step * args.device_batch_size
'''),
    ("loop MTP weights", "        optimizer.zero_grad(set_to_none=True)\n        last_loss = None\n",
     '''        if MTP149:   # (149) this update's weights from the agreed progress; None once they are 0 (run 148's head path)
            _mtp_w = mtp149_weights(synced_progress)
            _MTP["w"] = _mtp149_device(_mtp_w, device) if any(_mtp_w) else None
            _MTP["ce"] = None
        optimizer.zero_grad(set_to_none=True)
        last_loss = None
'''),
    ("loop MTP accumulator", "    smooth_loss = 0.0\n    total_train_tokens = 0\n",
     "    smooth_loss = 0.0\n    mtp_ce = 0.0   # (149) the plain next-token CE while R149_MTP is on, smoothed like smooth_loss\n"
     "    total_train_tokens = 0\n"),
    ("loop MTP log", "        smooth_loss = 0.9 * smooth_loss + 0.1 * train_loss\n",
     '''        smooth_loss = 0.9 * smooth_loss + 0.1 * train_loss
        if MTP149 and rank == 0:   # (149) the loss column includes the MTP terms while they are on; this is the plain CE
            mtp_ce = 0.9 * mtp_ce + 0.1 * (float(_MTP["ce"].item()) if _MTP["ce"] is not None else train_loss)
            if _MTP["ce"] is not None and (step < 5 or step % 10 == 0):
                print(f"mtp step {step:05d} | ce {mtp_ce / (1 - 0.9 ** (step + 1)):.4f} | "
                      f"w {','.join(f'{v:g}' for v in _mtp_w)}", flush=True)
'''),
    ("loop end MTP off", "    if pending_control is not None:\n        pending_control[0].wait()      # every rank submitted",
     "    _MTP[\"w\"] = None   # (149) no MTP term after the loop\n"
     "    if pending_control is not None:\n        pending_control[0].wait()      # every rank submitted"),
    # ---- R149_PIN in HostMemory
    ("pin buffers", "        self._host_rows = torch.zeros((e_, d_), dtype=torch.bfloat16)\n",
     '''        self._host_rows = torch.zeros((e_, d_), dtype=torch.bfloat16)
        # (149) R149_PIN: pinned rows by batch parity (the publish of batch j+2 follows the synchronize after batch j's
        # non-blocking copy, which now reads this buffer directly) and pinned gradient staging per exchange slot
        self._host_pin, self._stage = _pin149_buffers(e_, d_, device) if PIN149 != "0" else (None, None)
        if self._host_pin is not None:
            self._host_rows = self._host_pin[0]
'''),
    ("pin gather parity", "        j, lag = self._published, HOSTMEM_STALENESS + 1\n",
     "        j, lag = self._published, HOSTMEM_STALENESS + 1\n"
     "        if self._host_pin is not None:   # (149) R149_PIN: batch j's pinned rows\n"
     "            self._host_rows = self._host_pin[j % 2]\n"),
    ("pin push", '''        if grad is None:
            target.zero_()
        else:
            target.copy_(grad.reshape(self.entries, self.dim))
''', '''        if self._stage is not None:   # (149) R149_PIN: into pinned staging; the update thread copies it into the slot
            stage = self._stage[step % HOSTMEM_SLOTS]
            if grad is None:
                stage.zero_()
            else:
                stage.copy_(grad.reshape(self.entries, self.dim))
        elif grad is None:
            target.zero_()
        else:
            target.copy_(grad.reshape(self.entries, self.dim))
'''),
    ("pin slot copy", '''        torch.add(order, r * e_, out=self._pos[p, r])
        self._barrier()                                                   # A: every slot p is written
''', '''        torch.add(order, r * e_, out=self._pos[p, r])
        if self._stage is not None:   # (149) R149_PIN: this rank's staged gradients into its exchange slot, before A
            self._grads[p, r].copy_(self._stage[p])
        self._barrier()                                                   # A: every slot p is written
'''),
    ("pin helper", "class HostMemory:\n",
     '''def _pin149_buffers(e_: int, d_: int, device):
    """(149) R149_PIN: ([2 pinned bf16 [e_, d_] row buffers], [HOSTMEM_SLOTS pinned staging buffers]) from the Neuron host
    allocator (non-blocking H2D without the bounce copy; D2H into registered memory), or (None, None) with a line saying
    why: CPU devices, or an allocator that cannot pin."""
    if torch.device(device).type != "neuron":
        return None, None
    try:
        rows = [torch.zeros((e_, d_), dtype=torch.bfloat16, pin_memory=True) for _ in range(2)]
        stage = [torch.zeros((e_, d_), dtype=torch.bfloat16, pin_memory=True) for _ in range(HOSTMEM_SLOTS)]
        if not all(t.is_pinned() for t in rows + stage):
            raise RuntimeError("is_pinned() is False")
    except Exception as exc:   # noqa: BLE001
        print(f"(149) R149_PIN: pinned buffers unavailable ({type(exc).__name__}: {exc}); pageable buffers", flush=True)
        return None, None
    print0(f"(149) R149_PIN={PIN149}: {len(rows) + len(stage)} pinned hostmem buffers of {e_ * d_ * 2 / 2 ** 20:.1f} MiB")
    return rows, stage


class HostMemory:
'''),
]


def render(src: str) -> str:
    out = src
    for name, old, new in EDITS:
        n = out.count(old)
        assert n == 1, f"edit {name!r}: anchor found {n} times"
        out = out.replace(old, new)
    for name, sig, end, n_tanh in SH_KERNELS:
        text, variant = sh_variant(out, name, sig, end, n_tanh)
        assert out.count(text) == 1, name
        out = out.replace(text, text + variant)
    # every remaining hand-written softcap is on a path the switch refuses (XOLT / GCM training) or is the helper itself
    rest = [ln.strip() for ln in out.splitlines() if "LOGIT_SOFTCAP * torch.tanh(" in ln]
    allowed = {"return LOGIT_SOFTCAP * torch.tanh((z + b) / LOGIT_SOFTCAP)", "return LOGIT_SOFTCAP * torch.tanh(z / LOGIT_SOFTCAP)",
               "logits = LOGIT_SOFTCAP * torch.tanh(logits / LOGIT_SOFTCAP)",           # _xolt_train_head (refused)
               "sk = LOGIT_SOFTCAP * torch.tanh(zk / LOGIT_SOFTCAP)", "st = LOGIT_SOFTCAP * torch.tanh(zt / LOGIT_SOFTCAP)"}
    assert set(rest) <= allowed and len(rest) == 5, rest
    return out


def main() -> int:
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else BASE
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "train.py"
    src = base.read_text()
    sha = hashlib.sha256(src.encode()).hexdigest()
    assert sha == BASE_SHA, f"unexpected base {sha}"
    out = render(src)
    dst.write_text(out)
    print(f"{len(EDITS)} edits + {len(SH_KERNELS)} generated kernels; {dst} sha256 {hashlib.sha256(out.encode()).hexdigest()} "
          f"({out.count(chr(10))} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
