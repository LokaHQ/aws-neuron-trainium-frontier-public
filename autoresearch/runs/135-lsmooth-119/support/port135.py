"""Write run 135's train.py: run 119's source f0bf1ecf (train_v14.py: run 103's model with 119's layout switches; the
maxcore02 configuration) with one switch, label smoothing on the training cross-entropy (plan item A14, the collaborator 2026-10-29).

R135_LABEL_SMOOTH = eps makes the training loss (1 - eps) * CE(target) + eps * mean_v(-log p_v) over the same softcapped
logits c = cap * tanh(z / cap) and the same rows: the plain mean over all N tokens of the micro-batch, weight 1 each (the
fused head has no ignored targets or per-token weights). Per row that is CE + eps * (c_target - mean_v c_v), since
-log p_v = lse - c_v. Only the fused training head (_HeadCE, or _HeadCEOM with the output memory) changes; evaluation, BPB
scoring and inference.py never use it (scoring calls model(x) without targets), and every other head path with targets
refuses a non-zero switch.

Forward: the plain CE as before, plus mean_v c_v per row from the bf16 logits head_ce_fwd already materializes (row blocks
of LS_ROW_BLOCK, so any unfused fp32 temporary stays at 256 MiB). Backward, no kernel change: dL/dc = p - (1 - eps) onehot
- eps / V. softcap_ce_bwd3 run with gscale * (1 - eps) and lse + log(1 - eps) (its p = exp(c - lse) becomes p / (1 - eps))
returns gscale * (p - (1 - eps) onehot) * (1 - t^2); the dense remainder -gscale * eps / V * (1 - t^2) is added from the
saved logits in row blocks, each block going straight into the parent's head-backward GEMMs (_head_bwd / _head_bwd_om), so
no second full [N, V] buffer is allocated next to logits and dz at the backward peak (about 0.6 GiB headroom there).
The returned loss, which the bad-loss check (NaN or > 100) sees, is the smoothed loss; it is at most eps * (log V + 2 cap)
above the plain CE (~0.3 at eps 0.01; CE itself is bounded by log V + 2 cap ~ 30.4 under the softcap), and a NaN in the CE
is a NaN in it. With the switch on, rank 0 also prints the plain CE of the same micro-batch ("ls step" lines, smoothed and
bias-corrected like the loss column) so the train curve stays comparable with the control's.
Unset or 0: run 119's source bit for bit in behaviour (every new branch is skipped). Every edit is anchored, matches once.
Usage (repository root): python3 autoresearch/runs/135-lsmooth-119/support/port135.py
"""
from __future__ import annotations

import hashlib
from pathlib import Path

RUN = Path("autoresearch/runs/135-lsmooth-119")
PARENT = Path("/mnt/frontier-data/autodata-analysis/taskmix/train_v14.py")
PARENT_SHA = "f0bf1ecf"

EDITS = [
    # 1. the switch and the helpers, after _head_loss
    ("""    z = logits.gather(1, targets.reshape(-1, 1).long()).float()
    return (lse - LOGIT_SOFTCAP * torch.tanh(z / LOGIT_SOFTCAP)).mean()
""", """    z = logits.gather(1, targets.reshape(-1, 1).long()).float()
    return (lse - LOGIT_SOFTCAP * torch.tanh(z / LOGIT_SOFTCAP)).mean()


# (135) R135_LABEL_SMOOTH = eps: label smoothing on the fused training head only (Szegedy et al. 2016, sec. 7). The loss
# becomes (1 - eps) CE + eps mean_v(-log p_v) over the same softcapped logits and rows, = CE + eps (c_t - mean_v c_v) per
# row. 0 (default): run 119's loss and gradient (the branches below are skipped).
LABEL_SMOOTH = float(os.environ.get("R135_LABEL_SMOOTH", "0"))
assert 0.0 <= LABEL_SMOOTH < 1.0, f"R135_LABEL_SMOOTH must be in [0, 1), got {LABEL_SMOOTH}"
LS_ROW_BLOCK = 2048   # (135) rows per block of the smoothing passes over the [N, V] logits (bounded temporaries)
_LS_LAST = {}         # (135) the plain CE of the last micro-batch (detached), for the "ls step" log line


def _ls_mean_c(logits: torch.Tensor) -> torch.Tensor:
    \"\"\"(135) mean over the vocabulary of the softcapped logits, per row: [R, V] bf16 -> [R] fp32.\"\"\"
    return (LOGIT_SOFTCAP * torch.tanh(logits.float() / LOGIT_SOFTCAP)).mean(dim=1)


def _head_loss_ls(logits: torch.Tensor, lse: torch.Tensor, targets: torch.Tensor, mean_c: torch.Tensor):
    \"\"\"(135) (smoothed loss, plain CE): CE + eps * (mean c_target - mean mean_v c), CE as _head_loss.\"\"\"
    z = logits.gather(1, targets.reshape(-1, 1).long()).float()
    ct = LOGIT_SOFTCAP * torch.tanh(z / LOGIT_SOFTCAP)
    ce = (lse - ct).mean()
    return ce + LABEL_SMOOTH * (ct.mean() - mean_c.mean()), ce


def _ls_rows(n: int) -> int:
    return LS_ROW_BLOCK if n > LS_ROW_BLOCK and n % LS_ROW_BLOCK == 0 else n


def _ls_loss(logits: torch.Tensor, lse: torch.Tensor, t32: torch.Tensor) -> torch.Tensor:
    \"\"\"(135) The smoothed training loss from the fused forward's outputs; stashes the plain CE.\"\"\"
    n = logits.shape[0]
    rows = _ls_rows(n)
    mean_c = torch.cat([_compiled("ls_mean_c", _ls_mean_c)(logits[r0:r0 + rows]) for r0 in range(0, n, rows)])
    loss, ce = _compiled("head_loss_ls", _head_loss_ls)(logits, lse, t32, mean_c)
    _LS_LAST["ce"] = ce.detach()
    return loss


def _ls_lse(lse: torch.Tensor) -> torch.Tensor:
    \"\"\"(135) The lse the CE backward kernel reads: its p = exp(c - lse) becomes p / (1 - eps).\"\"\"
    return lse + math.log1p(-LABEL_SMOOTH)


def _ls_dz(dz: torch.Tensor, logits: torch.Tensor, gscale: torch.Tensor) -> torch.Tensor:
    \"\"\"(135) dz - gscale * eps / V * (1 - t^2), t = tanh(z / cap): the uniform part of the smoothed target.\"\"\"
    t = torch.tanh(logits.float() / LOGIT_SOFTCAP)
    return (dz.float() - (gscale * (LABEL_SMOOTH / logits.shape[1])) * (1.0 - t * t)).to(dz.dtype)


def _head_bwd_ls(dz, logits, gscale, x, weight):
    \"\"\"(135) _head_bwd of one row block, on the smoothed dz.\"\"\"
    return _head_bwd(_ls_dz(dz, logits, gscale), x, weight)


def _head_bwd_om_ls(dz, logits, gscale, x, weight, code):
    \"\"\"(135) _head_bwd_om of one row block, on the smoothed dz.\"\"\"
    return _head_bwd_om(_ls_dz(dz, logits, gscale), x, weight, code)


def _ls_backward(logits, t32, lse, gscale, x, weight, code=None):
    \"\"\"(135) Head backward of the smoothed loss: the unchanged CE kernel gives gscale (p - (1 - eps) onehot) (1 - t^2);
    the dense -gscale eps / V (1 - t^2) is added per row block right before that block's head GEMMs (dw summed in fp32,
    dx / dom concatenated: the RMSNorm backward is row-local).\"\"\"
    dz = softcap_ce_bwd3[2](logits, t32, _compiled("ls_lse", _ls_lse)(lse), gscale * (1.0 - LABEL_SMOOTH),
                            LOGIT_SOFTCAP, chunk=2048)
    n = logits.shape[0]
    rows = _ls_rows(n)
    xf = x.reshape(-1, x.size(-1))
    dxs, doms, dw = [], [], None
    for r0 in range(0, n, rows):
        r1 = r0 + rows
        if code is None:
            dxb, dwb = _compiled("head_bwd_ls", _head_bwd_ls)(dz[r0:r1], logits[r0:r1], gscale, xf[r0:r1], weight)
        else:
            dxb, dwb, domb = _compiled("head_bwd_om_ls", _head_bwd_om_ls)(dz[r0:r1], logits[r0:r1], gscale,
                                                                          xf[r0:r1], weight, code)
            doms.append(domb)
        dxs.append(dxb)
        dw = dwb if dw is None else dw + dwb
    return torch.cat(dxs).view_as(x), dw, (torch.cat(doms) if code is not None else None)
"""),
    # 2. _HeadCE forward
    ("""        logits, lse = head_ce_fwd[2](xn, wT, LOGIT_SOFTCAP)
        t32 = targets.reshape(-1).to(torch.int32)
        ctx.save_for_backward(logits, t32, lse, x, weight)
        return _compiled("head_loss", _head_loss)(logits, lse, t32)
""", """        logits, lse = head_ce_fwd[2](xn, wT, LOGIT_SOFTCAP)
        t32 = targets.reshape(-1).to(torch.int32)
        ctx.save_for_backward(logits, t32, lse, x, weight)
        if LABEL_SMOOTH:   # (135)
            return _ls_loss(logits, lse, t32)
        return _compiled("head_loss", _head_loss)(logits, lse, t32)
"""),
    # 3. _HeadCE backward
    ("""        logits, t32, lse, x, weight = ctx.saved_tensors
        gscale = (gout.float() / logits.shape[0]).reshape(1)
        dz = softcap_ce_bwd3[2](logits, t32, lse, gscale, LOGIT_SOFTCAP, chunk=2048)
""", """        logits, t32, lse, x, weight = ctx.saved_tensors
        gscale = (gout.float() / logits.shape[0]).reshape(1)
        if LABEL_SMOOTH:   # (135)
            dx, dw, _ = _ls_backward(logits, t32, lse, gscale, x, weight)
            return dx, dw, None
        dz = softcap_ce_bwd3[2](logits, t32, lse, gscale, LOGIT_SOFTCAP, chunk=2048)
"""),
    # 4. _HeadCEOM forward
    ("""        ctx.save_for_backward(logits, t32, lse, x, weight, code)
        ctx.om_shape = om.shape
        return _compiled("head_loss", _head_loss)(logits, lse, t32)
""", """        ctx.save_for_backward(logits, t32, lse, x, weight, code)
        ctx.om_shape = om.shape
        if LABEL_SMOOTH:   # (135)
            return _ls_loss(logits, lse, t32)
        return _compiled("head_loss", _head_loss)(logits, lse, t32)
"""),
    # 5. _HeadCEOM backward
    ("""        logits, t32, lse, x, weight, code = ctx.saved_tensors
        gscale = (gout.float() / logits.shape[0]).reshape(1)
        dz = softcap_ce_bwd3[2](logits, t32, lse, gscale, LOGIT_SOFTCAP, chunk=2048)
""", """        logits, t32, lse, x, weight, code = ctx.saved_tensors
        gscale = (gout.float() / logits.shape[0]).reshape(1)
        if LABEL_SMOOTH:   # (135)
            dx, dw, dom = _ls_backward(logits, t32, lse, gscale, x, weight, code)
            return dx, dw, None, dom.view(ctx.om_shape), None
        dz = softcap_ce_bwd3[2](logits, t32, lse, gscale, LOGIT_SOFTCAP, chunk=2048)
"""),
    # 6. every other head path with targets refuses the switch (the smoothing exists only in the fused head)
    ("""            return _HeadCE.apply(x, self.lm_head.weight, targets)
        if om is not None and targets is not None and x.device.type == "neuron":
""", """            return _HeadCE.apply(x, self.lm_head.weight, targets)
        if LABEL_SMOOTH and targets is not None:
            raise RuntimeError("(135) R135_LABEL_SMOOTH needs the fused training head (HEAD_FUSED, NKI, neuron device)")
        if om is not None and targets is not None and x.device.type == "neuron":
"""),
    # 7. training loop: the plain-CE accumulator
    ("""    smooth_loss = 0.0
""", """    smooth_loss = 0.0
    ls_ce = 0.0   # (135) plain CE of the smoothed runs, accumulated like smooth_loss
"""),
    # 8. training loop: the plain-CE log line (rank 0, same cadence and bias correction as the loss column)
    ("""        smooth_loss = 0.9 * smooth_loss + 0.1 * train_loss
""", """        smooth_loss = 0.9 * smooth_loss + 0.1 * train_loss
        if LABEL_SMOOTH and rank == 0:   # (135) the loss column above is the smoothed loss; this is the plain CE
            ls_ce = 0.9 * ls_ce + 0.1 * float(_LS_LAST["ce"].item())
            if step < 5 or step % 10 == 0:
                print(f"ls step {step:05d} | ce {ls_ce / (1 - 0.9 ** (step + 1)):.4f} | eps {LABEL_SMOOTH:g}", flush=True)
"""),
]


def render(src: str) -> str:
    out = src
    for i, (old, new) in enumerate(EDITS):
        n = out.count(old)
        assert n == 1, f"edit {i}: anchor found {n} times: {old[:80]!r}"
        out = out.replace(old, new)
    return out


def main() -> int:
    src = PARENT.read_text()
    assert hashlib.sha256(src.encode()).hexdigest().startswith(PARENT_SHA), "unexpected parent source"
    out = render(src)
    (RUN / "train.py").write_text(out)
    print(f"{len(EDITS)} edits; train.py {hashlib.sha256(out.encode()).hexdigest()} ({out.count(chr(10))} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
