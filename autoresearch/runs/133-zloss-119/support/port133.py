"""Write run 133's train.py: run 119's source f0bf1ecf (train_v14.py: run 103's model with 119's layout switches; the
maxcore02 configuration) with one switch, an auxiliary z-loss on the training head (plan item A11, the collaborator 2026-10-29).

R133_ZLOSS = c adds c * mean(lse^2) to the training loss, lse = log(sum(exp(cap * tanh(z / cap)))) the log-partition of
the softcapped logits whose softmax the CE uses (PaLM, Chowdhery et al. 2022, sec. 5: 1e-4 * log^2 Z "to encourage the
softmax normalizer log(Z) to stay close to 0", for stability). The training path on the device is the fused head
(_HeadCE, or _HeadCEOM with the output memory): head_ce_fwd already returns lse per token, and the loss is the plain mean
over all N tokens (no ignored targets, weight 1 each), so the z-term is the same mean over the same rows. The backward
needs no kernel change: softcap_ce_bwd3 reads lse only through p = exp(c - lse), so passing lse - log1p(2 c lse) makes it
return gscale * ((1 + 2 c lse) p - onehot) * (1 - t^2), exactly d(CE + c * mean(lse^2)) / dz (lse >= log V - cap > 0, so
the log1p argument is positive). The returned (logged) loss is CE + c * mean(lse^2): the bad-loss check (NaN or > 100) sees
that sum. Evaluation never uses this path (scoring calls model(x) without targets and computes the trusted CE from the
logits); every other training head path refuses a non-zero R133_ZLOSS. Unset or 0: run 119's source bit for bit in
behaviour (the new branches are skipped). Every edit is anchored and must match once.
Usage (repository root): python3 autoresearch/runs/133-zloss-119/support/port133.py
"""
from __future__ import annotations

import hashlib
from pathlib import Path

RUN = Path("autoresearch/runs/133-zloss-119")
PARENT = Path("/mnt/frontier-data/autodata-analysis/taskmix/train_v14.py")
PARENT_SHA = "f0bf1ecf"

EDITS = [
    # 1. the switch and the two helpers, after _head_loss
    ("""    z = logits.gather(1, targets.reshape(-1, 1).long()).float()
    return (lse - LOGIT_SOFTCAP * torch.tanh(z / LOGIT_SOFTCAP)).mean()
""", """    z = logits.gather(1, targets.reshape(-1, 1).long()).float()
    return (lse - LOGIT_SOFTCAP * torch.tanh(z / LOGIT_SOFTCAP)).mean()


# (133) R133_ZLOSS: auxiliary z-loss coefficient c on the fused training head only (PaLM, Chowdhery et al. 2022, sec. 5:
# c = 1e-4). The loss becomes CE + c * mean(lse^2) over the same tokens, lse the log-partition of the softcapped logits.
# 0 (default): run 119's loss and gradient (the branches below are skipped).
ZLOSS = float(os.environ.get("R133_ZLOSS", "0"))


def _head_loss_z(logits: torch.Tensor, lse: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    \"\"\"(133) _head_loss + ZLOSS * mean(lse^2).\"\"\"
    return _head_loss(logits, lse, targets) + ZLOSS * lse.square().mean()


def _zloss_lse(lse: torch.Tensor) -> torch.Tensor:
    \"\"\"(133) The lse the CE backward kernel reads instead of lse: its p = exp(c - lse) becomes (1 + 2 ZLOSS lse) p, which
    adds the z-loss gradient 2 ZLOSS lse p_j (1 - t_j^2) * gscale to every row (lse >= log V - cap > 0).\"\"\"
    return lse - torch.log1p((2.0 * ZLOSS) * lse)
"""),
    # 2. _HeadCE forward
    ("""        logits, lse = head_ce_fwd[2](xn, wT, LOGIT_SOFTCAP)
        t32 = targets.reshape(-1).to(torch.int32)
        ctx.save_for_backward(logits, t32, lse, x, weight)
        return _compiled("head_loss", _head_loss)(logits, lse, t32)
""", """        logits, lse = head_ce_fwd[2](xn, wT, LOGIT_SOFTCAP)
        t32 = targets.reshape(-1).to(torch.int32)
        ctx.save_for_backward(logits, t32, lse, x, weight)
        if ZLOSS:   # (133)
            return _compiled("head_loss_z", _head_loss_z)(logits, lse, t32)
        return _compiled("head_loss", _head_loss)(logits, lse, t32)
"""),
    # 3. _HeadCE backward
    ("""        logits, t32, lse, x, weight = ctx.saved_tensors
        gscale = (gout.float() / logits.shape[0]).reshape(1)
        dz = softcap_ce_bwd3[2](logits, t32, lse, gscale, LOGIT_SOFTCAP, chunk=2048)
""", """        logits, t32, lse, x, weight = ctx.saved_tensors
        gscale = (gout.float() / logits.shape[0]).reshape(1)
        if ZLOSS:   # (133)
            lse = _compiled("zloss_lse", _zloss_lse)(lse)
        dz = softcap_ce_bwd3[2](logits, t32, lse, gscale, LOGIT_SOFTCAP, chunk=2048)
"""),
    # 4. _HeadCEOM forward
    ("""        ctx.save_for_backward(logits, t32, lse, x, weight, code)
        ctx.om_shape = om.shape
        return _compiled("head_loss", _head_loss)(logits, lse, t32)
""", """        ctx.save_for_backward(logits, t32, lse, x, weight, code)
        ctx.om_shape = om.shape
        if ZLOSS:   # (133)
            return _compiled("head_loss_z", _head_loss_z)(logits, lse, t32)
        return _compiled("head_loss", _head_loss)(logits, lse, t32)
"""),
    # 5. _HeadCEOM backward
    ("""        logits, t32, lse, x, weight, code = ctx.saved_tensors
        gscale = (gout.float() / logits.shape[0]).reshape(1)
        dz = softcap_ce_bwd3[2](logits, t32, lse, gscale, LOGIT_SOFTCAP, chunk=2048)
""", """        logits, t32, lse, x, weight, code = ctx.saved_tensors
        gscale = (gout.float() / logits.shape[0]).reshape(1)
        if ZLOSS:   # (133)
            lse = _compiled("zloss_lse", _zloss_lse)(lse)
        dz = softcap_ce_bwd3[2](logits, t32, lse, gscale, LOGIT_SOFTCAP, chunk=2048)
"""),
    # 6. every other head path with targets refuses the switch (the z-term exists only in the fused head)
    ("""            return _HeadCE.apply(x, self.lm_head.weight, targets)
        if om is not None and targets is not None and x.device.type == "neuron":
""", """            return _HeadCE.apply(x, self.lm_head.weight, targets)
        if ZLOSS and targets is not None:
            raise RuntimeError("(133) R133_ZLOSS needs the fused training head (HEAD_FUSED, NKI, neuron device)")
        if om is not None and targets is not None and x.device.type == "neuron":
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
