"""Write run 132's train.py: run 119's source f0bf1ecf (run 103's model with 119's layout switches; the maxcore02
configuration) with one switch on the AdamW second-moment decay during the LR cooldown (plan item A7; Dremov et al. 2025,
on cooldowns: raising AdamW's beta2 in the cooldown gives consistent gains).

R132_COOL_BETA2 (unset or empty: run 119's source bit for bit): while the agreed progress is past the cooldown entry
(progress > 1 - COOLDOWN_FRACTION, lr_multiplier's own test), every AdamW group uses beta2 = max(its own beta2, target):
a group is only ever raised, never lowered. The AdamW groups are the embedding, lm_head, value-embedding, scalar and aux
groups (run 103: beta2 0.995, 0.96, 0.995, 0.95, 0.95). Not touched: the Anvil/Muon matrices, and the hashed host-memory
tables, which have their own row Adam (HOSTMEM_BETAS).

Paths that update those groups and how the switch reaches each:
- PackedAnvilAdamW (every multi-rank run): the ZeRO tables (`_table_adamw`) and the replicated small groups
  (`_small_adamw_dev`) take beta2 as a compile-time Python constant. With the switch set they run variants that read
  beta2 and 1 - beta2 from fp32 device tensors instead (`_table_adamw_b2`, `_small_adamw_dev_b2`: the same operations in
  the same order, compiled once at the first update, which the budget excludes), and `set_cool_beta2` writes the raised
  values from the host once, at the boundary: no mid-run recompile.
- AnvilAdamW (single process only): `set_cool_beta2` rewrites the group states' beta2 / 1 - beta2 (eager, NKI and compiled
  small paths read them from the state each step).
Bias correction keeps the existing formula 1 - beta2**t with the beta2 in force and the global step t: the probe's cooldown
starts near update 1,000, where 1 - 0.99**t differs from 1 by < 5e-5, so the switch does not jolt the step size.
Every edit is anchored and must match once.
Usage (repository root): python3 autoresearch/runs/132-beta2cool-119/support/port132.py
"""
from __future__ import annotations

import hashlib
from pathlib import Path

RUN = Path("autoresearch/runs/132-beta2cool-119")
PARENT = Path("/mnt/frontier-data/autodata-analysis/taskmix/train_v14.py")
PARENT_SHA = "f0bf1ecf"

EDITS = [
    # 1. the switch
    ("""COOLDOWN_FLOOR = 0.02
""", """COOLDOWN_FLOOR = 0.02
# (132) R132_COOL_BETA2: during the LR cooldown (agreed progress > 1 - COOLDOWN_FRACTION) every AdamW group uses
# beta2 = max(its beta2, R132_COOL_BETA2) (raised only, never lowered); Muon/Anvil matrices and the host-memory rows keep
# theirs. Bias correction stays 1 - beta2**t with the beta2 in force. Unset or empty: run 119's optimizer.
_R132_COOL_BETA2 = os.environ.get("R132_COOL_BETA2", "")
COOL_BETA2 = float(_R132_COOL_BETA2) if _R132_COOL_BETA2 else None
if COOL_BETA2 is not None and not 0.0 < COOL_BETA2 < 1.0:
    raise ValueError(f"R132_COOL_BETA2 must lie in (0, 1): {_R132_COOL_BETA2!r}")


def cool_beta2(beta2: float, cool: bool) -> float:
    \"\"\"(132) The beta2 in force for a group whose own beta2 is ``beta2``.\"\"\"
    return max(beta2, COOL_BETA2) if cool and COOL_BETA2 is not None else beta2
"""),
    # 2. AnvilAdamW (single process): rewrite the cached group states
    ("""        for group in self._anvil_groups:
            group["momentum"] = momentum

    @torch.no_grad()
    def _adamw_state(self, group):
""", """        for group in self._anvil_groups:
            group["momentum"] = momentum

    @torch.no_grad()
    def set_cool_beta2(self, cool: bool) -> None:
        \"\"\"(132) Switch every AdamW group's state to the beta2 in force (state is created here if not yet).\"\"\"
        if cool == getattr(self, "_cool_on", False):
            return
        self._cool_on = cool
        for group in self._adamw_groups:
            state = self._adamw_state(group)
            beta2 = cool_beta2(float(group["betas"][1]), cool)
            state["beta2"], state["one_minus_beta2"] = beta2, 1 - beta2
        print0(f"(132) cooldown beta2 {'on' if cool else 'off'}: "
               f"{[self._adamw_state(g)['beta2'] for g in self._adamw_groups]}")

    @torch.no_grad()
    def _adamw_state(self, group):
"""),
    # 3. tensor-beta2 variants of the packed optimizer's two AdamW helpers
    ("""class PackedAnvilAdamW(torch.optim.Optimizer):
""", """def _small_adamw_dev_b2(ps, grads, exp_avgs, exp_avg_sqs, lrm, t, b2t, lr0: float, beta1: float,
                        beta2: float, eps: float, wd: float, bad=None):
    \"\"\"(132) `_small_adamw_dev` with beta2 and 1 - beta2 read from the fp32 device tensor ``b2t`` = [[beta2], [1 - beta2]]
    (the constant ``beta2`` is unused): the same operations, so the beta2 switch is a runtime input, not a recompile.\"\"\"
    b2, omb2 = b2t[0, 0], b2t[1, 0]
    t.add_(1.0)
    lr = lrm * lr0
    bias1 = 1.0 - torch.pow(torch.full_like(t, beta1), t)
    bias2 = 1.0 - torch.pow(b2, t)
    for p, g, a, b in zip(ps, grads, exp_avgs, exp_avg_sqs):
        g = _guarded(g, bad)
        p.mul_(1.0 - lr * wd)
        a.lerp_(g, 1.0 - beta1)
        b.lerp_(g.square(), omb2)
        p.sub_((lr / bias1) * a / ((b / bias2).sqrt() + eps))


def _table_adamw_b2(g, w, m, v, lrm, t, hparams, b2t, bad=None):
    \"\"\"(132) `_table_adamw` with table i's beta2 and 1 - beta2 read from the fp32 device tensor ``b2t`` = [[beta2...],
    [1 - beta2...]] (the constants in ``hparams`` give lr, beta1, eps and wd); addcmul_(omb2*g, g) is
    addcmul_(g, g, value=omb2).\"\"\"
    b2, omb2 = b2t[0], b2t[1]
    t.add_(1.0)
    outs = []
    for i, (lr0, beta1, _beta2, eps, wd) in enumerate(hparams):
        gi = _guarded(g[i].float(), bad)
        lr = lrm * lr0
        m[i].mul_(beta1).add_(gi, alpha=1.0 - beta1)
        v[i].mul_(b2[i]).addcmul_(gi * omb2[i], gi)
        bias1 = 1.0 - torch.pow(torch.full_like(t, beta1), t)
        bias2 = 1.0 - torch.pow(b2[i], t)
        denom = v[i].sqrt() * torch.rsqrt(bias2) + eps
        w[i].mul_(1.0 - lr * wd).sub_((lr / bias1) * m[i] / denom)
        outs.append(w[i].to(COMM_DTYPE))
    return torch.stack(outs).reshape(-1)


def _beta2_tensors(values, device):
    \"\"\"(132) Host and device fp32 [beta2...] and [1 - beta2...] (1 - beta2 rounded from float64, as the constants).\"\"\"
    host = torch.tensor([[b for b in values], [1.0 - b for b in values]], dtype=torch.float32)
    dev = torch.zeros(host.shape, dtype=torch.float32, device=device)
    dev.copy_(host)
    return host, dev


class PackedAnvilAdamW(torch.optim.Optimizer):
"""),
    # 4. packed optimizer: per-table beta2 tensors
    ("""        self._lrm_last = 1.0
""", """        self._lrm_last = 1.0
        self._cool_on = False   # (132)
        if COOL_BETA2 is not None and self._tables is not None:
            tab = self._tables
            tab["b2_host"], tab["b2_dev"] = _beta2_tensors([hp[2] for hp in tab["hparams"]], device)
"""),
    # 5. packed optimizer: the boundary switch
    ("""        for group in self._anvil_groups:
            group["momentum"] = momentum
        self._lrm = lrm
""", """        for group in self._anvil_groups:
            group["momentum"] = momentum
        self._lrm = lrm

    @torch.no_grad()
    def set_cool_beta2(self, cool: bool) -> None:
        \"\"\"(132) Write the beta2 in force into the table and small-group tensors (once per change, from the host).\"\"\"
        if COOL_BETA2 is None or cool == self._cool_on:
            return
        self._cool_on = cool
        tab = self._tables
        report = []
        if tab is not None:
            for i, hp in enumerate(tab["hparams"]):
                beta2 = cool_beta2(hp[2], cool)
                tab["b2_host"][0, i], tab["b2_host"][1, i] = beta2, 1.0 - beta2
                report.append(("table", hp[2], beta2))
            tab["b2_dev"].copy_(tab["b2_host"])
        for st in self._small_state.values():
            beta2 = cool_beta2(st["hp"][2], cool)
            st["b2_host"][0, 0], st["b2_host"][1, 0] = beta2, 1.0 - beta2
            st["b2_dev"].copy_(st["b2_host"])
            report.append(("small", st["hp"][2], beta2))
        print0(f"(132) cooldown beta2 {'on' if cool else 'off'} at update {self._step_index}: {report}")
"""),
    # 6. packed optimizer: small groups through the tensor-beta2 variant
    ("""        if any(p.grad is None for p in params):
            raise RuntimeError("small AdamW group expects every gradient each step")
""", """        if any(p.grad is None for p in params):
            raise RuntimeError("small AdamW group expects every gradient each step")
        if COOL_BETA2 is not None:   # (132) beta2 as a runtime tensor
            if "b2_dev" not in st:
                st["b2_host"], st["b2_dev"] = _beta2_tensors([cool_beta2(st["hp"][2], self._cool_on)], p0.device)
            fn = (_compiled(f"small_adamw_b2_{len(params)}_{key}", _small_adamw_dev_b2)
                  if p0.device.type == "neuron" else _small_adamw_dev_b2)
            fn([p.detach() for p in params], [p.grad for p in params], st["exp_avg"], st["exp_avg_sq"],
               lrm, st["t"], st["b2_dev"], *st["hp"], _guard_counter("small", p0.device))
            return
"""),
    # 7. packed optimizer: tables through the tensor-beta2 variant
    ("""            out = fn(tab["grad"].view(len(tab["params"]), rows, cols), tab["master"], tab["m"], tab["v"],
                     self._lrm_dev, tab["t"], tab["hparams"], _guard_counter("tables", tab["master"].device))
""", """            if COOL_BETA2 is None:
                out = fn(tab["grad"].view(len(tab["params"]), rows, cols), tab["master"], tab["m"], tab["v"],
                         self._lrm_dev, tab["t"], tab["hparams"], _guard_counter("tables", tab["master"].device))
            else:   # (132) beta2 as runtime tensors
                fn = _compiled("table_adamw_b2", _table_adamw_b2) if tab["neuron"] else _table_adamw_b2
                out = fn(tab["grad"].view(len(tab["params"]), rows, cols), tab["master"], tab["m"], tab["v"],
                         self._lrm_dev, tab["t"], tab["hparams"], tab["b2_dev"],
                         _guard_counter("tables", tab["master"].device))
"""),
    # 8. training loop: the cooldown's own entry test on the agreed progress
    ("""        optimizer.set_schedule(lrm, anvil_momentum(step, synced_progress))
""", """        optimizer.set_schedule(lrm, anvil_momentum(step, synced_progress))
        if COOL_BETA2 is not None:   # (132) every rank agrees on synced_progress
            optimizer.set_cool_beta2(synced_progress > 1.0 - COOLDOWN_FRACTION)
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
