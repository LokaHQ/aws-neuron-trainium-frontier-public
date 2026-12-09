"""Write run 131's train.py: run 119's source f0bf1ecf (run 103's model with 119's layout switches; probed under the
maxcore02 configuration) with one switch, a learning-rate warmup for the two scalar AdamW groups only (plan item A1).
R131_SCALAR_WARMUP=K multiplies the learning rate of the SCALAR_LR group (block_scales, ve_lambdas, mem_gain) and of the
AUX_SCALAR_LR group (smear gate, mem_ctx, skip weights, OM gains) by min(1, (step + 1) / K) during their first K updates, on
top of lr_multiplier; the embedding, head, value-embedding and Muon matrix groups are unchanged. Several probes on this
architecture went unstable within 300 updates (negative s0/s1 minima in the health lines), and run 124's new gain diverged
at the scalar rate; the stability literature (Wortsman et al. 2023; OLMo 2) attributes such failures to too-large early
steps on these parameters.
The 64-rank run uses PackedAnvilAdamW, whose small-group AdamW (_small_adamw_dev) derives lr on device from the shared
``lrm`` tensor and the group's initial_lr: it never reads group["lr"]. The warmup therefore goes in on device there, from the
group's own update counter ``t`` (t = step before the update), in a wrapper that calls the parent's _small_adamw_dev with
``lrm * min(1, (t + 1) / K)``: no host-to-device copy per step, and the parent's update math. The single-process
AnvilAdamW (_adamw_step) applies the same factor from its own state["step"] (= step + 1 there). Only groups that carry the
"scalar_warmup" key take either path, and the key is added only when K > 0: unset (or 0), run 119's source bit for bit.
Every edit is anchored and must match once.
Usage (repository root): python3 autoresearch/runs/131-scalarwarm-119/support/port131.py
"""
from __future__ import annotations

import hashlib
from pathlib import Path

RUN = Path("autoresearch/runs/131-scalarwarm-119")
PARENT = Path("/mnt/frontier-data/autodata-analysis/taskmix/train_v14.py")
PARENT_SHA = "f0bf1ecf"

EDITS = [
    # 1. The switch.
    ("""SCALAR_LR = 0.25
AUX_SCALAR_LR = 0.0625
""", """SCALAR_LR = 0.25
AUX_SCALAR_LR = 0.0625
# (131) R131_SCALAR_WARMUP=K: the SCALAR_LR and AUX_SCALAR_LR AdamW groups take an extra linear warmup
# min(1, (step + 1) / K) on top of lr_multiplier during their first K updates; 0 (default) is run 119's schedule.
R131_SCALAR_WARMUP = int(os.environ.get("R131_SCALAR_WARMUP", "0"))
if R131_SCALAR_WARMUP < 0:
    raise ValueError("R131_SCALAR_WARMUP must be >= 0")
"""),
    # 2. Mark the two scalar groups (no key at all when the switch is off).
    ("""        param_groups = [
            dict(kind="adamw", params=embed_params,
""", """        # (131) the scalar groups carry their warmup length; absent when R131_SCALAR_WARMUP is off.
        scalar_warm = {"scalar_warmup": R131_SCALAR_WARMUP} if R131_SCALAR_WARMUP > 0 else {}
        param_groups = [
            dict(kind="adamw", params=embed_params,
"""),
    ("""            dict(kind="adamw", params=[self.block_scales] + ve_lambdas,
                 lr=SCALAR_LR, betas=(0.9, 0.95), eps=1e-10, weight_decay=0.0),
            dict(kind="adamw", params=aux_params,
                 lr=AUX_SCALAR_LR, betas=(0.9, 0.95), eps=1e-10, weight_decay=0.0),
""", """            dict(kind="adamw", params=[self.block_scales] + ve_lambdas,
                 lr=SCALAR_LR, betas=(0.9, 0.95), eps=1e-10, weight_decay=0.0, **scalar_warm),
            dict(kind="adamw", params=aux_params,
                 lr=AUX_SCALAR_LR, betas=(0.9, 0.95), eps=1e-10, weight_decay=0.0, **scalar_warm),
"""),
    # 3. Single-process AnvilAdamW: the factor on the host lr (state["step"] is step + 1 here).
    ("""        state["step"] += 1
        lr = group["lr"]
""", """        state["step"] += 1
        lr = group["lr"]
        if group.get("scalar_warmup"):   # (131) scalar-group warmup min(1, (step + 1) / K)
            lr = lr * min(1.0, state["step"] / group["scalar_warmup"])
"""),
    # 4. The on-device small AdamW of PackedAnvilAdamW: a wrapper that scales lrm by the warmup from t.
    ("""def _table_adamw(g, w, m, v, lrm, t, hparams, bad=None):
""", """def _small_adamw_dev_warm(ps, grads, exp_avgs, exp_avg_sqs, lrm, t, lr0: float, beta1: float,
                          beta2: float, eps: float, wd: float, bad=None, warmup: float = 1.0):
    \"\"\"(131) `_small_adamw_dev` with lrm scaled by min(1, (t + 1) / warmup); t counts the group's updates so far.\"\"\"
    warm = torch.clamp((t + 1.0) / warmup, max=1.0)
    _small_adamw_dev(ps, grads, exp_avgs, exp_avg_sqs, lrm * warm, t, lr0, beta1, beta2, eps, wd, bad)


def _table_adamw(g, w, m, v, lrm, t, hparams, bad=None):
"""),
    ("""        if any(p.grad is None for p in params):
            raise RuntimeError("small AdamW group expects every gradient each step")
""", """        if any(p.grad is None for p in params):
            raise RuntimeError("small AdamW group expects every gradient each step")
        if group.get("scalar_warmup"):   # (131) the scalar groups' warmup, on device from the group's own t
            fn = (_compiled(f"small_adamw_warm_{len(params)}_{key}", _small_adamw_dev_warm)
                  if p0.device.type == "neuron" else _small_adamw_dev_warm)
            fn([p.detach() for p in params], [p.grad for p in params], st["exp_avg"], st["exp_avg_sq"],
               lrm, st["t"], *st["hp"], _guard_counter("small", p0.device), float(group["scalar_warmup"]))
            return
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
