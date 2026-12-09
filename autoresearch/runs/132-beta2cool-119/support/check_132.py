"""CPU checks for 132-beta2cool-119 (no device; run with TORCH_DEVICE_BACKEND_AUTOLOAD=0 and the venv's bin on PATH).
source:   train.py is exactly run 119's source f0bf1ecf... (train_v14.py) with support/port132.py's edits; inference.py is
          run 119's (run 103's).
switch:   R132_COOL_BETA2 unset or empty gives COOL_BETA2 None; 0.99 gives 0.99; the loop calls set_cool_beta2 right
          after set_schedule, before optimizer.step, with lr_multiplier's own cooldown test.
packed:   PackedAnvilAdamW on CPU at world size 1 (collectives are identities), with run 103's AdamW group layout in small:
          three ZeRO tables (embedding 0.995, head 0.96, value embedding 0.995) and two replicated small groups (scalars
          and aux, 0.95), over 12 updates whose agreed progress crosses the cooldown entry (0.5 -> 0.55):
          - unset: masters and small parameters bitwise equal to the parent's (train_v14.py) at every update;
          - 0.99: bitwise equal to the parent's through the last pre-cooldown update; the beta2 in force per group is
            [0.995, 0.96, 0.995] / [0.95, 0.95] before and [0.995, 0.99, 0.995] / [0.99, 0.99] after the boundary;
            every update matches a float64 AdamW reference with that schedule and bias correction 1 - beta2**t (the same
            reference matches the parent with constant beta2, so it is faithful);
          - a target 0.97 raises the head and the scalar groups to 0.97 and leaves the 0.995 groups at 0.995.
anvil:    AnvilAdamW (single process, eager on CPU): the same schedule; bitwise the parent's before the boundary, the
          float64 reference after, the group states' beta2 switched as above.
runner:   support/run_probe.sh exports exactly package_119.MAXCORE02_ENV and R132_COOL_BETA2 from its VALUE argument.
prepare:  prepare.py's submission check passes for the plain launch command (00-baseline's torch-free lift of it); ruff.
Writes artifacts/local-checks.json only when every check passes.
Usage: bash <guard> autoresearch/runs/132-beta2cool-119/support/check_132.py   (from the repository root)
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "autoresearch/runs/132-beta2cool-119"
R119 = ROOT / "autoresearch/runs/119-autodata-103"
LAUNCH = "NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py"
sys.path.insert(0, str(RUN / "support"))
sys.path.insert(0, str(R119 / "support"))
import package_119  # noqa: E402
import port132  # noqa: E402

PROGRESS = [0.1, 0.2, 0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 0.8, 0.9, 1.0]   # agreed progress seen by update k
FIRST_COOL = 6                                                              # first update with progress > 0.5
TABLE_BETAS = [(0.8, 0.995), (0.8, 0.96), (0.8, 0.995)]
TABLE_WD = [0.000299, 0.00299, 0.0]
SMALL = [((14,), (4,)), ((1024,),)]                                         # scalars group, aux group


def load(path: Path, name: str, env: dict):
    saved = {k: os.environ.get(k) for k in env}
    for k, v in env.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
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


def check_source() -> str:
    parent = port132.PARENT.read_text()
    assert hashlib.sha256(parent.encode()).hexdigest().startswith(port132.PARENT_SHA), "parent changed since the port"
    assert (RUN / "train.py").read_text() == port132.render(parent), "train.py is not the port of the parent"
    assert (RUN / "inference.py").read_bytes() == (R119 / "inference.py").read_bytes()
    return f"train.py = train_v14.py {port132.PARENT_SHA} + {len(port132.EDITS)} port132 edits; inference.py = run 119's"


class _Done:
    def wait(self):
        return None


def world1(m):
    """World-size-1 collectives as identities (the CPU check has no process group)."""
    def reduce_scatter_tensor(out, inp, op=None, async_op=False):
        out.copy_(inp)
        return _Done() if async_op else None

    def all_gather_into_tensor(out, inp, async_op=False):
        out.copy_(inp)
        return _Done() if async_op else None

    def all_reduce(t, op=None, async_op=False):
        return _Done() if async_op else None

    m.dist.reduce_scatter_tensor = reduce_scatter_tensor
    m.dist.all_gather_into_tensor = all_gather_into_tensor
    m.dist.all_reduce = all_reduce


def make_params(torch):
    g = torch.Generator().manual_seed(132)
    tables = [torch.nn.Parameter(torch.randn(1024, 1024, generator=g) * 0.02) for _ in TABLE_BETAS]
    small = [[torch.nn.Parameter(torch.randn(*s, generator=g) * 0.5 + 1.0) for s in grp] for grp in SMALL]
    return tables, small


def make_groups(tables, small):
    groups = [dict(kind="adamw", params=[t], lr=0.01, betas=b, eps=1e-10, weight_decay=wd)
              for t, b, wd in zip(tables, TABLE_BETAS, TABLE_WD)]
    groups += [dict(kind="adamw", params=ps, lr=0.02, betas=(0.9, 0.95), eps=1e-10, weight_decay=0.0) for ps in small]
    for grp in groups:
        grp["initial_lr"] = grp["lr"]
    return groups


def grads(torch, k, tables, small):
    """bf16-representable gradients (the table gradients reduce-scatter in TABLE_GRAD_DTYPE), fixed per update k."""
    g = torch.Generator().manual_seed(1000 + k)
    out = []
    for p in tables + [p for grp in small for p in grp]:
        out.append((torch.randn(p.shape, generator=g) * 0.01).to(torch.bfloat16).float())
    return out


def run(m, torch, packed: bool, steps=len(PROGRESS)):
    """Run the optimizer over the schedule as the training loop does; returns per-update fp32 state and beta2 in force."""
    world1(m)
    tables, small = make_params(torch)
    opt = (m.PackedAnvilAdamW if packed else m.AnvilAdamW)(make_groups(tables, small))
    trace = []
    for k in range(steps):
        gs = grads(torch, k, tables, small)
        for p, g in zip(tables + [p for grp in small for p in grp], gs):
            p.grad = g.clone()
        if packed:
            opt.sync_gradients()
        progress = PROGRESS[k]
        lrm = m.lr_multiplier(100 + k, progress)
        opt.set_schedule(lrm, m.anvil_momentum(100 + k, progress))
        if getattr(m, "COOL_BETA2", None) is not None:   # the training loop's (132) call, verbatim condition
            opt.set_cool_beta2(progress > 1.0 - m.COOLDOWN_FRACTION)
        opt.step()
        if packed:
            ws = [opt.table_master(t).clone() for t in tables]
        else:
            ws = [t.detach().clone() for t in tables]
        ws += [p.detach().clone() for grp in small for p in grp]
        b2 = None
        if getattr(m, "COOL_BETA2", None) is not None:
            if packed:
                b2 = ([float(x) for x in opt._tables["b2_dev"][0]],
                      [float(st["b2_dev"][0, 0]) for st in opt._small_state.values()])
            else:
                st = [opt._adamw_state(grp)["beta2"] for grp in opt._adamw_groups]
                b2 = (st[:3], st[3:])
        trace.append((lrm, ws, b2))
    return trace


def reference(torch, lrms, beta2_at):
    """float64 AdamW with the documented update and beta2 schedule; returns per-update parameters."""
    tables, small = make_params(torch)
    params = [t.detach().double().clone() for t in tables] + [p.detach().double().clone() for grp in small for p in grp]
    hp = [(0.01, b, wd) for b, wd in zip(TABLE_BETAS, TABLE_WD)]
    hp += [(0.02, (0.9, 0.95), 0.0) for grp in small for _ in grp]
    ms = [torch.zeros_like(p) for p in params]
    vs = [torch.zeros_like(p) for p in params]
    out = []
    for k, lrm in enumerate(lrms):
        t = k + 1
        gs = [g.double() for g in grads(torch, k, tables, small)]
        for i, (p, g) in enumerate(zip(params, gs)):
            lr0, (b1, b2), wd = hp[i]
            b2 = beta2_at(k, b2)
            lr = lr0 * lrm
            ms[i].mul_(b1).add_(g, alpha=1 - b1)
            vs[i].mul_(b2).add_(g * g, alpha=1 - b2)
            p.mul_(1 - lr * wd).sub_((lr / (1 - b1 ** t)) * ms[i] / ((vs[i] / (1 - b2 ** t)).sqrt() + 1e-10))
        out.append([p.clone() for p in params])
    return out


def max_rel(ws, ref, start):
    """Largest |w - ref| over the update size scale (|w - w0|), so the bound is relative to how far the weights moved."""
    worst = 0.0
    for w, r, w0 in zip(ws, ref, start):
        moved = (r - w0).abs().max().item()
        worst = max(worst, (w.double() - r).abs().max().item() / max(moved, 1e-30))
    return worst


def check_optimizers(torch, parent, unset, cool) -> dict:
    tables, small = make_params(torch)
    start = [t.detach().double() for t in tables] + [p.detach().double() for grp in small for p in grp]
    out = {}
    for packed in (True, False):
        name = "packed" if packed else "anvil"
        a = run(parent, torch, packed)
        b = run(unset, torch, packed)
        c = run(cool, torch, packed)
        lrms = [x[0] for x in a]
        assert lrms == [x[0] for x in c] and lrms[FIRST_COOL - 1] == 1.0 and lrms[FIRST_COOL] < 1.0, lrms
        for k in range(len(PROGRESS)):
            assert all(torch.equal(x, y) for x, y in zip(a[k][1], b[k][1])), f"{name}: unset differs from parent at {k}"
        for k in range(FIRST_COOL):
            assert all(torch.equal(x, y) for x, y in zip(a[k][1], c[k][1])), f"{name}: 0.99 differs before cooldown at {k}"
        assert any(not torch.equal(x, y) for x, y in zip(a[FIRST_COOL][1], c[FIRST_COOL][1])), f"{name}: no change"
        before, after = ([0.995, 0.96, 0.995], [0.95, 0.95]), ([0.995, 0.99, 0.995], [0.99, 0.99])
        for k, (_, _, b2) in enumerate(c):
            want = after if k >= FIRST_COOL else before
            assert all(abs(x - y) < 1e-7 for x, y in zip(b2[0] + b2[1], want[0] + want[1])), (name, k, b2)
        ref_const = reference(torch, lrms, lambda k, b2: b2)
        ref_cool = reference(torch, lrms, lambda k, b2: max(b2, 0.99) if k >= FIRST_COOL else b2)
        e_parent = max(max_rel(a[k][1], ref_const[k], start) for k in range(len(PROGRESS)))
        e_cool = max(max_rel(c[k][1], ref_cool[k], start) for k in range(len(PROGRESS)))
        e_wrong = max_rel(c[-1][1], ref_const[-1], start)
        assert e_parent < 1e-4 and e_cool < 1e-4 and e_wrong > 10 * e_cool, (name, e_parent, e_cool, e_wrong)
        out[name] = (f"unset bitwise parent at all {len(PROGRESS)} updates; 0.99 bitwise parent through update "
                     f"{FIRST_COOL - 1} (progress {PROGRESS[FIRST_COOL - 1]}), beta2 in force tables/small "
                     f"{before} -> {after} from update {FIRST_COOL} (progress {PROGRESS[FIRST_COOL]}); float64 "
                     f"reference error (relative to weight movement): parent {e_parent:.1e}, 0.99 {e_cool:.1e}, 0.99 "
                     f"against the constant-beta2 reference {e_wrong:.1e}")
    # never lowered: a 0.97 target
    cool.COOL_BETA2 = 0.97
    try:
        d = run(cool, torch, True)
    finally:
        cool.COOL_BETA2 = 0.99
    got = d[-1][2][0] + d[-1][2][1]
    assert len(got) == 5 and all(abs(x - y) < 1e-7 for x, y in zip(got, [0.995, 0.97, 0.995, 0.97, 0.97])), got
    out["never lowered"] = (f"target 0.97: beta2 in force after the boundary tables/small "
                            f"{[round(x, 6) for x in d[-1][2][0]]} / {[round(x, 6) for x in d[-1][2][1]]}")
    return out


def check_switch(unset, empty, cool) -> str:
    assert unset.COOL_BETA2 is None and empty.COOL_BETA2 is None and cool.COOL_BETA2 == 0.99
    src = (RUN / "train.py").read_text()
    loop = ("        optimizer.set_schedule(lrm, anvil_momentum(step, synced_progress))\n"
            "        if COOL_BETA2 is not None:   # (132) every rank agrees on synced_progress\n"
            "            optimizer.set_cool_beta2(synced_progress > 1.0 - COOLDOWN_FRACTION)\n"
            "        optimizer.step()\n")
    assert src.count(loop) == 1, "set_cool_beta2 is not between set_schedule and step"
    assert len(re.findall(r"set_cool_beta2\(", src)) == 3   # two definitions, one call
    for p in (0.0, 0.25, 0.5):
        assert cool.lr_multiplier(10_000, p) == 1.0
    assert cool.lr_multiplier(10_000, 0.5 + 1e-6) <= 1.0
    bc = {t: 1 - 0.99 ** t for t in (500, 1000, 1045, 9000)}
    return (f"COOL_BETA2 unset None, empty None, '0.99' {cool.COOL_BETA2}; the loop call sits between set_schedule and "
            f"step; 1 - 0.99**t at t=1000: {bc[1000]:.6f} (bias correction ~1 when the probe's cooldown starts)")


def check_runner() -> str:
    text = (RUN / "support/run_probe.sh").read_text()
    exports = [ln for ln in text.splitlines() if ln.startswith("export R119_")]
    assert len(exports) == 1, exports
    got = dict(tok.split("=", 1) for tok in shlex.split(exports[0][len("export "):]))
    assert got == package_119.MAXCORE02_ENV, (got, package_119.MAXCORE02_ENV)
    assert text.count('export R132_COOL_BETA2="$beta2"\n') == 1 and "budget=1800\n" in text
    assert "out/probe/$attempt" in text and "attempt=probe-1800-" in text
    return f"run_probe.sh exports the {len(got)} maxcore02 switches exactly, R132_COOL_BETA2 from VALUE, budget 1800"


def check_prepare() -> str:
    lifted = ROOT / "autoresearch/runs/00-baseline/support/submission_check_static_2026_10_25.py"
    out = subprocess.run([sys.executable, "-I", str(lifted), str(ROOT / "prepare.py"), str(RUN / "train.py"),
                          str(RUN / "inference.py"), LAUNCH], capture_output=True, text=True)
    assert out.returncode == 0 and "check passed" in out.stdout, out.stdout + out.stderr
    return "check passed (prepare.check_submission, lifted without torch)"


def check_ruff() -> str:
    out = subprocess.run(["/home/ubuntu/workspace/native_venv/bin/ruff", "check", str(RUN / "train.py"),
                          str(RUN / "inference.py"), str(RUN / "support")], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout
    return out.stdout.strip()


def main() -> int:
    started = time.time()
    os.chdir(ROOT)
    checks = {"source": check_source()}
    import torch
    parent = load(port132.PARENT, "train119p", {"R132_COOL_BETA2": None})
    unset = load(RUN / "train.py", "train132u", {"R132_COOL_BETA2": None})
    empty = load(RUN / "train.py", "train132e", {"R132_COOL_BETA2": ""})
    cool = load(RUN / "train.py", "train132c", {"R132_COOL_BETA2": "0.99"})
    checks["switch"] = check_switch(unset, empty, cool)
    for name, text in check_optimizers(torch, parent, unset, cool).items():
        checks[f"optimizer ({name}, CPU)"] = text
    checks["runner"] = check_runner()
    checks["prepare.py check"] = check_prepare()
    checks["ruff"] = check_ruff()
    result = {"status": "passed", "source_sha256": hashlib.sha256((RUN / "train.py").read_bytes()).hexdigest(),
              "inference_sha256": hashlib.sha256((RUN / "inference.py").read_bytes()).hexdigest(),
              "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "seconds": round(time.time() - started, 1), "checks": checks,
              "not_checked": ("The device path: the Neuron compile of the tensor-beta2 graphs (table_adamw_b2, "
                              "small_adamw_b2_*: same operations as the parent's, beta2 read from a [2, n] fp32 input), "
                              "their bitwise agreement with the constant-beta2 graphs before the boundary on device, "
                              "and the host-to-device beta2 copy at the boundary; the probe's train.log line "
                              "'(132) cooldown beta2 on at update N' records the switch.")}
    (RUN / "artifacts" / "local-checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
