"""CPU checks for 131-scalarwarm-119 (no device; run through the CPU guard, which keeps the Neuron backend unloaded).
source:   train.py is exactly run 119's source f0bf1ecf... with support/port131.py's edits; inference.py is run 119's.
switch:   R131_SCALAR_WARMUP evaluates to 0 unset and 200 at 200; the "scalar_warmup" key goes on exactly the SCALAR_LR and
          AUX_SCALAR_LR group dicts and only when the switch is > 0.
packed:   PackedAnvilAdamW._small_step (the 64-rank path, whose on-device AdamW derives lr from lrm and initial_lr and never
          reads group["lr"]), on CPU with a constant unit gradient so each update moves a parameter by its effective lr:
          a warmed group moves by base * lr_multiplier(s) * min(1, (s + 1) / 200), an unmarked group by base *
          lr_multiplier(s); with the switch off every update is bitwise the parent module's.
single:   AnvilAdamW (the single-process path, which reads group["lr"]) through set_schedule + step: the same values, and
          bitwise the parent with the switch off.
runner:   support/run_probe.sh exports exactly package_119.MAXCORE02_ENV and R131_SCALAR_WARMUP from its argument.
prepare:  prepare.py's submission check passes for the plain launch command (00-baseline's torch-free lift of it); ruff.
Writes artifacts/local-checks.json only when every check passes.
Usage (repository root): bash <scratchpad>/run_guarded.sh autoresearch/runs/131-scalarwarm-119/support/check_131.py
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
import types
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "autoresearch/runs/131-scalarwarm-119"
RUN119 = ROOT / "autoresearch/runs/119-autodata-103"
LAUNCH = "NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py"
K = 200
STEPS = (0, 99, 199, 500)
sys.path.insert(0, str(RUN / "support"))
sys.path.insert(0, str(RUN119 / "support"))
import package_119  # noqa: E402
import port131  # noqa: E402


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def check_source() -> str:
    parent = port131.PARENT.read_text()
    assert hashlib.sha256(parent.encode()).hexdigest().startswith(port131.PARENT_SHA), "parent changed since the port"
    assert (RUN / "train.py").read_text() == port131.render(parent), "train.py is not the port of the parent"
    assert (RUN / "inference.py").read_bytes() == (RUN119 / "inference.py").read_bytes()
    return f"train.py = run 119 {port131.PARENT_SHA} + {len(port131.EDITS)} port131 edits; inference.py = run 119's"


def check_switch() -> str:
    src = (RUN / "train.py").read_text()
    lines = [ln for ln in src.splitlines() if re.match(r"R131_SCALAR_WARMUP\s*=", ln)]
    assert len(lines) == 1, lines
    values = {}
    saved = os.environ.pop("R131_SCALAR_WARMUP", None)
    for v in (None, "0", str(K)):
        if v is not None:
            os.environ["R131_SCALAR_WARMUP"] = v
        scope = {"os": os}
        exec(lines[0], scope)
        values[v or "unset"] = scope["R131_SCALAR_WARMUP"]
        os.environ.pop("R131_SCALAR_WARMUP", None)
    if saved is not None:
        os.environ["R131_SCALAR_WARMUP"] = saved
    assert values == {"unset": 0, "0": 0, str(K): K}, values
    marked = [ln.strip() for ln in src.splitlines() if "**scalar_warm" in ln]
    assert marked == ["lr=SCALAR_LR, betas=(0.9, 0.95), eps=1e-10, weight_decay=0.0, **scalar_warm),",
                      "lr=AUX_SCALAR_LR, betas=(0.9, 0.95), eps=1e-10, weight_decay=0.0, **scalar_warm),"], marked
    assert src.count('scalar_warm = {"scalar_warmup": R131_SCALAR_WARMUP} if R131_SCALAR_WARMUP > 0 else {}') == 1
    assert src.count('group.get("scalar_warmup")') == 2   # _adamw_step and _small_step, the only readers
    return f"R131_SCALAR_WARMUP unset {values['unset']}, 0 -> {values['0']}, {K} -> {values[str(K)]}; key only on the two scalar groups"


def packed_run(m, torch, groups, n):
    """PackedAnvilAdamW._small_step for each group (float64 params, unit gradient), lrm a device-style 0-d fp32 tensor."""
    fake = types.SimpleNamespace(_small_state={})
    params = [[torch.zeros(3, dtype=torch.float64)] for _ in groups]
    lrm_dev = torch.ones((), dtype=torch.float32)
    out = []
    for s in range(n):
        lrm_dev.fill_(m.lr_multiplier(s, s / n))
        before = [p[0].clone() for p in params]
        for group, ps in zip(groups, params):
            ps[0].grad = torch.ones_like(ps[0])
            m.PackedAnvilAdamW._small_step(fake, group, ps, lrm_dev)
        out.append([(b - p[0]) for b, p in zip(before, params)])
    return out


def single_run(m, torch, specs, n):
    """AnvilAdamW (adamw groups only) through set_schedule + step, float64 params, unit gradient."""
    params = [torch.nn.Parameter(torch.zeros(3, dtype=torch.float64)) for _ in specs]
    groups = []
    for p, (lr, extra) in zip(params, specs):
        g = dict(kind="adamw", params=[p], lr=lr, betas=(0.9, 0.95), eps=1e-10, weight_decay=0.0, **extra)
        g["initial_lr"] = g["lr"]
        groups.append(g)
    opt = m.AnvilAdamW(groups)
    for group in opt.param_groups:
        group["initial_lr"] = group["lr"]
    out = []
    for s in range(n):
        opt.set_schedule(m.lr_multiplier(s, s / n), 0.9)
        before = [p.detach().clone() for p in params]
        for p in params:
            p.grad = torch.ones_like(p)
        opt.step()
        out.append([(b - p.detach()) for b, p in zip(before, params)])
    return out


def group(lr, warm):
    g = dict(kind="adamw", params=[], lr=lr, initial_lr=lr, betas=(0.9, 0.95), eps=1e-10, weight_decay=0.0)
    if warm:
        g["scalar_warmup"] = warm
    return g


def expect(m, base, s, n, warm):
    return base * m.lr_multiplier(s, s / n) * (min(1.0, (s + 1) / warm) if warm else 1.0)


def check_packed(m, parent, torch) -> dict:
    n = max(STEPS) + 1
    bases = (m.SCALAR_LR, m.AUX_SCALAR_LR, 0.5)   # scalar group, aux group, an unmarked group (embedding-like)
    on = packed_run(m, torch, [group(bases[0], K), group(bases[1], K), group(bases[2], 0)], n)
    table = {}
    for s in range(n):
        for i, (base, warm) in enumerate(zip(bases, (K, K, 0))):
            got = float(on[s][i].mean())
            want = expect(m, base, s, n, warm)
            assert abs(got - want) <= 1e-6 * want + 1e-12, (s, i, got, want)
            assert torch.equal(on[s][i], on[s][i][0].expand(3))
        if s in STEPS:
            table[f"step {s}"] = {"lr_multiplier": m.lr_multiplier(s, s / n),
                                  "warmup": min(1.0, (s + 1) / K),
                                  "scalar (0.25)": float(on[s][0].mean()),
                                  "aux (0.0625)": float(on[s][1].mean()),
                                  "unmarked (0.5)": float(on[s][2].mean())}
    # Switch off: no key on any group; every move bitwise equal to the parent module's _small_step.
    off = packed_run(m, torch, [group(b, 0) for b in bases], n)
    ref = packed_run(parent, torch, [group(b, 0) for b in bases], n)
    assert all(torch.equal(a, b) for row_a, row_b in zip(off, ref) for a, b in zip(row_a, row_b)), "off != parent"
    # After the warmup the on-device factor is exactly 1.0 in fp32 (so lrm * warm == lrm bitwise), and below 1 before.
    for t in range(n):
        tt = torch.tensor(float(t), dtype=torch.float32)
        warm = torch.clamp((tt + 1.0) / float(K), max=1.0)
        lrm = torch.tensor(m.lr_multiplier(t, t / n), dtype=torch.float32)
        assert (float(warm) == 1.0) == (t >= K - 1), (t, float(warm))
        if t >= K - 1:
            assert torch.equal(lrm * warm, lrm)
    # The parameter moves then match the unwarmed path's to float64 rounding (the parameters themselves differ).
    assert all(abs(float(on[s][i].mean()) - float(off[s][i].mean())) <= 1e-12 for s in range(K, n) for i in (0, 1))
    return {"effective lr (per-update move, unit gradient)": table,
            "tolerance": "relative 1e-6 at every update 0..500",
            "switch off": "bitwise the parent module's PackedAnvilAdamW._small_step over 501 updates",
            "after warmup": (f"the on-device factor is exactly 1.0 from t = {K - 1} (lrm * warm == lrm bitwise); moves "
                             f"at updates {K}..{n - 1} equal the unwarmed path's to 1e-12")}


def check_single(m, parent, torch) -> str:
    n = max(STEPS) + 1
    specs = [(m.SCALAR_LR, {"scalar_warmup": K}), (m.AUX_SCALAR_LR, {"scalar_warmup": K}), (0.5, {})]
    on = single_run(m, torch, specs, n)
    for s in range(n):
        for i, (base, extra) in enumerate(specs):
            got = float(on[s][i].mean())
            want = expect(m, base, s, n, extra.get("scalar_warmup", 0))
            assert abs(got - want) <= 1e-9 * want + 1e-12, (s, i, got, want)
    off_specs = [(b, {}) for b, _ in specs]
    off, ref = single_run(m, torch, off_specs, n), single_run(parent, torch, off_specs, n)
    assert all(torch.equal(a, b) for row_a, row_b in zip(off, ref) for a, b in zip(row_a, row_b)), "off != parent"
    return ("AnvilAdamW: warmed groups move by base*lrm*min(1,(s+1)/200), unmarked by base*lrm (float64, rel 1e-9, "
            "updates 0..500); switch off bitwise the parent over 501 updates")


def check_runner() -> str:
    text = (RUN / "support/run_probe.sh").read_text()
    exports = [ln for ln in text.splitlines() if ln.startswith("export R119_")]
    assert len(exports) == 1, exports
    got = dict(tok.split("=", 1) for tok in shlex.split(exports[0][len("export "):]))
    assert got == package_119.MAXCORE02_ENV, (got, package_119.MAXCORE02_ENV)
    assert text.count('export R131_SCALAR_WARMUP="$warmup"') == 1 and "budget=1800\n" in text
    plan = json.loads((RUN / "artifacts/experiment-plan.json").read_text())
    assert [(a["label"], a["R131_SCALAR_WARMUP"]) for a in plan["attempts"]] == [("scalarwarm200", K)]
    return f"run_probe.sh exports the {len(got)} maxcore02 switches exactly and R131_SCALAR_WARMUP from its argument"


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
    os.environ.pop("R131_SCALAR_WARMUP", None)
    checks = {"source": check_source(), "switch": check_switch()}
    m = load(RUN / "train.py", "train131")
    parent = load(port131.PARENT, "train119v14")
    import torch
    assert m.R131_SCALAR_WARMUP == 0
    checks["packed small AdamW (CPU)"] = check_packed(m, parent, torch)
    checks["single-process AnvilAdamW (CPU)"] = check_single(m, parent, torch)
    checks["runner"] = check_runner()
    checks["prepare.py check"] = check_prepare()
    checks["ruff"] = check_ruff()
    result = {"status": "passed", "source_sha256": hashlib.sha256((RUN / "train.py").read_bytes()).hexdigest(),
              "inference_sha256": hashlib.sha256((RUN / "inference.py").read_bytes()).hexdigest(),
              "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "seconds": round(time.time() - started, 1), "checks": checks,
              "not_checked": ("The device path: the Neuron compile of the new small graph small_adamw_warm_* (same ops as "
                              "_small_adamw_dev plus one clamp and one multiply on 0-d tensors) and the 64-rank run; "
                              "setup_optimizer on the full model (the group marking is checked on the source text).")}
    (RUN / "artifacts" / "local-checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
