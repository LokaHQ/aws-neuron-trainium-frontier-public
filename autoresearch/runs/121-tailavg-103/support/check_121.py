"""CPU checks for 121-tailavg-103 (no device; run with TORCH_DEVICE_BACKEND_AUTOLOAD=0 and the venv's bin on PATH).
source:   train.py is exactly run 103's source (f10fa954...) with support/port121.py's edits; inference.py is run 103's.
defaults: with R121_* unset, COOLDOWN_FLOOR is 0.02, EMA_MATRICES is off and the lr multiplier matches run 103's at
          every progress on a fine grid.
ema:      LateGroupEMA with a flat master (world size 1): a short schedule of samples gives the flat average of the
          closed-form recurrence; finalize() writes lerp(master, average, blend) into the master in place and leaves the
          table parameters' blend as run 103's; prime() leaves the master bitwise unchanged; without flats the result is
          bitwise run 103's LateGroupEMA.
floor:    R121_FLOOR=0.08 moves the multiplier's floor to 0.08 and keeps 1.0 before the cooldown.
prepare:  prepare.py's submission check passes for the plain launch command (00-baseline's torch-free lift of it); ruff.
Writes artifacts/local-checks.json only when every check passes.
Usage: PATH=<venv>/bin:$PATH TORCH_DEVICE_BACKEND_AUTOLOAD=0 python autoresearch/runs/121-tailavg-103/support/check_121.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "autoresearch/runs/121-tailavg-103"
PARENT = ROOT / "autoresearch/runs/103-layouts-noom-97"
LAUNCH = "NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py"


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def check_source() -> str:
    sys.path.insert(0, str(RUN / "support"))
    os.chdir(ROOT)
    import port121
    src = (PARENT / "train.py").read_text()
    assert hashlib.sha256(src.encode()).hexdigest().startswith(port121.PARENT_SHA)
    assert port121.render(src) == (RUN / "train.py").read_text(), "train.py differs from port121.py's rendering"
    assert (RUN / "inference.py").read_bytes() == (PARENT / "inference.py").read_bytes()
    return f"train.py = run 103 + {len(port121.EDITS)} port121 edits; inference.py = run 103's"


def run_ema(m, torch, flats: bool, progresses, blend=0.65):
    """A table parameter and (optionally) a flat master through prime, a sample schedule and finalize."""
    g = torch.Generator().manual_seed(0)
    table = torch.nn.Parameter(torch.randn(8, 4, generator=g))
    master = torch.randn(3, 5, generator=g)
    ema = m.LateGroupEMA([("t", table)], 0, 1, flats={"muon_master": master} if flats else None, blend=blend)
    before = master.clone()
    ema.prime()
    assert torch.equal(master, before), "prime() changed the master"
    seen = []
    for step, p in enumerate(progresses):
        with torch.no_grad():
            table.add_(torch.randn(8, 4, generator=g) * 0.1)
            master.add_(torch.randn(3, 5, generator=g) * 0.1)
        ema.update(step, p)
        if p >= ema.start_fraction and (not seen or step - seen[-1][0] >= ema.period):
            seen.append((step, p, master.clone()))
    ema.update(len(progresses) - 1, progresses[-1], force=True)
    live_master = master.clone()
    ema.finalize()
    return table.detach().clone(), master.clone(), live_master, seen, ema


def check_ema(m, torch) -> str:
    progresses = [0.80 + 0.002 * i for i in range(101)]   # 0.80 .. 1.00, samples from 0.9 every 10 updates
    t0, _, _, _, _ = run_ema(m, torch, False, progresses)
    p103 = load(PARENT / "train.py", "train103")
    g = torch.Generator().manual_seed(0)
    table = torch.nn.Parameter(torch.randn(8, 4, generator=g))
    torch.randn(3, 5, generator=g)   # the same generator draws as run_ema's master
    ema = p103.LateGroupEMA([("t", table)], 0, 1, blend=0.65)
    ema.prime()
    for step, p in enumerate(progresses):
        with torch.no_grad():
            table.add_(torch.randn(8, 4, generator=g) * 0.1)
            torch.randn(3, 5, generator=g)
        ema.update(step, p)
    ema.update(len(progresses) - 1, progresses[-1], force=True)
    ema.finalize()
    assert torch.equal(t0, table.detach()), "without flats the table blend is not run 103's"
    t1, final, live, seen, ema1 = run_ema(m, torch, True, progresses)
    assert torch.equal(t0, t1), "the flats changed the table blend"
    # closed-form recurrence of the flat average over the samples LateGroupEMA took
    avg, last = None, None
    for _, p, w in seen:
        if avg is None:
            avg = w.float().clone()
        else:
            rate = -math.expm1(-math.log(2) * (p - last) / ema1.half_life_fraction)
            avg = torch.lerp(avg, w.float(), torch.tensor(rate, dtype=torch.float32))
        last = p
    # forced terminal sample (the last step was already sampled only if it fell on the period)
    if seen[-1][0] != len(progresses) - 1:
        rate = -math.expm1(-math.log(2) * (progresses[-1] - last) / ema1.half_life_fraction)
        avg = torch.lerp(avg, live.float(), torch.tensor(rate, dtype=torch.float32))
    want = torch.lerp(live.float(), avg, 0.65)
    err = (final - want).abs().max().item()
    assert err < 1e-6, f"flat blend off by {err}"
    assert ema1.samples == len(seen) + (seen[-1][0] != len(progresses) - 1)
    return f"{ema1.samples} samples; flat blend matches the recurrence (max err {err:.1e}); table blend bitwise run 103's"


def check_schedule(m) -> str:
    p103 = load(PARENT / "train.py", "train103s")
    assert m.COOLDOWN_FLOOR == 0.02 and not m.EMA_MATRICES
    for i in range(1001):
        p = i / 1000
        assert m.lr_multiplier(10_000, p) == p103.lr_multiplier(10_000, p), p
    return "defaults: floor 0.02, EMA_MATRICES off, lr_multiplier equal to run 103's on 1,001 progress points"


def check_floor() -> str:
    code = ("import importlib.util,sys;s=importlib.util.spec_from_file_location('t',sys.argv[1]);m=importlib.util."
            "module_from_spec(s);sys.modules['t']=m;s.loader.exec_module(m);print(m.COOLDOWN_FLOOR, m.EMA_MATRICES, "
            "m.lr_multiplier(10000,0.2), m.lr_multiplier(10000,0.999999))")
    env = dict(os.environ, R121_FLOOR="0.08", R121_EMA_MATRICES="1")
    out = subprocess.run([sys.executable, "-c", code, str(RUN / "train.py")], capture_output=True, text=True, env=env)
    assert out.returncode == 0, out.stderr[-2000:]
    floor, flag, early, late = out.stdout.split()[-4:]
    assert float(floor) == 0.08 and flag == "True" and float(early) == 1.0 and abs(float(late) - 0.08) < 0.01, out.stdout
    return f"R121_FLOOR=0.08: floor {floor}, multiplier {early} at progress 0.2 and {float(late):.4f} at the end"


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
    checks = {"source": check_source()}
    m = load(RUN / "train.py", "train121")
    import torch
    checks["defaults"] = check_schedule(m)
    checks["ema (CPU)"] = check_ema(m, torch)
    checks["floor"] = check_floor()
    checks["prepare.py check"] = check_prepare()
    checks["ruff"] = check_ruff()
    result = {"status": "passed", "source_sha256": hashlib.sha256((RUN / "train.py").read_bytes()).hexdigest(),
              "inference_sha256": hashlib.sha256((RUN / "inference.py").read_bytes()).hexdigest(),
              "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "seconds": round(time.time() - started, 1), "checks": checks,
              "not_checked": ("The device path: the Anvil owner masters' in-place blend on 64 ranks and the gather of "
                              "publish_masters, which the probe's checkpoint and scores exercise.")}
    (RUN / "artifacts" / "local-checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
