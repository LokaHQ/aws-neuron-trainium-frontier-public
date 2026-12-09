"""CPU checks for 137-optstack-119 (no device, no torch import).
source:   train.py is exactly run 119's v16 source 7cd4167d... with support/port137.py's two edits; inference.py is run 103's
          (as in the maxcore-04 package).
switch:   MATRIX_LR and WEIGHT_DECAY evaluate to 0.04375 and 0.0299 unset (bitwise run 119's) and to 0.0328125 and 0.01495
          with R137_MATRIX_LR_MULT=0.75 and R137_WD_MULT=0.5; each is the only assignment of its name, and the Muon/Anvil
          update still reads both.
runner:   support/run_full.sh exports exactly package_119.MAXCORE04_ENV, the switches of 119 full-14400-maxcore04-01.
prepare:  prepare.py's submission check passes for the plain launch command (00-baseline's torch-free lift of it); ruff.
Writes artifacts/local-checks.json only when every check passes.
Usage (repository root): python3 autoresearch/runs/137-optstack-119/support/check_137.py
"""
from __future__ import annotations

import hashlib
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
RUN = ROOT / "autoresearch/runs/137-optstack-119"
PARENT = ROOT / "autoresearch/runs/119-autodata-103"
LAUNCH = "NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py"
SWITCHES = {"MATRIX_LR": ("R137_MATRIX_LR_MULT", 0.04375, "0.75"), "WEIGHT_DECAY": ("R137_WD_MULT", 0.0299, "0.5")}
sys.path.insert(0, str(RUN / "support"))
sys.path.insert(0, str(PARENT / "support"))
import package_119  # noqa: E402
import port137  # noqa: E402


def check_source() -> str:
    parent = port137.PARENT.read_text()
    assert hashlib.sha256(parent.encode()).hexdigest().startswith(port137.PARENT_SHA), "parent changed since the port"
    assert (RUN / "train.py").read_text() == port137.render(parent), "train.py is not the port of the parent"
    assert (RUN / "inference.py").read_bytes() == (ROOT / "autoresearch/runs/103-layouts-noom-97/inference.py").read_bytes()
    return f"train.py = run 119 {port137.PARENT_SHA} + {len(port137.EDITS)} port137 edits; inference.py = run 103's"


def check_switch() -> str:
    src = (RUN / "train.py").read_text()
    assert "effective_lr * WEIGHT_DECAY * w * aligned" in src and re.search(r"\bMATRIX_LR\b.*\n", src.split("MATRIX_LR =", 1)[1])
    out = []
    for name, (var, base, mult) in SWITCHES.items():
        lines = [ln for ln in src.splitlines() if re.match(rf"{name}\s*=", ln)]
        assert len(lines) == 1, lines
        assert len(re.findall(rf"\b{name}\b", src)) >= 2, f"{name} is not read"
        values = {}
        for m in (None, mult):
            saved = os.environ.pop(var, None)
            if m is not None:
                os.environ[var] = m
            scope = {"os": os}
            exec(lines[0], scope)
            values[m or "unset"] = scope[name]
            os.environ.pop(var, None)
            if saved is not None:
                os.environ[var] = saved
        assert values["unset"] == base and values[mult] == base * float(mult), values
        out.append(f"{name} unset {values['unset']!r}, x{mult} {values[mult]!r}")
    return "; ".join(out)


def check_runner() -> str:
    text = (RUN / "support/run_full.sh").read_text()
    exports = [ln for ln in text.splitlines() if ln.startswith("export R119_")]
    assert len(exports) == 1, exports
    got = dict(tok.split("=", 1) for tok in shlex.split(exports[0][len("export "):]))
    assert got == package_119.MAXCORE04_ENV, (got, package_119.MAXCORE04_ENV)
    assert 'export R137_MATRIX_LR_MULT="$lr_mult" R137_WD_MULT="$wd_mult"' in text
    return f"run_full.sh exports the {len(got)} maxcore-04 switches exactly, and both R137 multipliers"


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
    checks = {"source": check_source(), "switch": check_switch(), "runner": check_runner(),
              "prepare.py check": check_prepare(), "ruff": check_ruff()}
    result = {"status": "passed", "source_sha256": hashlib.sha256((RUN / "train.py").read_bytes()).hexdigest(),
              "inference_sha256": hashlib.sha256((RUN / "inference.py").read_bytes()).hexdigest(),
              "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "seconds": round(time.time() - started, 1), "checks": checks,
              "not_checked": "The device path; both changes are Python constants read by the Muon/Anvil update."}
    (RUN / "artifacts" / "local-checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
