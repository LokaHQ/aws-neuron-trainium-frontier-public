"""CPU checks for 128-wdscale-119 (no device, no torch import).
source:   train.py is exactly run 119's source f0bf1ecf... with support/port128.py's edit; inference.py is run 119's (run 103's).
switch:   the WEIGHT_DECAY statement evaluates to 0.0299 unset (bitwise run 119's) and to 0.01495 with R128_WD_MULT=0.5; it is
          the only WEIGHT_DECAY assignment, and the Anvil update still reads it.
runner:   support/run_full.sh exports exactly package_119.MAXCORE02_ENV, the switches of 119 full-14400-maxcore02-01.
prepare:  prepare.py's submission check passes for the plain launch command (00-baseline's torch-free lift of it); ruff.
Writes artifacts/local-checks.json only when every check passes.
Usage (repository root): python3 autoresearch/runs/128-wdscale-119/support/check_128.py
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
RUN = ROOT / "autoresearch/runs/128-wdscale-119"
PARENT = ROOT / "autoresearch/runs/119-autodata-103"
LAUNCH = "NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py"
sys.path.insert(0, str(RUN / "support"))
sys.path.insert(0, str(PARENT / "support"))
import package_119  # noqa: E402
import port128  # noqa: E402


def check_source() -> str:
    parent = port128.PARENT.read_text()
    assert hashlib.sha256(parent.encode()).hexdigest().startswith(port128.PARENT_SHA), "parent changed since the port"
    assert (RUN / "train.py").read_text() == port128.render(parent), "train.py is not the port of the parent"
    assert (RUN / "inference.py").read_bytes() == (PARENT / "inference.py").read_bytes()
    return f"train.py = run 119 {port128.PARENT_SHA} + {len(port128.EDITS)} port128 edit; inference.py = run 119's"


def check_switch() -> str:
    src = (RUN / "train.py").read_text()
    lines = [ln for ln in src.splitlines() if re.match(r"WEIGHT_DECAY\s*=", ln)]
    assert len(lines) == 1, lines
    assert "effective_lr * WEIGHT_DECAY * w * aligned" in src
    values = {}
    for mult in (None, "0.5", "1.5"):
        env = {} if mult is None else {"R128_WD_MULT": mult}
        saved = os.environ.pop("R128_WD_MULT", None)
        os.environ.update(env)
        scope = {"os": os}
        exec(lines[0], scope)
        values[mult or "unset"] = scope["WEIGHT_DECAY"]
        os.environ.pop("R128_WD_MULT", None)
        if saved is not None:
            os.environ["R128_WD_MULT"] = saved
    assert values["unset"] == 0.0299 and values["0.5"] == 0.0299 * 0.5 and values["1.5"] == 0.0299 * 1.5, values
    return f"WEIGHT_DECAY unset {values['unset']!r}, x0.5 {values['0.5']!r}, x1.5 {values['1.5']!r}"


def check_runner() -> str:
    text = (RUN / "support/run_full.sh").read_text()
    exports = [ln for ln in text.splitlines() if ln.startswith("export R119_")]
    assert len(exports) == 1, exports
    got = dict(tok.split("=", 1) for tok in shlex.split(exports[0][len("export "):]))
    assert got == package_119.MAXCORE02_ENV, (got, package_119.MAXCORE02_ENV)
    return f"run_full.sh exports the {len(got)} maxcore02 switches exactly"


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
              "not_checked": "The device path; the decay change is one Python constant read by the Anvil update."}
    (RUN / "artifacts" / "local-checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
