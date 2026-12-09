"""CPU checks for 103-layouts-noom-97 (no device; run with TORCH_DEVICE_BACKEND_AUTOLOAD=0).

source:   train.py is run 97's source (0b95fb15...) with exactly two edits: the output-memory switch defaults to off and the
          host-memory finalization reserve is run 93's 75 s; inference.py is run 97's byte for byte.
defaults: imported on the CPU with no R9x_* variable set, the source has no OM heads, the layouts (brackets, recall/repeat
          relay, Q&A repeat) on, no count features, no document masking, the global row optimizer and a 75 s reserve, and
          its GPT config carries no OM tables. Run 97's own check_97.py already verified that with no OM heads the model
          computes run 95's logits at count_orders=() exactly (run 93's model).
prepare:  prepare.py's submission check passes for the plain launch command (00-baseline's torch-free lift of it).
Writes the results to artifacts/local-checks.json only when every check passes.
Usage: TORCH_DEVICE_BACKEND_AUTOLOAD=0 python autoresearch/runs/103-layouts-noom-97/support/check_103.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "autoresearch/runs/103-layouts-noom-97"
PARENT = ROOT / "autoresearch/runs/97-omscale-93"
PARENT_SHA = "0b95fb15576605ae475ec70ebb2a8b03ec9340e1bdd9e8b7016896a2caef8c2b"
LAUNCH = "NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py"
EDITS = [
    ('OM_ORDERS = (12, 16, 24, 32) if _r97_flag("OM", True) else ()\n',
     '# (103) Off by default: run 97\'s layouts on run 93\'s model without the output memory (R97_OM=1 restores run 97).\n'
     'OM_ORDERS = (12, 16, 24, 32) if _r97_flag("OM", False) else ()\n'),
    ("# until the probe's measured finalization says otherwise.\nHOSTMEM_RESERVE_SECONDS = 330.0\n",
     "# until the probe's measured finalization says otherwise.\n"
     "# 103: without the output memory the checkpoint is run 92's ~72 GB again, so run 93's 75 s (runs 92 and 93) applies.\n"
     "HOSTMEM_RESERVE_SECONDS = 75.0\n"),
]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_source() -> str:
    parent = (PARENT / "train.py").read_text()
    assert sha(PARENT / "train.py") == PARENT_SHA, "run 97's source changed"
    for old, new in EDITS:
        assert parent.count(old) == 1, old
        parent = parent.replace(old, new)
    assert parent == (RUN / "train.py").read_text(), "train.py is not run 97's source plus the two edits"
    assert (RUN / "inference.py").read_bytes() == (PARENT / "inference.py").read_bytes(), "inference.py differs from 97's"
    return "PASS: run 97's source plus exactly the two declared edits; inference.py identical"


def check_defaults() -> str:
    assert not [k for k in os.environ if k.startswith(("R9", "R10"))], "probe switches are set"
    spec = importlib.util.spec_from_file_location("t103", RUN / "train.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["t103"] = m
    spec.loader.exec_module(m)
    assert m.OM_ORDERS == (), m.OM_ORDERS
    assert m.BRACKETS and m.RELAY and m.QA_REPEAT, (m.BRACKETS, m.RELAY, m.QA_REPEAT)
    assert not m.DOC_MASK and not m.BESTFIT and not m.CANON
    assert m.HOSTMEM_ROWOPT == "global" and m.HOSTMEM_RESERVE_SECONDS == 75.0
    assert getattr(m, "COUNT_ORDERS", ()) == (), getattr(m, "COUNT_ORDERS", None)
    return (f"PASS: OM_ORDERS () , layouts on (brackets, relay, Q&A repeat), no masking/best-fit/canonical ids, "
            f"count orders {getattr(m, 'COUNT_ORDERS', ())}, row optimizer {m.HOSTMEM_ROWOPT}, reserve "
            f"{m.HOSTMEM_RESERVE_SECONDS} s")


def check_prepare() -> str:
    lifted = ROOT / "autoresearch/runs/00-baseline/support/submission_check_static_2026_10_25.py"
    out = subprocess.run([sys.executable, "-I", str(lifted), str(ROOT / "prepare.py"), str(RUN / "train.py"),
                          str(RUN / "inference.py"), LAUNCH], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.strip() == "check passed", out.stdout + out.stderr
    return "check passed (prepare.check_submission, lifted without torch)"


def check_ruff() -> str:
    ruff = Path(sys.executable).with_name("ruff")
    out = subprocess.run([str(ruff), "check", str(RUN / "train.py"), str(RUN / "support/check_103.py")],
                         capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stdout + out.stderr
    return out.stdout.strip().splitlines()[-1]


def main() -> int:
    checks = {"source": check_source(), "check_103.py defaults (CPU)": check_defaults(),
              "prepare.py check": check_prepare(), "ruff": check_ruff()}
    for name, result in checks.items():
        print(f"{name}: {result}")
    result = {"status": "passed", "source_sha256": sha(RUN / "train.py"), "inference_sha256": sha(RUN / "inference.py"),
              "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "checks": checks,
              "not_checked": "No device check: the device graph is run 93's (no OM columns), and the loader-side layouts "
                             "are run 97's, which ran four hours on the device."}
    (RUN / "artifacts/local-checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
