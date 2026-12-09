"""Mechanical gate between 84's 600 s probe and its four-hour run (plan: numerical_bounds, decision_criterion).

Reads the newest completed probe-600-NN attempt: the launcher must have reached phase "complete" (training, public BPB
and CORE), every logged loss must be finite with no bad-loss stop, the update-20 loss must lie within 0.3 of the
control's 6.6179 and the update-100 loss within 0.2 of 4.0186 (same data order; only the memory keys differ), the
public BPB and core.json must exist. Writes artifacts/probe-gate-NN.json and exits 0 (pass) or 1 (fail).
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
CONTROL = {20: 6.6179, 100: 4.0186}
TOLERANCE = {20: 0.3, 100: 0.2}


def main() -> int:
    attempts = sorted(p for p in (RUN / "out/probe").glob("probe-600-*") if (p / "status.json").exists())
    if not attempts:
        print("no probe attempt with a status"); return 1
    attempt = attempts[-1]
    status = json.loads((attempt / "status.json").read_text())
    log = (attempt / "train.log").read_text(errors="replace") if (attempt / "train.log").exists() else ""
    losses = {int(m.group(1)): float(m.group(2)) for m in re.finditer(r"^step (\d+) \| loss ([-\d.na]+) ", log, re.M)}
    finite = bool(losses) and all(v == v and abs(v) < 1e6 for v in losses.values())
    checks = {
        "launcher_phase_complete": status.get("phase") == "complete" and status.get("exit_code") == 0,
        "all_logged_losses_finite": finite,
        "no_bad_loss_stop": "bad loss detected" not in log,
    }
    for step, ref in CONTROL.items():
        value = losses.get(step)
        checks[f"loss_at_{step}_within_{TOLERANCE[step]}_of_{ref}"] = value is not None and abs(value - ref) <= TOLERANCE[step]
    bpb = None
    if (attempt / "eval-public.log").exists():
        text = (attempt / "eval-public.log").read_text(errors="replace")
        # prepare.py eval-public's JSON summary, else the trainers' own evaluation line
        m = re.findall(r'"val_bpb":\s*([0-9.eE+-]+)', text) or re.findall(r"public_val_bpb:\s*([0-9.eE+-]+)", text)
        bpb = float(m[-1]) if m else None
    checks["public_bpb_present"] = bpb is not None
    checks["core_json_present"] = (attempt / "core.json").exists()
    result = {"run_id": RUN.name, "attempt": attempt.name, "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "losses_at": {str(k): losses.get(k) for k in CONTROL}, "public_bpb": bpb, "checks": checks,
              "passed": all(checks.values())}
    (RUN / "artifacts" / f"probe-gate-{attempt.name.split('-')[-1]}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
