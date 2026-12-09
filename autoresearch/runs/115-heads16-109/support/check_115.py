"""CPU checks of run 115 (run 111 with 16 hashed heads by default), without torch and without the device.

1. source: train.py is exactly run 111's source plus port115.py's two edits; inference.py is run 111's.
2. heads: the lifted head settings give the first 16 of run 111's 24 heads by default and all 24 with R97_HEADS_N=24,
   and the reserve is 200 s. heads16-s01 trained this exact configuration on the device (111's source, R97_HEADS_N=16).
3. prepare.py check (prepare's own check_submission, lifted without torch) with the plain launch command, and ruff.
Writes artifacts/local-checks.json. Usage (repository root): python3 autoresearch/runs/115-heads16-109/support/check_115.py
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

RUN = Path("autoresearch/runs/115-heads16-109")
PARENT_RUN = Path("autoresearch/runs/111-heads24-109")
LAUNCH = "NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py"
NAMES = {"_HEADS_ALL", "HOSTMEM_HEADS_N", "HOSTMEM_HEADS", "HOSTMEM_RESERVE_SECONDS"}


def lift(path: Path) -> dict:
    keep = [n for n in ast.parse(path.read_text()).body
            if isinstance(n, (ast.Assign, ast.If)) and (
                (isinstance(n, ast.Assign) and {t.id for t in n.targets if isinstance(t, ast.Name)} & NAMES)
                or (isinstance(n, ast.If) and "HOSTMEM_HEADS_N" in ast.unparse(n.test)))]
    ns = {"os": os}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), "exec"), ns)
    return ns


def main() -> int:
    checks, ok = {}, True
    sys.path.insert(0, str(RUN / "support"))
    import port115
    src = (PARENT_RUN / "train.py").read_text()
    out = src
    for old, new in port115.EDITS:
        assert out.count(old) == 1
        out = out.replace(old, new)
    train = (RUN / "train.py").read_text()
    same_inf = (RUN / "inference.py").read_bytes() == (PARENT_RUN / "inference.py").read_bytes()
    passed = out == train and same_inf and hashlib.sha256(src.encode()).hexdigest().startswith(port115.PARENT_SHA)
    checks["source"] = (f"{'PASS' if passed else 'FAIL'}: run 111's source (492da191) plus exactly port115.py's "
                        f"{len(port115.EDITS)} edits; inference.py {'identical to run 111' if same_inf else 'DIFFERS'}")
    ok &= passed

    os.environ.pop("R97_HEADS_N", None)
    new, ref = lift(RUN / "train.py"), lift(PARENT_RUN / "train.py")
    os.environ["R97_HEADS_N"] = "24"
    new24 = lift(RUN / "train.py")
    os.environ.pop("R97_HEADS_N")
    passed = (new["HOSTMEM_HEADS_N"] == 16 and new["HOSTMEM_HEADS"] == ref["_HEADS_ALL"][:16]
              and new24["HOSTMEM_HEADS"] == ref["HOSTMEM_HEADS"] and len(ref["HOSTMEM_HEADS"]) == 24
              and new["HOSTMEM_RESERVE_SECONDS"] == 200.0 and ref["HOSTMEM_RESERVE_SECONDS"] == 300.0)
    orders = [len(h) for h in new["HOSTMEM_HEADS"]]
    checks["heads and reserve"] = (f"{'PASS' if passed else 'FAIL'}: default 16 heads = run 111's first 16 (orders {orders}); "
                                   f"R97_HEADS_N=24 gives run 111's 24; reserve 200 s (111: 300 s)")
    ok &= passed

    sys.path.insert(0, "autoresearch/runs/00-baseline/support")
    from submission_check_static_2026_10_25 import lifted
    warnings = lifted("prepare.py")["check_submission"](str(RUN / "train.py"), LAUNCH,
                                                        inference_py_path=str(RUN / "inference.py"))
    checks["prepare.py check"] = ("check passed (prepare.check_submission, lifted without torch)" if not warnings
                                  else f"FAIL: {warnings}")
    ok &= not warnings
    ruff = subprocess.run(["/home/ubuntu/workspace/native_venv/bin/ruff", "check", str(RUN / "train.py"),
                           str(RUN / "inference.py"), str(RUN / "support")], capture_output=True, text=True)
    checks["ruff"] = ruff.stdout.strip() or ruff.stderr.strip()
    ok &= ruff.returncode == 0
    result = {"status": "passed" if ok else "failed",
              "source_sha256": hashlib.sha256(train.encode()).hexdigest(),
              "inference_sha256": hashlib.sha256((RUN / "inference.py").read_bytes()).hexdigest(),
              "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "checks": checks,
              "device_evidence": ("run 111's heads16-s01 (2,000 updates, live-weight checkpoint, both scorers) trained this "
                                  "configuration: 111's source with R97_HEADS_N=16, BPB 0.840696, CORE 0.1877, 0.826 s per update"),
              "not_checked": "No new device check: the code path is run 111's with fewer heads, as heads16-s01 ran it."}
    (RUN / "artifacts" / "local-checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
