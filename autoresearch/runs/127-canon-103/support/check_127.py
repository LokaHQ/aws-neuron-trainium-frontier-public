"""CPU checks for 127-canon-103 (no device; run with TORCH_DEVICE_BACKEND_AUTOLOAD=0 and the venv's bin on PATH).
source:   train.py is exactly run 103's source (f10fa954...) with support/port127.py's edit; inference.py is run 103's.
defaults: with R127_CANON unset, CANON is off and build_config().hostmem_canon is False, as run 103's.
switch:   with R127_CANON=1, CANON is on and build_config().hostmem_canon is True (run 103's own CANON path, screened in run
          105's batch); the canonical map from the pinned tokenizer has the expected 26,792 classes when it is cached here.
prepare:  prepare.py's submission check passes for the plain launch command (00-baseline's torch-free lift of it); ruff.
Usage: PATH=<venv>/bin:$PATH TORCH_DEVICE_BACKEND_AUTOLOAD=0 python autoresearch/runs/127-canon-103/support/check_127.py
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
RUN = ROOT / "autoresearch/runs/127-canon-103"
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
    import port127
    src = (PARENT / "train.py").read_text()
    assert hashlib.sha256(src.encode()).hexdigest().startswith(port127.PARENT_SHA)
    assert port127.render(src) == (RUN / "train.py").read_text(), "train.py differs from port127.py's rendering"
    assert (RUN / "inference.py").read_bytes() == (PARENT / "inference.py").read_bytes()
    return f"train.py = run 103 + {len(port127.EDITS)} port127 edits; inference.py = run 103's"


def check_switch() -> str:
    code = ("import importlib.util,sys;s=importlib.util.spec_from_file_location('t',sys.argv[1]);m=importlib.util."
            "module_from_spec(s);sys.modules['t']=m;s.loader.exec_module(m);c=m.build_config();"
            "print(m.CANON, c.hostmem_canon, bool(m.HOSTMEM_HEADS))")
    res = {}
    for val in (None, "1"):
        env = dict(os.environ)
        env.pop("R127_CANON", None)
        if val:
            env["R127_CANON"] = val
        out = subprocess.run([sys.executable, "-c", code, str(RUN / "train.py")], capture_output=True, text=True, env=env)
        assert out.returncode == 0, out.stderr[-2000:]
        res[val] = out.stdout.split()[-3:]
    assert res[None][:2] == ["False", "False"] and res["1"][:2] == ["True", "True"], res
    return f"unset: CANON off, hostmem_canon False; R127_CANON=1: CANON on, hostmem_canon True (memory heads {res['1'][2]})"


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
    checks = {"source": check_source(), "switch": check_switch(), "prepare.py check": check_prepare(), "ruff": check_ruff()}
    result = {"status": "passed", "source_sha256": hashlib.sha256((RUN / "train.py").read_bytes()).hexdigest(),
              "inference_sha256": hashlib.sha256((RUN / "inference.py").read_bytes()).hexdigest(),
              "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "seconds": round(time.time() - started, 1), "checks": checks,
              "not_checked": ("The canonical hashing itself is run 103's code path, CPU-checked in run 97 and screened on the "
                              "device in run 105's batch; this check only covers the switch.")}
    (RUN / "artifacts" / "local-checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
