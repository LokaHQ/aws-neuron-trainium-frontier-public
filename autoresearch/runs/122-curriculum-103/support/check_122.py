"""CPU checks for 122-curriculum-103 (no device; run with TORCH_DEVICE_BACKEND_AUTOLOAD=0 and the venv's bin on PATH).
source:    train.py is exactly run 103's source (f10fa954...) with support/port122.py's edits; inference.py is run 103's.
defaults:  with R122_* unset, _select_documents returns exactly run 103's kept and textbook lists on 6,500 real documents
           (one row group from every 13th permitted shard), at every progress.
warmup:    with R122_UNTIL=0.4 the kept list before progress 0.4 is run 103's kept list filtered by Flesch >= 45 (order
           kept), and from 0.4 on it is run 103's again; the fraction kept and the per-document cost are reported.
prepare:   prepare.py's submission check passes for the plain launch command (00-baseline's torch-free lift of it); ruff.
Writes artifacts/local-checks.json only when every check passes.
Usage: PATH=<venv>/bin:$PATH TORCH_DEVICE_BACKEND_AUTOLOAD=0 python autoresearch/runs/122-curriculum-103/support/check_122.py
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
RUN = ROOT / "autoresearch/runs/122-curriculum-103"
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
    import port122
    src = (PARENT / "train.py").read_text()
    assert hashlib.sha256(src.encode()).hexdigest().startswith(port122.PARENT_SHA)
    assert port122.render(src) == (RUN / "train.py").read_text(), "train.py differs from port122.py's rendering"
    assert (RUN / "inference.py").read_bytes() == (PARENT / "inference.py").read_bytes()
    return f"train.py = run 103 + {len(port122.EDITS)} port122 edits; inference.py = run 103's"



def sample_docs() -> list:
    import pyarrow.parquet as pq
    docs = []
    for s in range(0, 6500, 13):
        f = pq.ParquetFile(f"/mnt/frontier-data/neuron_competition_r2/data/shard_{s:05d}.parquet")
        docs += f.read_row_group(s % f.metadata.num_row_groups, columns=["text"]).column("text").to_pylist()[:13]
    return docs


def load_env(name: str, env: dict):
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        return load(RUN / "train.py", name)
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def check_defaults(docs) -> str:
    m = load(RUN / "train.py", "train122")
    p103 = load(PARENT / "train.py", "train103")
    assert m.CURRICULUM_UNTIL == 0.0
    want = p103._select_documents(docs)
    for p in (0.0, 0.2, 0.5, 1.0):
        m._CURRICULUM_STATE["progress"] = p
        assert m._select_documents(docs) == want, p
    return f"R122 unset: run 103's kept ({len(want[0])}) and textbook ({len(want[1])}) lists on {len(docs)} documents"


def check_warmup(docs) -> str:
    m = load_env("train122w", {"R122_UNTIL": "0.4"})
    p103 = load(PARENT / "train.py", "train103w")
    kept103, edu103 = p103._select_documents(docs)
    m._CURRICULUM_STATE["progress"] = 0.1
    t = time.time()
    kept, edu = m._select_documents(docs)
    dt = time.time() - t
    assert kept == [d for d in kept103 if m.flesch_reading_ease(d) >= 45.0]
    assert edu == [d for d in edu103 if d in set(kept)]
    m._CURRICULUM_STATE["progress"] = 0.4
    assert m._select_documents(docs) == (kept103, edu103)
    words = sum(len(d.split()) for d in kept) / max(1, sum(len(d.split()) for d in kept103))
    return (f"R122_UNTIL=0.4: before 0.4 keeps {len(kept)}/{len(kept103)} length-rule documents ({len(kept) / len(kept103):.3f}; "
            f"{words:.3f} of their words), {1e3 * dt / len(docs):.3f} ms per raw document; from 0.4 run 103's lists")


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
    docs = sample_docs()
    checks["defaults"] = check_defaults(docs)
    checks["warmup"] = check_warmup(docs)
    checks["prepare.py check"] = check_prepare()
    checks["ruff"] = check_ruff()
    result = {"status": "passed", "source_sha256": hashlib.sha256((RUN / "train.py").read_bytes()).hexdigest(),
              "inference_sha256": hashlib.sha256((RUN / "inference.py").read_bytes()).hexdigest(),
              "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "seconds": round(time.time() - started, 1), "checks": checks,
              "not_checked": ("The device path: the loader thread's reading of the published progress on 64 ranks and the "
                              "throughput of the extra Flesch pass, which the probe's update count measures.")}
    (RUN / "artifacts" / "local-checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
