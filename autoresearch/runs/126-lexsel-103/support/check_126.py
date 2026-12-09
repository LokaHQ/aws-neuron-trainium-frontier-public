"""CPU checks for 126-lexsel-103 (no device; run with TORCH_DEVICE_BACKEND_AUTOLOAD=0 and the venv's bin on PATH).
source:    train.py is exactly run 103's source (f10fa954...) with support/port126.py's edits; inference.py is run 103's.
defaults:  with R126_* unset, _select_documents returns exactly run 103's kept and textbook lists on 6,500 real documents.
selection: with R126_LEXSEL=1 on 6,500 real documents (13 from every 13th permitted shard), streamed in order: every kept
           document is a run 103 survivor; once each bin has its band, about 2/7 + 5/7 x 20% of survivors are kept and about
           a third of the kept ones come from the band; distinctness matches a direct computation; cost per document.
prepare:   prepare.py's submission check passes for the plain launch command (00-baseline's torch-free lift of it); ruff.
Writes artifacts/local-checks.json only when every check passes.
Usage: PATH=<venv>/bin:$PATH TORCH_DEVICE_BACKEND_AUTOLOAD=0 python autoresearch/runs/126-lexsel-103/support/check_126.py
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
RUN = ROOT / "autoresearch/runs/126-lexsel-103"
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
    import port126
    src = (PARENT / "train.py").read_text()
    assert hashlib.sha256(src.encode()).hexdigest().startswith(port126.PARENT_SHA)
    assert port126.render(src) == (RUN / "train.py").read_text(), "train.py differs from port126.py's rendering"
    assert (RUN / "inference.py").read_bytes() == (PARENT / "inference.py").read_bytes()
    return f"train.py = run 103 + {len(port126.EDITS)} port126 edits; inference.py = run 103's"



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
    m = load(RUN / "train.py", "train126")
    p103 = load(PARENT / "train.py", "train103")
    assert not m.LEXSEL
    want = p103._select_documents(docs)
    assert m._select_documents(docs) == want
    return f"R126 unset: run 103's kept ({len(want[0])}) and textbook ({len(want[1])}) lists on {len(docs)} documents"


def check_selection(docs) -> str:
    m = load_env("train126s", {"R126_LEXSEL": "1"})
    p103 = load(PARENT / "train.py", "train103s")
    kept103 = p103._select_documents(docs)[0]
    t = time.time()
    kept = []
    for i in range(0, len(docs), 50):   # streamed in loader-sized batches
        kept += m._select_documents(docs[i:i + 50])[0]
    dt = time.time() - t
    assert set(kept) <= set(kept103)
    w = docs[0].split()
    low = [x.lower() for x in w]
    direct = sum(len(set(zip(*(low[i:] for i in range(n))))) / (len(low) - n + 1) for n in range(1, 6)) / 5
    assert abs(m.distinctness(w) - direct) < 1e-12
    bands = {b: st["band"] for b, st in m._LEXSEL_STATE.items()}
    late = kept103[len(kept103) // 2:]
    late_kept = [d for d in kept if d in set(late)]
    rate = len(late_kept) / len(late)
    import hashlib as h
    backbone = [d for d in late_kept if int.from_bytes(h.blake2b(d.encode(), digest_size=4, person=b"lexsel126").digest(),
                                                     "little") < m.LEXSEL_BACKBONE * 2**32]
    share = 1 - len(backbone) / max(1, len(late_kept))
    assert 0.30 <= rate <= 0.56 and 0.15 <= share <= 0.50, (rate, share)
    return (f"keeps {len(kept)}/{len(kept103)} length-rule survivors; second half {rate:.3f} kept (target 0.429), "
            f"{share:.3f} of them from the band (target 0.333); {len(bands)} bins, "
            f"{sum(v is not None for v in bands.values())} with a band; {1e3 * dt / len(docs):.3f} ms per raw document")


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
    checks["selection"] = check_selection(docs)
    checks["prepare.py check"] = check_prepare()
    checks["ruff"] = check_ruff()
    result = {"status": "passed", "source_sha256": hashlib.sha256((RUN / "train.py").read_bytes()).hexdigest(),
              "inference_sha256": hashlib.sha256((RUN / "inference.py").read_bytes()).hexdigest(),
              "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "seconds": round(time.time() - started, 1), "checks": checks,
              "not_checked": ("The device path: the loader thread's extra reading (about 2.3 raw "
                              "documents per kept one) and the distinctness pass on 64 ranks, which the probe's update count measures.")}
    (RUN / "artifacts" / "local-checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
