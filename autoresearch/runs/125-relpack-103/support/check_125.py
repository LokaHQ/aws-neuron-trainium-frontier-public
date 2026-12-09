"""CPU checks for 125-relpack-103 (no device; run with TORCH_DEVICE_BACKEND_AUTOLOAD=0 and the venv's bin on PATH).
source:    train.py is exactly run 103's source (f10fa954...) with support/port125.py's edits; inference.py is run 103's.
defaults:  RELPACK_DOCS is 0 and _stream_rows only wraps prepare's batches when it is set (source inspection); the selection
           and layout functions are run 103's.
order:     on 6,500 real documents (13 from every 13th permitted shard) relpack_order is a deterministic permutation, never
           chains a near duplicate while another document is left, and raises the mean cosine of adjacent documents over
           prepare's order; its cost per document is reported.
batches:   _relpack_batches re-releases exactly the documents of prepare's batches (same multiset, same batch sizes and
           epochs, each buffer a permutation of its own documents).
prepare:   prepare.py's submission check passes for the plain launch command (00-baseline's torch-free lift of it); ruff.
Writes artifacts/local-checks.json only when every check passes.
Usage: PATH=<venv>/bin:$PATH TORCH_DEVICE_BACKEND_AUTOLOAD=0 python autoresearch/runs/125-relpack-103/support/check_125.py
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
RUN = ROOT / "autoresearch/runs/125-relpack-103"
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
    import port125
    src = (PARENT / "train.py").read_text()
    assert hashlib.sha256(src.encode()).hexdigest().startswith(port125.PARENT_SHA)
    assert port125.render(src) == (RUN / "train.py").read_text(), "train.py differs from port125.py's rendering"
    assert (RUN / "inference.py").read_bytes() == (PARENT / "inference.py").read_bytes()
    return f"train.py = run 103 + {len(port125.EDITS)} port125 edits; inference.py = run 103's"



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
    m = load(RUN / "train.py", "train125")
    p103 = load(PARENT / "train.py", "train103")
    assert m.RELPACK_DOCS == 0
    import inspect
    src = inspect.getsource(m._stream_rows)
    assert "if RELPACK_DOCS:" in src and "batches = _relpack_batches(batches)" in src
    assert m._select_documents(docs) == p103._select_documents(docs)
    return "R125 unset: RELPACK_DOCS 0, _stream_rows wraps the reader only when set; selection equals run 103's"


def check_order(docs) -> str:
    import torch
    m = load(RUN / "train.py", "train125o")
    buf = docs[:1024]
    t = time.time()
    order = m.relpack_order(buf)
    dt = time.time() - t
    assert sorted(order) == list(range(len(buf))) and order == m.relpack_order(buf)
    x = m._relpack_vectors(buf)
    s = x @ x.T
    adj = torch.tensor([float(s[order[i], order[i + 1]]) for i in range(len(order) - 1)])
    base = torch.tensor([float(s[i, i + 1]) for i in range(len(buf) - 1)])
    # a near-duplicate link is allowed only when every unvisited document was a near duplicate of the current one
    for i in range(len(order) - 1):
        if adj[i] > m.RELPACK_DUP:
            rest = [j for j in order[i + 1:]]
            assert all(float(s[order[i], j]) > m.RELPACK_DUP for j in rest), i
    assert adj.mean() > 2 * base.mean()
    return (f"1,024 documents: permutation, deterministic, no avoidable near-duplicate link; mean adjacent cosine "
            f"{adj.mean():.3f} vs {base.mean():.3f} in prepare's order; {1e3 * dt / len(buf):.2f} ms per document")


def check_batches(docs) -> str:
    m = load_env("train125b", {"R125_RELPACK": "512"})
    sizes = [37, 50, 13, 64, 41, 77, 29, 90, 55, 61, 48, 70, 33, 58, 66, 49]
    src, pos = [], 0
    for i, k in enumerate(sizes):
        src.append((docs[pos:pos + k], 1 + i // 12))
        pos += k
    out = []
    it = m._relpack_batches(iter(src))
    try:
        while True:
            out.append(next(it))
    except (StopIteration, RuntimeError):
        pass
    got = len(out)
    assert got >= 1 and [len(d) for d, _ in out] == sizes[:got] and [e for _, e in out] == [e for _, e in src[:got]]
    flat_in = [d for docs_, _ in src[:got] for d in docs_]
    flat_out = [d for docs_, _ in out for d in docs_]
    assert sorted(flat_in) == sorted(flat_out) and flat_in != flat_out
    return f"{got} batches re-released with prepare's sizes and epochs; the same {len(flat_out)} documents, reordered"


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
    checks["order"] = check_order(docs)
    checks["batches"] = check_batches(docs)
    checks["prepare.py check"] = check_prepare()
    checks["ruff"] = check_ruff()
    result = {"status": "passed", "source_sha256": hashlib.sha256((RUN / "train.py").read_bytes()).hexdigest(),
              "inference_sha256": hashlib.sha256((RUN / "inference.py").read_bytes()).hexdigest(),
              "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "seconds": round(time.time() - started, 1), "checks": checks,
              "not_checked": ("The device path: the loader thread's ordering cost on 64 ranks and its "
                              "effect on throughput, which the probe's update count measures.")}
    (RUN / "artifacts" / "local-checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
