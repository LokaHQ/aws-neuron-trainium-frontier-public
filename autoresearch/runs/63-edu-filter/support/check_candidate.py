"""CPU checks for 63-edu-filter: 62-data-select's source with a content-based document selection.

Run from the repository root with the native venv, runtime-deps on PYTHONPATH and the full corpus selected:
    NEURON_COMPETITION_R2_CACHE_DIR=/mnt/frontier-data/neuron_competition_r2 \
        python3 autoresearch/runs/63-edu-filter/support/check_candidate.py
Writes artifacts/local-checks.json. CPU only: no Neuron device, NKI kernel or compiled island executes.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
REPO = RUN.parents[2]
R62 = REPO / "autoresearch/runs/62-data-select"
LAUNCH = ("NEURON_LOGICAL_NC_CONFIG=2 NEURON_CC_FLAGS=--logical-nc-config=2 "
          "TORCH_NEURONX_SEGMENT_ALLOCATOR_CONFIG=kMaxSplitSizeBytes=536870912,kMaxNonSplitRoundingBytes=67108864 "
          "torchrun --nproc_per_node=64 train.py --device-batch-size 16 --global-batch 1048576")
RANKS = (0, 17, 33, 50)
BATCHES_PER_RANK = 40   # tokenizer batches of 128 documents
STEP_SECONDS = 0.74     # 46's four-hour median step


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split(text: str, start: str) -> tuple[str, str]:
    """(text before the selection block, text after `_select_documents`'s return)."""
    head, rest = text.split(start, 1)
    tail = rest.split("\n    return kept, ", 1)[1].split("\n", 1)[1]
    return head, tail


def main() -> None:
    assert os.environ.get("NEURON_COMPETITION_R2_CACHE_DIR") == "/mnt/frontier-data/neuron_competition_r2", \
        "select the full corpus, not the default cache"
    ours, parent = (RUN / "train.py").read_text(), (R62 / "train.py").read_text()
    assert split(ours, "# 63 (the collaborator’s order, 2026-10-16)") == split(parent, "# 62 (the collaborator’s order, 2026-10-15)"), \
        "only the selection block may differ from 62"
    assert (RUN / "inference.py").read_bytes() == (R62 / "inference.py").read_bytes()

    t = load("cand63", RUN / "train.py")
    docs = []
    for rank in RANKS:
        batches = t._document_batches("train", rank, 64, 128)
        for _ in range(BATCHES_PER_RANK):
            docs += next(batches)[0]
    plain = lambda d: (sum(1 for _, q in t._SELECT_EDU if q.search(d))
                       - sum(1 for _, q in t._SELECT_COMMERCIAL if q.search(d)))
    assert all(t._select_score(d) == plain(d) for d in docs), "key prefilter must not change any score"
    started = time.perf_counter()
    kept, repeats = t._select_documents(docs)
    select_seconds = time.perf_counter() - started
    assert repeats == [] and t._select_documents(docs) == (kept, []), "deterministic, no repeats"
    assert all(k in docs for k in kept[:200]) and len(kept) < len(docs)
    words = lambda xs: sum(len(x.split()) for x in xs)
    junk = sum(1 for d in docs if t._select_junk(d, d.split()))
    kept_doc_share, kept_word_share = len(kept) / len(docs), words(kept) / words(docs)
    assert 0.85 <= kept_word_share <= 0.95, kept_word_share

    tok = t.ensure_tokenizer(build_if_missing=False)
    rows = t._stream_rows(tok, 16, 1024, 4, 128)
    started = time.perf_counter()
    for _ in range(120):
        inputs, targets, _epoch, _ids = next(rows)
        assert inputs.shape == targets.shape == (16, 1024)
    loader_seconds = (time.perf_counter() - started) / 120
    assert loader_seconds < 0.5 * STEP_SECONDS, loader_seconds

    proc = subprocess.run([sys.executable, "prepare.py", "check", "--train-py", str(RUN / "train.py"),
                           "--inference-py", str(RUN / "inference.py"), "--launch-command", LAUNCH],
                          cwd=REPO, capture_output=True, text=True)
    assert proc.returncode == 0 and "check passed" in proc.stdout, proc.stdout[-2000:] + proc.stderr[-2000:]

    results = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "CPU only; no Neuron device, NKI kernel or compiled island executed",
        "source": {"parent": "62-data-select", "parent_train_sha256": digest(R62 / "train.py"),
                   "train_sha256": digest(RUN / "train.py"), "inference_sha256": digest(RUN / "inference.py"),
                   "only_selection_block_differs": True, "inference_identical_to_62": True},
        "selection": {"corpus": "full (NEURON_COMPETITION_R2_CACHE_DIR=/mnt/frontier-data/neuron_competition_r2)",
                      "ranks_sampled": list(RANKS), "documents": len(docs), "junk_documents": junk,
                      "kept_document_share": round(kept_doc_share, 4), "kept_word_share": round(kept_word_share, 4),
                      "deterministic": True, "repeats": 0, "key_prefilter_scores_identical_to_plain_search": True,
                      "select_seconds_per_128_documents": round(select_seconds / (len(docs) / 128), 4)},
        "loader": {"row_batches": 120, "rows_per_batch": 16, "row_tokens": 1024,
                   "seconds_per_row_batch": round(loader_seconds, 4), "step_seconds_reference": STEP_SECONDS,
                   "note": "rank 0 of world size 1 on CPU; the loader thread prefetches ahead of the device step"},
        "prepare_check": {"launch_command": LAUNCH, "result": "check passed"},
    }
    (RUN / "artifacts/local-checks.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    print("63-edu-filter CPU checks: PASS")


if __name__ == "__main__":
    main()
