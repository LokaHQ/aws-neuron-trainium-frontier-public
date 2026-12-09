"""CPU check of 71's document selection on the real training stream (rank 0 of 64, no device).

Usage (repository root, native venv, runtime-deps on PYTHONPATH):
    python3 autoresearch/runs/71-length-strict/support/check_selection.py OUT.json
Counts kept/skipped documents and tokens over the first tokenizer batches of rank 0's fixed `prepare` stream,
checks determinism, and times the CPU loader against the four-hour step time (16 x 1024 tokens per rank).
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("cand71", RUN / "train.py")
t = importlib.util.module_from_spec(spec)
sys.modules["cand71"] = t
spec.loader.exec_module(t)

out = Path(sys.argv[1])
tok = t.ensure_tokenizer(build_if_missing=False)
batches = t._document_batches("train", 0, 64, 128)
seen = kept = edu = 0
seen_words = kept_words = 0
for _ in range(80):
    docs, _epoch = next(batches)
    k, e = t._select_documents(docs)
    again, _ = t._select_documents(docs)
    assert k == again, "selection must be deterministic"
    seen += len(docs)
    kept += len(k)
    edu += len(e)
    seen_words += sum(len(d.split()) for d in docs)
    kept_words += sum(len(d.split()) for d in k)
t._stream_rows.__globals__["get_dist_info"] = lambda: (False, 0, 0, 64)
rows = t._stream_rows(tok, 16, t.SEQ_LEN, 4, 128)
next(rows)
start = time.perf_counter()
for _ in range(20):
    next(rows)
per_batch = (time.perf_counter() - start) / 20
result = {"documents_seen": seen, "documents_kept": kept, "kept_fraction": round(kept / seen, 4),
          "word_share_kept": round(kept_words / seen_words, 4), "textbook_repeats": edu,
          "textbook_fraction_of_kept": round(edu / max(1, kept), 4),
          "loader_seconds_per_rank_batch": round(per_batch, 4), "deterministic": True}
out.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
