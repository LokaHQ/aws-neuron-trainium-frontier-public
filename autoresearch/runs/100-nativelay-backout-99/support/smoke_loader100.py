"""Real-pipeline smoke test of run 100's loader on one simulated rank (CPU only, real tokenizer and shards, no device).

Usage (server): source ~/frontier-env.sh; RANK=5 LOCAL_RANK=5 WORLD_SIZE=64 python autoresearch/runs/100-nativelay-backout-99/support/smoke_loader100.py [BATCHES]
Iterates train.py's own _stream_rows (answer weighting, native blocks, harvest, row fit) and reports seconds per batch of 16 rows
(the device consumes one per ~0.8 s), the weighted-token shares and a few decoded weighted spans.
"""
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUN.parents[2]))
import prepare  # noqa: E402

spec = importlib.util.spec_from_file_location("train100_smoke", RUN / "train.py")
t = importlib.util.module_from_spec(spec)
sys.modules["train100_smoke"] = t
spec.loader.exec_module(t)
n_batches = int(sys.argv[1]) if len(sys.argv) > 1 else 150
tok = prepare.ensure_tokenizer(build_if_missing=False)
t0 = time.time()
rows = t._stream_rows(tok, 16, 1024, 4, 128)
first = next(rows)
print(f"first batch after {time.time() - t0:.1f}s (loader start incl. harvest metadata)", flush=True)
times, w_all, spans = [], [], []
last = time.time()
for i in range(n_batches):
    inputs, targets, epoch, ids, w = next(rows)
    now = time.time()
    times.append(now - last)
    last = now
    w_all.append(w.numpy())
    if i in (10, 60, 120) and len(spans) < 12:
        ww = w[0].numpy()
        hv = np.nonzero(ww > 1.0)[0]
        if len(hv):
            a = max(0, hv[0] - 25)
            spans.append((float(ww[hv[0]]), tok.decode(targets[0, a:hv[0] + 25].tolist())))
w = np.concatenate([x.reshape(-1) for x in w_all])
print(f"{n_batches} batches: {np.mean(times):.3f} s/batch mean, median {np.median(times):.3f}, p95 {np.percentile(times, 95):.3f}, max {max(times):.3f}")
for lo, hi, name in ((0, 0.5, "weight 0 (context/BOS)"), (0.5, 1.5, "weight 1 (ordinary)"), (1.5, 100, "weight > 1")):
    print(f"  {name}: {100 * np.mean((w >= lo) & (w < hi)):.2f}% of target tokens")
vals, counts = np.unique(np.round(w[w > 1.0], 2), return_counts=True)
print("  distinct weights > 1:", dict(zip(vals.tolist(), counts.tolist())))
print("weighted tokens zeroed at row edges so far:", t._ROW_ZEROED[0])
for wt, text in spans[:4]:
    print(f"--- first weighted token weight {wt}: {text!r}")
