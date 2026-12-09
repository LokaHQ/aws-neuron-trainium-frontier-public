"""Per-update timing and cProfile of run 100's real loader on one simulated rank (CPU only, real shards and tokenizer, no device).

Usage (server): source ~/frontier-env.sh; RANK=5 LOCAL_RANK=5 WORLD_SIZE=64 python .../support/profile_loader100.py UPDATES [OUT.txt]
Times every next() of train.py's _stream_rows (one update's 16 rows), lists the slow updates, and profiles the whole run so the
heavy function shows up in the cumulative column. Used to find the 2026-10-25 probe stalls (updates ~580+ at both widths).
"""
import cProfile
import importlib.util
import io
import os
import pstats
import sys
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUN.parents[2]))
import prepare  # noqa: E402

spec = importlib.util.spec_from_file_location("train100_prof", RUN / "train.py")
t = importlib.util.module_from_spec(spec)
sys.modules["train100_prof"] = t
spec.loader.exec_module(t)
n = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
out = sys.argv[2] if len(sys.argv) > 2 else None
tok = prepare.ensure_tokenizer(build_if_missing=False)
rows = t._stream_rows(tok, 16, 1024, 4, 128)
prof = cProfile.Profile()
times = []
for i in range(n):
    prof.enable()
    a = time.perf_counter()
    next(rows)
    d = time.perf_counter() - a
    prof.disable()
    times.append(d)
times = np.array(times)
slow = np.nonzero(times > 0.5)[0]
buf = io.StringIO()
print(f"rank {os.environ.get('RANK')}: {n} updates, total {times.sum():.1f}s, mean {times.mean():.3f}s, median {np.median(times):.4f}s, "
      f"max {times.max():.2f}s; updates > 0.5s: {len(slow)} (total {times[slow].sum():.1f}s) at {slow[:40].tolist()}", file=buf)
for lo in range(0, n, 250):
    w = times[lo:lo + 250]
    print(f"  updates {lo}-{lo + 249}: sum {w.sum():.1f}s, max {w.max():.2f}s, >0.5s: {int((w > 0.5).sum())}", file=buf)
stats = pstats.Stats(prof, stream=buf)
stats.sort_stats("cumulative").print_stats(28)
stats.sort_stats("tottime").print_stats(14)
tot = t._PACK_STATS.get("tokens.total", 1)
print("placed items / share of all tokens:", {k[7:]: (v, round(100 * t._PACK_STATS.get("tokens." + k[7:], 0) / tot, 3)) for k, v in sorted(t._PACK_STATS.items()) if k.startswith("placed.")}, file=buf)
print("weighted tokens zeroed at row edges:", t._ROW_ZEROED[0], file=buf)
text = buf.getvalue()
if out:
    Path(out).write_text(text)
print(text[:9000])
