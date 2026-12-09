"""Measure run104's real CPU text loader on one simulated rank; no device work.

Uses the fixed tokenizer and permitted training reader with the selected101
layouts. Does not initialize a process group, model or Neuron runtime, train,
write a checkpoint or alter numerical acceptance bounds.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import statistics
import sys
import time

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--batches", type=int, default=256)
    args = parser.parse_args()
    if args.receipt.exists() or not 1 <= args.batches <= 5000:
        parser.error("Use a fresh receipt and1..5000 CPU batches")
    if os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD") != "0":
        parser.error("Set TORCH_DEVICE_BACKEND_AUTOLOAD=0 to keep this check CPU-only")
    if (os.environ.get("RANK"), os.environ.get("LOCAL_RANK"), os.environ.get("WORLD_SIZE")) != ("5", "5", "64"):
        parser.error("Use RANK=5 LOCAL_RANK=5 WORLD_SIZE=64 for this one-process reader sample")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT))
    import prepare

    spec = importlib.util.spec_from_file_location("run104_cpu_loader", RUN / "train.py")
    train = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = train
    spec.loader.exec_module(train)
    tokenizer = prepare.ensure_tokenizer(build_if_missing=False)
    rows = train._stream_rows(tokenizer, 16, 1024, 4, 128)
    times, epochs = [], []
    previous_target = None
    for _ in range(args.batches + 1):
        started = time.perf_counter()
        batch = next(rows)
        elapsed = time.perf_counter() - started
        assert len(batch) == 4, "Loss weights must not leave the CPU layout boundary"
        x, y, epoch, _ = batch
        assert x.device.type == y.device.type == "cpu"
        assert str(x.dtype) == str(y.dtype) == "torch.int32"
        assert tuple(x.shape) == tuple(y.shape) == (16, 1024)
        assert bool((x[:, 1:] == y[:, :-1]).all()), "Next-token alignment"
        assert bool((x[1:, 0] == y[:-1, -1]).all()), "Row continuity"
        assert bool((y >= 0).all()), "Ordinary CE must retain all target tokens"
        if previous_target is not None:
            assert int(x[0, 0]) == previous_target, "Batch continuity"
        previous_target = int(y[-1, -1])
        times.append(elapsed)
        epochs.append(int(epoch))
    steady = times[1:]
    ordered = sorted(steady)
    result = {
        "status": "passed",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Real corpus/tokenizer CPU reader sample; one simulated rank5 of64; no native device/model/training evidence",
        "source_sha256": hashlib.sha256((RUN / "train.py").read_bytes()).hexdigest(),
        "reader_rank": 5, "reader_world": 64, "batches_after_first": args.batches,
        "rows_per_batch": 16, "sequence_length": 1024,
        "first_batch_seconds": times[0], "mean_seconds": statistics.mean(steady),
        "median_seconds": statistics.median(steady),
        "p95_seconds": ordered[min(len(ordered) - 1, int(.95 * len(ordered)))],
        "max_seconds": max(steady),
        "batches_over_half_second": sum(value > .5 for value in steady),
        "window_means": [statistics.mean(steady[i:i + 64]) for i in range(0, len(steady), 64)],
        "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "epochs": sorted(set(epochs)), "output_tuple_length": 4,
        "loss_weights_emitted": False, "all_targets_retained": True,
        "quota_scale": train.QUOTA_SCALE, "multi_span": train.MULTI_SPAN,
        "harvest_shards": train.HARVEST_SHARDS, "harvest_row_groups": train.HARVEST_ROW_GROUPS,
        "packer_statistics": dict(train._PACK_STATS),
    }
    with args.receipt.open("x") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
