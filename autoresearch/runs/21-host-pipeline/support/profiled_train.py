"""Run an unchanged trainer with a torch_neuronx profiler window on selected ranks.

The trainer source is executed as ``__main__`` without edits, so its hash stays the
measured one. ``prepare.record_step_boundary`` is wrapped before the trainer imports
it; each completed optimizer boundary advances the profiler schedule. Profiling
perturbs the captured steps; use it for separate capture jobs, not scored budgets.

Environment:
    PROFILE_OUT: output directory (required).
    PROFILE_RANKS: comma-separated global ranks to capture (default ``0``).
    PROFILE_SKIP: completed boundaries before warmup (default 20).
    PROFILE_ACTIVE: captured steps (default 2).
    PROFILE_MODES: ``device,runtime`` subset (default: both on PROFILE_DEVICE_RANKS, runtime elsewhere).
    PROFILE_DEVICE_RANKS: ranks with device traces (default ``0``).
    PROFILE_BURST_GAP_MS: treat boundaries closer than this as one profiler step (windowed loops).
    PROFILE_LOADER: when ``1``, every rank records data-loader wait times
        (document reads, tokenization) to ``loader-rankNN.json``.
"""

import json
import os
import runpy
import sys
import time
from pathlib import Path

import prepare

train_py = sys.argv[1]
sys.argv = [train_py, *sys.argv[2:]]
rank = int(os.environ.get("RANK", "0"))
ranks = {int(r) for r in os.environ.get("PROFILE_RANKS", "0").split(",") if r}

if os.environ.get("PROFILE_LOADER") == "1":
    import atexit

    loader_log = {"rank": rank, "reads": [], "encodes": []}
    original_batches = prepare._document_batches

    def timed_batches(*args, **kwargs):
        source = original_batches(*args, **kwargs)
        while True:
            started = time.monotonic()
            item = next(source)
            loader_log["reads"].append((started, time.monotonic() - started))
            yield item

    prepare._document_batches = timed_batches
    original_encode = prepare.Tokenizer.encode

    def timed_encode(self, *args, **kwargs):
        started = time.monotonic()
        out = original_encode(self, *args, **kwargs)
        loader_log["encodes"].append((started, time.monotonic() - started))
        return out

    prepare.Tokenizer.encode = timed_encode
    loader_log["boundaries"] = []
    original_boundary_all = prepare.record_step_boundary

    def boundary_all(step):
        original_boundary_all(step)
        loader_log["boundaries"].append((step, time.monotonic()))

    prepare.record_step_boundary = boundary_all

    def dump_loader():
        target = Path(os.environ["PROFILE_OUT"]) / f"loader-rank{rank:02d}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(loader_log) + "\n")

    atexit.register(dump_loader)

if rank in ranks:
    import torch
    from torch.profiler import ProfilerActivity, profile, schedule

    from torch_neuronx.profiling import NeuronConfig, ProfileMode

    out = Path(os.environ["PROFILE_OUT"]) / f"rank{rank:02d}"
    out.mkdir(parents=True, exist_ok=True)
    device_ranks = {int(r) for r in os.environ.get("PROFILE_DEVICE_RANKS", "0").split(",") if r}
    default_modes = "device,runtime" if rank in device_ranks else "runtime"
    modes = [ProfileMode(m) for m in os.environ.get("PROFILE_MODES", default_modes).split(",")]
    skip = int(os.environ.get("PROFILE_SKIP", "20"))
    active = int(os.environ.get("PROFILE_ACTIVE", "2"))
    config = NeuronConfig(modes=modes, profile_output_dir=str(out), max_events_per_nc=4_000_000,
                          neff_cache_dir=os.environ.get("TORCH_NEURONX_NEFF_CACHE_DIR", "/tmp/neff_cache"))
    record = {"rank": rank, "skip_first": skip, "warmup": 1, "active": active,
              "modes": [m.value for m in modes], "boundaries": []}

    def ready(prof):
        started = time.monotonic()
        session = config.get_session_dir()
        prof.export_chrome_trace(os.path.join(session, "trace.json"))
        table = prof.key_averages().table(sort_by="self_device_time_total", row_limit=80)
        Path(session, "key_averages.txt").write_text(table)
        record.update(session_dir=session, export_seconds=time.monotonic() - started)

    prof = profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.PrivateUse1],
        schedule=schedule(skip_first=skip, wait=0, warmup=1, active=active, repeat=1),
        experimental_config=config, on_trace_ready=ready, record_shapes=False)
    prof.start()
    original = prepare.record_step_boundary

    burst_gap = float(os.environ.get("PROFILE_BURST_GAP_MS", "0")) / 1000.0
    last_boundary = [0.0]

    def boundary(step):
        original(step)
        if record.get("stopped"):
            return
        now = time.monotonic()
        record["boundaries"].append((step, now))
        # Windowed loops report several completed updates at once: one profiler step per burst.
        first_of_burst = now - last_boundary[0] > burst_gap
        last_boundary[0] = now
        if not first_of_burst:
            return
        prof.step()
        if (step >= skip + active + 2 and not burst_gap) or (burst_gap and len(record["boundaries"]) > 1
                                                            and prof.step_num > skip + active + 1):
            prof.stop()
            record["stopped"] = True
            (out / "profile-window.json").write_text(json.dumps(record, indent=2) + "\n")

    prepare.record_step_boundary = boundary

runpy.run_path(train_py, run_name="__main__")
