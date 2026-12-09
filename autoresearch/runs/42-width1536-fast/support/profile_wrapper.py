"""Unscored diagnostic: profile a few steady-state updates of an unchanged trainer on selected ranks.

Usage (under torchrun, repository root):
    torchrun --standalone --nproc_per_node=64 profile_wrapper.py \\
        autoresearch/runs/41-width1536/train.py -- <trainer arguments>

The trainer source is executed unchanged as a module (no constant overrides, so the
training numerics and NEFF cache keys are those of the measured run) and `save_checkpoint`
becomes a no-op, as in runs/26-depth16-fast/support/flag_bisect.py. The profiler setup
mirrors runs/24-head-bwd-fused/support/profiled_train.py (torch.profiler + torch_neuronx
NeuronConfig), which produced the analysable 23/24 captures. `prepare.record_step_boundary`
is wrapped before the trainer imports it; every completed optimizer update advances the
profiler schedule, so ProfilerStep#k covers update k (plus the tail of update k-1's loop:
loss readback, control all-reduce, logging).

Environment:
    PROFILE_OUT           output directory (required)
    PROFILE_RANKS         comma-separated ranks with a runtime/system profile (default "0")
    PROFILE_DEVICE_RANKS  subset that also records device (NTFF) traces (default: none)
    PROFILE_FIRST         first profiled update (default 250: after the 240-update Anvil momentum
                          warmup, during which every step uploads a new schedule tensor and drains
                          the queue inside optimizer.step)
    PROFILE_ACTIVE        number of profiled updates (default 6)
    PROFILE_WARMUP        profiler warmup updates before PROFILE_FIRST (default 1)
    PROFILE_MAX_EVENTS    max_events_per_nc for NeuronConfig (default 4000000, as profiled_train.py)
On profiled ranks, every update boundary is recorded as [step, monotonic time before the
official record_step_boundary call (rank 0 appends and fsyncs the step log there), time after]
in rankNN/profile-window.json (written when the trace is exported, when profiling stops and at
exit), so profiled and unprofiled update times and the per-step fsync cost can be compared.
"""

import atexit
import json
import os
import sys
import time
import types
from pathlib import Path

import prepare

train_py = Path(sys.argv[1])
separator = sys.argv.index("--")
if sys.argv[2:separator]:
    raise SystemExit("profile_wrapper takes no overrides: the profiled source must stay unchanged")
rank = int(os.environ.get("RANK", "0"))
ranks = {int(r) for r in os.environ.get("PROFILE_RANKS", "0").split(",") if r}
device_ranks = {int(r) for r in os.environ.get("PROFILE_DEVICE_RANKS", "").split(",") if r}
first = int(os.environ.get("PROFILE_FIRST", "250"))
active = int(os.environ.get("PROFILE_ACTIVE", "6"))
warmup = int(os.environ.get("PROFILE_WARMUP", "1"))

if rank in ranks:
    from torch.profiler import ProfilerActivity, profile, schedule

    from torch_neuronx.profiling import NeuronConfig, ProfileMode

    out = Path(os.environ["PROFILE_OUT"]) / f"rank{rank:02d}"
    out.mkdir(parents=True, exist_ok=True)
    modes = [ProfileMode(m) for m in (("device", "runtime") if rank in device_ranks else ("runtime",))]
    config = NeuronConfig(modes=modes, profile_output_dir=str(out),
                          max_events_per_nc=int(os.environ.get("PROFILE_MAX_EVENTS", "4000000")),
                          neff_cache_dir=os.environ.get("TORCH_NEURONX_NEFF_CACHE_DIR", "/tmp/neff_cache"))
    record = {"rank": rank, "train_py": str(train_py), "first_update": first, "warmup": warmup, "active": active,
              "modes": [m.value for m in modes], "boundaries": [], "argv": sys.argv[separator + 1:]}
    window = out / "profile-window.json"

    def ready(prof):
        started = time.monotonic()
        session = config.get_session_dir()
        prof.export_chrome_trace(os.path.join(session, "trace.json"))
        table = prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=80)
        Path(session, "key_averages.txt").write_text(table)
        record.update(session_dir=session, export_seconds=time.monotonic() - started)
        window.write_text(json.dumps(record, indent=1) + "\n")

    prof = profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.PrivateUse1],
        schedule=schedule(skip_first=first - warmup, wait=0, warmup=warmup, active=active, repeat=1),
        experimental_config=config, on_trace_ready=ready, record_shapes=False)
    original = prepare.record_step_boundary

    def boundary(step):
        before = time.monotonic()
        original(step)
        record["boundaries"].append((step, before, time.monotonic()))
        if not record.get("stopped"):
            prof.step()
            if step >= first + active:
                prof.stop()
                record["stopped"] = True
                window.write_text(json.dumps(record, indent=1) + "\n")

    prepare.record_step_boundary = boundary
    atexit.register(lambda: window.write_text(json.dumps(record, indent=1) + "\n"))

source = train_py.read_text()
module = types.ModuleType("profile_trainer")
module.__file__ = str(train_py)
sys.modules[module.__name__] = module
sys.argv = [str(train_py), *sys.argv[separator + 1:]]
exec(compile(source, str(train_py), "exec"), module.__dict__)
module.save_checkpoint = lambda *args, **kwargs: None
print(f"profile_wrapper: ranks {sorted(ranks)} device {sorted(device_ranks)} updates {first}..{first + active - 1}"
      f" (warmup {warmup}); checkpoint disabled", flush=True)
if rank in ranks:
    prof.start()
module.main()
