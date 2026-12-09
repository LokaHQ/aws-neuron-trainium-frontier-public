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

if rank not in ranks and os.environ.get("BOUNDARY_ALL", "0") == "1":
    # (82) Every unprofiled rank records [step, monotonic before, after] of its record_step_boundary calls
    # (CLOCK_MONOTONIC is shared by all processes on the host), written at exit, to measure rank skew.
    _original_boundary = prepare.record_step_boundary
    _marks = []

    def _all_boundary(step):
        before = time.monotonic()
        _original_boundary(step)
        _marks.append((step, before, time.monotonic()))

    prepare.record_step_boundary = _all_boundary
    _skew_dir = Path(os.environ["PROFILE_OUT"]) / "boundaries"
    _skew_dir.mkdir(parents=True, exist_ok=True)
    atexit.register(lambda: (_skew_dir / f"rank{rank:02d}.json").write_text(json.dumps(_marks)))

source = train_py.read_text()
module = types.ModuleType("profile_trainer")
module.__file__ = str(train_py)
sys.modules[module.__name__] = module
sys.argv = [str(train_py), *sys.argv[separator + 1:]]
exec(compile(source, str(train_py), "exec"), module.__dict__)
module.save_checkpoint = lambda *args, **kwargs: None
if os.environ.get("STALL_TRACE", "0") == "1":
    # (82) Timing-only trace of training-thread waits >= 200 ms (loader queue, condition waits, host memory,
    # synchronize, collectives), tagged with the last completed update; written per rank at exit.
    import queue as _queue
    import threading as _threading
    import torch.distributed as _dist
    _stalls, _last = [], [-1]
    _main = _threading.main_thread()

    def _traced(name, fn):
        def wrapper(*a, **k):
            if _threading.current_thread() is not _main:
                return fn(*a, **k)
            t0 = time.monotonic()
            try:
                return fn(*a, **k)
            finally:
                dt = time.monotonic() - t0
                if dt >= 0.2:
                    _stalls.append((_last[0], name, round(dt, 3), round(t0, 3)))
        return wrapper

    _queue.Queue.get = _traced("Queue.get", _queue.Queue.get)
    _threading.Condition.wait = _traced("Condition.wait", _threading.Condition.wait)
    module.synchronize = _traced("synchronize", module.synchronize)
    _orig_gather = module.HostMemory.gather
    _orig_index_select = module.torch.index_select

    def _gather_traced(self, cpu_inputs):
        # Time the gather's CPU row lookup separately from the rest (wait + device copy).
        def _isel(*a, **k):
            t1 = time.monotonic()
            try:
                return _orig_index_select(*a, **k)
            finally:
                d = time.monotonic() - t1
                if d >= 0.2 and _threading.current_thread() is _main:
                    _stalls.append((_last[0], "gather.index_select", round(d, 3), round(t1, 3)))
        module.torch.index_select = _isel
        try:
            return _orig_gather(self, cpu_inputs)
        finally:
            module.torch.index_select = _orig_index_select

    module.HostMemory.gather = _traced("HostMemory.gather", _gather_traced)
    module.HostMemory.push = _traced("HostMemory.push", module.HostMemory.push)
    for _n in ("reduce_scatter_tensor", "all_reduce", "all_gather_into_tensor", "barrier"):
        setattr(_dist, _n, _traced(_n, getattr(_dist, _n)))
    _orig_boundary2 = prepare.record_step_boundary

    def _mark(step):
        _orig_boundary2(step)
        _last[0] = step

    prepare.record_step_boundary = _mark
    module.record_step_boundary = _mark
    _sdir = Path(os.environ["PROFILE_OUT"]) / "stalls"
    _sdir.mkdir(parents=True, exist_ok=True)
    atexit.register(lambda: (_sdir / f"rank{rank:02d}.json").write_text(json.dumps(_stalls)))
if os.environ.get("PYPROF", "0") == "1" and rank == 0:
    # (113) cProfile of the training (main) thread over updates first..first+active-1: where the host spends the gaps
    # in which the device idles. Python-level times are inflated by the profiler; use the ranking, not the totals.
    import cProfile as _cprof
    import io as _io
    import pstats as _pstats
    _pp, _ppon = _cprof.Profile(), [False]
    _orig_pyb = prepare.record_step_boundary

    def _pymark(step):
        _orig_pyb(step)
        if step == first and not _ppon[0]:
            _pp.enable()
            _ppon[0] = True
        elif step == first + active and _ppon[0]:
            _pp.disable()
            _ppon[0] = False
            buf = _io.StringIO()
            st = _pstats.Stats(_pp, stream=buf)
            st.sort_stats("tottime").print_stats(70)
            st.sort_stats("cumulative").print_stats(70)
            (Path(os.environ["PROFILE_OUT"]) / "pyprof.txt").write_text(buf.getvalue())

    prepare.record_step_boundary = _pymark
    module.record_step_boundary = _pymark
print(f"profile_wrapper: ranks {sorted(ranks)} device {sorted(device_ranks)} updates {first}..{first + active - 1}"
      f" (warmup {warmup}); checkpoint disabled", flush=True)
if rank in ranks:
    prof.start()
module.main()
