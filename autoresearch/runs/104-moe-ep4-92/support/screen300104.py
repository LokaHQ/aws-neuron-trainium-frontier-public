"""Checkpoint-free300-second diagnostic through run104's canonical training loop.

Launch only in an explicitly authorized full64/LNC2 device window:
  torchrun --nproc_per_node=64 support/screen300104.py --screen-out RECEIPTS -- \
    --device-type neuron --expected-world-size 64 --max-train-seconds 300 \
    --num-steps 1000000 --no-eval-public --out-dir ATTEMPT
The standalone300-second cooldown is
diagnostic; this screen does not predict1800-second quality. No checkpoint,
host-table export, terminal EMA blend or master publication is allowed.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import time
import traceback
import types

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[2]
SOURCE = RUN / "train.py"
EXPECTED_SOURCE_SHA256 = "669ee78ed4f6d4a081becd9f0eb28044285d05cbb81841e968ef553fce380532"


class _ScreenComplete(BaseException):
    """Private normal-loop-end sentinel, never raised at an optimizer boundary."""


def validate_training_args(training_args):
    """Require a fresh diagnostic with canonical topology, batch and300s horizon."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--device-type", choices=["neuron"], required=True)
    parser.add_argument("--expected-world-size", type=int, required=True)
    parser.add_argument("--device-batch-size", type=int, default=16)
    parser.add_argument("--global-batch-tokens", type=int, default=1_048_576)
    parser.add_argument("--max-train-seconds", type=int, required=True)
    parser.add_argument("--num-steps", type=int, required=True)
    parser.add_argument("--no-eval-public", action="store_true", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(training_args)
    if (args.expected_world_size, args.device_batch_size, args.global_batch_tokens,
            args.max_train_seconds, args.num_steps) != (64, 16, 1_048_576, 300, 1_000_000):
        raise ValueError("screen requires full64, batch16/global1048576,300seconds and1000000-step ceiling")
    if any(args.out_dir.glob("*.pt")):
        raise FileExistsError("diagnostic output already contains a checkpoint")
    return args


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--screen-out", type=Path, required=True)
    args, training_args = parser.parse_known_args(argv)
    if training_args[:1] == ["--"]:
        training_args = training_args[1:]
    validate_training_args(training_args)
    return args.screen_out, training_args


def load_source():
    """Execute the immutable canonical source in a separate module namespace."""
    raw = SOURCE.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != EXPECTED_SOURCE_SHA256:
        raise RuntimeError(f"Canonical run104 source mismatch: {actual}")
    sys.path.insert(0, str(ROOT))
    name = "_run104_screen300_" + actual[:16]
    module = types.ModuleType(name)
    module.__file__ = str(SOURCE)
    sys.modules[name] = module
    try:
        exec(compile(raw, str(SOURCE), "exec"), module.__dict__)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def run(screen_out: Path, training_args: list[str], loader=None) -> Path:
    """Run the original loop, intercept its terminal finalization, then clean up.

    Args:
        screen_out: Fresh attempt directory for exclusive per-rank JSON receipts.
        training_args: Canonical trainer arguments with the fixed diagnostic limits.
        loader: Optional disposable CPU mock source loader for contract checks.

    Returns:
        Path of this rank's diagnostic receipt.
    """
    args = validate_training_args(training_args)
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    if world != 64 or not 0 <= rank < world or os.environ.get("NEURON_LOGICAL_NC_CONFIG") != "2":
        raise ValueError("screen requires the original full64-rank LNC2 launch")
    screen_out.mkdir(parents=True, exist_ok=True)
    path = screen_out / f"rank{rank:02d}.json"
    receipt = {"status": "running", "rank": rank, "world_size": world, "lnc": 2,
               "pid": os.getpid(), "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
               "wrapper_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "training_args": list(training_args), "seed": 42,
               "diagnostic_budget_seconds": 300, "startup_steps_excluded": 5,
               "scope": "fresh checkpoint-free300s training diagnostic; no quality score or1800s prediction",
               "schedule": "unchanged standalone300s cooldown; only checkpoint/host-export reserves are zero",
               "boundaries": [], "snapshots": [], "cleanup": [], "forbidden_calls": [],
               "started_monotonic_ns": time.monotonic_ns()}
    module, originals, owned = None, {}, []
    original_argv = sys.argv
    initialized = False
    with path.open("x", encoding="utf-8") as handle:
        def publish():
            handle.seek(0)
            json.dump(receipt, handle, indent=2)
            handle.write("\n")
            handle.truncate()
            handle.flush()

        def snapshot(phase):
            entry = {"phase": phase, "monotonic_ns": time.monotonic_ns()}
            try:
                api = module.torch.neuron
                entry.update(available=True, stats=api.memory_stats(), peak_snapshot=api.peak_memory_stats())
            except Exception as exc:
                # Telemetry is evidence only; never replace a training outcome
                # with absence of an optional public allocator query.
                entry.update(available=False, error=repr(exc))
            receipt["snapshots"].append(entry)

        def forbidden(name):
            def reject(*_args, **_kwargs):
                receipt["forbidden_calls"].append(name)
                raise RuntimeError(f"checkpoint-free screen forbids {name}")
            return reject

        publish()
        try:
            module = (load_source if loader is None else loader)()
            originals = {"init_runtime": module.init_runtime, "record_step_boundary": module.record_step_boundary,
                         "save_checkpoint": module.save_checkpoint, "host_init": module.HostMemory.__init__,
                         "host_export": module.HostMemory.export, "ema_finalize": module.LateGroupEMA.finalize,
                         "checkpoint_reserve": module.CHECKPOINT_RESERVE_SECONDS,
                         "host_reserve": module.HOSTMEM_RESERVE_SECONDS}
            module.CHECKPOINT_RESERVE_SECONDS = module.HOSTMEM_RESERVE_SECONDS = 0.0
            receipt["original_reserves"] = {"checkpoint": originals["checkpoint_reserve"], "host": originals["host_reserve"]}

            def init_runtime(*a, **kw):
                nonlocal initialized
                result = originals["init_runtime"](*a, **kw)
                initialized = True
                if result[1] != rank or result[3] != world or result[-1].type != "neuron":
                    raise RuntimeError("runtime differs from full64 Neuron launch")
                api = module.torch.neuron
                reset = getattr(api, "reset_peak_memory_stats", None)
                if callable(reset):
                    reset()
                snapshot("runtime/ready-before-model")
                return result

            def boundary(*a, **kw):
                # The original official call runs exactly once; this hook never
                # alters stop/control/host-push ordering or raises a stop signal.
                result = originals["record_step_boundary"](*a, **kw)
                step = a[0] if a else kw["step"]
                receipt["boundaries"].append({"step": int(step), "monotonic_ns": time.monotonic_ns()})
                if len(receipt["boundaries"]) == 5:
                    receipt["fifth_boundary_monotonic_ns"] = receipt["boundaries"][-1]["monotonic_ns"]
                publish()
                return result

            def host_init(instance, *a, **kw):
                owned.append(instance)
                return originals["host_init"](instance, *a, **kw)

            def finalize(instance, *a, **kw):
                frame = inspect.currentframe().f_back
                try:
                    if frame.f_code is not module.main.__code__:
                        # Canonical step0 EMA.prime calls finalize to exercise
                        # collectives while preserving exact live parameters.
                        return originals["ema_finalize"](instance, *a, **kw)
                    local = frame.f_locals
                    if local.get("late_ema") is not instance:
                        raise RuntimeError("unexpected terminal EMA instance")
                    steps, tokens = int(local["step"]), int(local["total_train_tokens"])
                    expected = list(range(steps))
                    if [b["step"] for b in receipt["boundaries"]] != expected or steps < 5:
                        raise RuntimeError("terminal step count does not match original official boundaries")
                    if tokens != steps * args.global_batch_tokens:
                        raise RuntimeError("terminal token count does not match completed optimizer updates")
                    pending = local.get("pending_control")
                    if pending is not None and not pending[0].is_completed():
                        raise RuntimeError("terminal pending control is incomplete")
                    host = local.get("hostmem")
                    if host is not None and (host not in owned or host._thread.is_alive()):
                        raise RuntimeError("terminal host-memory drain is incomplete")
                    receipt["terminal"] = {"steps": steps, "total_train_tokens": tokens,
                        "intercept_monotonic_ns": time.monotonic_ns(),
                        "charged_steps": max(0, steps - 5),
                        "charged_wall_seconds": time.monotonic() - local["budget_started"],
                        "loop_wall_seconds": time.monotonic() - local["loop_started"],
                        "startup_allowance_est": float(local["startup_allowance_est"]),
                        "last_train_loss": float(local["train_loss"]),
                        "smoothed_loss": float(local["smooth_loss"] / (1 - .9 ** steps)),
                        "synced_progress": float(local["synced_progress"]),
                        "ema_samples": instance.samples, "ema_last_step": instance.last_step,
                        "pending_control_completed": True, "host_memory_drained": True,
                        "interception": "canonical main normal-loop-end before terminal EMA blend"}
                    # Already reduced training buffers; this copies compact
                    # evidence without adding a collective or changing a gate.
                    model = local.get("model")
                    if model is not None:
                        loads = [b.mlp.global_loads.detach().float().cpu().tolist() for b in model.blocks]
                        overflow = [b.mlp.global_overflow.detach().float().cpu().tolist() for b in model.blocks]
                        totals = [sum(v) for v in loads]
                        receipt["terminal"]["routing"] = {
                            "global_loads": loads, "global_overflow": overflow,
                            "max_expert_share": max((max(v) / max(sum(v), 1.) for v in loads), default=0.),
                            "mean_overflow_fraction": sum(map(sum, overflow)) / max(sum(totals), 1.),
                            "scope": "final already-reduced buffers; evidence only, original health gates unchanged"}
                    snapshot("terminal/before-EMA-blend-no-extra-fence")
                    raise _ScreenComplete()
                finally:
                    del frame

            module.init_runtime, module.record_step_boundary = init_runtime, boundary
            module.HostMemory.__init__, module.HostMemory.export = host_init, forbidden("HostMemory.export")
            module.save_checkpoint = forbidden("save_checkpoint")
            module.LateGroupEMA.finalize = finalize
            sys.argv = [str(SOURCE), *training_args]
            try:
                module.main()
            except _ScreenComplete:
                if "terminal" not in receipt:
                    raise RuntimeError("screen sentinel did not originate from terminal interception")
                receipt["status"] = "complete"
            else:
                raise RuntimeError("canonical main returned without the normal-loop-end screen interception")
        except BaseException as exc:
            receipt["status"] = "failed"
            receipt["exception"] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
            raise
        finally:
            cleanup_errors = []
            if module is not None:
                for host in owned:
                    try:
                        host.close()
                        receipt["cleanup"].append("HostMemory.close")
                    except BaseException as exc:
                        cleanup_errors.append({"phase": "HostMemory.close", "type": type(exc).__name__, "message": str(exc)})
                # Canonical cleanup safely checks dist.is_initialized. Call it
                # even if initialization created a group before raising.
                try:
                    module.cleanup_runtime()
                    receipt["cleanup"].append("cleanup_runtime")
                except BaseException as exc:
                    cleanup_errors.append({"phase": "cleanup_runtime", "type": type(exc).__name__, "message": str(exc)})
                if originals:
                    for name in ("init_runtime", "record_step_boundary", "save_checkpoint"):
                        setattr(module, name, originals[name])
                    module.HostMemory.__init__, module.HostMemory.export = originals["host_init"], originals["host_export"]
                    module.LateGroupEMA.finalize = originals["ema_finalize"]
                    module.CHECKPOINT_RESERVE_SECONDS, module.HOSTMEM_RESERVE_SECONDS = originals["checkpoint_reserve"], originals["host_reserve"]
            sys.argv = original_argv
            receipt["runtime_init_returned"] = initialized
            if cleanup_errors:
                receipt["cleanup_errors"] = cleanup_errors
                if receipt["status"] == "complete":
                    receipt["status"] = "failed"
            receipt["finished_monotonic_ns"] = time.monotonic_ns()
            publish()
            if cleanup_errors and "exception" not in receipt:
                raise RuntimeError(f"screen cleanup failed: {cleanup_errors}")
    return path


def main():
    output, training_args = parse_args()
    run(output, training_args)


if __name__ == "__main__":
    main()
