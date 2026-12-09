"""Record public allocator telemetry around run104's unchanged compile-only step.

Example (only in an authorized, idle full-server device window):
  NEURON_LOGICAL_NC_CONFIG=2 torchrun --nproc_per_node=64 support/compile_memory104.py \
      --memory-out out/checks/compile-01/memory -- --compile-only

Allocator statistics do not include allocations managed outside PyTorch. The
wrapper adds no synchronization, optimizer step, data read, scorer or checkpoint.
"""

from __future__ import annotations

import argparse
import hashlib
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


def parse_args(argv=None):
    """Parse wrapper arguments and require the unchanged synthetic entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memory-out", type=Path, required=True)
    args, training_args = parser.parse_known_args(argv)
    if training_args[:1] == ["--"]:
        training_args = training_args[1:]
    if "--compile-only" not in training_args:
        parser.error("allocator telemetry is restricted to --compile-only")
    return args.memory_out, training_args


def load_source():
    """Load the hash-pinned canonical source, without invoking its main function."""
    raw = SOURCE.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != EXPECTED_SOURCE_SHA256:
        raise RuntimeError(f"Canonical run104 source mismatch: {actual}")
    sys.path.insert(0, str(ROOT))
    name = "_run104_compile_memory_" + actual[:16]
    module = types.ModuleType(name)
    module.__file__ = str(SOURCE)
    sys.modules[name] = module
    try:
        exec(compile(raw, str(SOURCE), "exec"), module.__dict__)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def run(memory_out: Path, training_args: list[str], loader=None) -> Path:
    """Execute one canonical synthetic step and write exclusive per-rank JSON.

    Args:
        memory_out: Attempt-specific directory for rankNN.json files.
        training_args: Original train.py flags, including --compile-only.
        loader: Optional source loader for disposable CPU contract tests.

    Returns:
        Path of this rank's allocator receipt.
    """
    if "--compile-only" not in training_args:
        raise ValueError("allocator telemetry is restricted to --compile-only")
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    lnc = os.environ.get("NEURON_LOGICAL_NC_CONFIG")
    if world != 64 or not 0 <= rank < world or lnc != "2":
        raise ValueError("memory bring-up requires the unchanged full64-rank LNC2 launch")
    memory_out.mkdir(parents=True, exist_ok=True)
    receipt_path = memory_out / f"rank{rank:02d}.json"
    receipt = {
        "status": "running", "rank": rank, "world_size": world, "lnc": int(lnc),
        "pid": os.getpid(), "source": str(SOURCE),
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "wrapper_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "training_args": list(training_args), "snapshots": [], "official_boundaries": [],
        "measurement": "public torch.neuron allocator statistics; no additional fences",
        "limitation": "does not measure allocations outside the PyTorch allocator",
    }
    initialized = False
    module = None
    originals = {}
    original_argv = sys.argv
    # Exclusive ownership prevents replacing evidence from a prior attempt.
    with receipt_path.open("x", encoding="utf-8") as handle:
        def publish():
            handle.seek(0)
            json.dump(receipt, handle, indent=2)
            handle.write("\n")
            handle.truncate()
            handle.flush()

        def snapshot(phase):
            api = module.torch.neuron
            receipt["snapshots"].append({
                "phase": phase, "monotonic_ns": time.monotonic_ns(),
                "stats": api.memory_stats(), "peak_snapshot": api.peak_memory_stats(),
            })
            publish()

        publish()
        try:
            module = (load_source if loader is None else loader)()
            probe_depth = os.environ.get("RUN104_PROBE_DEPTH")
            if probe_depth:
                # Diagnostic only: measure per-layer HBM slope with the same source at reduced depth.
                original_build_config = module.build_config
                module.build_config = lambda *a, **k: original_build_config(*a, depth=int(probe_depth), **k)
                receipt["probe_depth"] = int(probe_depth)
            originals = {name: getattr(module, name) for name in
                         ("init_runtime", "synchronize", "record_step_boundary")}

            def init_runtime(*args, **kwargs):
                nonlocal initialized
                result = originals["init_runtime"](*args, **kwargs)
                if result[1] != rank or result[3] != world or result[-1].type != "neuron":
                    raise RuntimeError("runtime rank/world/device differs from the full64 Neuron launch")
                for name in ("reset_peak_memory_stats", "memory_stats", "peak_memory_stats"):
                    if not callable(getattr(module.torch.neuron, name, None)):
                        raise RuntimeError(f"Installed public torch.neuron.{name} is unavailable")
                module.torch.neuron.reset_peak_memory_stats()
                initialized = True
                snapshot("runtime/ready-before-model")
                return result

            def synchronize(*args, **kwargs):
                result = originals["synchronize"](*args, **kwargs)
                # Original main calls this while model and optimizer remain live,
                # after the synthetic optimizer/bias update. No fence is added.
                if initialized:
                    snapshot("existing-synchronize/after")
                return result

            def boundary(*args, **kwargs):
                result = originals["record_step_boundary"](*args, **kwargs)
                receipt["official_boundaries"].append(args[0] if args else kwargs["step"])
                publish()
                return result

            module.init_runtime, module.synchronize, module.record_step_boundary = init_runtime, synchronize, boundary
            sys.argv = [str(SOURCE), *training_args]
            module.main()
            if receipt["official_boundaries"] != [0]:
                raise RuntimeError("compile-only main must complete exactly official boundary zero")
            if not any(s["phase"] == "existing-synchronize/after" for s in receipt["snapshots"]):
                raise RuntimeError("compile-only main did not complete its existing synchronization")
            snapshot("main/returned")
            receipt["status"] = "complete"
        except BaseException as exc:
            receipt["status"] = "failed"
            receipt["exception"] = {"type": type(exc).__name__, "message": str(exc),
                                    "traceback": traceback.format_exc()}
            if initialized:
                try:
                    snapshot("exception/current-without-fence")
                except BaseException as capture_exc:
                    # Preserve the original device failure; record telemetry's
                    # secondary failure without replacing that cause.
                    receipt["capture_exception"] = {
                        "type": type(capture_exc).__name__, "message": str(capture_exc)}
            publish()
            raise
        finally:
            sys.argv = original_argv
            if module is not None:
                for name, original in originals.items():
                    setattr(module, name, original)
            receipt["finished_monotonic_ns"] = time.monotonic_ns()
            publish()
    return receipt_path


def main():
    """Run only when explicitly launched as a compile-only telemetry wrapper."""
    memory_out, training_args = parse_args()
    run(memory_out, training_args)


if __name__ == "__main__":
    main()
