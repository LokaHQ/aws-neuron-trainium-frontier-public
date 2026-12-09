"""Disposable CPU mocks of the compile-memory wrapper; no HBM measurements."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch


RUN = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("compile_memory104_cpu_test", RUN / "support/compile_memory104.py")
wrapper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wrapper)


def fake_module(events, fail=False, telemetry_fails=False):
    def memory_stats():
        events.append("stats")
        if telemetry_fails and "failure" in events:
            raise RuntimeError("mock telemetry failure")
        # These are sentinels for serialization and ordering, not HBM evidence.
        return {"allocated_bytes.all.current": 123, "allocated_bytes.all.peak": 456,
                "num_ooms": 0, "num_alloc_retries": 2}

    def reset():
        events.append("reset")

    def peak():
        events.append("peak")
        return {"valid": True, "mock_only": True}

    def init_runtime(*args):
        events.append("init")
        return True, 0, 0, 64, SimpleNamespace(type="neuron")

    def synchronize(device):
        events.append("synchronize")

    def boundary(step):
        events.append(f"boundary{step}")

    module = SimpleNamespace(
        init_runtime=init_runtime, synchronize=synchronize, record_step_boundary=boundary,
        torch=SimpleNamespace(neuron=SimpleNamespace(
            reset_peak_memory_stats=reset, memory_stats=memory_stats, peak_memory_stats=peak)))

    def main():
        module.init_runtime("neuron")
        events.append("model-construction")
        if fail:
            events.append("failure")
            raise ValueError("mock original failure")
        events.append("optimizer-step")
        module.synchronize(SimpleNamespace(type="neuron"))
        module.record_step_boundary(0)
        events.append("cleanup")

    module.main = main
    return module


def main():
    """Check CLI, hook order, exclusive evidence, and preservation of failures."""
    with contextlib.redirect_stderr(io.StringIO()):
        try:
            wrapper.parse_args(["--memory-out", "/unused"])
        except SystemExit as exc:
            assert exc.code == 2
        else:
            raise AssertionError("CLI accepted a non-compile-only launch")
    path, args = wrapper.parse_args(["--memory-out", "/unused", "--", "--compile-only", "--num-steps", "1"])
    assert path == Path("/unused") and args == ["--compile-only", "--num-steps", "1"]
    _, no_separator = wrapper.parse_args(["--memory-out", "/unused", "--compile-only"])
    assert no_separator == ["--compile-only"]
    env = {"RANK": "0", "WORLD_SIZE": "64", "NEURON_LOGICAL_NC_CONFIG": "2"}
    with tempfile.TemporaryDirectory(dir=RUN / "support") as temporary, patch.dict(os.environ, env):
        root = Path(temporary)
        events = []
        module = fake_module(events)
        originals = (module.init_runtime, module.synchronize, module.record_step_boundary)
        result = wrapper.run(root / "pass", ["--compile-only"], loader=lambda: module)
        receipt = json.loads(result.read_text())
        assert receipt["status"] == "complete" and receipt["official_boundaries"] == [0]
        assert events[:4] == ["init", "reset", "stats", "peak"]
        assert events[4:9] == ["model-construction", "optimizer-step", "synchronize", "stats", "peak"]
        assert events.count("synchronize") == events.count("optimizer-step") == events.count("boundary0") == 1
        assert [s["phase"] for s in receipt["snapshots"]] == [
            "runtime/ready-before-model", "existing-synchronize/after", "main/returned"]
        assert receipt["snapshots"][1]["stats"]["num_alloc_retries"] == 2
        assert originals == (module.init_runtime, module.synchronize, module.record_step_boundary)
        try:
            wrapper.run(root / "pass", ["--compile-only"], loader=lambda: module)
        except FileExistsError:
            pass
        else:
            raise AssertionError("Wrapper replaced an earlier receipt")
        for telemetry_fails in (False, True):
            events = []
            module = fake_module(events, fail=True, telemetry_fails=telemetry_fails)
            out = root / f"failure-{telemetry_fails}"
            try:
                wrapper.run(out, ["--compile-only"], loader=lambda: module)
            except ValueError as exc:
                assert str(exc) == "mock original failure"
            else:
                raise AssertionError("Original exception was swallowed")
            receipt = json.loads((out / "rank00.json").read_text())
            assert receipt["status"] == "failed" and receipt["exception"]["type"] == "ValueError"
            assert ("capture_exception" in receipt) == telemetry_fails
            assert events.count("synchronize") == 0, "Failure capture added a fence"
    print(json.dumps({"passed": True, "scope": "disposable CPU mocks only; no HBM measurements",
                      "checks": ["compile-only CLI", "public API hook ordering", "one original fence/boundary",
                                 "exclusive evidence", "original/telemetry exception preservation"]}))


if __name__ == "__main__":
    main()
