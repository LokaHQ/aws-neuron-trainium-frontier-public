"""Disposable CPU contracts for the checkpoint-free300s screen; no device work."""
from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

RUN = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("screen300104_contract", RUN / "support/screen300104.py")
wrapper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wrapper)


def fake_module(events, mode="complete"):
    class Vector:
        def __init__(self, values):
            self.values = values

        def detach(self):
            return self

        float = cpu = detach

        def tolist(self):
            return self.values

    class HostMemory:
        def __init__(self):
            events.append("host-init")
            self.drained = False
            self._thread = SimpleNamespace(is_alive=lambda: not self.drained)

        def push(self, step):
            events.append(f"host-push{step}")

        def drain(self):
            events.append("host-drain")
            self.drained = True

        def export(self):
            events.append("FORBIDDEN-EXPORT")
            raise AssertionError("original export ran")

        def close(self):
            events.append("host-close")
            if mode == "cleanup-failure":
                raise RuntimeError("mock cleanup failure")

    class EMA:
        def __init__(self):
            self.samples, self.last_step = 0, None

        def finalize(self):
            events.append("original-EMA-finalize")

        def prime(self):
            events.append("EMA-prime")
            self.finalize()

        def update(self, step, progress, force=False):
            events.append("terminal-EMA-update" if force else "EMA-update")
            self.samples += 1
            self.last_step = step

    class Work:
        done = False

        def wait(self):
            events.append("pending-control-wait")
            self.done = True

        def is_completed(self):
            return self.done

    def init_runtime(*args):
        events.append("init-runtime")
        if mode == "init-failure":
            raise RuntimeError("mock initialization failure after group creation")
        return True, int(os.environ["RANK"]), int(os.environ["RANK"]), 64, SimpleNamespace(type="neuron")

    def boundary(step):
        events.append(f"original-boundary{step}")

    def save_checkpoint(*args, **kwargs):
        events.append("FORBIDDEN-SAVE")
        raise AssertionError("original save ran")

    module = SimpleNamespace(HostMemory=HostMemory, LateGroupEMA=EMA, init_runtime=init_runtime,
        record_step_boundary=boundary, save_checkpoint=save_checkpoint,
        cleanup_runtime=lambda: events.append("cleanup-runtime"), CHECKPOINT_RESERVE_SECONDS=15.,
        HOSTMEM_RESERVE_SECONDS=75., unrelated_math={"lr": .04375, "loss_gate": 7.5},
        torch=SimpleNamespace(neuron=SimpleNamespace(reset_peak_memory_stats=lambda: events.append("reset-peak"),
            memory_stats=lambda: {"allocated_bytes.all.current": 123, "num_ooms": 0},
            peak_memory_stats=lambda: {"allocated_bytes.all.peak": 456, "mock_only": True})))

    def main():
        assert module.CHECKPOINT_RESERVE_SECONDS == module.HOSTMEM_RESERVE_SECONDS == 0
        assert module.unrelated_math == {"lr": .04375, "loss_gate": 7.5}
        module.init_runtime("neuron")
        hostmem, late_ema = module.HostMemory(), module.LateGroupEMA()
        model = SimpleNamespace(blocks=[SimpleNamespace(mlp=SimpleNamespace(
            global_loads=Vector([10., 20., 30., 40.]), global_overflow=Vector([0., 1., 0., 0.]))) for _ in range(19)])
        pending_control = (Work(), None)
        budget_started = loop_started = time.monotonic() - 300.
        startup_allowance_est, synced_progress, train_loss, smooth_loss = .4, .99, 4., 0.
        total_train_tokens = 0
        late_ema.prime()
        for step in range(8):
            events.append(f"optimizer{step}")
            module.record_step_boundary(step)
            hostmem.push(step)
            smooth_loss = .9 * smooth_loss + .1 * train_loss
            total_train_tokens += 1_048_576
            if step == 5 and mode == "bad-loss":
                raise ValueError("mock canonical bad loss")
            if step == 5 and mode == "early-finalize":
                late_ema.finalize()
        step += 1
        pending_control[0].wait()
        hostmem.drain()
        late_ema.update(step - 1, synced_progress, force=True)
        if mode == "save":
            module.save_checkpoint(Path("should-not-exist.pt"), None, {})
        if mode == "export":
            hostmem.export()
        late_ema.finalize()
        events.append("FORBIDDEN-MASTER-PUBLICATION")
        module.save_checkpoint(Path("should-not-exist.pt"), None, {})

    module.main = main
    return module


def source_order_proof():
    tree = ast.parse(wrapper.SOURCE.read_text())
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    calls = [n for n in ast.walk(main) if isinstance(n, ast.Call)]
    def line(name):
        return max(n.lineno for n in calls if ast.unparse(n.func) == name)
    terminal = {"pending_control_wait": line("pending_control[0].wait"),
                "host_memory_drain": line("hostmem.drain"), "terminal_EMA_update": line("late_ema.update"),
                "EMA_finalize_interception": line("late_ema.finalize"),
                "master_publication": line("optimizer.publish_masters"), "save_checkpoint": line("save_checkpoint")}
    assert list(terminal.values()) == sorted(terminal.values())
    assert wrapper.EXPECTED_SOURCE_SHA256 == hashlib.sha256(wrapper.SOURCE.read_bytes()).hexdigest()
    return terminal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    if args.receipt and args.receipt.exists():
        parser.error("receipt already exists")
    flags = ["--device-type", "neuron", "--expected-world-size", "64", "--max-train-seconds", "300",
             "--num-steps", "1000000", "--no-eval-public", "--out-dir", "/unused-screen-contract"]
    for name, value in (("--max-train-seconds", "1800"), ("--num-steps", "8"),
                        ("--expected-world-size", "4"), ("--device-type", "cpu")):
        bad = flags.copy();bad[bad.index(name) + 1] = value
        with contextlib.redirect_stderr(io.StringIO()):
            try:
                wrapper.validate_training_args(bad)
            except (ValueError, SystemExit):
                pass
            else:
                raise AssertionError("accepted invalid diagnostic flags")
    proof = source_order_proof()
    env = {"RANK": "0", "WORLD_SIZE": "64", "NEURON_LOGICAL_NC_CONFIG": "2"}
    modes = ("complete", "init-failure", "bad-loss", "early-finalize", "save", "export", "cleanup-failure")
    with tempfile.TemporaryDirectory(prefix="screen300-contract-") as temporary, patch.dict(os.environ, env):
        for mode in modes:
            events = []
            module = fake_module(events, mode)
            originals = (module.init_runtime, module.record_step_boundary, module.HostMemory.__init__,
                         module.HostMemory.export, module.LateGroupEMA.finalize, module.save_checkpoint)
            out = Path(temporary) / mode
            error = None
            try:
                wrapper.run(out, flags, loader=lambda: module)
            except (ValueError, RuntimeError) as exc:
                error = exc
            receipt = json.loads((out / "rank00.json").read_text())
            assert (error is None) == (mode == "complete"), (mode, error)
            assert receipt["status"] == ("complete" if mode == "complete" else "failed")
            assert events[-2:] == (["init-runtime", "cleanup-runtime"] if mode == "init-failure" else ["host-close", "cleanup-runtime"])
            assert events.count("original-EMA-finalize") == (0 if mode == "init-failure" else 1), "startup EMA prime was changed"
            assert "FORBIDDEN-MASTER-PUBLICATION" not in events and "FORBIDDEN-SAVE" not in events and "FORBIDDEN-EXPORT" not in events
            assert originals == (module.init_runtime, module.record_step_boundary, module.HostMemory.__init__,
                                 module.HostMemory.export, module.LateGroupEMA.finalize, module.save_checkpoint)
            assert (module.CHECKPOINT_RESERVE_SECONDS, module.HOSTMEM_RESERVE_SECONDS) == (15., 75.)
            if mode == "complete":
                assert [v["step"] for v in receipt["boundaries"]] == list(range(8))
                assert receipt["terminal"]["steps"] == 8 and receipt["terminal"]["total_train_tokens"] == 8 * 1_048_576
                assert events.index("original-boundary7") < events.index("host-push7") < events.index("pending-control-wait") < events.index("host-drain") < events.index("terminal-EMA-update") < events.index("host-close")
                assert receipt["terminal"]["routing"]["max_expert_share"] == .4
                assert receipt["terminal"]["routing"]["mean_overflow_fraction"] == .01
                try:
                    wrapper.run(out, flags, loader=lambda: module)
                except FileExistsError:
                    pass
                else:
                    raise AssertionError("overwrote prior evidence")
            if mode == "bad-loss":
                assert isinstance(error, ValueError) and str(error) == "mock canonical bad loss"
            assert not list(Path(temporary).rglob("*.pt"))
    result = {"passed": True, "scope": "disposable CPU mocks/source ordering only; no training or device work",
              "source_sha256": wrapper.EXPECTED_SOURCE_SHA256,
              "wrapper_sha256": hashlib.sha256((RUN / "support/screen300104.py").read_bytes()).hexdigest(),
              "test_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "canonical_terminal_order_lines": proof, "modes": list(modes),
              "checks": ["fixed300s/full64/LNC2 CLI", "startup EMA prime delegates unchanged",
                         "original boundary exactly once then host push/control/drain/terminal update",
                         "normal-loop-end interception before blend/master publication/save/export",
                         "original bad-loss errors remain failures", "owned host/runtime cleanup and hook restoration",
                         "exclusive per-rank receipts", "routing/public allocator metadata only"]}
    if args.receipt:
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        with args.receipt.open("x") as handle:
            json.dump(result, handle, indent=2);handle.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
