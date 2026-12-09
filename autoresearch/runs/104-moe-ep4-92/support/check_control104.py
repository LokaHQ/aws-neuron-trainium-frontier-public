"""CPU-only controller/staging guards; no server, device or training work."""

from __future__ import annotations

import importlib.util
import argparse
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch

SUPPORT = Path(__file__).resolve().parent


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, SUPPORT / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CONTROL = load("control104_checks", "run_control.py")
STAGING = load("staging104_checks", "stage_server104.py")


def refuses(function, *args):
    try:
        function(*args)
    except (RuntimeError, FileNotFoundError, ValueError):
        return
    raise AssertionError(f"Guard accepted invalid input: {function.__name__}")


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def probe(out, charged="1799.9", maximum="1800"):
    out.mkdir(parents=True)
    (out / "final.pt").write_bytes(b"synthetic checkpoint marker; never loaded")
    (out / "train.log").write_text(f"max_train_seconds: {maximum}\ncharged_seconds_est: {charged}\n"
                                  "world_size: 64\nlnc: 2\nover_budget: False\n")


def check_completion_and_scorers(root):
    valid = root / "valid"
    probe(valid)
    assert CONTROL.probe_completion(valid)["passed"]
    for index, (charge, maximum) in enumerate((("1800.1", "1800"), ("nan", "1800"), ("1600", "14400"))):
        invalid = root / f"invalid{index}"
        probe(invalid, charge, maximum)
        refuses(CONTROL.probe_completion, invalid)
    missing = root / "missing"
    missing.mkdir()
    refuses(CONTROL.probe_completion, missing)
    # A failed/timed-out training process still leaves a checkpoint to score.
    with patch.object(CONTROL, "verify_idle_devices"), patch.object(
            CONTROL, "run_command", side_effect=[subprocess.TimeoutExpired("bpb", 1), 0]) as command:
        assert CONTROL.finalize_probe(valid, {}, "/unused/native", 124) == 124
    assert command.call_count == 2
    status = json.loads((valid / "scorer-status.json").read_text())
    assert status["bpb_exit"] == 124 and status["core_exit"] == 0
    blocked = root / "blocked"
    probe(blocked)
    with patch.object(CONTROL, "verify_idle_devices", side_effect=RuntimeError("device busy")), \
            patch.object(CONTROL, "run_command") as command:
        assert CONTROL.finalize_probe(blocked, {}, "/unused/native", 0) != 0
    assert command.call_count == 0
    status = json.loads((blocked / "scorer-status.json").read_text())
    assert status["bpb"]["blocked"] and status["core"]["blocked"]


def check_proofs(root):
    source = "fixed source hash"
    checker = root / "support/check_native104.py"
    checker.parent.mkdir()
    checker.write_text("synthetic checker identity")
    memory_wrapper = root / "support/compile_memory104.py"
    memory_wrapper.write_text("synthetic allocator wrapper identity")
    for action in ("native", "compile"):
        out = root / "out/probe" / f"{action}-01"
        write(out / "status.json", {"exit_code": 0, "phase": "complete"})
        write(out / "preflight.json", {"source_sha256": source, "action": action,
              "attempt": f"{action}-01", "run_id": CONTROL.RUN_ID, "world_size": 64, "lnc": 2})
    out = root / "out/probe/compile-01"
    (out / "train.log").write_text("device=neuron dtype=torch.bfloat16 world_size=64\n"
                                  "compile-only synthetic training step completed\n")
    (out / "steps.log").write_text("0\n")
    for rank in range(64):
        write(out / f"memory/rank{rank:02d}.json", {
            "status": "complete", "rank": rank, "world_size": 64, "lnc": 2,
            "source_sha256": source, "wrapper_sha256": CONTROL.digest(memory_wrapper),
            "official_boundaries": [0], "snapshots": [{"phase": "existing-synchronize/after"}]})
    proof = {"passed": True, "mode": "native", "world": 64, "source_sha256": source,
             "script_sha256": CONTROL.digest(checker), "single_rank": {"passed": True},
             "rank_checks": [{"rank": i, "collectives": {"passed": True},
                              "layers": [{"mode": mode, "passed": True} for mode in ("all_to_all", "all_gather", "fused")]}
                             for i in range(64)],
             "topology": {"passed": True, "mode": "native", "core_ids": list(range(64)),
                          "workers": [{"rank": i, "local_rank": i, "local_world_size": 64,
                                       "visible_core": i, "visible_cores": str(i), "chip_id_from_arrival": i // 4}
                                      for i in range(64)]}}
    native = root / "out/probe/native-01/native.json"
    write(native, proof)
    with patch.object(CONTROL, "RUN", root):
        CONTROL.verified_native_attempt("native-01", source, "native")
        CONTROL.verified_native_attempt("compile-01", source, "compile")
        compile_status = out / "status.json"
        write(compile_status, {"exit_code": -6, "phase": "synthetic-step"})
        refuses(CONTROL.verified_native_attempt, "compile-01", source, "compile")
        write(compile_status, {"exit_code": 0, "phase": "complete"})
        refuses(CONTROL.verified_native_attempt, "native-01", "different source", "native")
        allocator = out / "memory/rank63.json"
        allocator.unlink()
        refuses(CONTROL.verified_native_attempt, "compile-01", source, "compile")
        write(allocator, {"status": "complete", "rank": 63, "world_size": 64, "lnc": 2,
              "source_sha256": source, "wrapper_sha256": CONTROL.digest(memory_wrapper),
              "official_boundaries": [0], "snapshots": [{"phase": "existing-synchronize/after"}]})
        refuses(CONTROL.verified_native_attempt, "compile-01", source, "native")
        refuses(CONTROL.verified_native_attempt, "../native-01", source, "native")
        proof["topology"]["workers"][1]["visible_core"] = 0
        write(native, proof)
        refuses(CONTROL.verified_native_attempt, "native-01", source, "native")
        proof["topology"]["workers"][1]["visible_core"] = 1
        proof["mode"] = "cpu-dry-run"
        write(native, proof)
        refuses(CONTROL.verified_native_attempt, "native-01", source, "native")
        (out / "steps.log").write_text("")
        refuses(CONTROL.verified_native_attempt, "compile-01", source, "compile")
    for name, value in (("NEURON_RT_VISIBLE_CORES", "0"), ("NEURON_RT_NUM_CORES", "1"),
                        ("PET_VIRTUAL_LOCAL_RANK", "1")):
        refuses(CONTROL.topology_environment, {name: value})
    # Exercise the actual mixed pretty-JSON/JSONL receipt formats without
    # pretending the server's installed source paths exist on this CPU host.
    expected = {}
    for name in ("topology-source", "topology-launcher-mode", "topology-launcher-env", "topology-launcher-source"):
        receipt = json.loads((SUPPORT.parent / f"artifacts/{name}-20261026-01.json").read_text())
        payload = receipt["StandardOutputContent"]
        sources = [json.loads(payload)] if name == "topology-source" else [json.loads(line) for line in payload.splitlines()]
        expected.update({source["path"]: source["sha256"] for source in sources})
    with patch.object(CONTROL, "digest", side_effect=lambda path: expected[str(path)]):
        assert CONTROL.topology_environment({})["visible_core_for_local_rank"] == list(range(64))


def screen_fixture(out, source, wrapper_hash, charged=300.):
    stamps = [1_000_000_000 * (i + 1) for i in range(8)]
    for rank in range(64):
        write(out / f"screen/rank{rank:02d}.json", {
            "status": "complete", "rank": rank, "world_size": 64, "lnc": 2,
            "seed": 42, "source_sha256": source, "wrapper_sha256": wrapper_hash,
            "diagnostic_budget_seconds": 300, "startup_steps_excluded": 5,
            "runtime_init_returned": True, "training_args": CONTROL.screen_training_args(out),
            "forbidden_calls": [], "cleanup": ["HostMemory.close", "cleanup_runtime"],
            "fifth_boundary_monotonic_ns": stamps[4], "finished_monotonic_ns": 11_000_000_000,
            "boundaries": [{"step": i, "monotonic_ns": t} for i, t in enumerate(stamps)],
            "snapshots": [{"phase": phase, "available": True, "stats": {"mock_only": True}}
                          for phase in ("runtime/ready-before-model", "terminal/before-EMA-blend-no-extra-fence")],
            "terminal": {"steps": 8, "charged_steps": 3, "total_train_tokens": 8 * 1_048_576,
                "intercept_monotonic_ns": 10_000_000_000, "charged_wall_seconds": charged,
                "startup_allowance_est": 120., "last_train_loss": 4., "smoothed_loss": 4.1,
                "pending_control_completed": True, "host_memory_drained": True,
                "interception": "canonical main normal-loop-end before terminal EMA blend",
                "routing": {"global_loads": [[262144.] * 4 for _ in range(CONTROL.MODEL_DEPTH)],
                            "global_overflow": [[0.] * 4 for _ in range(CONTROL.MODEL_DEPTH)]}}})
    (out / "steps.log").write_text("".join(f"{i}\n" for i in range(8)))


def check_screens(root):
    root.mkdir();(root / "support").mkdir()
    wrapper = root / "support/screen300104.py"
    wrapper.write_text("synthetic screen wrapper identity")
    source = "fixed screen source"
    options = ["screen", "screen-300-01", "--native-proof", "native-01", "--compile-proof", "compile-01"]
    args = CONTROL.parse_args(options)
    with patch.object(CONTROL, "verified_native_attempt") as verify:
        CONTROL.verify_prerequisites(args, source)
        assert verify.call_args_list == [(("native-01", source, "native"),), (("compile-01", source, "compile"),)]
    for removed in ("native_proof", "compile_proof"):
        invalid = copy.copy(args);setattr(invalid, removed, None)
        with patch.object(CONTROL, "verified_native_attempt"):
            refuses(CONTROL.verify_prerequisites, invalid, source)
    with contextlib.redirect_stderr(io.StringIO()):
        for identity in ("screen-1800-01", "screen-300-1", "../screen-300-01"):
            try:
                CONTROL.parse_args(["screen", identity])
            except SystemExit as exc:
                assert exc.code == 2
            else:
                raise AssertionError("invalid screen identity accepted")
    env = {"NEURON_CC_FLAGS": "preserved --logical-nc-config=2"}
    for action in ("native", "probe", "screen"):
        before = env.copy()
        assert CONTROL.compile_diagnostics(action, root, env) == {} and env == before
    diag = CONTROL.compile_diagnostics("compile", root, env)
    assert diag == {"NEURON_RT_ENABLE_DEVICE_MEMORY_OOM_LOG": "1", "NEURON_RT_OOM_DUMP_DIRECTORY": str(root / "tmp")}
    assert env["NEURON_CC_FLAGS"] == "preserved --logical-nc-config=2"
    with patch.object(CONTROL, "RUN", root):
        valid = root / "valid"
        screen_fixture(valid, source, CONTROL.digest(wrapper))
        assert CONTROL.screen_completion(valid, source)["passed"]
        edge = root / "edge330"
        screen_fixture(edge, source, CONTROL.digest(wrapper), 330.)
        assert CONTROL.screen_completion(edge, source)["passed"]
        over = root / "over330"
        screen_fixture(over, source, CONTROL.digest(wrapper), 330.001)
        result = CONTROL.screen_completion(over, source)
        assert not result["passed"] and result["max_charged_seconds"] == 330.001
        assert result["timing_by_rank"][0]["overrun_above_target_seconds"] > 30.
        for index, (key, value) in enumerate((
            ("source_sha256", "wrong"), ("wrapper_sha256", "wrong"), ("status", "failed"),
            ("world_size", 4), ("lnc", 1), ("seed", 1), ("runtime_init_returned", False),
            ("forbidden_calls", ["save_checkpoint"]), ("cleanup", ["cleanup_runtime"]),
            ("cleanup_errors", [{"message": "mock failure"}]), ("exception", {"type": "ValueError"}),
            ("rank", 62), ("boundaries", []), ("snapshots", []), ("training_args", []))):
            bad = root / f"bad{index}"
            screen_fixture(bad, source, CONTROL.digest(wrapper))
            path = bad / "screen/rank63.json";receipt = json.loads(path.read_text());receipt[key] = value;write(path, receipt)
            refuses(CONTROL.screen_completion, bad, source)
        for index, (key, value) in enumerate((("total_train_tokens", 1), ("charged_wall_seconds", float("nan")),
                ("startup_allowance_est", 1800.1), ("pending_control_completed", False),
                ("host_memory_drained", False), ("routing", {}))):
            bad = root / f"bad-terminal{index}"
            screen_fixture(bad, source, CONTROL.digest(wrapper))
            path = bad / "screen/rank63.json";receipt = json.loads(path.read_text());receipt["terminal"][key] = value;write(path, receipt)
            refuses(CONTROL.screen_completion, bad, source)
        missing = root / "missing"
        screen_fixture(missing, source, CONTROL.digest(wrapper));(missing / "screen/rank63.json").unlink()
        refuses(CONTROL.screen_completion, missing, source)
        with patch.object(CONTROL, "scorer_command") as score:
            assert CONTROL.finalize_screen(valid, {}, "/unused/native", 0, source) == 0
            score.assert_not_called()
        with patch.object(CONTROL, "scorer_command") as score:
            assert CONTROL.finalize_screen(over, {}, "/unused/native", 0, source) != 0
            score.assert_not_called()
        unexpected = root / "unexpected-checkpoint"
        screen_fixture(unexpected, source, CONTROL.digest(wrapper))
        (unexpected / "final.pt").write_bytes(b"synthetic checkpoint marker; never loaded")
        refuses(CONTROL.screen_completion, unexpected, source)
        with patch.object(CONTROL, "verify_idle_devices"), patch.object(CONTROL, "run_command",
                side_effect=[subprocess.TimeoutExpired("bpb", 1), 0]) as command:
            assert CONTROL.finalize_screen(unexpected, {}, "/unused/native", 0, source) != 0
        assert command.call_count == 2
        status = json.loads((unexpected / "scorer-status.json").read_text())
        assert status["bpb_exit"] == 124 and status["core_exit"] == 0
        assert not (unexpected / "screen-completion.json").is_symlink()


def check_staging(root):
    root.mkdir()
    target = root / "new.py"
    target.write_bytes(b"unknown bytes")
    incoming = [{"path": "new.py", "bytes": 3, "sha256": STAGING.hashlib.sha256(b"new").hexdigest()}]
    refuses(STAGING.validate_incoming_targets, root, None, incoming)
    assert target.read_bytes() == b"unknown bytes"
    target.write_bytes(b"new")
    STAGING.validate_incoming_targets(root, None, incoming)
    target.unlink()
    target.symlink_to(root / "other.py")
    refuses(STAGING.validate_incoming_targets, root, None, incoming)
    refuses(STAGING.validate_incoming_targets, root, None, [{"path": "../escape", "bytes": 0, "sha256": ""}])


def check_telemetry(root):
    """Verify official telemetry identity and exact FD modes, including its RW FDs."""
    monitor = {"pid": 350762, "start_ticks": 43497259, "comm": "neuron-monitor",
               "executable": str(CONTROL.OFFICIAL_MONITOR), "executable_sha256": "1" * 64,
               "device_fds": [{"fd": i + 4, "target": f"/dev/neuron{i}", "flags_octal": "0o100002", "access_mode": 2}
                              for i in range(16)] +
                             [{"fd": 22, "target": "/dev/neuron0", "flags_octal": "0o100001", "access_mode": 1}]}
    window = {"status": "released", "run_id": CONTROL.RUN_ID, "expires_at_utc": "2099-01-01T00:00:00+00:00",
              "telemetry_monitors": [monitor]}
    CONTROL.verify_telemetry_holders({350762}, window, lambda _: copy.deepcopy(monitor))
    refuses(CONTROL.verify_telemetry_holders, {350762, 999999}, window, lambda _: copy.deepcopy(monitor))
    for field, value in (("start_ticks", 43497260), ("executable", "/tmp/neuron-monitor"),
                         ("executable_sha256", "unexpected binary"), ("comm", "train.py")):
        changed = copy.deepcopy(monitor)
        changed[field] = value
        refuses(CONTROL.verify_telemetry_holders, {350762}, window, lambda _: changed)
    changed = copy.deepcopy(monitor)
    changed["device_fds"][0].update(flags_octal="0o100000", access_mode=0)
    refuses(CONTROL.verify_telemetry_holders, {350762}, window, lambda _: changed)
    changed = copy.deepcopy(monitor)
    changed["device_fds"].append({"fd": 23, "target": "/dev/neuron0", "flags_octal": "0o100002", "access_mode": 2})
    refuses(CONTROL.verify_telemetry_holders, {350762}, window, lambda _: changed)
    expired = {**window, "expires_at_utc": "2000-01-01T00:00:00+00:00"}
    refuses(CONTROL.verify_telemetry_holders, {350762}, expired, lambda _: monitor)
    # Parse a disposable proc-shaped tree, proving octal flags are inspected rather
    # than treating an official process name as sufficient evidence.
    executable = root / "official-monitor"
    executable.write_bytes(b"fixture telemetry executable")
    proc = root / "proc/350762"
    (proc / "fd").mkdir(parents=True)
    (proc / "fdinfo").mkdir()
    (proc / "exe").symlink_to(executable)
    (proc / "comm").write_text("neuron-monitor\n")
    (proc / "stat").write_text("350762 (neuron-monitor) S 1 " + "0 " * 17 + "43497259\n")
    for row in monitor["device_fds"]:
        (proc / "fd" / str(row["fd"])).symlink_to(row["target"])
        (proc / "fdinfo" / str(row["fd"])).write_text(f"pos:\t0\nflags:\t{row['flags_octal'][2:]}\n")
    got = CONTROL.telemetry_fingerprint(350762, root / "proc")
    assert got["start_ticks"] == monitor["start_ticks"]
    assert got["device_fds"] == monitor["device_fds"]
    assert got["executable_sha256"] == CONTROL.digest(executable)
    (proc / "cmdline").write_bytes(b"neuron-monitor\0")
    validate = CONTROL.verify_telemetry_holders
    fuser = subprocess.CompletedProcess([], 0, stdout="350762 350762\n", stderr="/dev/neuron0:")
    with patch.object(Path, "glob", lambda path, _: iter([Path("/dev/neuron0")] if str(path) == "/dev" else [proc])), \
            patch.object(CONTROL.subprocess, "run", return_value=fuser), \
            patch.object(CONTROL, "verify_telemetry_holders", side_effect=lambda pids, grant: validate(pids, grant, lambda _: monitor)):
        CONTROL.verify_idle_devices(window)
        # Telemetry approval must not bypass the independent compute-process scan.
        (proc / "cmdline").write_bytes(b"python\0core_eval.score\0")
        refuses(CONTROL.verify_idle_devices, window)
        (proc / "cmdline").write_bytes(b"neuron-monitor\0")
        fuser.stdout = "350762 999999\n"
        refuses(CONTROL.verify_idle_devices, window)


def check_owned_cleanup(root):
    child_pid_file = root / "owned-child.pid"
    child = ("import os,signal,time;from pathlib import Path;"
             "signal.signal(signal.SIGTERM,signal.SIG_IGN);"
             f"Path({str(child_pid_file)!r}).write_text(str(os.getpid()));time.sleep(60)")
    launcher = ("import subprocess,sys,time;"
                f"subprocess.Popen([sys.executable,'-c',{child!r}],start_new_session=True);time.sleep(60)")
    bystander = subprocess.Popen([sys.executable, "-c", "import time;time.sleep(60)"], start_new_session=True)
    try:
        with patch.object(CONTROL, "TERM_GRACE_SECONDS", .2), patch.object(CONTROL, "KILL_GRACE_SECONDS", 2):
            result = CONTROL.recorded_command([sys.executable, "-c", launcher], root / "cleanup.log", os.environ.copy(), .5)
        assert result["exit_code"] == 124, result
        assert child_pid_file.exists()
        pid = int(child_pid_file.read_text())
        identity = CONTROL.process_identity(pid)
        assert identity is None or identity[2] == "Z"
        assert bystander.poll() is None, "Cleanup signaled an unrelated process"
        # A stale PID birth identity must never authorize a signal.
        identity = CONTROL.process_identity(bystander.pid)
        with patch.object(CONTROL.os, "kill") as kill:
            CONTROL.signal_owned({bystander.pid: identity[1] + 1}, signal.SIGKILL)
            kill.assert_not_called()
    finally:
        bystander.terminate()
        bystander.wait(timeout=5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path)
    arguments = parser.parse_args()
    if arguments.receipt and arguments.receipt.exists():
        parser.error("receipt already exists")
    with tempfile.TemporaryDirectory(prefix="run104-control-check-") as directory:
        root = Path(directory)
        check_completion_and_scorers(root / "completion")
        (root / "proofs").mkdir()
        check_proofs(root / "proofs")
        check_screens(root / "screens")
        check_staging(root / "staging")
        check_telemetry(root)
        check_owned_cleanup(root)
    result = {"passed": True, "scope": "CPU fixtures and disposable local child processes only; no server/device work",
              "controller_sha256": CONTROL.digest(SUPPORT / "run_control.py"),
              "test_sha256": CONTROL.digest(Path(__file__)),
              "screen_target_seconds": 300, "screen_charged_limit_seconds": 330,
              "checks": ["probe budgets unchanged", "independent pinned scorer attempts", "typed exact-source native/compile proofs",
                         "screen64 receipts/source/wrapper/sequence/tokens/cleanup/no checkpoint", "screen330 edge and overrun rejection",
                         "missing/wrong/failed screen receipts", "unexpected screen checkpoint attempts both scorers",
                         "compile-only OOM diagnostic environment", "staging guards", "telemetry identity/FDs", "owned cleanup"]}
    if arguments.receipt:
        arguments.receipt.parent.mkdir(parents=True, exist_ok=True)
        with arguments.receipt.open("x") as handle:
            json.dump(result, handle, indent=2);handle.write("\n")
    print(json.dumps(result, indent=2))
