"""Run one explicitly selected run104 stage in its released shared-device window.

This foreground controller never waits for a window or schedules a later stage.
Native validation, full-model synthetic compilation, the checkpoint-free300s
screen and the1800s learning probe are separate invocations. A screen requires
review before any probe. It cannot launch a four-hour run or submission.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[2]
RUN_ID = RUN.name
COORD = Path("/tmp/frontier-collaborator-coordination.txt")
INSTANCE = "i-REDACTED"
_UNREAPED_OWNED: dict[int, int] = {}
TERM_GRACE_SECONDS = 60
KILL_GRACE_SECONDS = 10
OFFICIAL_MONITOR = Path("/opt/aws/neuron/bin/neuron-monitor")
SCREEN_TARGET_SECONDS = 300
MODEL_DEPTH = int(re.search(r"^DEPTH = (\d+)$", (Path(__file__).resolve().parents[1] / "train.py").read_text(),
                            re.MULTILINE).group(1))  # routing evidence has one row per MoE layer
SCREEN_CHARGED_LIMIT_SECONDS = 330  # Predeclared diagnostic stop/drain allowance; never adjust after a failure.


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path: Path, value: dict) -> None:
    with path.open("x") as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")


def announce(message: str) -> None:
    with COORD.open("r+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        handle.seek(0, 2)
        handle.write(f"=== {now()} Codex (the user session): {message} ===\n")
        handle.flush()


def verify_window() -> dict:
    """Require a recorded release plus fresh live checks before every stage."""
    receipt = json.loads((RUN / "artifacts/device-window.json").read_text())
    if receipt.get("status") != "released" or receipt.get("run_id") != RUN_ID:
        raise RuntimeError("Run104 is reserved but the colleague has not released the device")
    expires = datetime.fromisoformat(receipt["expires_at_utc"])
    if datetime.now(timezone.utc) >= expires:
        raise RuntimeError("Device-window receipt expired; inspect coordination again")
    if not receipt.get("release_line") or receipt["release_line"] not in COORD.read_text():
        raise RuntimeError("Recorded release is absent from shared coordination")
    verify_idle_devices(receipt)
    return receipt


def telemetry_fingerprint(pid: int, proc_root: Path = Path("/proc")) -> dict:
    """Inspect a telemetry process without inferring purpose from FD access modes."""
    proc = proc_root / str(pid)
    fields = (proc / "stat").read_text().rsplit(")", 1)[1].split()
    if fields[0] == "Z":
        raise RuntimeError(f"Telemetry process {pid} is a zombie")
    executable = (proc / "exe").resolve(strict=True)
    device_fds = []
    for fd in (proc / "fd").iterdir():
        target = os.readlink(fd)
        if not target.startswith("/dev/neuron"):
            continue
        if not re.fullmatch(r"/dev/neuron\d+", target):
            raise RuntimeError(f"Unexpected telemetry device target: {target}")
        flags = re.findall(r"^flags:\s+(\S+)$", (proc / "fdinfo" / fd.name).read_text(), re.MULTILINE)
        if len(flags) != 1:
            raise RuntimeError(f"Cannot inspect telemetry FD flags: {pid}/{fd.name}")
        value = int(flags[0], 8)
        device_fds.append({"fd": int(fd.name), "target": target, "flags_octal": oct(value),
                           "access_mode": value & os.O_ACCMODE})
    comm, executable_sha = (proc / "comm").read_text().strip(), digest(proc / "exe")
    final_fields = (proc / "stat").read_text().rsplit(")", 1)[1].split()
    if final_fields[19] != fields[19]:
        raise RuntimeError(f"Telemetry PID identity changed during inspection: {pid}")
    return {"pid": pid, "start_ticks": int(fields[19]), "comm": comm,
            "executable": str(executable), "executable_sha256": executable_sha,
            "device_fds": sorted(device_fds, key=lambda entry: entry["fd"])}


def verify_telemetry_holders(holders: set[int], window: dict, inspect=telemetry_fingerprint) -> None:
    """Allow only explicitly recorded official telemetry identities in a live window."""
    if (window.get("status") != "released" or window.get("run_id") != RUN_ID
            or datetime.now(timezone.utc) >= datetime.fromisoformat(window["expires_at_utc"])):
        raise RuntimeError("Telemetry allowance has no current released device window")
    approved = {entry["pid"]: entry for entry in window.get("telemetry_monitors", [])}
    if not holders or holders - approved.keys():
        raise RuntimeError(f"Unapproved Neuron device holders: {sorted(holders - approved.keys())}")
    for pid in holders:
        expected, actual = approved[pid], inspect(pid)
        if expected.get("executable") != str(OFFICIAL_MONITOR) or expected.get("comm") != "neuron-monitor":
            raise RuntimeError(f"Telemetry approval is not the official metrics collector: {pid}")
        if not re.fullmatch(r"[0-9a-f]{64}", expected.get("executable_sha256", "")):
            raise RuntimeError(f"Telemetry approval lacks an executable SHA256: {pid}")
        for name in ("pid", "start_ticks", "comm", "executable", "executable_sha256"):
            if actual.get(name) != expected.get(name):
                raise RuntimeError(f"Telemetry identity changed: PID{pid} field {name}")
        recorded = []
        for entry in expected.get("device_fds", []):
            flags = int(entry["flags_octal"], 8)
            if entry["access_mode"] != (flags & os.O_ACCMODE):
                raise RuntimeError(f"Invalid recorded telemetry FD mode: {pid}")
            recorded.append({"fd": entry["fd"], "target": entry["target"], "flags_octal": oct(flags),
                             "access_mode": entry["access_mode"]})
        if not recorded or actual["device_fds"] != sorted(recorded, key=lambda entry: entry["fd"]):
            raise RuntimeError(f"Telemetry device FD fingerprint changed: {pid}")


def verify_idle_devices(window: dict | None = None) -> None:
    """Require no compute users; permit only explicitly verified official telemetry."""
    survivors = alive_owned(_UNREAPED_OWNED)
    if survivors:
        raise RuntimeError(f"Owned workers remain after cleanup: {survivors}")
    devices = sorted(Path("/dev").glob("neuron[0-9]*"))
    if not devices:
        raise RuntimeError("No Neuron devices; this controller runs only on the reserved server")
    busy = subprocess.run(["fuser", *map(str, devices)], check=False, capture_output=True, text=True)
    if busy.returncode == 0:
        tokens = busy.stdout.split()
        if not tokens or any(not token.isdecimal() for token in tokens):
            raise RuntimeError("Cannot establish exact Neuron device holder PIDs")
        holders = {int(token) for token in tokens}
        if window is None:
            window = json.loads((RUN / "artifacts/device-window.json").read_text())
        verify_telemetry_holders(holders, window)
    elif busy.returncode != 1:
        raise RuntimeError(f"Cannot establish idle devices: fuser exit {busy.returncode}")
    active = []
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            args = (proc / "cmdline").read_bytes().split(b"\0")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if args and (any(arg == b"core_eval.score" for arg in args)
                     or any(arg.rsplit(b"/", 1)[-1] in (b"train.py", b"profile_wrapper.py") for arg in args)
                     or b"eval-public" in args):
            active.append(proc.name)
    if active:
        raise RuntimeError(f"Training/scoring processes remain active: {active}")


def topology_environment(env: dict) -> dict:
    """Pin the installed backend's default local-rank to core mapping."""
    for name in ("NEURON_RT_VISIBLE_CORES", "NEURON_RT_NUM_CORES"):
        if env.get(name):
            raise RuntimeError(f"Unexpected {name}; run104 requires the backend's unmodified core mapping")
    if "PET_VIRTUAL_LOCAL_RANK" in env and env["PET_VIRTUAL_LOCAL_RANK"] != "0":
        raise RuntimeError("PET_VIRTUAL_LOCAL_RANK must be absent or0; every worker needs its own LOCAL_RANK")
    evidence = json.loads((RUN / "artifacts/topology-source-20261026-01.json").read_text())
    backend = json.loads(evidence["StandardOutputContent"])
    if digest(Path(backend["path"])) != backend["sha256"]:
        raise RuntimeError("Installed Neuron backend differs from the reviewed topology source")
    launcher_sources = []
    for name in ("topology-launcher-mode", "topology-launcher-env", "topology-launcher-source"):
        recorded = json.loads((RUN / f"artifacts/{name}-20261026-01.json").read_text())
        # Launcher receipts contain one JSON object per installed source file.
        sources = [json.loads(line) for line in recorded["StandardOutputContent"].splitlines() if line.strip()]
        if not sources:
            raise RuntimeError(f"Reviewed launcher receipt is empty: {name}")
        for source in sources:
            if digest(Path(source["path"])) != source["sha256"]:
                raise RuntimeError(f"Installed launcher differs from reviewed source: {source['path']}")
            launcher_sources.append({"path": source["path"], "sha256": source["sha256"]})
    return {"backend_path": backend["path"], "backend_sha256": backend["sha256"],
            "launcher_sources": launcher_sources, "torchrun_local_world_size": 64,
            "visible_core_for_local_rank": list(range(64)), "ranks_per_chip": 4,
            "basis": "Reviewed backend default with unset core overrides; LNC2 physical mapping needs native proof"}


def compile_diagnostics(action: str, out: Path, env: dict) -> dict:
    """Enable public OOM logging only for the selected synthetic compile stage."""
    if action != "compile":
        return {}
    values = {"NEURON_RT_ENABLE_DEVICE_MEMORY_OOM_LOG": "1", "NEURON_RT_OOM_DUMP_DIRECTORY": str(out / "tmp")}
    env.update(values)
    return values


def verify_source() -> dict:
    plan = json.loads((RUN / "artifacts/experiment-plan.json").read_text())
    checks = json.loads((RUN / "artifacts/local-checks.json").read_text())
    manifest = json.loads((RUN / "artifacts/staging-manifest.json").read_text())
    for name, key in (("train.py", "source_sha256"), ("inference.py", "inference_sha256")):
        if digest(RUN / name) != plan[key] or checks.get(key) != plan[key]:
            raise RuntimeError(f"Source/plan/CPU-check mismatch: {name}")
    if checks.get("status") != "passed" or digest(ROOT / "prepare.py") != plan["prepare_sha256"]:
        raise RuntimeError("CPU preparation or trusted-prepare hash failed")
    for name, expected in plan.get("reference_sources", {}).items():
        if digest(ROOT / name) != expected:
            raise RuntimeError(f"Reference/scorer source mismatch: {name}")
    for entry in manifest["files"]:
        path = RUN / entry["path"]
        if path.stat().st_size != entry["bytes"] or digest(path) != entry["sha256"]:
            raise RuntimeError(f"Staged file mismatch: {entry['path']}")
    return plan


def verified_native_attempt(attempt: str, source_hash: str, action: str) -> None:
    """Require a typed, substantive exact-source native or synthetic proof."""
    if action not in ("native", "compile") or not re.fullmatch(rf"{action}-\d{{2}}", attempt):
        raise RuntimeError(f"Expected a {action}-NN prerequisite, got {attempt!r}")
    out = RUN / "out/probe" / attempt
    status = json.loads((out / "status.json").read_text())
    preflight = json.loads((out / "preflight.json").read_text())
    if (status.get("exit_code") != 0 or status.get("phase") != "complete"
            or preflight.get("source_sha256") != source_hash
            or preflight.get("action") != action or preflight.get("attempt") != attempt
            or preflight.get("run_id") != RUN_ID
            or preflight.get("world_size") != 64 or preflight.get("lnc") != 2):
        raise RuntimeError(f"Prerequisite {attempt} did not pass on this exact source")
    if action == "native":
        proof = json.loads((out / "native.json").read_text())
        ranks = proof.get("rank_checks", [])
        if (proof.get("passed") is not True or proof.get("mode") != "native"
                or proof.get("world") != 64 or proof.get("source_sha256") != source_hash
                or proof.get("script_sha256") != digest(RUN / "support/check_native104.py")
                or proof.get("single_rank", {}).get("passed") is not True
                or len(ranks) != 64 or {r.get("rank") for r in ranks} != set(range(64))):
            raise RuntimeError(f"Prerequisite {attempt} lacks a passing full64 native receipt")
        for rank in ranks:
            layers = rank.get("layers", [])
            if (rank.get("collectives", {}).get("passed") is not True
                    or {layer.get("mode") for layer in layers} != {"all_to_all", "all_gather", "fused"}
                    or len(layers) != 3 or any(layer.get("passed") is not True for layer in layers)):
                raise RuntimeError(f"Prerequisite {attempt} has incomplete rank checks")
        topology = proof.get("topology", {})
        workers = topology.get("workers", [])
        if (topology.get("passed") is not True or topology.get("mode") != "native"
                or topology.get("core_ids") != list(range(64)) or len(workers) != 64
                or {worker.get("rank") for worker in workers} != set(range(64))):
            raise RuntimeError(f"Prerequisite {attempt} lacks full native core placement proof")
        for worker in workers:
            rank = worker["rank"]
            if (worker.get("local_rank") != rank or worker.get("local_world_size") != 64
                    or worker.get("visible_core") != rank or worker.get("visible_cores") != str(rank)
                    or worker.get("chip_id_from_arrival") != rank // 4):
                raise RuntimeError(f"Prerequisite {attempt} has an invalid worker placement")
    else:
        log = (out / "train.log").read_text()
        if (log.count("compile-only synthetic training step completed") != 1
                or not re.search(r"^device=neuron dtype=torch.bfloat16 world_size=64$", log, re.MULTILINE)
                or (out / "steps.log").read_text().splitlines() != ["0"]):
            raise RuntimeError(f"Prerequisite {attempt} lacks a completed full64 synthetic optimizer step")
        memory = sorted((out / "memory").glob("rank[0-9][0-9].json"))
        if len(memory) != 64:
            raise RuntimeError(f"Prerequisite {attempt} lacks64 allocator receipts")
        wrapper_hash = digest(RUN / "support/compile_memory104.py")
        ranks = set()
        for path in memory:
            receipt = json.loads(path.read_text())
            ranks.add(receipt.get("rank"))
            if (receipt.get("status") != "complete" or receipt.get("source_sha256") != source_hash
                    or receipt.get("wrapper_sha256") != wrapper_hash
                    or receipt.get("world_size") != 64 or receipt.get("lnc") != 2
                    or receipt.get("official_boundaries") != [0]
                    or not any(s.get("phase") == "existing-synchronize/after"
                               for s in receipt.get("snapshots", []))):
                raise RuntimeError(f"Prerequisite {attempt} has invalid allocator evidence: {path.name}")
        if ranks != set(range(64)):
            raise RuntimeError(f"Prerequisite {attempt} has duplicate/missing allocator ranks")


def probe_completion(out: Path, selected_seconds: int = 1800) -> dict:
    """Validate the selected probe budget using the post-checkpoint footer."""
    checkpoint = out / "final.pt"
    if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
        raise RuntimeError("Probe has no nonempty final.pt checkpoint")
    log = (out / "train.log").read_text()

    def field(name):
        values = re.findall(rf"^{name}:\s+(\S+)\s*$", log, re.MULTILINE)
        if len(values) != 1:
            raise RuntimeError(f"Probe needs exactly one {name} footer value")
        return values[0]

    charged = float(field("charged_seconds_est"))
    maximum = float(field("max_train_seconds"))
    if (not math.isfinite(charged) or charged <= 0 or charged > selected_seconds
            or maximum != selected_seconds or field("world_size") != "64" or field("lnc") != "2"):
        raise RuntimeError(f"Probe budget/topology failed: charged={charged}, selected={selected_seconds}, max={maximum}")
    return {"passed": True, "selected_seconds": selected_seconds,
            "charged_seconds_est": charged, "max_train_seconds": maximum}


def screen_training_args(out: Path) -> list[str]:
    """Return the fully fixed fresh300-second diagnostic arguments."""
    return ["--device-type", "neuron", "--expected-world-size", "64", "--device-batch-size", "16",
            "--global-batch-tokens", "1048576", "--max-train-seconds", "300", "--num-steps", "1000000",
            "--no-eval-public", "--out-dir", str(out)]


def screen_completion(out: Path, source_hash: str) -> dict:
    """Require64 completed checkpoint-free receipts under the fixed330s ceiling."""
    checkpoint_paths = list(out.glob("*.pt"))
    if checkpoint_paths:
        raise RuntimeError(f"Checkpoint-free screen produced a checkpoint: {[p.name for p in checkpoint_paths]}")
    paths = sorted((out / "screen").glob("rank[0-9][0-9].json"))
    if len(paths) != 64:
        raise RuntimeError("Screen needs exactly64 per-rank completion receipts")
    wrapper_hash = digest(RUN / "support/screen300104.py")
    ranks, step_counts, token_counts, timing, timing_failures = set(), set(), set(), [], []
    for path in paths:
        receipt = json.loads(path.read_text())
        rank = receipt.get("rank")
        if (receipt.get("status") != "complete" or receipt.get("source_sha256") != source_hash
                or receipt.get("wrapper_sha256") != wrapper_hash or receipt.get("world_size") != 64
                or receipt.get("lnc") != 2 or receipt.get("seed") != 42
                or receipt.get("diagnostic_budget_seconds") != SCREEN_TARGET_SECONDS
                or receipt.get("startup_steps_excluded") != 5 or receipt.get("runtime_init_returned") is not True
                or receipt.get("training_args") != screen_training_args(out)
                or receipt.get("forbidden_calls") != [] or receipt.get("cleanup_errors")
                or receipt.get("exception") or receipt.get("cleanup") != ["HostMemory.close", "cleanup_runtime"]
                or type(rank) is not int or not 0 <= rank < 64 or path.name != f"rank{rank:02d}.json"):
            raise RuntimeError(f"Invalid screen completion receipt: {path.name}")
        phases = {v.get("phase") for v in receipt.get("snapshots", [])}
        if not {"runtime/ready-before-model", "terminal/before-EMA-blend-no-extra-fence"} <= phases:
            raise RuntimeError(f"Screen lacks runtime/terminal allocator capture attempts: {path.name}")
        ranks.add(rank)
        terminal, boundaries = receipt.get("terminal", {}), receipt.get("boundaries", [])
        steps, tokens = terminal.get("steps"), terminal.get("total_train_tokens")
        if (type(steps) is not int or not 5 <= steps <= 1_000_000
                or type(tokens) is not int or tokens != steps * 1_048_576
                or terminal.get("charged_steps") != steps - 5
                or [b.get("step") for b in boundaries] != list(range(steps))
                or terminal.get("pending_control_completed") is not True
                or terminal.get("host_memory_drained") is not True
                or terminal.get("interception") != "canonical main normal-loop-end before terminal EMA blend"):
            raise RuntimeError(f"Screen terminal sequence is incomplete: {path.name}")
        stamps = [b.get("monotonic_ns") for b in boundaries]
        end = terminal.get("intercept_monotonic_ns")
        if (any(type(t) is not int for t in stamps) or stamps != sorted(set(stamps))
                or receipt.get("fifth_boundary_monotonic_ns") != stamps[4]
                or type(end) is not int or end < stamps[-1]
                or receipt.get("finished_monotonic_ns", 0) < end):
            raise RuntimeError(f"Screen clock evidence is invalid: {path.name}")
        charged = terminal.get("charged_wall_seconds")
        startup = terminal.get("startup_allowance_est")
        if (not isinstance(charged, (int, float)) or not math.isfinite(charged)
                or not 0 < charged
                or not isinstance(startup, (int, float)) or not math.isfinite(startup) or not 0 <= startup <= 1800):
            raise RuntimeError(f"Screen exceeds its fixed330s charged ceiling or startup cap: {path.name}; charged={charged}")
        if charged > SCREEN_CHARGED_LIMIT_SECONDS:
            timing_failures.append(rank)
        for key in ("last_train_loss", "smoothed_loss"):
            if not isinstance(terminal.get(key), (int, float)) or not math.isfinite(terminal[key]):
                raise RuntimeError(f"Screen loss evidence is non-finite: {path.name}")
        routing = terminal.get("routing", {})
        for key in ("global_loads", "global_overflow"):
            values = routing.get(key, [])
            if (len(values) != MODEL_DEPTH or any(len(row) != 4 for row in values)
                    or any(not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for row in values for v in row)):
                raise RuntimeError(f"Screen lacks final{MODEL_DEPTH}x4 routing evidence: {path.name}")
        step_counts.add(steps);token_counts.add(tokens)
        spans = [(b - a) / 1e9 for a, b in zip(stamps[4:], stamps[5:])]
        timing.append({"rank": rank, "charged_seconds": charged,
            "overrun_above_target_seconds": max(0., charged - SCREEN_TARGET_SECONDS),
            "terminal_after_last_boundary_seconds": (end - stamps[-1]) / 1e9,
            "last_post_startup_boundary_interval_seconds": spans[-1] if spans else None,
            "max_post_startup_boundary_interval_seconds": max(spans) if spans else None})
    if ranks != set(range(64)) or len(step_counts) != 1 or len(token_counts) != 1:
        raise RuntimeError("Screen rank identities, completed steps or tokens disagree")
    if (out / "steps.log").read_text().splitlines() != [str(i) for i in range(next(iter(step_counts)))]:
        raise RuntimeError("Screen official step log differs from completed per-rank boundaries")
    return {"passed": not timing_failures, "source_sha256": source_hash, "wrapper_sha256": wrapper_hash,
            "target_seconds": SCREEN_TARGET_SECONDS, "charged_limit_seconds": SCREEN_CHARGED_LIMIT_SECONDS,
            "charged_limit_basis": "predeclared300s target plus30s diagnostic stop/drain allowance; unchanged after failures",
            "steps": next(iter(step_counts)), "total_train_tokens": next(iter(token_counts)),
            "timing_by_rank": timing, "max_charged_seconds": max(v["charged_seconds"] for v in timing),
            "timing_failure_ranks": timing_failures,
            "checkpoint_free": True, "quality_claim": "diagnostic standalone300s cooldown; review required before1800s probe"}


def process_identity(pid: int) -> tuple[int, int, str] | None:
    """Return parent, birth tick and state without trusting a reusable PID alone."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return int(fields[1]), int(fields[19]), fields[0]


def alive_owned(owned: dict[int, int]) -> dict[int, int]:
    result = {}
    for pid, birth in owned.items():
        identity = process_identity(pid)
        if identity is not None and identity[1] == birth and identity[2] != "Z":
            result[pid] = birth
    return result


def snapshot_descendants(owned: dict[int, int]) -> None:
    table = {}
    for path in Path("/proc").glob("[0-9]*/stat"):
        try:
            identity = process_identity(int(path.parent.name))
        except PermissionError:
            continue  # Other users' processes are never candidates for signaling.
        if identity is not None:
            table[int(path.parent.name)] = identity
    parents = set(alive_owned(owned))
    changed = True
    while changed:
        changed = False
        for pid, (parent, birth, _) in table.items():
            if parent in parents and pid not in owned:
                owned[pid] = birth
                parents.add(pid)
                changed = True


def signal_owned(owned: dict[int, int], sig: signal.Signals) -> None:
    for pid in alive_owned(owned):
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            pass  # The verified process exited between the identity check and signal.


def cleanup_owned(process: subprocess.Popen, owned: dict[int, int]) -> None:
    """Bound cleanup of the launcher and its verified descendant birth identities."""
    snapshot_descendants(owned)
    signal_owned(owned, signal.SIGTERM)
    deadline = time.monotonic() + TERM_GRACE_SECONDS
    while alive_owned(owned) and time.monotonic() < deadline:
        snapshot_descendants(owned)
        process.poll()
        time.sleep(.1)
    signal_owned(owned, signal.SIGKILL)
    deadline = time.monotonic() + KILL_GRACE_SECONDS
    while alive_owned(owned) and time.monotonic() < deadline:
        process.poll()
        time.sleep(.1)
    process.poll()
    survivors = alive_owned(owned)
    _UNREAPED_OWNED.update(survivors)
    if survivors:
        raise RuntimeError(f"Owned cleanup could not prove worker exit: {survivors}")


def run_command(command: list[str], log: Path, env: dict, seconds: int) -> int:
    """Bound command execution and terminate only this launcher's owned descendants."""
    with log.open("xb") as handle:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=handle,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        identity = process_identity(process.pid)
        owned = {} if identity is None else {process.pid: identity[1]}
        try:
            return process.wait(timeout=seconds)
        except BaseException:
            cleanup_owned(process, owned)
            raise


def recorded_command(command: list[str], log: Path, env: dict, seconds: int) -> dict:
    """Record command failure without preventing a required following scorer."""
    try:
        return {"exit_code": run_command(command, log, env, seconds)}
    except Exception as exc:
        # User interrupts still propagate; ordinary execution errors and timeouts
        # retain their cause while allowing both checkpoint scorers to be tried.
        return {"exit_code": 124 if isinstance(exc, subprocess.TimeoutExpired) else 1,
                "error_type": type(exc).__name__, "error": str(exc)}


def scorer_command(command: list[str], log: Path, env: dict, seconds: int) -> dict:
    """Record a required scorer as blocked when cleanup/device idleness is unproven."""
    try:
        verify_idle_devices()
    except Exception as exc:
        return {"exit_code": 1, "blocked": True, "error_type": type(exc).__name__, "error": str(exc)}
    return recorded_command(command, log, env, seconds)


def finalize_probe(out: Path, env: dict, native_bin: str, training_exit: int) -> int:
    """Validate charge and independently attempt both scorers for any checkpoint."""
    try:
        completion = probe_completion(out)
    except Exception as exc:
        completion = {"passed": False, "error_type": type(exc).__name__, "error": str(exc)}
    write_json(out / "probe-completion.json", completion)
    result = training_exit or (0 if completion["passed"] else 1)
    return score_if_checkpoint(out, env, native_bin, result)


def score_if_checkpoint(out: Path, env: dict, native_bin: str, result: int) -> int:
    """Independently try both pinned scorers whenever canonical final.pt exists."""
    if (out / "final.pt").is_file():
        # Each attempt independently records timeout/exception/blocking evidence.
        bpb = scorer_command([f"{native_bin}/python", "prepare.py", "eval-public", "--device", "neuron",
                              "--train-py", str(RUN / "train.py"), "--checkpoint", str(out / "final.pt"),
                              "--batch-size", "1", "--seq-len", "1024", "--eval-tokens", "2097152",
                              "--timeout-seconds", "1200"], out / "eval-public.log", env, 1500)
        core = scorer_command(["bash", str(RUN / "support/evaluate_core.sh"), str(out)],
                              out / "core-driver.log", env, 7500)
        write_json(out / "scorer-status.json", {"bpb_exit": bpb["exit_code"], "core_exit": core["exit_code"],
                                               "bpb": bpb, "core": core})
        result = result or bpb["exit_code"] or core["exit_code"]
    return result


def finalize_screen(out: Path, env: dict, native_bin: str, training_exit: int, source_hash: str) -> int:
    """Record diagnostic completion; an unexpected checkpoint fails and is scored."""
    try:
        completion = screen_completion(out, source_hash)
    except Exception as exc:
        completion = {"passed": False, "target_seconds": SCREEN_TARGET_SECONDS,
                      "charged_limit_seconds": SCREEN_CHARGED_LIMIT_SECONDS,
                      "error_type": type(exc).__name__, "error": str(exc)}
    write_json(out / "screen-completion.json", completion)
    result = training_exit or (0 if completion["passed"] else 1)
    return score_if_checkpoint(out, env, native_bin, result)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("native", "compile", "screen", "probe"))
    parser.add_argument("attempt", help="Fresh native-NN, compile-NN, screen-300-NN or probe-1800-NN identity")
    parser.add_argument("--native-proof")
    parser.add_argument("--compile-proof")
    args = parser.parse_args(argv)
    pattern = {"native": r"native-\d{2}", "compile": r"compile-\d{2}",
               "screen": r"screen-300-\d{2}", "probe": r"probe-1800-\d{2}"}
    if not re.fullmatch(pattern[args.action], args.attempt):
        parser.error("Attempt identity does not match action")
    return args


def verify_prerequisites(args, source_hash: str) -> None:
    """Require exact-source native proof and successful full-model memory proof."""
    if args.action in ("compile", "screen", "probe"):
        if not args.native_proof:
            raise ValueError("A passing exact-source native proof is required")
        verified_native_attempt(args.native_proof, source_hash, "native")
    if args.action in ("screen", "probe"):
        if not args.compile_proof:
            raise ValueError("A passing full-model synthetic step is required")
        verified_native_attempt(args.compile_proof, source_hash, "compile")


def main() -> int:
    args = parse_args()
    os.chdir(ROOT)
    # The OS lock complements the public coordination protocol; it never queues.
    lock = (RUN / "artifacts/controller.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = verify_source()
    window = verify_window()
    verify_prerequisites(args, plan["source_sha256"])
    if not Path("/mnt/frontier-data").is_mount():
        raise RuntimeError("Competition data volume is not mounted")
    storage = Path("/mnt/frontier-data/frontier-attempts") / RUN_ID / "probe" / args.attempt
    out = RUN / "out/probe" / args.attempt
    if storage.exists() or out.exists() or out.is_symlink():
        raise FileExistsError("Preserve prior attempt evidence; choose a fresh identity")
    storage.mkdir(parents=True, mode=0o700)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.symlink_to(storage)
    deps = ROOT / "autoresearch/runs/00-baseline/out/probe/probe-600-01/runtime-deps"
    if not deps.is_dir():
        raise RuntimeError("Existing pinned runtime-deps missing; no installation attempted")
    shutil.copytree(deps, out / "runtime-deps")
    snapshot = out / "source-records"
    snapshot.mkdir()
    for name in ("train.py", "inference.py"):
        shutil.copy2(RUN / name, snapshot / name)
    for name in ("experiment-plan.json", "local-checks.json", "staging-manifest.json"):
        shutil.copy2(RUN / "artifacts" / name, snapshot / name)
    shutil.copy2(__file__, out / "executed-control.py")
    env = os.environ.copy()
    native_bin = "/home/ubuntu/workspace/native_venv/bin"
    env.update(PATH=f"{native_bin}:/opt/aws/neuron/bin:{env.get('PATH', '')}",
               PYTHONPATH=f"{out / 'runtime-deps'}:{ROOT}" + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""),
               NEURON_LOGICAL_NC_CONFIG="2",
               NEURON_CC_FLAGS=(env.get("NEURON_CC_FLAGS", "") + " --logical-nc-config=2").strip(),
               NEURON_COMPETITION_R2_CACHE_DIR="/mnt/frontier-data/neuron_competition_r2",
               NEURON_COMPETITION_R2_STEP_LOG=str(out / "steps.log"),
               HOSTMEM_SHM_ROOT=f"/dev/shm/frontier-{RUN_ID}-{args.attempt}",
               TMPDIR=str(out / "tmp"), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for name in list(env):
        if re.match(r"R\d+_", name):
            raise RuntimeError(f"Unexpected experiment override {name}; exact source defaults required")
    topology = topology_environment(env)
    Path(env["TMPDIR"]).mkdir(mode=0o700)
    diagnostics = compile_diagnostics(args.action, out, env)
    shm = Path(env["HOSTMEM_SHM_ROOT"])
    if shm.exists():
        raise FileExistsError(f"Owned scratch identity already exists: {shm}")
    shm.mkdir(mode=0o700)  # training creates its host-memory directories under this owned root
    if shutil.disk_usage("/dev/shm").free < 450 * 1024**3:
        raise RuntimeError("Insufficient free shared memory for unchanged hashed tables")
    if shutil.disk_usage(storage).free < 250 * 1024**3:
        raise RuntimeError("Insufficient output/export headroom")
    write_json(out / "preflight.json", {"run_id": RUN_ID, "action": args.action, "attempt": args.attempt,
               "source_sha256": plan["source_sha256"], "inference_sha256": plan["inference_sha256"],
               "instance_id": INSTANCE, "started_at_utc": now(), "window": window,
               "pid": os.getpid(), "world_size": 64, "lnc": 2, "topology": topology,
               **({"compile_diagnostic_environment": diagnostics}
                  if args.action == "compile" else {}),
               **({"diagnostic_target_seconds": SCREEN_TARGET_SECONDS,
                   "diagnostic_charged_limit_seconds": SCREEN_CHARGED_LIMIT_SECONDS,
                   "diagnostic_time_policy": "300s target plus fixed30s stop/drain allowance; no quality claim"}
                  if args.action == "screen" else {})})
    phase, result = "corpus-verification", 1
    started = time.monotonic()
    announced = False
    try:
        result = run_command([f"{native_bin}/python", str(RUN / "support/verify_corpus.py"),
                              "--output", str(out / "data-inventory.json")],
                             out / "data-verification.log", env, 300)
        if result:
            raise RuntimeError("Complete-corpus verification failed")
        # Recheck immediately before occupying the device, after CPU preparation.
        verify_window()
        announce(f"104 {args.attempt} STARTED action={args.action}; device reserved through native/compile/screen/probe "
                 "and required scorers; priority remains with104 until explicit RELEASE")
        announced = True
        torchrun = [f"{native_bin}/torchrun", "--standalone", "--nproc_per_node=64"]
        if args.action == "native":
            phase = "native-numerics"
            result = run_command([*torchrun, str(RUN / "support/check_native104.py"), str(out / "native.json")],
                                 out / "native.log", env, 5400)
        else:
            phase = "synthetic-step" if args.action == "compile" else "screen-training" if args.action == "screen" else "training"
            command = [*torchrun, str(RUN / "train.py"), "--device-type", "neuron", "--expected-world-size", "64",
                       "--device-batch-size", "16", "--global-batch-tokens", "1048576", "--max-train-seconds", "1800",
                       "--num-steps", "1000000", "--no-eval-public", "--out-dir", str(out)]
            if args.action == "compile":
                command = [*torchrun, str(RUN / "support/compile_memory104.py"),
                           "--memory-out", str(out / "memory"), "--",
                           *command[len(torchrun) + 1:], "--compile-only"]
            elif args.action == "screen":
                command = [*torchrun, str(RUN / "support/screen300104.py"),
                           "--screen-out", str(out / "screen"), "--", *screen_training_args(out)]
            training = recorded_command(command, out / "train.log", env, 5400)
            write_json(out / "training-status.json", training)
            result = training["exit_code"]
            if args.action == "probe":
                phase = "probe-validation-and-scoring"
                result = finalize_probe(out, env, native_bin, result)
            elif args.action == "screen":
                phase = "screen-validation"
                result = finalize_screen(out, env, native_bin, result, plan["source_sha256"])
        if result:
            raise RuntimeError(f"{phase} failed with exit {result}; retain all evidence")
        phase = "complete"
        return 0
    finally:
        write_json(out / "status.json", {"phase": phase, "exit_code": 0 if phase == "complete" else result or 1,
                   "finished_at_utc": now(), "controller_seconds": time.monotonic() - started})
        # Delete only this unique controller-owned training scratch, never caches.
        if shm.is_dir() and shm.name == f"frontier-{RUN_ID}-{args.attempt}":
            shutil.rmtree(shm)
        if announced:
            announce(f"104 {args.attempt} STOPPED phase={phase}; this stage ended,104 priority remains reserved; "
                     "no next stage or colleague job is auto-launched")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"run104: {exc}", file=sys.stderr)
        raise
