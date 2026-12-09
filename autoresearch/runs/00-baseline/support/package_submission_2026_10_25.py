"""Package a recorded four-hour run's canonical source for upload (standard library only, no torch, so it can run beside
device jobs), in the format of the earlier packages: artifacts/submission-<label>.zip in the run's own folder (train.py,
inference.py, launch-command.txt, manifest.json) and the receipt artifacts/queue-package-<label>.json with status
prepared_not_submitted.

It refuses unless: the plan's hashes match train.py, inference.py and prepare.py; the run's local checks passed for this
train.py; the six upload settings of runs 75-99 occur exactly once; the four-hour attempt completed with exit code 0 and
has its public BPB and a full 22-task CORE inside the limit; the stored-data receipt (stored_data_check_2026_10_24.py) is
for this attempt's final.pt at its current size and fits the allowance; and prepare's submission check passes with the
given launch command (submission_check_static_2026_10_25.py, prepare's own check without torch). Existing packages are
never overwritten.

It uploads nothing. Submission is the user's decision, through the portal, which this server cannot reach.
Usage: package_submission_2026_10_25.py RUN_DIR LABEL STORED_DATA_JSON "LAUNCH COMMAND" [--note TEXT ...]
"""
import argparse
import hashlib
import json
import re
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from submission_check_static_2026_10_25 import lifted  # noqa: E402

ATTEMPT = "out/full/full-14400-01"
CORE_TASKS, CORE_LIMIT_SECONDS = 22, 3600
# Upload settings of runs 75-99, each present exactly once in the canonical source (whole lines).
SETTINGS = (
    'os.environ["TORCH_NEURONX_SEGMENT_ALLOCATOR_CONFIG"] = (',
    '    os.environ.get("NEURON_CC_FLAGS", "") + " --logical-nc-config=2"',
    "DEVICE_BATCH_SIZE = 16",
    "TOTAL_BATCH_SIZE = 1_048_576",
    "EVAL_COMPUTE_DTYPE = torch.float32",
    "    COMPUTE_DTYPE = EVAL_COMPUTE_DTYPE",
)
LIMITATIONS = (
    "Packaged without torch: prepare's submission check ran through its own functions lifted by syntax tree; `make check`, "
    "which imports torch, was not run in this window.",
    "No new device execution: the evidence is the recorded four-hour attempt of this exact source.",
)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("label")
    ap.add_argument("stored_data")
    ap.add_argument("launch")
    ap.add_argument("--note", action="append", default=[])
    args = ap.parse_args()
    run = Path(args.run).resolve()
    repo = run.parents[2]
    if not re.fullmatch(r"\d{8}-\d{2}", args.label):
        raise SystemExit("LABEL must be YYYYMMDD-NN")
    archive = run / "artifacts" / f"submission-{args.label}.zip"
    receipt = run / "artifacts" / f"queue-package-{args.label}.json"
    if archive.exists() or receipt.exists():
        raise SystemExit(f"refusing to overwrite package evidence: {archive.name}, {receipt.name}")

    train, inference = (run / "train.py").read_bytes(), (run / "inference.py").read_bytes()
    source = digest(train)
    plan = json.loads((run / "artifacts/experiment-plan.json").read_text())
    assert plan["source_sha256"] == source and plan["inference_sha256"] == digest(inference), "plan hashes differ"
    assert plan["prepare_sha256"] == digest((repo / "prepare.py").read_bytes()), "prepare.py differs from the plan's"
    checks_path = run / "artifacts/local-checks.json"
    checks = json.loads(checks_path.read_text())
    assert checks["status"] == "passed" and checks["source_sha256"] == source, "local checks did not pass for train.py"
    lines = train.decode().splitlines()
    for setting in SETTINGS:
        assert lines.count(setting) == 1, f"upload setting not present exactly once: {setting.strip()}"

    attempt = run / ATTEMPT
    status = json.loads((attempt / "status.json").read_text())
    assert status["phase"] == "complete" and status["exit_code"] == 0, status
    core = json.loads((attempt / "core.json").read_text())
    assert len(core["results"]) == CORE_TASKS and core["wall_seconds"] <= CORE_LIMIT_SECONDS, "CORE incomplete or late"
    bpb = [float(m) for m in re.findall(r'"val_bpb":\s*([0-9.]+)', (attempt / "eval-public.log").read_text())]
    assert len(bpb) == 1, f"expected one public BPB, found {bpb}"
    stored_path = Path(args.stored_data).resolve()
    stored = json.loads(stored_path.read_text())
    final = attempt / "final.pt"
    checked = Path(stored["checkpoint"])   # as given to the checker, usually relative to the repository
    assert (checked if checked.is_absolute() else repo / checked).resolve() == final.resolve(), \
        "stored-data receipt is for another checkpoint"
    assert stored["file_bytes"] == final.stat().st_size and stored["fits"], "stored-data receipt is stale or over"
    assert stored["payload_keys"] == ["model_state", "model_config", "meta"] and not stored["irregular_storages"]

    warnings = lifted(str(repo / "prepare.py"))["check_submission"](
        str(run / "train.py"), args.launch, inference_py_path=str(run / "inference.py"))
    assert not warnings, warnings

    files = {"train.py": {"bytes": len(train), "sha256": source},
             "inference.py": {"bytes": len(inference), "sha256": digest(inference)}}
    manifest = {"run_id": run.name, "source_sha256": source, "inference_sha256": digest(inference),
                "launch_command": args.launch, "budget_seconds": 14400, "files": files}
    contents = {"train.py": train, "inference.py": inference, "launch-command.txt": (args.launch + "\n").encode(),
                "manifest.json": (json.dumps(manifest, indent=2) + "\n").encode()}
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as package:
        for name, blob in contents.items():
            package.writestr(name, blob)
    with zipfile.ZipFile(archive) as package:
        assert package.testzip() is None and set(package.namelist()) == set(contents)
        assert all(package.read(name) == blob for name, blob in contents.items())

    rel = lambda p: Path(p).relative_to(repo).as_posix()  # noqa: E731  (lexical: out/ may link to the data mount)
    data = {**manifest, "label": args.label, "status": "prepared_not_submitted",
            "prepared_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source_changes": "None: the upload is the canonical train.py and inference.py byte for byte.",
            "checks": {"local_checks": {"receipt": rel(checks_path), "status": checks["status"],
                                        "checked_at_utc": checks.get("checked_at_utc"), "names": list(checks["checks"])},
                       "prepare_check": "check passed (prepare.check_submission, lifted without torch by "
                                        "00-baseline/support/submission_check_static_2026_10_25.py)",
                       "upload_settings": "each present exactly once", "plan_hashes": "train.py, inference.py and "
                                                                                       "prepare.py match"},
            "evidence": {"attempt": rel(attempt), "status": status, "val_bpb": bpb[0], "core": core["core_metric"],
                         "core_wall_seconds": core["wall_seconds"], "core_limit_seconds": CORE_LIMIT_SECONDS,
                         "stored_data": {"receipt": rel(stored_path), "checkpoint_bytes": stored["file_bytes"],
                                         "non_parameter_bytes": stored["non_parameter_bytes"],
                                         "allowance_bytes": stored["allowance_bytes"], "fits": stored["fits"]}},
            "limitations": list(LIMITATIONS) + args.note,
            "submission": "Not submitted. The user decides, through the portal.",
            "archive": {"path": rel(archive), "bytes": archive.stat().st_size, "sha256": digest(archive.read_bytes())}}
    receipt.write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps({"run": run.name, "archive": data["archive"], "source_sha256": source,
                      "launch_command": args.launch, "val_bpb": bpb[0], "core": core["core_metric"],
                      "status": data["status"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
