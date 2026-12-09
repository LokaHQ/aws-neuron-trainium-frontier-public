"""Package run 91's canonical source for upload once its CPU checks have passed (standard library only, no torch).

The upload is train.py and inference.py byte for byte: source e0f4eb3b already carries 87c's submission settings
(device batch 16 / 1,048,576 tokens, allocator and LNC2 settings before the Neuron imports, inference-only fp32 frozen
in load_for_eval). The script refuses unless artifacts/local-checks.json passed for these exact files; its "inference"
section runs the official worker contract and validate_inference_behavior, and its "contract" section runs
prepare.py check with the official launch command. It then writes artifacts/submission-<label>.zip (train.py,
inference.py, launch-command.txt, manifest.json) and the receipt artifacts/queue-package-<label>.json with status
prepared_not_submitted, listing the device evidence that exists for this source at packaging time.

It uploads nothing. Submission is the user's decision, through the portal, which this server cannot reach.

    /usr/bin/python3 -I -S autoresearch/runs/91-countmem-87/support/prepare_submission.py 20261023-01
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import zipfile

RUN = Path(__file__).resolve().parents[1]
REPO = RUN.parents[2]
LAUNCH = "NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py"
# Upload settings of runs 75-89, each present exactly once in the canonical source (whole lines).
SETTINGS = (
    'os.environ["TORCH_NEURONX_SEGMENT_ALLOCATOR_CONFIG"] = (',
    '    os.environ.get("NEURON_CC_FLAGS", "") + " --logical-nc-config=2"',
    "DEVICE_BATCH_SIZE = 16",
    "TOTAL_BATCH_SIZE = 1_048_576",
    "EVAL_COMPUTE_DTYPE = torch.float32",
    "    COMPUTE_DTYPE = EVAL_COMPUTE_DTYPE",
)
LIMITATIONS = (
    "CPU fixture checks only (torch CPU, gloo); the full-size scratch tables, NKI kernels and compiled islands are not "
    "exercised.",
    "Without a device attempt of this source, startup HBM, step time, the /dev/shm peak (about 564 GB estimated), the "
    "compaction time and the fit of the 615 s finalization reserve are unmeasured.",
    "Run 81 (sub-ac09248f, the same count memory on run 75's line) was last observed under review on 2026-10-20; its "
    "official outcome is the best available evidence for this mechanism in the official environment.",
)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def device_evidence() -> list:
    """Recorded device attempts of this run (artifacts/<stage>-<budget>-<nn>.json), at packaging time."""
    out = []
    for path in sorted((RUN / "artifacts").glob("*-*-[0-9][0-9].json")):
        if not path.name.startswith(("probe-", "full-")):
            continue
        record = json.loads(path.read_text())
        out.append({"attempt": path.stem, "source_sha256": record.get("source_sha256"),
                    "status": record.get("status"), "receipt": path.relative_to(REPO).as_posix()})
    return out


def main() -> int:
    if len(sys.argv) != 2 or not re.fullmatch(r"\d{8}-\d{2}", sys.argv[1]):
        raise SystemExit("usage: prepare_submission.py YYYYMMDD-NN")
    label = sys.argv[1]
    archive = RUN / "artifacts" / f"submission-{label}.zip"
    receipt = RUN / "artifacts" / f"queue-package-{label}.json"
    if archive.exists() or receipt.exists():
        raise SystemExit(f"refusing to overwrite package evidence: {archive.name}, {receipt.name}")
    train, inference = (RUN / "train.py").read_bytes(), (RUN / "inference.py").read_bytes()
    source = digest(train)
    plan = json.loads((RUN / "artifacts/experiment-plan.json").read_text())
    assert plan["source_sha256"] == source and plan["inference_sha256"] == digest(inference), "plan hashes differ"
    checks_path = RUN / "artifacts/local-checks.json"
    if not checks_path.exists():
        raise SystemExit("artifacts/local-checks.json is missing: run support/check_candidate.py in a safe window first")
    checks = json.loads(checks_path.read_text())
    if checks.get("status") != "passed" or checks.get("source_sha256") != source:
        raise SystemExit(f"CPU checks have not passed for train.py {source[:8]} (status {checks.get('status')})")
    assert checks["inference_sha256"] == digest(inference), "CPU checks ran on another inference.py"
    assert all(checks["checks"][name]["passed"] is True for name in checks["sections"]), "a CPU check section failed"
    assert checks["checks"]["contract"]["launch_command"] == LAUNCH, "prepare.py check ran another launch command"
    lines = train.decode().splitlines()
    for setting in SETTINGS:
        assert lines.count(setting) == 1, f"upload setting not present exactly once: {setting.strip()}"

    files = {"train.py": {"bytes": len(train), "sha256": source},
             "inference.py": {"bytes": len(inference), "sha256": digest(inference)}}
    manifest = {"run_id": RUN.name, "source_sha256": source, "inference_sha256": digest(inference),
                "launch_command": LAUNCH, "budget_seconds": 14400, "files": files}
    contents = {"train.py": train, "inference.py": inference, "launch-command.txt": (LAUNCH + "\n").encode(),
                "manifest.json": (json.dumps(manifest, indent=2) + "\n").encode()}
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as package:
        for name, blob in contents.items():
            package.writestr(name, blob)
    with zipfile.ZipFile(archive) as package:
        assert package.testzip() is None and set(package.namelist()) == set(contents)
        assert all(package.read(name) == blob for name, blob in contents.items())

    data = {**manifest, "label": label, "status": "prepared_not_submitted",
            "prepared_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source_changes": "None: the upload is the canonical train.py and inference.py byte for byte.",
            "cpu_checks": {"receipt": checks_path.relative_to(REPO).as_posix(), "status": checks["status"],
                           "checked_at_utc": checks["checked_at_utc"], "scope": checks["scope"],
                           "section_seconds": {name: checks["checks"][name].get("seconds") for name in checks["sections"]},
                           "prepare_check": checks["checks"]["contract"]["prepare_check"]},
            "device_evidence": device_evidence(), "limitations": list(LIMITATIONS),
            "submission": "Not submitted. The user decides, through the portal.",
            "archive": {"path": archive.relative_to(REPO).as_posix(), "bytes": archive.stat().st_size,
                        "sha256": digest(archive.read_bytes())}}
    receipt.write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps({"run": RUN.name, "archive": data["archive"], "source_sha256": source,
                      "device_attempts": len(data["device_evidence"]), "status": data["status"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
