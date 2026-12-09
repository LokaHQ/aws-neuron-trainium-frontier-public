"""Blind package of run 145 (the collaborator’s order 2026-11-01 ~01:05Z: "try to derive more submissions and get them ready for me in
the morning"): run 138's upload sub-d69332f7 (official BPB 0.718994, CORE 0.346753, composite 0.104939, the team's board
entry since 2026-11-01) with run 140's SCALAR_LR x0.5 (sub-e2fa2e01 on sub-38a38700: BPB -0.004468) added to its frozen
table. Run 138's configuration is the maxcore-04 configuration with MATRIX_LR x0.75 and the
nine gains-only lane switches of the other session's /mnt/frontier-data/autodata-analysis/xolt_probe.sh (SQuAD answer
spans, nested brackets, multiple-choice letter sessions; the d22x lane switches behind its BoolQ and CoQA losses stay off).
train.py is train_lanes4.py 14971a54 (canonical here) with every R119_* read redirected to one constant table
(run 119's package_119.freeze_reads); the 19 x 1536 model of maxcore-04, so the checkpoint, inference.py and stored data
are run 103's. Standard library only, no torch. It refuses unless support/check_145.py passed for these exact bytes and
prepare's submission check passes. Existing packages are never overwritten. It uploads nothing.
Usage (repository root): python3 autoresearch/runs/145-scalar-138/support/package_145.py LABEL [--write-source PATH]
"""
import argparse
import hashlib
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
RUN = REPO / "autoresearch/runs/145-scalar-138"
sys.path.insert(0, str(REPO / "autoresearch/runs/119-autodata-103/support"))
import package_119  # noqa: E402

PARENT = package_119.PARENT   # run 103: model, checkpoint and inference
LAUNCH = package_119.LAUNCH
CANONICAL_SHA = "14971a54e05e197a"
# The nine switches xolt_probe.sh's gains-only line adds to maxcore-04's (ANS_CASE 1 -> 2 is the SQuAD "The" fix).
GAINS = {"R119_ANS_CASE": "2", "R119_ANS_SPAN": "2", "R119_ANS_SPAN_KEEP": "112", "R119_ANS_TRIM": "1", "R119_ANS_STOP": "1",
         "R119_BRACKET_NEST": "1", "R119_MC_LETTERSESS": "1", "R119_MC_ALLROT": "1", "R119_MC_LETTER_IID": "1"}
ENV = {**package_119.MAXCORE04_ENV, **GAINS, "R119_MATRIX_LR_MULT": "0.75", "R119_SCALAR_LR_MULT": "0.5"}
TAG_OLD = "(probe-1800-relaid-maxcore02-01's switches)"
TAG_NEW = "(145: maxcore-04 + MATRIX_LR x0.75 + gains-only lanes + SCALAR_LR x0.5)"
SOURCE_CHANGES = ("The canonical train.py (train_lanes4.py 14971a54) with every R119_* environment read redirected to one "
                  "constant table (support/package_145.py ENV: package_119.MAXCORE04_ENV, the nine gains-only lane switches "
                  "and R119_MATRIX_LR_MULT=0.75, R119_SCALAR_LR_MULT=0.5); unset switches keep their defaults (19 x 1536 model, no memory hashing, "
                  "no speed switches). inference.py is run 103's byte for byte.")
LIMITATIONS = [
    "Blind: run 138's upload sub-d69332f7 (official BPB 0.718994, CORE 0.346753) with one more frozen switch, "
    "R119_SCALAR_LR_MULT=0.5 (SCALAR_LR 0.25 -> 0.125; sub-e2fa2e01 on sub-38a38700: BPB -0.004468, CORE -0.003269). "
    "The two have not run together; the local replay of sub-3f3a20d1 (run 143) measures the LR pair without the lanes.",
    "No device attempt of this source at 19 blocks exists. The lane switches were measured on the other session's "
    "22-block lanes probes and full-14400-d22x-04-01 (SQuAD +0.035 on both lanes probes, Dyck +0.086 and CSQA +0.073 at "
    "four hours); MATRIX_LR x0.75 on maxcore-04 by sub-50f81947. The pieces have not run together.",
    "train_lanes4.py carries default-off code (memory hashing, HBM and speed switches, 22-block Muon plan); the CPU checks "
    "show that its maxcore-04 stream equals v16's and that every constant shared with v16 is equal, but its 19-block device "
    "path has not run.",
    "MATRIX_LR is 0.04375 * 0.75 = 0.032812499999999994 (sub-50f81947 froze the literal 0.0328125); equal in fp32.",
    "R119_RELAID_EXTRA_PROC=1 mines in a forked process per rank, reniced by R119_MINER_NICE=5, as in sub-38a38700.",
    "Model, checkpoint and inference are run 103's, so run 103's four-hour checkpoint stands in for scorer compatibility, "
    "scoring time and stored data.",
]


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def package_source(canonical: str) -> str:
    out = package_119.freeze_reads(canonical, ENV)
    if out.count(TAG_OLD) != 1:
        raise SystemExit("frozen-table tag not found exactly once")
    return out.replace(TAG_OLD, TAG_NEW)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("--write-source", default=None, help="only write the package train.py here (for the checks) and stop")
    args = ap.parse_args()
    canonical = (RUN / "train.py").read_text(encoding="utf-8")
    assert digest(canonical.encode()).startswith(CANONICAL_SHA), "canonical train.py is not train_lanes4.py 14971a54"
    train = package_source(canonical).encode("utf-8")
    if args.write_source:
        Path(args.write_source).write_bytes(train)
        print(json.dumps({"package_sha256": digest(train), "path": args.write_source}))
        return 0

    archive, receipt = RUN / f"artifacts/submission-{args.label}.zip", RUN / f"artifacts/queue-package-{args.label}.json"
    if archive.exists() or receipt.exists():
        raise SystemExit(f"refusing to overwrite package evidence: {archive.name}, {receipt.name}")
    inference = (RUN / "inference.py").read_bytes()
    assert inference == (PARENT / "inference.py").read_bytes(), "inference.py differs from run 103's"
    checks_path = RUN / f"artifacts/local-checks-submission-{args.label}.json"
    checks = json.loads(checks_path.read_text())
    assert checks["status"] == "passed" and checks["package_sha256"] == digest(train), "checks did not pass for these bytes"
    lines = train.decode().splitlines()
    for setting in package_119.SETTINGS:
        assert lines.count(setting) == 1, f"upload setting not present exactly once: {setting.strip()}"

    staged = RUN / f"artifacts/.package-train-{args.label}.py"
    staged.write_bytes(train)
    try:
        warnings = package_119.lifted(str(REPO / "prepare.py"))["check_submission"](
            str(staged), LAUNCH, inference_py_path=str(RUN / "inference.py"))
    finally:
        staged.unlink()
    assert not warnings, warnings

    attempt = PARENT / "out/full/full-14400-01"
    status = json.loads((attempt / "status.json").read_text())
    assert status["phase"] == "complete" and status["exit_code"] == 0, status
    core = json.loads((attempt / "core.json").read_text())
    assert len(core["results"]) == package_119.CORE_TASKS and core["wall_seconds"] <= package_119.CORE_LIMIT_SECONDS
    stored = json.loads(package_119.STORED.read_text())
    assert stored["fits"] and stored["file_bytes"] == (attempt / "final.pt").stat().st_size

    files = {"train.py": {"bytes": len(train), "sha256": digest(train)},
             "inference.py": {"bytes": len(inference), "sha256": digest(inference)}}
    manifest = {"run_id": RUN.name, "source_sha256": digest(train), "inference_sha256": digest(inference),
                "launch_command": LAUNCH, "budget_seconds": 14400, "files": files}
    contents = {"train.py": train, "inference.py": inference, "launch-command.txt": (LAUNCH + "\n").encode(),
                "manifest.json": (json.dumps(manifest, indent=2) + "\n").encode()}
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as package:
        for name, blob in contents.items():
            package.writestr(name, blob)
    with zipfile.ZipFile(archive) as package:
        assert package.testzip() is None and all(package.read(n) == b for n, b in contents.items())

    rel = lambda p: Path(p).relative_to(REPO).as_posix()  # noqa: E731
    data = {**manifest, "label": args.label, "status": "prepared_not_submitted",
            "prepared_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "canonical_source_sha256": digest(canonical.encode()), "env": ENV, "source_changes": SOURCE_CHANGES,
            "checks": {"package_checks": {"receipt": rel(checks_path), "status": checks["status"],
                                          "names": list(checks["checks"])},
                       "prepare_check": "check passed (prepare.check_submission, lifted without torch)",
                       "upload_settings": "each present exactly once"},
            "evidence": {"attempt": rel(attempt), "blind": True, "evidence_run": PARENT.name, "status": status,
                         "core": core["core_metric"], "core_wall_seconds": core["wall_seconds"],
                         "stored_data": {"receipt": rel(package_119.STORED),
                                         "non_parameter_bytes": stored["non_parameter_bytes"],
                                         "allowance_bytes": stored["allowance_bytes"], "fits": stored["fits"]}},
            "limitations": LIMITATIONS,
            "submission": "Not submitted. The user decides, through the portal.",
            "archive": {"path": rel(archive), "bytes": archive.stat().st_size, "sha256": digest(archive.read_bytes())}}
    receipt.write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps({"archive": data["archive"], "source_sha256": digest(train), "status": data["status"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
