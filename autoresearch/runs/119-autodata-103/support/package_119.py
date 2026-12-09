"""Package run 119 for upload without AutoData's feature bank (AWS 2026-10-28: the bank is not allowed; selection must be
computed in the run or fixed beforehand, and the re-laid layouts may be used). Standard library only, no torch.

The upload is the canonical train.py with every R119_* environment read frozen to a constant (EDITS, each anchored and
matched exactly once): run 103's prepare stream (no selection mask: the mask reader is frozen off), the bracket layout
over the far-end reader's documents under Input:/Output: labels, and the fixed task layouts (lower-case yes/no pairs from
half the far-end documents, non-negated multiple choice) at RELAID_EXTRA = 16 far-end documents per stream document, the
dose of probe-1800-relaid-stack-bio-tmfix-01 (CORE 0.2272, BPB 0.807639 with the core_gemini3pro_step93 mask). Every
other switch keeps the canonical default. inference.py is run 103's, byte for byte.

It refuses unless support/check_package_119.py has passed for these exact package bytes (stream parity with the canonical
source under the probe's switches, re-laid dose, loader speed), prepare's submission check passes with the launch
command, and the six upload settings of runs 75-99 occur exactly once. Evidence is run 103's four-hour attempt (same
model, checkpoint and inference code), so the package is blind: no attempt of this source exists. Existing packages are
never overwritten. It uploads nothing; submission is the user's decision.
Usage (repository root): python3 autoresearch/runs/119-autodata-103/support/package_119.py LABEL [--write-source PATH]
"""
import argparse
import hashlib
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
RUN = REPO / "autoresearch/runs/119-autodata-103"
PARENT = REPO / "autoresearch/runs/103-layouts-noom-97"
LAUNCH = "NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py"
STORED = PARENT / "artifacts/stored-data-full-14400-01.json"
sys.path.insert(0, str(REPO / "autoresearch/runs/00-baseline/support"))
from package_submission_2026_10_25 import CORE_LIMIT_SECONDS, CORE_TASKS, SETTINGS  # noqa: E402
from submission_check_static_2026_10_25 import lifted  # noqa: E402

TAG = "   # (119 submission) frozen"
EDITS = (
    ('if os.environ.get("R119_BRACKET_LABELS"):\n    BRACKET_LABELS = tuple(os.environ["R119_BRACKET_LABELS"].split("|", 1))\n',
     'BRACKET_LABELS = ("Input:", "Output:")' + TAG + "\n"),
    ('RECALL_EVERY = int(os.environ.get("R119_RECALL_EVERY", RECALL_EVERY))\n', ""),
    ('RECALL_PAIRS = min(5, int(os.environ.get("R119_RECALL_PAIRS", RECALL_PAIRS)))\n', ""),
    ('REPEAT_EVERY = int(os.environ.get("R119_REPEAT_EVERY", REPEAT_EVERY))\n', ""),
    ('SELECT_MASK = os.environ.get("R119_MASK", "")\n', 'SELECT_MASK = ""' + TAG + " (no selection mask)\n"),
    ('SELECT_MASK_UNTIL = float(os.environ.get("R119_MASK_UNTIL", "1.0"))\n', "SELECT_MASK_UNTIL = 1.0" + TAG + "\n"),
    ('SELECT_MASK_FROM = float(os.environ.get("R119_MASK_FROM", "0.0"))\n', "SELECT_MASK_FROM = 0.0" + TAG + "\n"),
    ('SELECT_BRACKET_ALL = os.environ.get("R119_BRACKET_ALL", "0") == "1"\n', "SELECT_BRACKET_ALL = True" + TAG + "\n"),
    ('TASKMIX = os.environ.get("R119_TASKMIX", "0") == "1"\n', "TASKMIX = True" + TAG + "\n"),
    ('TASKMIX_DROPPED_BYTE = int(os.environ.get("R119_TASKMIX_DROPPED_BYTE", "64"))\n', "TASKMIX_DROPPED_BYTE = 128" + TAG + "\n"),
    ('TASKMIX_KINDS = frozenset(os.environ.get("R119_TASKMIX_KINDS", "yesno,mc,cloze,copy").split(","))\n',
     'TASKMIX_KINDS = frozenset(("yesno", "mc"))' + TAG + "\n"),
    ('YESNO_LOWER = os.environ.get("R119_YESNO_LOWER", "0") == "1"\n', "YESNO_LOWER = True" + TAG + "\n"),
    ('MC_NO_NEGATED = os.environ.get("R119_MC_NO_NEGATED", "0") == "1"\n', "MC_NO_NEGATED = True" + TAG + "\n"),
    ('RELAID_EXTRA = int(os.environ.get("R119_RELAID_EXTRA", "0"))\n', "RELAID_EXTRA = 16" + TAG + "\n"),
)
# The canonical switches that reproduce the package's stream (support/check_package_119.py runs the canonical source with
# these and the package with none).
PROBE_ENV = {"R119_BRACKET_ALL": "1", "R119_BRACKET_LABELS": "Input:|Output:", "R119_TASKMIX": "1",
             "R119_TASKMIX_KINDS": "yesno,mc", "R119_YESNO_LOWER": "1", "R119_MC_NO_NEGATED": "1",
             "R119_TASKMIX_DROPPED_BYTE": "128", "R119_RELAID_EXTRA": "16"}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def package_source(canonical: str) -> str:
    """The upload's train.py: the canonical source with EDITS applied, each matched exactly once."""
    for old, new in EDITS:
        if canonical.count(old) != 1:
            raise SystemExit(f"edit anchor not found exactly once: {old.splitlines()[0]}")
        canonical = canonical.replace(old, new)
    code = [line for line in canonical.splitlines() if not line.lstrip().startswith("#")]
    leftover = [line for line in code if "R119_" in line.split("#", 1)[0]]
    if leftover:
        raise SystemExit(f"R119_ environment reads left in the package: {leftover}")
    return canonical


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("--write-source", default=None, help="only write the package train.py here (for the checks) and stop")
    args = ap.parse_args()
    canonical = (RUN / "train.py").read_text(encoding="utf-8")
    train = package_source(canonical).encode("utf-8")
    if args.write_source:
        Path(args.write_source).write_bytes(train)
        print(json.dumps({"package_sha256": digest(train), "canonical_sha256": digest(canonical.encode()), "path": args.write_source}))
        return 0

    archive, receipt = RUN / f"artifacts/submission-{args.label}.zip", RUN / f"artifacts/queue-package-{args.label}.json"
    if archive.exists() or receipt.exists():
        raise SystemExit(f"refusing to overwrite package evidence: {archive.name}, {receipt.name}")
    inference = (RUN / "inference.py").read_bytes()
    assert inference == (PARENT / "inference.py").read_bytes(), "inference.py differs from run 103's"
    checks_path = RUN / f"artifacts/local-checks-submission-{args.label}.json"
    checks = json.loads(checks_path.read_text())
    assert checks["status"] == "passed" and checks["package_sha256"] == digest(train), "package checks did not pass for these bytes"
    assert checks["canonical_sha256"] == digest(canonical.encode()), "package checks were run on another canonical source"
    lines = train.decode().splitlines()
    for setting in SETTINGS:
        assert lines.count(setting) == 1, f"upload setting not present exactly once: {setting.strip()}"

    staged = RUN / f"artifacts/.package-train-{args.label}.py"
    staged.write_bytes(train)
    try:
        warnings = lifted(str(REPO / "prepare.py"))["check_submission"](
            str(staged), LAUNCH, inference_py_path=str(RUN / "inference.py"))
    finally:
        staged.unlink()
    assert not warnings, warnings

    attempt = PARENT / "out/full/full-14400-01"
    status = json.loads((attempt / "status.json").read_text())
    assert status["phase"] == "complete" and status["exit_code"] == 0, status
    core = json.loads((attempt / "core.json").read_text())
    assert len(core["results"]) == CORE_TASKS and core["wall_seconds"] <= CORE_LIMIT_SECONDS
    stored = json.loads(STORED.read_text())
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
            "canonical_source_sha256": digest(canonical.encode()),
            "source_changes": "The canonical train.py with every R119_* environment read frozen to a constant "
                              "(support/package_119.py EDITS): no selection mask, the bracket layout over far-end "
                              "documents under Input:/Output: labels, lower-case yes/no and non-negated multiple-choice "
                              "layouts, RELAID_EXTRA = 16. inference.py is run 103's byte for byte.",
            "checks": {"package_checks": {"receipt": rel(checks_path), "status": checks["status"],
                                          "names": list(checks["checks"])},
                       "prepare_check": "check passed (prepare.check_submission, lifted without torch)",
                       "upload_settings": "each present exactly once"},
            "evidence": {"attempt": rel(attempt), "blind": True, "evidence_run": PARENT.name, "status": status,
                         "core": core["core_metric"], "core_wall_seconds": core["wall_seconds"],
                         "stored_data": {"receipt": rel(STORED), "non_parameter_bytes": stored["non_parameter_bytes"],
                                         "allowance_bytes": stored["allowance_bytes"], "fits": stored["fits"]}},
            "limitations": [
                "Blind: no device attempt of this exact configuration exists. The re-laid stack was measured once at "
                "1,800 s (probe-1800-relaid-stack-bio-tmfix-01) on top of the core_gemini3pro_step93 selection, which this "
                "package cannot use; without the selection, the layouts draw on the far-end reader at the same dose.",
                "Model, checkpoint and inference are run 103's, so run 103's four-hour checkpoint stands in for scorer "
                "compatibility, scoring time and stored data; its scores are run 103's, not this source's.",
                "3 of 14 run-119 probes on run 103's architecture entered an unstable regime within 300 updates "
                "(health lines with negative s0/s1 minima); a four-hour run of this source should be watched there.",
                "Compliance items for the user: the yes/no answer word is case-folded (Yes -> yes) and the answer's own "
                "text is placed before its question (reordering); both are on permitted-shard text with fixed labels."],
            "submission": "Not submitted. The user decides, through the portal.",
            "archive": {"path": rel(archive), "bytes": archive.stat().st_size, "sha256": digest(archive.read_bytes())}}
    receipt.write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps({"archive": data["archive"], "source_sha256": digest(train), "status": data["status"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
