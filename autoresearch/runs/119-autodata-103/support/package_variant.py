"""Blind packages of one-constant variants of the maxcore02 upload (the collaborator’s order 2026-10-29: "build all the blind
submissions"). Standard library only, no torch.

The base is the train.py inside artifacts/submission-20261029-01.zip (sha256 812e468d..., the upload the collaborator submitted as
sub-58984305: run 119 f0bf1ecf with every R119_* read frozen to maxcore02's switches, whose parity, constants, diff and loader
checks passed in artifacts/local-checks-submission-20261029-01.json). A variant replaces exactly one anchored constant line of
that base, nothing else. Checks, recorded in the child run's artifacts/local-checks-submission-LABEL.json:
- base: the base's hash is the submitted package's;
- diff: the variant differs from the base in exactly the declared line;
- canonical: the child run's own train.py (run 119's source plus its environment switch), frozen by package_119.freeze_reads
  with maxcore02's switches and with its switch line replaced by the frozen constant, equals the variant byte for byte;
- value: the frozen line evaluates to the declared value;
- prepare: prepare.check_submission (lifted without torch) passes with the launch command, and the upload settings of runs
  75-99 occur exactly once;
- inference.py is run 103's byte for byte.
build_edits(...) does the same for several constants at once and for another frozen base package (run 137: the maxcore-04
package, artifacts/submission-20261029-05.zip, with MAXCORE04_ENV); the diff check then covers exactly the declared lines.
It writes the zip and a receipt into the child run and uploads nothing; submission is the user's decision.
Usage: from a child run's support script, call build(...) or build_edits(...).
"""
from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
RUN119 = REPO / "autoresearch/runs/119-autodata-103"
BASE_ZIP = RUN119 / "artifacts/submission-20261029-01.zip"
BASE_SHA = "812e468d66900ed718801d09dd0f2eab846ec0fd59e8c913bb8c5aeb48e4b320"
PARENT103 = REPO / "autoresearch/runs/103-layouts-noom-97"
sys.path.insert(0, str(RUN119 / "support"))
import package_119 as pkg  # noqa: E402


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build(run: Path, label: str, base_line: str, frozen_line: str, switch_line: str, name: str, value, summary: str,
          limitations: list) -> dict:
    """base_line/frozen_line: the constant's line in the base and in the variant; switch_line: the same constant's line
    in the child run's canonical train.py (its environment switch); name/value: the module constant and its value."""
    return build_edits(run, label, [(base_line, frozen_line, switch_line, name, value)], summary, limitations)


def build_edits(run: Path, label: str, edits: list, summary: str, limitations: list, base_zip: Path = BASE_ZIP,
                base_sha: str = BASE_SHA, base_id: str = "sub-58984305", env: dict | None = None,
                configuration_evidence: str = "119 full-14400-maxcore02-01 (local BPB 0.719571, CORE 0.316530)",
                defaults: list = ()) -> dict:
    """edits: (base_line, frozen_line, switch_line, name, value) per changed constant, as for build(); base_zip/base_sha/
    base_id: the uploaded package the variant changes; env: the R119_* switches frozen into it (maxcore02's by default);
    defaults: (switch_line, base_line) for the child run's other switches, left at their defaults in this variant."""
    env = pkg.MAXCORE02_ENV if env is None else env
    archive = run / f"artifacts/submission-{label}.zip"
    receipt = run / f"artifacts/queue-package-{label}.json"
    checks_path = run / f"artifacts/local-checks-submission-{label}.json"
    if archive.exists() or receipt.exists():
        raise SystemExit(f"refusing to overwrite package evidence: {archive.name}, {receipt.name}")
    base = zipfile.ZipFile(base_zip).read("train.py")
    checks = {"base": digest(base) == base_sha}
    base_text = base.decode()
    variant = base_text
    for base_line, frozen_line, *_ in edits:
        assert variant.count(base_line) == 1, f"base line not found exactly once: {base_line!r}"
        variant = variant.replace(base_line, frozen_line)
    removed = [ln for ln in base_text.splitlines() if ln not in variant.splitlines()]
    added = [ln for ln in variant.splitlines() if ln not in base_text.splitlines()]
    checks["diff"] = (removed == [e[0].strip("\n") for e in edits]
                      and added == [ln for e in edits for ln in e[1].strip("\n").splitlines()])
    canonical = (run / "train.py").read_text(encoding="utf-8")
    frozen = pkg.freeze_reads(canonical, env)
    ok = True
    for _, frozen_line, switch_line, *_ in edits:
        ok = ok and frozen.count(switch_line) == 1
        frozen = frozen.replace(switch_line, frozen_line)
    for switch_line, base_line in defaults:
        ok = ok and frozen.count(switch_line) == 1
        frozen = frozen.replace(switch_line, base_line)
    checks["canonical"] = ok and frozen == variant
    values = True
    for _, frozen_line, _, name, value in edits:
        scope: dict = {}
        exec(frozen_line.strip("\n").splitlines()[-1], scope)
        values = values and scope[name] == value
    checks["value"] = values
    inference = (run / "inference.py").read_bytes()
    checks["inference"] = inference == (PARENT103 / "inference.py").read_bytes()
    lines = variant.splitlines()
    checks["upload_settings"] = all(lines.count(s) == 1 for s in pkg.SETTINGS)
    staged = run / f"artifacts/.package-train-{label}.py"
    staged.write_text(variant, encoding="utf-8")
    try:
        warnings = pkg.lifted(str(REPO / "prepare.py"))["check_submission"](
            str(staged), pkg.LAUNCH, inference_py_path=str(run / "inference.py"))
    finally:
        staged.unlink()
    checks["prepare"] = not warnings
    status = "passed" if all(checks.values()) else "failed"
    train = variant.encode()
    checks_doc = {"status": status, "label": label, "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "base_package_sha256": digest(base), "package_sha256": digest(train),
                  "canonical_sha256": digest(canonical.encode()), "checks": checks,
                  "frozen_lines": [e[1].strip("\n") for e in edits], "device_evidence": "none: CPU checks only"}
    checks_path.write_text(json.dumps(checks_doc, indent=2) + "\n")
    if status != "passed":
        raise SystemExit(f"package checks failed: {checks}")

    files = {"train.py": {"bytes": len(train), "sha256": digest(train)},
             "inference.py": {"bytes": len(inference), "sha256": digest(inference)}}
    manifest = {"run_id": run.name, "source_sha256": digest(train), "inference_sha256": digest(inference),
                "launch_command": pkg.LAUNCH, "budget_seconds": 14400, "files": files}
    contents = {"train.py": train, "inference.py": inference, "launch-command.txt": (pkg.LAUNCH + "\n").encode(),
                "manifest.json": (json.dumps(manifest, indent=2) + "\n").encode()}
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as package:
        for fname, blob in contents.items():
            package.writestr(fname, blob)
    with zipfile.ZipFile(archive) as package:
        assert package.testzip() is None and all(package.read(n) == b for n, b in contents.items())
    rel = lambda p: Path(p).relative_to(REPO).as_posix()  # noqa: E731
    data = {**manifest, "label": label, "status": "prepared_not_submitted",
            "prepared_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "base_package": {"path": rel(base_zip), "train_py_sha256": base_sha, "submission_id": base_id},
            "canonical_source_sha256": digest(canonical.encode()), "source_changes": summary,
            "checks": {"package_checks": {"receipt": rel(checks_path), "status": status, "names": list(checks)}},
            "evidence": {"blind": True, "configuration_evidence": configuration_evidence,
                         "variant_evidence": "none on the device"},
            "limitations": limitations,
            "submission": "Not submitted. The user decides, through the portal.",
            "archive": {"path": rel(archive), "bytes": archive.stat().st_size, "sha256": digest(archive.read_bytes())}}
    receipt.write_text(json.dumps(data, indent=2) + "\n")
    return data["archive"]
