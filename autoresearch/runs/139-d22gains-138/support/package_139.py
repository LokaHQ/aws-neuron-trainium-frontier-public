"""Blind package of run 139 (the collaborator’s order 2026-10-31: "Go along with everything!"): the model of run 119's
full-14400-d22x-04-01 (22 x 1536, xor memory hashing over spans of 7, matrix LR x0.75, scalar LR x0.5, its HBM and speed
switches; local four-hour BPB 0.715719, CORE 0.334010) with the gains-only lane line of the other session's
/mnt/frontier-data/autodata-analysis/xolt_probe.sh instead of d22x's lanes: run 138's lane switches, without the yes/no
sessions, convqa, mcspan, BVALID_MIX, CAUSAL, REPEAT_WIDE and ANS_LOWERFIRST that d22x added (BoolQ -0.195, CoQA -0.136,
CS-algorithms -0.067 against maxcore-04 at four hours). It is that probe's configuration without R119_XOLT.
train.py is train_lanes4.py 14971a54 with every R119_* read redirected to one constant table (run 119's
package_119.freeze_reads). inference.py is run 103's (it loads train.py's load_for_eval, so the frozen table also governs
scoring). Stored data and CORE time are full-14400-d22x-04-01's (same model). Standard library only, no torch. It refuses
unless support/check_139.py passed for these exact bytes and prepare's submission check passes. Existing packages are
never overwritten. It uploads nothing.
Usage (repository root): python3 autoresearch/runs/139-d22gains-138/support/package_139.py LABEL [--write-source PATH]
"""
import argparse
import hashlib
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
RUN = REPO / "autoresearch/runs/139-d22gains-138"
sys.path.insert(0, str(REPO / "autoresearch/runs/119-autodata-103/support"))
import package_119  # noqa: E402

PARENT = package_119.PARENT   # run 103: inference.py
LAUNCH = package_119.LAUNCH
CANONICAL_SHA = "14971a54e05e197a"
EVIDENCE = REPO / "autoresearch/runs/119-autodata-103/out/full/full-14400-d22x-04-01"
STORED = RUN / "artifacts/stored-data-full-14400-d22x-04-01.json"
# xolt_probe.sh's common + D22X lines (2026-10-31), without R119_XOLT; R119_MASK as run_full.sh exports it.
ENV = {"R119_BRACKET_ALL": "1", "R119_BRACKET_LABELS": "Input:|Output:", "R119_BRACKET_FULL": "1",
       "R119_BVALID": "1", "R119_CLEAN": "1", "R119_TASKMIX": "1",
       "R119_TASKMIX_KINDS": "yesno,mc,shortqa,extqa,qa2,arith", "R119_YESNO_LOWER": "1", "R119_MC_NO_NEGATED": "1",
       "R119_TASKMIX_DROPPED_BYTE": "128", "R119_RELAID_EXTRA": "16", "R119_RELAID_EXTRA_PROC": "1",
       "R119_YESNO_NATURAL": "1", "R119_YESNO_NOECHO": "1", "R119_MIXED": "qa2short:0.65,qa2longx:0.10,yesno:0.25",
       "R119_MC_FORMS": "1", "R119_MC_ROTATE": "1", "R119_QA_LABELLED": "1", "R119_EXTQA_EXACT": "1",
       "R119_LANE_CAPS": "mixedqa:0.035,arith:0.002,qa2long:0", "R119_BRACKET_TRAIL": "1", "R119_BVALID_MID": "1",
       "R119_MINER_NICE": "5", "R119_QA2LONG_EXACT": "1", "R119_ANS_CASE": "2", "R119_ANS_SPAN": "2",
       "R119_ANS_SPAN_KEEP": "112", "R119_ANS_TRIM": "1", "R119_ANS_STOP": "1", "R119_BRACKET_NEST": "1",
       "R119_MC_LETTERSESS": "1", "R119_MC_ALLROT": "1", "R119_MC_LETTER_IID": "1", "R119_DEPTH": "22",
       "R119_MATRIX_LR_MULT": "0.75", "R119_SCALAR_LR_MULT": "0.5", "R119_SPD1_KEEP_R": "all",
       "R119_SPD1_WGRAD_ROWS": "4096", "R119_SPD2_SCHED_NB": "1", "R119_SPD2_H2D": "nb",
       "R119_SPD2_EARLY_PREP": "1", "R119_SPDC_WGRAD_INTO": "1", "R119_SPDC_PROJ_INTO": "1", "R119_HBM_ATTN_T": "1",
       "R119_HBM_CE_INPLACE": "1", "R119_HBM_HEAD_SCRATCH": "1", "R119_HBM_MIX_RECOMPUTE": "1",
       "R119_HBM_REPORT": "1", "R119_MEM_HASH": "xor", "R119_CANON_FULL": "1", "R119_MEM_SPAN": "7",
       "R119_MEM_SPAN_PREV": "7", "R119_MASK": ""}
# d22x_full.sh's switches (full-14400-d22x-04-01, train_lanes12.py b5f4f60b), for the checks.
D22X_ENV = {"R119_BRACKET_ALL": "1", "R119_BRACKET_LABELS": "Input:|Output:", "R119_BRACKET_FULL": "1",
            "R119_BVALID": "1", "R119_CLEAN": "1", "R119_TASKMIX": "1",
            "R119_TASKMIX_KINDS": "yesno,mc,shortqa,extqa,qa2,arith,convqa,mcspan", "R119_YESNO_LOWER": "1",
            "R119_MC_NO_NEGATED": "1", "R119_TASKMIX_DROPPED_BYTE": "128", "R119_RELAID_EXTRA": "16",
            "R119_RELAID_EXTRA_PROC": "1", "R119_YESNO_NATURAL": "1", "R119_YESNO_NOECHO": "1",
            "R119_MIXED": "qa2short:0.65,qa2longx:0.10,yesno:0.25", "R119_MC_FORMS": "1", "R119_MC_ROTATE": "1",
            "R119_QA_LABELLED": "1", "R119_EXTQA_EXACT": "1",
            "R119_LANE_CAPS": "mixedqa:0.01,arith:0.002,qa2long:0,convqa:0.01,mcspan:0.01,yesno:0.008,causal:0.003",
            "R119_BRACKET_TRAIL": "1", "R119_BVALID_MID": "1", "R119_MINER_NICE": "5", "R119_QA2LONG_EXACT": "1",
            "R119_ANS_CASE": "2", "R119_ANS_SPAN": "2", "R119_ANS_LOWERFIRST": "1", "R119_ANS_TRIM": "1",
            "R119_ANS_STOP": "1", "R119_BRACKET_NEST": "1", "R119_BVALID_MIX": "1", "R119_REPEAT_WIDE": "1",
            "R119_MC_LETTERSESS": "1", "R119_MC_ALLROT": "1", "R119_YESNO_SESS_EXTRA": "1", "R119_CAUSAL": "1",
            "R119_DEPTH": "22", "R119_MATRIX_LR_MULT": "0.75", "R119_SCALAR_LR_MULT": "0.5", "R119_SPD1_KEEP_R": "all",
            "R119_SPD1_WGRAD_ROWS": "4096", "R119_SPD2_SCHED_NB": "1", "R119_SPD2_H2D": "nb",
            "R119_SPD2_EARLY_PREP": "1", "R119_SPDC_WGRAD_INTO": "1", "R119_SPDC_PROJ_INTO": "1",
            "R119_HBM_ATTN_T": "1", "R119_HBM_CE_INPLACE": "1", "R119_HBM_HEAD_SCRATCH": "1",
            "R119_HBM_MIX_RECOMPUTE": "1", "R119_HBM_REPORT": "1", "R119_MEM_HASH": "xor", "R119_CANON_FULL": "1",
            "R119_MEM_SPAN": "7", "R119_MEM_SPAN_PREV": "7", "R119_MASK": ""}
TAG_OLD = "(probe-1800-relaid-maxcore02-01's switches)"
TAG_NEW = "(139: full-14400-d22x-04-01's model + gains-only lanes)"
SOURCE_CHANGES = ("The canonical train.py (train_lanes4.py 14971a54) with every R119_* environment read redirected to one "
                  "constant table (support/package_139.py ENV: xolt_probe.sh's gains-only lane line and d22x's model, "
                  "HBM and speed switches, without R119_XOLT); unset switches keep their defaults. inference.py is "
                  "run 103's byte for byte.")
LIMITATIONS = [
    "Blind: no device attempt of this exact configuration exists. Its model ran four hours in full-14400-d22x-04-01 "
    "(train_lanes12.py b5f4f60b, local BPB 0.715719, CORE 0.334010, 16,720 updates at 0.850 s) and its source "
    "(train_lanes4.py) ran the same model in probe-1800-d22z-04-02 (BPB 0.809267, CORE 0.2409); the gains-only lanes "
    "ran only with R119_XOLT added (probe-1800-xolt4g-*).",
    "The CORE gain is an expectation, not a measurement: the d22x tasks that lost (BoolQ, CoQA, CS-algorithms) are "
    "assumed to come back with their lane switches off, as maxcore-04's scores on them suggest.",
    "R119_HBM_REPORT=1 prints device memory reports; R119_SPD2_H2D=nb and R119_SPD1_KEEP_R=all are device-path "
    "speed switches device-checked bitwise by the other session.",
    "R119_RELAID_EXTRA_PROC=1 mines in a forked process per rank, reniced by R119_MINER_NICE=5, as in sub-38a38700.",
    "hostmem_canon_ids (128 KB int32, from the tokenizer only) is the one persistent buffer; it counts as stored data.",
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

    status = json.loads((EVIDENCE / "status.json").read_text())
    assert status["phase"] == "complete" and status["exit_code"] == 0, status
    core = json.loads((EVIDENCE / "core.json").read_text())
    assert len(core["results"]) == package_119.CORE_TASKS and core["wall_seconds"] <= package_119.CORE_LIMIT_SECONDS
    stored = json.loads(STORED.read_text())
    assert stored["fits"] and stored["file_bytes"] == (EVIDENCE / "final.pt").stat().st_size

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
            "evidence": {"attempt": rel(EVIDENCE), "blind": True, "status": status, "core": core["core_metric"],
                         "core_wall_seconds": core["wall_seconds"],
                         "stored_data": {"receipt": rel(STORED), "non_parameter_bytes": stored["non_parameter_bytes"],
                                         "allowance_bytes": stored["allowance_bytes"], "fits": stored["fits"]}},
            "limitations": LIMITATIONS,
            "submission": "Not submitted. The user decides, through the portal.",
            "archive": {"path": rel(archive), "bytes": archive.stat().st_size, "sha256": digest(archive.read_bytes())}}
    receipt.write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps({"archive": data["archive"], "source_sha256": digest(train), "status": data["status"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
