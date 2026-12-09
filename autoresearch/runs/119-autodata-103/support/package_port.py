"""Blind packages of runs 131-136 as variants of the maxcore-04 upload sub-38a38700 (the collaborator’s order 2026-10-31: "Go along
with everything!"; the 1,800 s probes those runs were prepared for wait for the device). Each run's port (its
support/portNNN.py render(), written for v14 f0bf1ecf) is applied to v16 7cd4167d, the canonical source of sub-38a38700,
where all its anchors match once; the result is frozen with maxcore-04's switches (package_119.freeze_reads) and its own
switch lines are replaced by the predeclared probe values (SPECS). Checks, recorded in the run's
artifacts/local-checks-submission-LABEL.json:
- base:      freeze_reads(v16, MAXCORE04_ENV) is sub-38a38700's uploaded train.py byte for byte;
- diff:      the package differs from that upload exactly as the port differs from v16, with the switch lines frozen;
- reads:     no R119_* or RNNN_* environment read is left (os.environ or getenv on a line naming the switch);
- values:    loaded with contradicting RNNN_* and R119_* variables, the package holds the declared values;
- stream:    its training batches equal sub-38a38700's for N batches (run 136: they differ, and the BOS count falls by
             about the declared fraction of ordinary documents);
- inference: run 103's byte for byte; the upload settings occur once; prepare's submission check passes.
The port-specific numeric checks (each run's check_NNN.py) ran on v14; the anchored code they test is the same text in v16.
It writes the zip and a receipt into the run and uploads nothing; submission is the user's decision.
Usage (repository root, native environment, CPU only): package_port.py NNN LABEL
"""
from __future__ import annotations

import difflib
import hashlib
import importlib.util
import itertools
import json
import os
import re
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
RUNS = REPO / "autoresearch/runs"
sys.path.insert(0, str(RUNS / "119-autodata-103/support"))
import package_119 as pkg  # noqa: E402

V16 = Path("/mnt/frontier-data/autodata-analysis/taskmix/train_v16.py")
V16_SHA = "7cd4167d"
BASE_ZIP = RUNS / "119-autodata-103/artifacts/submission-20261029-05.zip"
BASE_SHA = "3e43ad0925f0e46aec0ce2c3cc71f957c47781c7c848a2f87a935984cc7f0a6f"
N = 40
TAG = "   # ({n} submission) frozen: predeclared probe value"
# run -> (directory, [(switch line, frozen line)], {module constant: value}, summary)
SPECS = {
    131: ("131-scalarwarm-119",
          [('R131_SCALAR_WARMUP = int(os.environ.get("R131_SCALAR_WARMUP", "0"))', "R131_SCALAR_WARMUP = 200")],
          {"R131_SCALAR_WARMUP": 200}, "linear warmup of the SCALAR_LR group over the first 200 updates"),
    132: ("132-beta2cool-119",
          [('_R132_COOL_BETA2 = os.environ.get("R132_COOL_BETA2", "")', '_R132_COOL_BETA2 = "0.99"')],
          {"_R132_COOL_BETA2": "0.99"}, "AdamW beta2 raised to at least 0.99 from the cooldown entry"),
    133: ("133-zloss-119",
          [('ZLOSS = float(os.environ.get("R133_ZLOSS", "0"))', "ZLOSS = 1e-4")],
          {"ZLOSS": 1e-4}, "z-loss 1e-4 * mean(lse^2) on the softcapped training logits"),
    134: ("134-voinit-119",
          [('R134_OUT_INIT = os.environ.get("R134_OUT_INIT", "")', 'R134_OUT_INIT = "mimetic"'),
           ('R134_OUT_INIT_SCALE = float(os.environ.get("R134_OUT_INIT_SCALE", "0.05" if R134_OUT_INIT == "mimetic" else "0.1"))',
            "R134_OUT_INIT_SCALE = 0.05")],
          {"R134_OUT_INIT": "mimetic", "R134_OUT_INIT_SCALE": 0.05}, "mimetic V-O initialization, scale 0.05"),
    135: ("135-lsmooth-119",
          [('LABEL_SMOOTH = float(os.environ.get("R135_LABEL_SMOOTH", "0"))', "LABEL_SMOOTH = 0.01")],
          {"LABEL_SMOOTH": 0.01}, "label smoothing 0.01 in the fused training head"),
    136: ("136-bosdrop-119",
          [('BOS_DROP = float(os.environ.get("R136_BOS_DROP", "0"))', "BOS_DROP = 0.25")],
          {"BOS_DROP": 0.25}, "the BOS left out before a hash-chosen 25% of ordinary documents"),
}
CONTRA = {131: {"R131_SCALAR_WARMUP": "7"}, 132: {"R132_COOL_BETA2": "0.5"}, 133: {"R133_ZLOSS": "0.3"},
          134: {"R134_OUT_INIT": "normal", "R134_OUT_INIT_SCALE": "0.9"}, 135: {"R135_LABEL_SMOOTH": "0.4"},
          136: {"R136_BOS_DROP": "0.9"}}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load(name: str, path: Path, env: dict):
    for key in [k for k in os.environ if k.startswith(("R119_", "R13"))]:
        del os.environ[key]
    os.environ.update(env)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def changes(a: str, b: str) -> list:
    return [ln for ln in difflib.unified_diff(a.splitlines(), b.splitlines(), lineterm="", n=0)
            if ln[:1] in "+-" and not ln.startswith(("+++", "---"))]


def main() -> int:
    n, label = int(sys.argv[1]), sys.argv[2]
    dirname, lines, values, summary = SPECS[n]
    run = RUNS / dirname
    archive, receipt = run / f"artifacts/submission-{label}.zip", run / f"artifacts/queue-package-{label}.json"
    checks_path = run / f"artifacts/local-checks-submission-{label}.json"
    if archive.exists() or receipt.exists():
        raise SystemExit(f"refusing to overwrite package evidence: {archive.name}, {receipt.name}")
    spec = importlib.util.spec_from_file_location(f"port{n}", run / f"support/port{n}.py")
    port = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(port)

    v16 = V16.read_text()
    base = zipfile.ZipFile(BASE_ZIP).read("train.py").decode()
    checks = {"base": digest(v16.encode()).startswith(V16_SHA) and digest(base.encode()) == BASE_SHA
              and pkg.freeze_reads(v16, pkg.MAXCORE04_ENV) == base}
    canonical = port.render(v16)
    frozen_canonical, package = canonical, pkg.freeze_reads(canonical, pkg.MAXCORE04_ENV)
    ok = True
    for old, new in lines:
        line = new + TAG.format(n=n)
        ok = ok and canonical.count(old + "\n") == 1 and package.count(old + "\n") == 1
        frozen_canonical = frozen_canonical.replace(old + "\n", line + "\n")
        package = package.replace(old + "\n", line + "\n")
    code = "\n".join(ln.split("#", 1)[0] for ln in package.splitlines() if not ln.lstrip().startswith("#"))
    # Environment reads only: 131, 132 and 135 name their switch in an error message ("R131_SCALAR_WARMUP must be >= 0"),
    # which the first attempt of this check (a bare '"RNNN_' search) counted as a read.
    checks["reads"] = (ok and not re.search(rf"(environ|getenv)[^\n]*R{n}_", code) and '"R119_' not in code
                       and not re.search(r"(environ|getenv)[^\n]*R119_", code))
    checks["diff"] = changes(base, package) == changes(v16, frozen_canonical)

    staged = Path(f"/mnt/frontier-data/autodata-analysis/taskmix/package-train-{n}-{label}.py")
    staged.write_text(package, encoding="utf-8")
    base_staged = Path("/mnt/frontier-data/autodata-analysis/taskmix/package-train-sub-38a38700.py")
    base_staged.write_text(base, encoding="utf-8")
    contra = {**{k: "0" for k in pkg.MAXCORE04_ENV}, **CONTRA[n]}
    up = load(f"package_{n}", staged, contra)
    got = {k: getattr(up, k) for k in values}
    checks["values"] = got == values
    from prepare import ensure_tokenizer
    tok = ensure_tokenizer()
    ref = load("package_base", base_staged, {})
    fresh = load(f"package_{n}_plain", staged, {})
    a = list(itertools.islice(ref._stream_rows(tok, 16, 1024, 8, 128), N))
    b = list(itertools.islice(fresh._stream_rows(tok, 16, 1024, 8, 128), N))
    equal = all((x[0] == y[0]).all() and (x[1] == y[1]).all() for x, y in zip(a, b)) and len(a) == len(b) == N
    bos = tok.get_bos_token_id()
    bos_a = sum(int((x[0] == bos).sum()) for x in a)
    bos_b = sum(int((x[0] == bos).sum()) for x in b)
    stream = {"batches": N, "equal": equal, "bos_tokens_base": bos_a, "bos_tokens_package": bos_b}
    checks["stream"] = (not equal and 0.6 * bos_a <= bos_b <= 0.9 * bos_a) if n == 136 else equal
    inference = (run / "inference.py").read_bytes()
    checks["inference"] = inference == (pkg.PARENT / "inference.py").read_bytes()
    checks["upload_settings"] = all(package.splitlines().count(s) == 1 for s in pkg.SETTINGS)
    warnings = pkg.lifted(str(REPO / "prepare.py"))["check_submission"](str(staged), pkg.LAUNCH,
                                                                      inference_py_path=str(run / "inference.py"))
    checks["prepare"] = not warnings
    status = "passed" if all(checks.values()) else "failed"
    train = package.encode()
    checks_doc = {"status": status, "label": label, "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "base_package_sha256": BASE_SHA, "v16_sha256": digest(v16.encode()),
                  "port_on_v16_sha256": digest(canonical.encode()), "package_sha256": digest(train), "checks": checks,
                  "values": {k: repr(v) for k, v in got.items()}, "stream": stream,
                  "frozen_lines": [new + TAG.format(n=n) for _, new in lines], "device_evidence": "none: CPU checks only"}
    checks_path.write_text(json.dumps(checks_doc, indent=2) + "\n")
    if status != "passed":
        print(json.dumps(checks_doc, indent=2))
        raise SystemExit(f"package checks failed: {checks}")

    files = {"train.py": {"bytes": len(train), "sha256": digest(train)},
             "inference.py": {"bytes": len(inference), "sha256": digest(inference)}}
    manifest = {"run_id": run.name, "source_sha256": digest(train), "inference_sha256": digest(inference),
                "launch_command": pkg.LAUNCH, "budget_seconds": 14400, "files": files}
    contents = {"train.py": train, "inference.py": inference, "launch-command.txt": (pkg.LAUNCH + "\n").encode(),
                "manifest.json": (json.dumps(manifest, indent=2) + "\n").encode()}
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname, blob in contents.items():
            zf.writestr(fname, blob)
    with zipfile.ZipFile(archive) as zf:
        assert zf.testzip() is None and all(zf.read(k) == v for k, v in contents.items())
    rel = lambda p: Path(p).relative_to(REPO).as_posix()  # noqa: E731
    data = {**manifest, "label": label, "status": "prepared_not_submitted",
            "prepared_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "base_package": {"path": rel(BASE_ZIP), "train_py_sha256": BASE_SHA, "submission_id": "sub-38a38700"},
            "source_changes": f"sub-38a38700's train.py with run {n}'s port (support/port{n}.py, applied to v16 7cd4167d): "
                              f"{summary}",
            "checks": {"package_checks": {"receipt": rel(checks_path), "status": status, "names": list(checks)}},
            "evidence": {"blind": True, "configuration_evidence": "sub-38a38700 (official BPB 0.720008, CORE 0.341636)",
                         "variant_evidence": "none on the device; the port's CPU checks ran on v14 (artifacts/local-checks.json)"},
            "limitations": [
                "Blind: the change has never run on the device; it was prepared for a 1,800 s probe on maxcore02 (v14).",
                "The value is the probe's predeclared value, not tuned.",
                "Model, checkpoint and inference are run 103's; run 103's four-hour checkpoint stands in for scorer "
                "compatibility, scoring time and stored data, as for sub-38a38700."],
            "submission": "Not submitted. The user decides, through the portal.",
            "archive": {"path": rel(archive), "bytes": archive.stat().st_size, "sha256": digest(archive.read_bytes())}}
    receipt.write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps({"run": n, "status": status, "archive": data["archive"], "stream": stream, "values": checks_doc["values"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
