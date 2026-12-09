"""CPU checks of run 119's upload (support/package_119.py), written to artifacts/local-checks-submission-LABEL.json.

- parity: the package with contradicting R119_* variables set produces the same training batches (inputs and targets, 40
  batches of 16 x 1,024) as the canonical source under package_119.PROBE_ENV, so the package ignores the environment;
- constants: the frozen switches have the declared values and the selection mask is off;
- diff: the package differs from the canonical source only in the declared EDITS;
- dose: bracket (Input:) and yes/no items per 960 rows against the stacked probe's configuration (selection mask) on the
  same stream documents, and loader time per batch against the ~0.77 s training step.
Usage (repository root, native environment): python3 autoresearch/runs/119-autodata-103/support/check_package_119.py LABEL
"""
import difflib
import hashlib
import importlib.util
import itertools
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

RUN = Path("autoresearch/runs/119-autodata-103")
sys.path.insert(0, str(RUN / "support"))
import package_119 as pkg  # noqa: E402

MASK = "/mnt/frontier-data/autodata-analysis/masks/core_gemini3pro_step93.npy"


def load(name, path, env):
    for key in [k for k in os.environ if k.startswith("R119_")]:
        del os.environ[key]
    os.environ.update(env)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def dose(module, tok, n=60):
    rows = list(itertools.islice(module._stream_rows(tok, 16, 1024, 8, 128), n))
    text = "".join(tok.decode(r.tolist()) for b in rows for r in b[0])
    return {"input_labels": text.count("Input:"),
            "yesno_lower": text.count("\nAnswer: yes") + text.count("\nAnswer: no"),
            "yesno_capitalised": text.count("\nAnswer: Yes") + text.count("\nAnswer: No"),
            "old_bracket_labels": text.count("Sequence:")}


def main() -> int:
    label = sys.argv[1]
    canonical = (RUN / "train.py").read_text(encoding="utf-8")
    package = pkg.package_source(canonical)
    staged = Path(f"/mnt/frontier-data/autodata-analysis/taskmix/package-train-{label}.py")
    staged.write_text(package, encoding="utf-8")
    from prepare import ensure_tokenizer
    tok = ensure_tokenizer()
    checks = {}

    can = load("canonical_probe_env", RUN / "train.py", pkg.PROBE_ENV)
    contra = {k: ("0" if v == "1" else "Sequence:|Closing:" if "|" in v else "0") for k, v in pkg.PROBE_ENV.items()}
    contra["R119_MASK"] = MASK
    up = load("package_contra_env", staged, contra)
    same = all((a[0] == b[0]).all() and (a[1] == b[1]).all()
               for a, b in itertools.islice(zip(can._stream_rows(tok, 16, 1024, 8, 128), up._stream_rows(tok, 16, 1024, 8, 128)), 40))
    checks["parity"] = {"passed": bool(same), "batches": 40, "package_env": "contradicting R119_* values and R119_MASK set"}

    want = {"SELECT_MASK": "", "SELECT_BRACKET_ALL": True, "BRACKET_LABELS": ("Input:", "Output:"), "TASKMIX": True,
            "TASKMIX_KINDS": frozenset(("yesno", "mc")), "YESNO_LOWER": True, "MC_NO_NEGATED": True,
            "TASKMIX_DROPPED_BYTE": 128, "RELAID_EXTRA": 16, "SELECT_MASK_UNTIL": 1.0, "SELECT_MASK_FROM": 0.0,
            "RECALL_EVERY": 40, "RECALL_PAIRS": 3, "REPEAT_EVERY": 25}
    got = {k: getattr(up, k) for k in want}
    checks["constants"] = {"passed": got == want, "values": {k: repr(v) for k, v in got.items()}}

    changed = [line for line in difflib.unified_diff(canonical.splitlines(), package.splitlines(), lineterm="", n=0)
               if line[:1] in "+-" and not line.startswith(("+++", "---"))]
    declared = {line for old, new in pkg.EDITS for line in old.splitlines() + new.splitlines()}
    checks["diff"] = {"passed": all(line[1:] in declared for line in changed), "changed_lines": len(changed)}

    probe = load("probe_config", RUN / "train.py", {**pkg.PROBE_ENV, "R119_MASK": MASK})
    probe_dose = dose(probe, tok)
    fresh = load("package_dose", staged, {})
    t0 = time.time()
    package_dose = dose(fresh, tok)
    seconds = (time.time() - t0) / 60
    ratio = package_dose["input_labels"] / max(probe_dose["input_labels"], 1), package_dose["yesno_lower"] / max(probe_dose["yesno_lower"], 1)
    checks["dose"] = {"passed": all(0.7 <= r <= 1.4 for r in ratio) and package_dose["old_bracket_labels"] == 0,
                      "stacked_probe_config": probe_dose, "package": package_dose,
                      "ratios_bracket_yesno": [round(r, 3) for r in ratio]}
    checks["loader_speed"] = {"passed": seconds < 0.5, "seconds_per_16x1024_batch": round(seconds, 4),
                              "note": "one rank's loader including decode and dose counting; training step ~0.77 s"}

    status = "passed" if all(c["passed"] for c in checks.values()) else "failed"
    out = {"status": status, "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "canonical_sha256": hashlib.sha256(canonical.encode()).hexdigest(),
           "package_sha256": hashlib.sha256(package.encode()).hexdigest(), "checks": checks,
           "device_evidence": "none: CPU checks only"}
    (RUN / f"artifacts/local-checks-submission-{label}.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0 if status == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
