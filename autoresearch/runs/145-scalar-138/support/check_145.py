"""CPU checks of run 145's upload (support/package_145.py), written to artifacts/local-checks-submission-LABEL.json.

- source:     train.py is train_lanes4.py 14971a54; inference.py is run 103's.
- base:       under maxcore-04's switches (package_119.MAXCORE04_ENV) train.py's training batches equal v16 7cd4167d's
              (sub-38a38700's canonical source) for N batches, and every upper-case module constant the two share is equal,
              so the lanes4 additions are off for maxcore-04;
- gains:      the nine gains-only switches change the batches (the switches are live);
- parity:     the package with contradicting values of every frozen switch (and six more R119_* switches) produces the
              same batches as train.py under package_145.ENV, so the package ignores the environment;
- constants:  the package's frozen switch values, MATRIX_LR = 0.04375 x 0.75, SCALAR_LR = 0.25 x 0.5 and maxcore-04's model constants;
- vs138:      the package differs from run 138's uploaded train.py only in the frozen-table line (which carries the
              tag), whose table is 138's plus SCALAR_LR_MULT 0.5;
- diff:       the package differs from train.py only in the frozen table and the redirected reads;
- loader:     one rank's loader time per 16 x 1,024 batch.
Usage (repository root, native environment, CPU only): python3 autoresearch/runs/145-scalar-138/support/check_145.py LABEL
"""
import ast
import difflib
import hashlib
import itertools
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

RUN = Path("autoresearch/runs/145-scalar-138")
BASE138 = Path("autoresearch/runs/138-lanegains-137/artifacts/submission-20261031-01.zip")
BASE138_TRAIN_SHA = "1c9a5bd4"
sys.path.insert(0, str(RUN / "support"))
sys.path.insert(0, "autoresearch/runs/119-autodata-103/support")
import check_package_119 as chk  # noqa: E402
import package_119  # noqa: E402
import package_145 as pkg  # noqa: E402
import zipfile  # noqa: E402

V16 = Path("/mnt/frontier-data/autodata-analysis/taskmix/train_v16.py")
V16_SHA = "7cd4167d"
N = 60
SIMPLE = (int, float, str, bool, tuple, frozenset, type(None))


def batches(module, tok, n=N):
    return list(itertools.islice(module._stream_rows(tok, 16, 1024, 8, 128), n))


def same(a, b) -> bool:
    return len(a) == len(b) and all((x[0] == y[0]).all() and (x[1] == y[1]).all() for x, y in zip(a, b))


def constants(module) -> dict:
    return {k: v for k, v in vars(module).items() if k.isupper() and not k.startswith("_") and isinstance(v, SIMPLE)}


def main() -> int:
    label = sys.argv[1]
    canonical = (RUN / "train.py").read_text(encoding="utf-8")
    package = pkg.package_source(canonical)
    staged = Path(f"/mnt/frontier-data/autodata-analysis/taskmix/package-train-145-{label}.py")
    staged.write_text(package, encoding="utf-8")
    from prepare import ensure_tokenizer
    tok = ensure_tokenizer()
    checks = {}

    inference_same = (RUN / "inference.py").read_bytes() == (package_119.PARENT / "inference.py").read_bytes()
    v16_sha = hashlib.sha256(V16.read_bytes()).hexdigest()
    checks["source"] = {"passed": hashlib.sha256(canonical.encode()).hexdigest().startswith(pkg.CANONICAL_SHA)
                        and v16_sha.startswith(V16_SHA) and inference_same,
                        "train_py": "train_lanes4.py " + pkg.CANONICAL_SHA, "v16": v16_sha, "inference": "run 103's"}

    v16 = chk.load("v16_m04", V16, package_119.MAXCORE04_ENV)
    lanes_m04 = chk.load("lanes4_m04", RUN / "train.py", package_119.MAXCORE04_ENV)
    b_v16, b_m04 = batches(v16, tok), batches(lanes_m04, tok)
    c_v16, c_m04 = constants(v16), constants(lanes_m04)
    differing = sorted(k for k in c_v16 if k in c_m04 and c_v16[k] != c_m04[k])
    checks["base"] = {"passed": same(b_v16, b_m04) and not differing and set(c_v16) <= set(c_m04), "batches": N,
                      "shared_constants": len(set(c_v16) & set(c_m04)), "differing": differing,
                      "only_in_lanes4": len(set(c_m04) - set(c_v16))}

    lanes = chk.load("lanes4_env", RUN / "train.py", pkg.ENV)
    b_env = batches(lanes, tok)
    changed = sum(not same([x], [y]) for x, y in zip(b_m04, b_env))
    checks["gains"] = {"passed": changed > 0, "batches_changed_by_the_nine_switches": changed, "of": N}

    contra = chk.contradicting(pkg.ENV)
    contra.pop("R119_MASK")
    contra["R119_MASK"] = chk.MASK
    contra["R119_MATRIX_LR_MULT"] = "1"
    contra["R119_SCALAR_LR_MULT"] = "1"
    contra["R119_DEPTH"] = "22"
    up = chk.load("package_contra", staged, contra)
    checks["parity"] = {"passed": same(b_env, batches(up, tok)), "batches": N,
                        "package_env": "contradicting values of every frozen switch, R119_MASK, R119_DEPTH=22 and six more"}

    want = {"ANS_CASE": True, "ANS_CASE_LOWER_ONLY": True, "ANS_SPAN_MASK": 112, "ANS_SPAN": 2, "ANS_TRIM": True, "ANS_STOP": True, "BRACKET_NEST": True, "MC_LETTERSESS": True,
            "MC_ALLROT": True, "MC_LETTER_IID": True, "SELECT_MASK": "", "RELAID_EXTRA": 16, "MINER_NICE": 5,
            "MATRIX_LR": 0.04375 * 0.75, "SCALAR_LR": v16.SCALAR_LR * 0.5, "DEPTH": v16.DEPTH,
            "E4_HASH": "", "HBM_ATTN_T": False, "SPDC_WGRAD_INTO": False}
    got = {k: getattr(up, k) for k in want}
    checks["constants"] = {"passed": got == want, "values": {k: repr(v) for k, v in got.items()}}

    diff = [ln for ln in difflib.unified_diff(canonical.splitlines(), package.splitlines(), lineterm="", n=0)
            if ln[:1] in "+-" and not ln.startswith(("+++", "---"))]
    added = [ln[1:] for ln in diff if ln[0] == "+"]
    removed = [ln[1:] for ln in diff if ln[0] == "-"]
    redirect = lambda line: line.replace('os.environ.get("R119_', f'{package_119.FROZEN}.get("').replace(  # noqa: E731
        'os.environ["R119_', f'{package_119.FROZEN}["')
    table = [ln for ln in added if ln.startswith(f"{package_119.FROZEN} = ")]
    checks["diff"] = {"passed": len(table) == 1 and sorted(added) == sorted(table + [redirect(ln) for ln in removed]),
                      "changed_lines": len(diff), "redirected_reads": len(removed)}

    base138 = zipfile.ZipFile(BASE138).read("train.py").decode()
    d138 = [ln for ln in difflib.unified_diff(base138.splitlines(), package.splitlines(), lineterm="", n=0)
            if ln[:1] in "+-" and not ln.startswith(("+++", "---"))]
    removed = [ln[1:] for ln in d138 if ln[0] == "-"]
    added = [ln[1:] for ln in d138 if ln[0] == "+"]
    table = lambda line: ast.literal_eval(line.split(" = ", 1)[1].split("   #", 1)[0])  # noqa: E731
    one_line = len(removed) == len(added) == 1 and all(ln.startswith(package_119.FROZEN + " = ") for ln in removed + added)
    t138, t145 = (table(removed[0]), table(added[0])) if one_line else ({}, {})
    checks["vs138"] = {"passed": hashlib.sha256(base138.encode()).hexdigest().startswith(BASE138_TRAIN_SHA) and one_line
                       and t145 == {**t138, "SCALAR_LR_MULT": "0.5"} and "(138:" in removed[0] and "(145:" in added[0],
                       "changed_lines": len(d138), "table_keys_added": sorted(set(t145) - set(t138)),
                       "base": "run 138 submission-20261031-01.zip train.py " + BASE138_TRAIN_SHA,
                       "note": "the only change is the frozen-table line (which carries the tag): SCALAR_LR_MULT 0.5 added"}

    fresh = chk.load("package_speed", staged, {})
    t0 = time.time()
    rows = batches(fresh, tok)
    seconds = (time.time() - t0) / N
    checks["loader_speed"] = {"passed": seconds < 0.5 and len(rows) == N, "seconds_per_16x1024_batch": round(seconds, 4),
                              "note": "one rank's loader; maxcore-04 training step ~0.79 s"}

    status = "passed" if all(c["passed"] for c in checks.values()) else "failed"
    out = {"status": status, "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "canonical_sha256": hashlib.sha256(canonical.encode()).hexdigest(),
           "package_sha256": hashlib.sha256(package.encode()).hexdigest(), "env": pkg.ENV, "checks": checks,
           "device_evidence": "none: CPU checks only"}
    (RUN / f"artifacts/local-checks-submission-{label}.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0 if status == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
