"""CPU checks of run 139's upload (support/package_139.py), written to artifacts/local-checks-submission-LABEL.json.

- source:     train.py is train_lanes4.py 14971a54, the d22x source is train_lanes12.py b5f4f60b, inference.py is run 103's;
- provenance: package_139.ENV is xolt_probe.sh's common + D22X lines without R119_XOLT, D22X_ENV is d22x_full.sh's line;
- base:       under d22x's switches train.py's training batches equal train_lanes12.py's (the source of
              full-14400-d22x-04-01) for N batches, and every upper-case constant the two share is equal;
- parity:     the package with contradicting values of every frozen switch (and six more R119_* switches) produces the
              same batches as train.py under package_139.ENV, so the package ignores the environment;
- constants:  the package's model (22 blocks, xor hashing, LR multipliers, HBM and speed switches) and lane values, and
              the d22x lane switches it drops are off;
- diff:       the package differs from train.py only in the frozen table and the redirected reads;
- loader:     one rank's loader time per 16 x 1,024 batch.
Usage (repository root, native environment, CPU only): python3 autoresearch/runs/139-d22gains-138/support/check_139.py LABEL
"""
import difflib
import hashlib
import itertools
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

RUN = Path("autoresearch/runs/139-d22gains-138")
sys.path.insert(0, str(RUN / "support"))
sys.path.insert(0, "autoresearch/runs/119-autodata-103/support")
import check_package_119 as chk  # noqa: E402
import package_119  # noqa: E402
import package_139 as pkg  # noqa: E402

A = Path("/mnt/frontier-data/autodata-analysis")
LANES12, LANES12_SHA = A / "taskmix/train_lanes12.py", "b5f4f60b"
N = 60
SIMPLE = (int, float, str, bool, tuple, frozenset, type(None))


def batches(module, tok, n=N):
    return list(itertools.islice(module._stream_rows(tok, 16, 1024, 8, 128), n))


def same(a, b) -> bool:
    return len(a) == len(b) and all((x[0] == y[0]).all() and (x[1] == y[1]).all() for x, y in zip(a, b))


def constants(module) -> dict:
    return {k: v for k, v in vars(module).items() if k.isupper() and not k.startswith("_") and isinstance(v, SIMPLE)}


def driver_envs() -> tuple:
    s = (A / "xolt_probe.sh").read_text()
    var = {n: re.search(rf'^{n}="([^"]*)"', s, re.M).group(1) for n in ("KEEP", "common", "D22X")}
    gains = dict(t.split("=", 1) for t in (var["common"] + " " + var["D22X"].replace("$KEEP", var["KEEP"])).split())
    s2 = (A / "d22x_full.sh").read_text()
    keep = re.search(r'^KEEP="([^"]*)"', s2, re.M).group(1)
    common = re.search(r'^common="([^"]*)"', s2, re.M).group(1)
    line = re.search(r'^env \$common \$extra \$\{OLT_ENV:-\} (.*) bash \$R/support/run_full.sh', s2, re.M).group(1)
    d22x = dict(t.split("=", 1) for t in (common + " " + line.replace("${KEEP}", keep)).split())
    return {**gains, "R119_MASK": ""}, {**d22x, "R119_MASK": ""}


def main() -> int:
    label = sys.argv[1]
    canonical = (RUN / "train.py").read_text(encoding="utf-8")
    package = pkg.package_source(canonical)
    staged = Path(f"/mnt/frontier-data/autodata-analysis/taskmix/package-train-139-{label}.py")
    staged.write_text(package, encoding="utf-8")
    from prepare import ensure_tokenizer
    tok = ensure_tokenizer()
    checks = {}

    inference_same = (RUN / "inference.py").read_bytes() == (package_119.PARENT / "inference.py").read_bytes()
    l12_sha = hashlib.sha256(LANES12.read_bytes()).hexdigest()
    checks["source"] = {"passed": hashlib.sha256(canonical.encode()).hexdigest().startswith(pkg.CANONICAL_SHA)
                        and l12_sha.startswith(LANES12_SHA) and inference_same,
                        "train_py": "train_lanes4.py " + pkg.CANONICAL_SHA, "lanes12": l12_sha, "inference": "run 103's"}

    gains, d22x = driver_envs()
    checks["provenance"] = {"passed": gains == pkg.ENV and d22x == pkg.D22X_ENV and "R119_XOLT" not in pkg.ENV,
                            "env_switches": len(pkg.ENV), "d22x_switches": len(pkg.D22X_ENV)}

    l12 = chk.load("lanes12_d22x", LANES12, pkg.D22X_ENV)
    l4 = chk.load("lanes4_d22x", RUN / "train.py", pkg.D22X_ENV)
    c12, c4 = constants(l12), constants(l4)
    differing = sorted(k for k in c12 if k in c4 and c12[k] != c4[k])
    checks["base"] = {"passed": same(batches(l12, tok), batches(l4, tok)) and not differing and set(c12) <= set(c4),
                      "batches": N, "shared_constants": len(set(c12) & set(c4)), "differing": differing,
                      "only_in_lanes4": sorted(set(c4) - set(c12))}

    lanes = chk.load("lanes4_env", RUN / "train.py", pkg.ENV)
    b_env = batches(lanes, tok)
    contra = chk.contradicting(pkg.ENV)
    contra.pop("R119_MASK")
    contra.update({"R119_MASK": chk.MASK, "R119_MATRIX_LR_MULT": "1", "R119_SCALAR_LR_MULT": "1", "R119_DEPTH": "19",
                   "R119_SPD1_KEEP_R": "0", "R119_SPD1_WGRAD_ROWS": "0", "R119_MEM_SPAN": "", "R119_MEM_SPAN_PREV": "",
                   "R119_CAUSAL": "1", "R119_YESNO_SESS_EXTRA": "1", "R119_BVALID_MIX": "1"})
    up = chk.load("package_contra", staged, contra)
    checks["parity"] = {"passed": same(b_env, batches(up, tok)), "batches": N,
                        "package_env": "contradicting values of every frozen switch, d22x's dropped lane switches on, "
                                       "R119_MASK and six more"}

    want = {"DEPTH": 22, "MATRIX_LR": 0.04375 * 0.75, "SCALAR_LR": 0.25 * 0.5, "E4_HASH": "xor", "E4_CANON_FULL": True,
            "E4_SPAN": lanes.E4_SPAN, "HBM_ATTN_T": True, "HBM_CE_INPLACE": True, "SPDC_WGRAD_INTO": True,
            "SPDC_PROJ_INTO": True, "SPD1_KEEP_R": "all", "SPD2_SCHED_NB": True, "ANS_CASE_LOWER_ONLY": True,
            "ANS_SPAN": 2, "ANS_SPAN_MASK": 112, "BRACKET_NEST": True, "MC_LETTERSESS": True, "MC_ALLROT": True,
            "MC_LETTER_IID": True, "TASKMIX_KINDS": frozenset("yesno,mc,shortqa,extqa,qa2,arith".split(",")),
            "CAUSAL": False, "REPEAT_WIDE": False, "ANS_LOWERFIRST": False, "BVALID_MIX": False,
            "YESNO_SESS_EXTRA": False, "SELECT_MASK": ""}
    got = {k: getattr(up, k) for k in want}
    checks["constants"] = {"passed": got == want and len(lanes.E4_SPAN) > 0,
                           "values": {k: repr(v) for k, v in got.items()}}

    diff = [ln for ln in difflib.unified_diff(canonical.splitlines(), package.splitlines(), lineterm="", n=0)
            if ln[:1] in "+-" and not ln.startswith(("+++", "---"))]
    added = [ln[1:] for ln in diff if ln[0] == "+"]
    removed = [ln[1:] for ln in diff if ln[0] == "-"]
    redirect = lambda line: line.replace('os.environ.get("R119_', f'{package_119.FROZEN}.get("').replace(  # noqa: E731
        'os.environ["R119_', f'{package_119.FROZEN}["')
    table = [ln for ln in added if ln.startswith(f"{package_119.FROZEN} = ")]
    checks["diff"] = {"passed": len(table) == 1 and sorted(added) == sorted(table + [redirect(ln) for ln in removed]),
                      "changed_lines": len(diff), "redirected_reads": len(removed)}

    fresh = chk.load("package_speed", staged, {})
    t0 = time.time()
    rows = batches(fresh, tok)
    seconds = (time.time() - t0) / N
    checks["loader_speed"] = {"passed": seconds < 0.5 and len(rows) == N, "seconds_per_16x1024_batch": round(seconds, 4),
                              "note": "one rank's loader; d22x training step ~0.85 s"}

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
