"""CPU checks of run 114 (run 103 + run 74's data annealing from progress 0.75), without torch and without the device.

1. source: train.py is exactly run 103's source plus port114.py's three edits; inference.py is run 103's.
2. selection: the selection code of both sources is lifted by syntax tree (constants, cue lists, helpers,
   _select_documents) and run on training shard 0 (prepare's cache, read with pyarrow). Below the anneal progress, and at
   any progress with R97_ANNEAL=0, 114 keeps exactly run 103's documents; from the anneal progress on, it keeps a subset.
   Retention (documents, words) and the selection time per document are recorded.
3. thresholds: synthetic clean documents with a cue score of exactly 2, 3 and 4 and a junk document behave as declared.
4. hook: the training loop publishes synced_progress to _SELECT_STATE exactly once, right after computing it.
5. prepare.py check (prepare's own check_submission, lifted without torch) with the plain launch command, and ruff.
Writes artifacts/local-checks.json. Usage (repository root, any python3 with pyarrow): python3 .../check_114.py [MAX_DOCS]
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

RUN = Path("autoresearch/runs/114-anneal-103")
PARENT_RUN = Path("autoresearch/runs/103-layouts-noom-97")
LAUNCH = "NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py"
SHARD0 = Path(os.environ.get("NEURON_COMPETITION_R2_CACHE_DIR", "/mnt/frontier-data/neuron_competition_r2")) / "data" / "shard_00000.parquet"
NAMES = {"SELECT_MIN_WORDS", "SELECT_HALF_BELOW", "SELECT_EDU_REPEAT", "SELECT_EDU_DELAY", "_EDU_START", "SELECT_ANNEAL",
         "SELECT_ANNEAL_PROGRESS", "SELECT_ANNEAL_MIN_SCORE", "SELECT_ANNEAL_BRACKET_BYTE", "_SELECT_STATE", "_SELECT_STOP",
         "_SELECT_EDU", "_SELECT_COMMERCIAL", "BRACKET_OPEN", "BRACKET_CLOSE", "BRACKET_MIN", "BRACKET_MAX",
         "BRACKET_MIN_DEPTH", "BRACKET_JOIN", "BRACKET_LABELS"}
FUNCS = {"_r97_flag", "_select_junk", "_select_score", "_select_documents", "_anneal_active", "_bracket_sources",
         "bracket_spans", "bracket_pairs"}
BASE = ("The river carries sediment through the valley and the particles settle when water slows as gravity acts "
        "on every grain.")
EDU_CUES = ("for example", "is defined as", "in other words", "equation", "theory")


def lift(path: Path) -> dict:
    keep = []
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.FunctionDef) and node.name in FUNCS:
            keep.append(node)
        elif isinstance(node, ast.Assign) and {n.id for t in node.targets for n in ast.walk(t)
                                               if isinstance(n, ast.Name)} & NAMES:
            keep.append(node)
    ns = {"re": re, "hashlib": hashlib, "os": os}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), "exec"), ns)
    return ns


def main() -> int:
    max_docs = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    checks, ok = {}, True

    # 1. source
    sys.path.insert(0, str(RUN / "support"))
    import port114
    src = (PARENT_RUN / "train.py").read_text()
    out = src
    for old, new in port114.EDITS:
        assert out.count(old) == 1
        out = out.replace(old, new)
    train = (RUN / "train.py").read_text()
    same_inf = (RUN / "inference.py").read_bytes() == (PARENT_RUN / "inference.py").read_bytes()
    passed = out == train and same_inf and hashlib.sha256(src.encode()).hexdigest().startswith(port114.PARENT_SHA)
    checks["source"] = (f"{'PASS' if passed else 'FAIL'}: run 103's source (f10fa954) plus exactly port114.py's "
                        f"{len(port114.EDITS)} edits; inference.py {'identical to run 103' if same_inf else 'DIFFERS'}")
    ok &= passed

    # 2. selection on training shard 0
    ref, new = lift(PARENT_RUN / "train.py"), lift(RUN / "train.py")
    os.environ["R97_ANNEAL"] = "0"   # read by _r97_flag when the lifted constants are evaluated
    off = lift(RUN / "train.py")
    os.environ.pop("R97_ANNEAL")
    import pyarrow.parquet as pq
    docs = pq.read_table(SHARD0).column("text").to_pylist()
    if max_docs:
        docs = docs[:max_docs]
    total_words = sum(len(d.split()) for d in docs)
    batches = [docs[i:i + 512] for i in range(0, len(docs), 512)]

    def run(ns, progress):
        if "_SELECT_STATE" in ns:
            ns["_SELECT_STATE"]["progress"] = progress
        kept, edu = [], []
        t0 = time.perf_counter()
        for b in batches:
            k, e = ns["_select_documents"](b)
            kept += k
            edu += e
        return kept, edu, time.perf_counter() - t0

    base_kept, base_edu, t_base = run(ref, 0.0)
    rows = {}
    for label, ns, progress in (("114 at progress 0.0", new, 0.0), ("114 at progress 0.7499", new, 0.7499),
                                ("114 at progress 0.75", new, 0.75), ("114 at progress 0.95", new, 0.95),
                                ("114 with R97_ANNEAL=0 at progress 0.95", off, 0.95)):
        kept, edu, t = run(ns, progress)
        rows[label] = {"documents_kept": len(kept), "documents_share": round(len(kept) / len(docs), 4),
                       "words_share": round(sum(len(d.split()) for d in kept) / total_words, 4),
                       "textbook_repeats": len(edu), "seconds": round(t, 2),
                       "equals_103": kept == base_kept and edu == base_edu,
                       "subset_of_103": set(kept) <= set(base_kept)}
    before = all(rows[k]["equals_103"] for k in ("114 at progress 0.0", "114 at progress 0.7499",
                                                 "114 with R97_ANNEAL=0 at progress 0.95"))
    after = (all(rows[k]["subset_of_103"] and not rows[k]["equals_103"] for k in ("114 at progress 0.75",
                                                                                   "114 at progress 0.95")))
    per_doc_us = 1e6 * rows["114 at progress 0.95"]["seconds"] / len(docs)
    checks["selection (shard 0)"] = (
        f"{'PASS' if before and after else 'FAIL'}: {len(docs):,} documents, {total_words:,} words; 103 keeps "
        f"{len(base_kept) / len(docs):.4f} of documents, {sum(len(d.split()) for d in base_kept) / total_words:.4f} of words; "
        f"114 equals 103 before progress 0.75 and with R97_ANNEAL=0; from 0.75 it keeps a subset: "
        f"{rows['114 at progress 0.75']['documents_share']:.4f} of documents, {rows['114 at progress 0.75']['words_share']:.4f} "
        f"of words; selection {per_doc_us:.0f} us per document annealed (103: {1e6 * t_base / len(docs):.0f} us)")
    ok &= before and after

    # 2b. layout mix: bracket text per kept word, run 103 against 114 in the anneal with and without the fixed share
    def brackets(ns, sources_of):
        words = 0
        for b in batches:
            pairs = ns["bracket_pairs"]([sp for d in sources_of(b) for sp in ns["bracket_spans"](d)])
            words += sum(len(p.split()) for p in pairs)
        return words
    kept_words_103 = sum(len(d.split()) for d in base_kept)
    kept_words_114 = sum(len(d.split()) for d in run(new, 0.95)[0])
    b103 = brackets(ref, lambda b: b)
    b114_all = brackets(new, lambda b: b)
    b114 = brackets(new, lambda b: new["_bracket_sources"](b, True))
    share = {"103": b103 / (b103 + kept_words_103), "114 anneal, every raw document": b114_all / (b114_all + kept_words_114),
             "114 anneal, fixed share (as trained)": b114 / (b114 + kept_words_114)}
    passed = abs(share["114 anneal, fixed share (as trained)"] / share["103"] - 1) < 0.15 and new["_bracket_sources"](
        docs[:64], False) == docs[:64]
    checks["layout mix"] = ("{}: bracket-layout words as a share of the trained words (before repeats): ".format(
        "PASS" if passed else "FAIL") + "; ".join(f"{k} {v:.4f}" for k, v in share.items())
        + "; before the anneal every raw document is scanned, as in run 103")
    ok &= passed

    # 3. thresholds
    def doc(score: int, salt: int) -> str:
        return " ".join([BASE] * 14 + [f"Note {cue} applies here." for cue in EDU_CUES[:score]] + [f"Sample {salt}."])
    new["_SELECT_STATE"]["progress"] = 0.9
    probe = [doc(2, 1), doc(3, 2), doc(4, 3), "buy buy buy " * 60]
    kept, _ = new["_select_documents"](probe)
    scores = [new["_select_score"](d) for d in probe[:3]]
    passed = scores == [2, 3, 4] and kept == probe[1:3]
    checks["thresholds"] = (f"{'PASS' if passed else 'FAIL'}: synthetic clean documents with cue scores {scores}: the "
                            f"anneal keeps scores 3 and 4, drops 2 and the junk document")
    ok &= passed

    # 4. hook
    tree = ast.parse(train)
    hooks = [n for n in ast.walk(tree) if isinstance(n, ast.Assign) and ast.unparse(n) ==
             "_SELECT_STATE['progress'] = synced_progress"]
    lines = train.splitlines()
    i = next(k for k, line in enumerate(lines) if line.strip() == "synced_progress = progress / 1_000_000")
    passed = len(hooks) == 1 and lines[i + 1].strip().startswith('_SELECT_STATE["progress"] = synced_progress')
    checks["progress hook"] = (f"{'PASS' if passed else 'FAIL'}: one assignment _SELECT_STATE['progress'] = synced_progress, "
                               f"the line after synced_progress is computed (rank-agreed, all-reduced with MAX)")
    ok &= passed

    # 5. prepare check and ruff
    sys.path.insert(0, "autoresearch/runs/00-baseline/support")
    from submission_check_static_2026_10_25 import lifted
    warnings = lifted("prepare.py")["check_submission"](str(RUN / "train.py"), LAUNCH,
                                                        inference_py_path=str(RUN / "inference.py"))
    checks["prepare.py check"] = ("check passed (prepare.check_submission, lifted without torch)" if not warnings
                                  else f"FAIL: {warnings}")
    ok &= not warnings
    ruff = subprocess.run(["/home/ubuntu/workspace/native_venv/bin/ruff", "check", str(RUN / "train.py"),
                           str(RUN / "inference.py"), str(RUN / "support")], capture_output=True, text=True)
    checks["ruff"] = ruff.stdout.strip() or ruff.stderr.strip()
    ok &= ruff.returncode == 0

    result = {"status": "passed" if ok else "failed",
              "source_sha256": hashlib.sha256(train.encode()).hexdigest(),
              "inference_sha256": hashlib.sha256((RUN / "inference.py").read_bytes()).hexdigest(),
              "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "checks": checks, "selection_rows": rows, "bracket_share": {k: round(v, 5) for k, v in share.items()},
              "not_checked": ("No device check: the model, optimizer, schedule, packer and launch are run 103's, which ran "
                              "four hours on the device and scored officially; the change is loader-side document "
                              "selection, checked here on real documents.")}
    (RUN / "artifacts" / "local-checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
