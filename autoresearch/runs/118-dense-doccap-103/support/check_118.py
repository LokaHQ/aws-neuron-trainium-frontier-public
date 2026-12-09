"""CPU checks of run 118 (run 103 + run 117's uniform 2048-token ordinary-document exposure cap), without the device.

1. source: train.py is exactly run 103's source plus port118.py's edits (one function body changed, two helpers added);
   inference.py is run 103's, byte for byte.
2. cap: _r118_units keeps documents of at most 2048 tokens whole and cuts a longer one into two disjoint 1023-token spans,
   one per half of the body, each led by the original BOS; the rank stream is deterministic and never touches the model RNG.
3. packer: the real patched _stream_rows runs on synthetic documents with unique token markers. A kept long document enters
   capped (2 x 1023 tokens), short documents stay whole, and the delayed Q&A replay of a long document enters in full.
4. prepare.py's own check_submission (lifted without torch) with the plain launch command, and ruff.
Writes artifacts/local-checks.json. Usage (repository root): .venv/bin/python autoresearch/runs/118-dense-doccap-103/support/check_118.py
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

RUN = Path("autoresearch/runs/118-dense-doccap-103")
PARENT_RUN = Path("autoresearch/runs/103-layouts-noom-97")
LAUNCH = "NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py"


def semantic_nodes(source: str) -> dict:
    result, unnamed = {}, 0
    for node in ast.parse(source).body:
        key = getattr(node, "name", None)
        if key is None:   # statements are keyed by their order among statements, so inserted functions do not shift them
            key, unnamed = f"stmt:{unnamed}:{type(node).__name__}", unnamed + 1
        result[key] = ast.dump(node, include_attributes=False)
    return result


def lift(source: str, names: set, extra: dict) -> dict:
    keep = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name in names]
    ns = dict(extra)
    exec(compile(ast.Module(body=keep, type_ignores=[]), "train.py", "exec"), ns)
    return ns


def main() -> int:
    checks, ok = {}, True
    sys.path.insert(0, str(RUN / "support"))
    import port118
    train = (RUN / "train.py").read_text()
    parent = (PARENT_RUN / "train.py").read_text()

    # 1. source
    reproduced = port118.build(parent) == train
    before, after = semantic_nodes(parent), semantic_nodes(train)
    changed = sorted(k for k in after if before.get(k) != after[k])
    same_inference = (RUN / "inference.py").read_bytes() == (PARENT_RUN / "inference.py").read_bytes()
    passed = reproduced and changed == ["_r118_cap", "_r118_rng", "_r118_units", "_stream_rows"] and same_inference
    checks["source"] = (f"{'PASS' if passed else 'FAIL'}: port118 reproduces train.py exactly; changed top-level nodes {changed}; "
                        f"inference.py identical to run 103's: {same_inference}")
    ok &= passed

    # 2. cap
    ns = lift(train, {"_r118_rng", "_r118_units", "_r118_cap"}, {"os": os})
    units, rng = ns["_r118_units"], ns["_r118_rng"]
    bos = 0
    short = [bos] + list(range(1, 2048))                       # 2048 tokens: intact
    long_doc = [bos] + list(range(1, 6001))                    # 6001 tokens: capped
    out_short = list(units(short, rng(0)))
    spans = list(units(long_doc, rng(0)))
    again = list(units(long_doc, rng(0)))
    halves = [(1 + 0, 1 + 3000), (3001, 6001)]
    in_halves = all(s[0] == bos and len(s) == 1024 and halves[i][0] <= s[1] <= halves[i][1] for i, s in enumerate(spans))
    disjoint = spans[0][-1] < spans[1][1]
    exact = out_short == [short] and len(spans) == 2 and in_halves and disjoint and spans == again
    other_rank = list(units(long_doc, rng(1))) != spans
    try:
        list(units([], rng(0)))
        empty_rejected = False
    except ValueError:
        empty_rejected = True
    passed = exact and other_rank and empty_rejected
    checks["cap"] = (f"{'PASS' if passed else 'FAIL'}: 2048-token document intact; 6001-token document gives two 1024-token units "
                     f"(BOS + 1023), one per half, disjoint, deterministic per rank (rank 1 differs: {other_rank}); empty document rejected")
    ok &= passed

    # 3. packer on the real patched _stream_rows
    import numpy as np
    import torch
    seq_len, batch = 1024, 8
    marker = lambda i: 100_000 * (i + 1)                       # noqa: E731

    class Tok:
        def get_bos_token_id(self):
            return bos

        def encode(self, docs, prepend=None, num_threads=0):
            return [[prepend] + [int(d.split("|")[1]) * 100_000 + j for j in range(int(d.split("|")[2]))] for d in docs]

    def run_stream(doc_specs, qa_repeat):
        batches = iter([([s], 1) for s in doc_specs] + [([f"filler|{99}|1500"], 1)] * 40)
        env = {"torch": torch, "deque": deque, "np": np, "BESTFIT": False, "BRACKETS": False, "RELAY": False,
               "QA_REPEAT": qa_repeat, "QA_DELAY": 1, "SELECT_EDU_DELAY": 10**9, "re": re,
               "_QA_Q": re.compile(r"QA"), "_QA_A": re.compile(r"QA"),
               "get_dist_info": lambda: (False, 0, 0, 1),
               "_document_batches": lambda *a, **k: batches,
               "_select_documents": lambda docs: (docs, []),
               "_compact_ids": lambda x: None, "_ngram_compact_ids": lambda x: None}
        env.update({k: v for k, v in lift(train, {"_r118_rng", "_r118_units", "_r118_cap"}, {"os": os}).items() if k.startswith("_r118")})
        env["os"] = os
        fn = lift(train, {"_stream_rows"}, env)["_stream_rows"]
        gen = fn(Tok(), batch, seq_len, 1, 1)
        tokens = []
        for _ in range(6):
            inputs, _targets, _epoch, _ids = next(gen)
            tokens.extend(inputs.flatten().tolist())
        return tokens

    specs = ["QA|1|3000", "plain|2|900", "plain|3|5000"]
    plain_only = run_stream(specs, False)
    with_replay = run_stream(specs, True)
    count = lambda toks, i: sum(1 for t in toks if t // 100_000 == i)   # noqa: E731
    a_plain, b_plain, c_plain = (count(plain_only, 1), count(plain_only, 2), count(plain_only, 3))
    a_replay = count(with_replay, 1)
    passed = (a_plain == 2 * 1023 and b_plain == 900 and c_plain == 2 * 1023 and a_replay == 2 * 1023 + 3000)
    checks["packer"] = (f"{'PASS' if passed else 'FAIL'}: kept 3000-token document enters as {a_plain} tokens (2 x 1023), 900-token "
                        f"document whole ({b_plain}), 5000-token document {c_plain}; with the Q&A replay the 3000-token document "
                        f"appears {a_replay} tokens (capped first pass + full replay {a_replay - a_plain})")
    ok &= passed

    # 3b. diagnostic switch: R118_CAP=0 leaves every document whole, a different value moves the cap, default is 2048
    os.environ["R118_CAP"] = "0"
    off = run_stream(specs, False)
    os.environ["R118_CAP"] = "4096"
    wide = run_stream(specs, False)
    del os.environ["R118_CAP"]
    default_cap = ns["_r118_cap"]()
    passed = (count(off, 1) == 3000 and count(off, 3) == 5000 and count(wide, 1) == 3000 and count(wide, 3) == 2 * 2047
              and default_cap == 2048)
    checks["cap switch"] = (f"{'PASS' if passed else 'FAIL'}: R118_CAP=0 keeps the 3000- and 5000-token documents whole "
                            f"({count(off, 1)}, {count(off, 3)}); R118_CAP=4096 caps only the 5000-token one "
                            f"({count(wide, 1)}, {count(wide, 3)} = 2 x 2047); default {default_cap}")
    ok &= passed

    # 4. prepare check and ruff
    sys.path.insert(0, "autoresearch/runs/00-baseline/support")
    from submission_check_static_2026_10_25 import lifted
    warnings = lifted("prepare.py")["check_submission"](str(RUN / "train.py"), LAUNCH,
                                                        inference_py_path=str(RUN / "inference.py"))
    checks["prepare.py check"] = ("check passed (prepare.check_submission, lifted without torch)" if not warnings
                                  else f"FAIL: {warnings}")
    ok &= not warnings
    ruff = subprocess.run([".venv/bin/ruff", "check", str(RUN / "train.py"), str(RUN / "inference.py"), str(RUN / "support")],
                          capture_output=True, text=True)
    checks["ruff"] = ruff.stdout.strip() or ruff.stderr.strip()
    ok &= ruff.returncode == 0

    result = {"status": "passed" if ok else "failed",
              "source_sha256": hashlib.sha256(train.encode()).hexdigest(),
              "inference_sha256": hashlib.sha256((RUN / "inference.py").read_bytes()).hexdigest(),
              "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "checks": checks,
              "not_checked": ("No device check: the model, optimizer, schedule, native layouts and launch are run 103's, which ran "
                              "four hours on the device and scored officially; the change is loader-side exposure of ordinary "
                              "documents. Throughput of full-document tokenization, and every quality effect, need a device probe.")}
    (RUN / "artifacts" / "local-checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
