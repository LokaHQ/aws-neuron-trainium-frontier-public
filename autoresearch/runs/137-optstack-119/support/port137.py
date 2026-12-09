"""Write run 137's train.py: run 119's v16 source 7cd4167d (run 103's model with 119's layout switches; the maxcore-04
configuration, local four-hour BPB 0.718506 and CORE 0.343839, blind package submission-20261029-05) with two optimizer
switches whose one-constant blind variants of sub-58984305 scored positive official BPB: R137_MATRIX_LR_MULT scales
MATRIX_LR (run 129, x0.75: BPB -0.0017) and R137_WD_MULT scales the matrix WEIGHT_DECAY (run 128, x0.5: BPB -0.0023).
Unset: run 119's v16 source bit for bit. Every edit is anchored and must match once.
Usage (repository root): python3 autoresearch/runs/137-optstack-119/support/port137.py
"""
from __future__ import annotations

import hashlib
from pathlib import Path

RUN = Path("autoresearch/runs/137-optstack-119")
PARENT = Path("/mnt/frontier-data/autodata-analysis/taskmix/train_v16.py")   # run 119 7cd4167d (the maxcore-04 package's source)
PARENT_SHA = "7cd4167d"

EDITS = [
    ("""MATRIX_LR = 0.04375
""", """# (137) R137_MATRIX_LR_MULT scales the Muon matrix learning rate (run 103/119: 0.04375, multiplier 1).
MATRIX_LR = 0.04375 * float(os.environ.get("R137_MATRIX_LR_MULT", "1"))
"""),
    ("""WEIGHT_DECAY = 0.0299
""", """# (137) R137_WD_MULT scales the matrix weight decay (run 103/119: 0.0299, multiplier 1).
WEIGHT_DECAY = 0.0299 * float(os.environ.get("R137_WD_MULT", "1"))
"""),
]


def render(src: str) -> str:
    out = src
    for i, (old, new) in enumerate(EDITS):
        n = out.count(old)
        assert n == 1, f"edit {i}: anchor found {n} times: {old[:80]!r}"
        out = out.replace(old, new)
    return out


def main() -> int:
    src = PARENT.read_text()
    assert hashlib.sha256(src.encode()).hexdigest().startswith(PARENT_SHA), "unexpected parent source"
    out = render(src)
    (RUN / "train.py").write_text(out)
    print(f"{len(EDITS)} edits; train.py {hashlib.sha256(out.encode()).hexdigest()} ({out.count(chr(10))} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
