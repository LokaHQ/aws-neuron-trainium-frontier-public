"""Write run 143's train.py: run 119's v16 source 7cd4167d (the maxcore-04 package's canonical source, sub-38a38700)
with two switches: R143_SCALAR_LR_MULT scales SCALAR_LR (scalar (AdamW) learning rate; run 103/119: 0.25) and
R143_MATRIX_LR_MULT scales MATRIX_LR (Muon matrix learning rate; run 103/119: 0.04375), both multiplier 1 by default.
Unset: run 119's v16 source bit for bit. The edits are anchored and must match once.
Usage (repository root): python3 autoresearch/runs/143-lrpair-140/support/port143.py
"""
from __future__ import annotations

import hashlib
from pathlib import Path

RUN = Path("autoresearch/runs/143-lrpair-140")
PARENT = Path("/mnt/frontier-data/autodata-analysis/taskmix/train_v16.py")   # run 119 7cd4167d (sub-38a38700's source)
PARENT_SHA = "7cd4167d"
EDITS = [
    ("SCALAR_LR = 0.25\n",
     "# (143) R143_SCALAR_LR_MULT scales the scalar (AdamW) learning rate (run 103/119: 0.25, multiplier 1).\n"
     'SCALAR_LR = 0.25 * float(os.environ.get("R143_SCALAR_LR_MULT", "1"))\n'),
    ("MATRIX_LR = 0.04375\n",
     "# (143) R143_MATRIX_LR_MULT scales the Muon matrix learning rate (run 103/119: 0.04375, multiplier 1).\n"
     'MATRIX_LR = 0.04375 * float(os.environ.get("R143_MATRIX_LR_MULT", "1"))\n'),
]


def render(src: str) -> str:
    for old, new in EDITS:
        assert src.count(old) == 1, f"anchor {old!r} found {src.count(old)} times"
        src = src.replace(old, new)
    return src


def main() -> int:
    src = PARENT.read_text()
    assert hashlib.sha256(src.encode()).hexdigest().startswith(PARENT_SHA), "unexpected parent source"
    out = render(src)
    (RUN / "train.py").write_text(out)
    print(f"train.py {hashlib.sha256(out.encode()).hexdigest()} ({out.count(chr(10))} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
