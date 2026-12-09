"""Write run 142's train.py: run 119's v16 source 7cd4167d (the maxcore-04 package's canonical source, sub-38a38700)
with one switch: R142_MATRIX_LR_MULT scales MATRIX_LR (Muon matrix learning rate; run 103/119: 0.04375, multiplier 1). Unset: run 119's v16
source bit for bit. The edit is anchored and must match once.
Usage (repository root): python3 autoresearch/runs/142-mlr060-119/support/port142.py
"""
from __future__ import annotations

import hashlib
from pathlib import Path

RUN = Path("autoresearch/runs/142-mlr060-119")
PARENT = Path("/mnt/frontier-data/autodata-analysis/taskmix/train_v16.py")   # run 119 7cd4167d (sub-38a38700's source)
PARENT_SHA = "7cd4167d"
OLD = "MATRIX_LR = 0.04375\n"
NEW = ("# (142) R142_MATRIX_LR_MULT scales the Muon matrix learning rate (run 103/119: 0.04375, multiplier 1).\n"
       'MATRIX_LR = 0.04375 * float(os.environ.get("R142_MATRIX_LR_MULT", "1"))\n')


def render(src: str) -> str:
    assert src.count(OLD) == 1, f"anchor found {src.count(OLD)} times"
    return src.replace(OLD, NEW)


def main() -> int:
    src = PARENT.read_text()
    assert hashlib.sha256(src.encode()).hexdigest().startswith(PARENT_SHA), "unexpected parent source"
    out = render(src)
    (RUN / "train.py").write_text(out)
    print(f"train.py {hashlib.sha256(out.encode()).hexdigest()} ({out.count(chr(10))} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
