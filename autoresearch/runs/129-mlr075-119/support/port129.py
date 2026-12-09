"""Write run 129's train.py: run 119's source f0bf1ecf (run 103's model with 119's layout switches; the maxcore02
configuration, local four-hour composite 0.120423 against 103's 0.137470, blind sub-58984305) with one switch on the Muon
matrix learning rate: R129_MATRIX_LR_MULT scales MATRIX_LR (run 103/119: 0.04375). The rate was tuned with 30-minute
probes; the optimal LR falls with training length (Bjorck et al.: tokens^-0.32 at 760M+, steeper at small scale), which puts
the four-hour optimum at roughly 0.26-0.51x a probe-tuned rate (reports/BPB CORE and training practices.md; plan B5). Run
51 measured x0.75 at 30 minutes only (+0.0046 BPB, the expected short-horizon loss). Unset: run 119's source bit for bit.
Every edit is anchored and must match once.
Usage (repository root): python3 autoresearch/runs/129-mlr075-119/support/port129.py
"""
from __future__ import annotations

import hashlib
from pathlib import Path

RUN = Path("autoresearch/runs/129-mlr075-119")
PARENT = Path("/mnt/frontier-data/autodata-analysis/taskmix/train_v14.py")   # run 119 f0bf1ecf (119/train.py is now v15)
PARENT_SHA = "f0bf1ecf"

EDITS = [
    ("""MATRIX_LR = 0.04375
""", """# (129) R129_MATRIX_LR_MULT scales the Muon matrix learning rate (run 103/119: 0.04375, multiplier 1).
MATRIX_LR = 0.04375 * float(os.environ.get("R129_MATRIX_LR_MULT", "1"))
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
