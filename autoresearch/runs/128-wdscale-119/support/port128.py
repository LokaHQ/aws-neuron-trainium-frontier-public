"""Write run 128's train.py: run 119's source f0bf1ecf (run 103's model with 119's layout switches; the maxcore02
configuration, local four-hour composite 0.120423 against 103's 0.137470, blind sub-58984305) with one switch on the matrix
weight decay; the collaborator 2026-10-29: the four-hour arms take maxcore02 as their base. The run sets maxcore02's R119_* switches
(support/run_full.sh). R128_WD_MULT scales WEIGHT_DECAY, the decoupled, cautious decay Anvil applies to the Muon matrices as
lr * WEIGHT_DECAY * w (train.py 103 line 10642); the embedding and head groups keep their own small decays. Run 103's
0.0299 at the matrix LR 0.04375 decays by ~1.3e-3 per update at peak LR, a timescale near 765 updates (~4% of a four-hour
run) before the cautious mask, against ~15% from the AdamW timescale fit of the Power Lines paper; the decay acts late, so
only four-hour runs decide it (reports/Experiment plan to Nov 4.md, B1/B2). Unset: run 119's source bit for bit. Every edit is
anchored and must match once.
Usage (repository root): python3 autoresearch/runs/128-wdscale-119/support/port128.py
"""
from __future__ import annotations

import hashlib
from pathlib import Path

RUN = Path("autoresearch/runs/128-wdscale-119")
PARENT = Path("/mnt/frontier-data/autodata-analysis/taskmix/train_v14.py")   # run 119 f0bf1ecf (119/train.py is now v15)
PARENT_SHA = "f0bf1ecf"

EDITS = [
    ("""WEIGHT_DECAY = 0.0299
""", """# (128) R128_WD_MULT scales the matrix weight decay (run 103: 0.0299, multiplier 1).
WEIGHT_DECAY = 0.0299 * float(os.environ.get("R128_WD_MULT", "1"))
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
