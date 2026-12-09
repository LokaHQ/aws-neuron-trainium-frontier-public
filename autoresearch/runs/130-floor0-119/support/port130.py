"""Write run 130's train.py: run 119's source f0bf1ecf (run 103's model with 119's layout switches; the maxcore02
configuration, local four-hour composite 0.120423 against 103's 0.137470, blind sub-58984305) with one switch on the end of
the learning-rate schedule: R130_FLOOR sets COOLDOWN_FLOOR, the floor of the 1-sqrt cooldown (run 103/119: 0.02). "Straight
to zero" (linear decay to zero beats a floor in several 2025 studies) against a 0.02 floor; run 121 measured a 0.08 floor at
30 minutes (-0.0008 BPB), so the direction at four hours is open (plan B6). Unset: run 119's source bit for bit. Every edit
is anchored and must match once.
Usage (repository root): python3 autoresearch/runs/130-floor0-119/support/port130.py
"""
from __future__ import annotations

import hashlib
from pathlib import Path

RUN = Path("autoresearch/runs/130-floor0-119")
PARENT = Path("/mnt/frontier-data/autodata-analysis/taskmix/train_v14.py")   # run 119 f0bf1ecf (119/train.py is now v15)
PARENT_SHA = "f0bf1ecf"

EDITS = [
    ("""COOLDOWN_FLOOR = 0.02
""", """# (130) R130_FLOOR sets the cooldown floor (run 103/119: 0.02).
COOLDOWN_FLOOR = float(os.environ.get("R130_FLOOR", "0.02"))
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
