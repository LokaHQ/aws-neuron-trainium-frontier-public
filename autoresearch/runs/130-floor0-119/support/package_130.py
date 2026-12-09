"""Blind package of run 130: the maxcore02 upload (sub-58984305's train.py) with the cooldown floor 0.02 -> 0 (the collaborator’s order 2026-10-29: "build all
the blind submissions"); built and checked by run 119's support/package_variant.py. It uploads nothing.
Usage (repository root): python3 autoresearch/runs/130-floor0-119/support/package_130.py LABEL
"""
import json
import sys
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUN.parent / "119-autodata-103/support"))
import package_variant  # noqa: E402

BASE_LINE = '\nCOOLDOWN_FLOOR = 0.02\n'
FROZEN_LINE = '\n# (130 submission) frozen: cooldown floor 0.02 -> 0 (straight to zero)\nCOOLDOWN_FLOOR = 0.0\n'
SWITCH_LINE = '\n# (130) R130_FLOOR sets the cooldown floor (run 103/119: 0.02).\nCOOLDOWN_FLOOR = float(os.environ.get("R130_FLOOR", "0.02"))\n'


def main() -> int:
    archive = package_variant.build(
        RUN, sys.argv[1], BASE_LINE, FROZEN_LINE, SWITCH_LINE, 'COOLDOWN_FLOOR', 0.0,
        "sub-58984305's train.py with COOLDOWN_FLOOR 0.02 -> 0.0 (1-sqrt cooldown straight to zero)",
        ['Blind: no device attempt of this exact source exists; it is the maxcore02 upload (sub-58984305, whose configuration scored local BPB 0.719571 and CORE 0.316530 at four hours) with one constant changed.', "Model, checkpoint and inference are run 103's; run 103's four-hour checkpoint stands in for scorer compatibility, scoring time and stored data, as for sub-58984305.", 'The last updates run at learning rate 0; the late EMA is unchanged.'])
    print(json.dumps(archive, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
