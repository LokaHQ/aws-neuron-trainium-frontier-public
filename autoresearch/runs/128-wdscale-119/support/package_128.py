"""Blind package of run 128: the maxcore02 upload (sub-58984305's train.py) with the matrix weight decay x0.5 (the collaborator’s order 2026-10-29: "build all
the blind submissions"); built and checked by run 119's support/package_variant.py. It uploads nothing.
Usage (repository root): python3 autoresearch/runs/128-wdscale-119/support/package_128.py LABEL
"""
import json
import sys
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUN.parent / "119-autodata-103/support"))
import package_variant  # noqa: E402

BASE_LINE = '\nWEIGHT_DECAY = 0.0299\n'
FROZEN_LINE = '\n# (128 submission) frozen: matrix weight decay 0.0299 x 0.5\nWEIGHT_DECAY = 0.01495\n'
SWITCH_LINE = '\n# (128) R128_WD_MULT scales the matrix weight decay (run 103: 0.0299, multiplier 1).\nWEIGHT_DECAY = 0.0299 * float(os.environ.get("R128_WD_MULT", "1"))\n'


def main() -> int:
    archive = package_variant.build(
        RUN, sys.argv[1], BASE_LINE, FROZEN_LINE, SWITCH_LINE, 'WEIGHT_DECAY', 0.01495,
        "sub-58984305's train.py with WEIGHT_DECAY 0.0299 -> 0.01495 (the matrix weight decay x0.5); the same change as the device attempt 128 full-14400-wd050-01",
        ['Blind: no device attempt of this exact source exists; it is the maxcore02 upload (sub-58984305, whose configuration scored local BPB 0.719571 and CORE 0.316530 at four hours) with one constant changed.', "Model, checkpoint and inference are run 103's; run 103's four-hour checkpoint stands in for scorer compatibility, scoring time and stored data, as for sub-58984305.", "The device attempt 128 full-14400-wd050-01 of the same change runs locally in parallel; its local scores will bound this entry's."])
    print(json.dumps(archive, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
