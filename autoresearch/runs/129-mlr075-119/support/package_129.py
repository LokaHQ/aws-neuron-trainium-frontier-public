"""Blind package of run 129: the maxcore02 upload (sub-58984305's train.py) with the Muon matrix learning rate x0.75 (the collaborator’s order 2026-10-29: "build all
the blind submissions"); built and checked by run 119's support/package_variant.py. It uploads nothing.
Usage (repository root): python3 autoresearch/runs/129-mlr075-119/support/package_129.py LABEL
"""
import json
import sys
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUN.parent / "119-autodata-103/support"))
import package_variant  # noqa: E402

BASE_LINE = '\nMATRIX_LR = 0.04375\n'
FROZEN_LINE = '\n# (129 submission) frozen: Muon matrix learning rate 0.04375 x 0.75\nMATRIX_LR = 0.0328125\n'
SWITCH_LINE = '\n# (129) R129_MATRIX_LR_MULT scales the Muon matrix learning rate (run 103/119: 0.04375, multiplier 1).\nMATRIX_LR = 0.04375 * float(os.environ.get("R129_MATRIX_LR_MULT", "1"))\n'


def main() -> int:
    archive = package_variant.build(
        RUN, sys.argv[1], BASE_LINE, FROZEN_LINE, SWITCH_LINE, 'MATRIX_LR', 0.0328125,
        "sub-58984305's train.py with MATRIX_LR 0.04375 -> 0.0328125 (x0.75)",
        ['Blind: no device attempt of this exact source exists; it is the maxcore02 upload (sub-58984305, whose configuration scored local BPB 0.719571 and CORE 0.316530 at four hours) with one constant changed.', "Model, checkpoint and inference are run 103's; run 103's four-hour checkpoint stands in for scorer compatibility, scoring time and stored data, as for sub-58984305.", 'Run 51 measured x0.75 on an older recipe at 30 minutes only (BPB +0.0046, slower early learning); the four-hour direction is the open question.'])
    print(json.dumps(archive, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
