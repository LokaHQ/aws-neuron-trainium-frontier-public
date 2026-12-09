"""Blind packages of run 137: the maxcore-04 package (run 119 artifacts/submission-20261029-05.zip, train.py 3e43ad09...)
with the optimizer constants whose one-constant variants of sub-58984305 scored positive official BPB (the collaborator’s order
2026-10-30: build the stacked packages, "I will submit all in a row"). Built and checked by run 119's
support/package_variant.py build_edits(); a switch the arm does not change must equal the base line at its default.
It uploads nothing.
Arms: mlr075 (MATRIX_LR x0.75, run 129: BPB -0.0017) and mlr075wd050 (also WEIGHT_DECAY x0.5, run 128: BPB -0.0023).
Usage (repository root): python3 autoresearch/runs/137-optstack-119/support/package_137.py LABEL {mlr075|mlr075wd050}
"""
import json
import sys
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUN.parent / "119-autodata-103/support"))
import package_119  # noqa: E402
import package_variant  # noqa: E402

BASE_ZIP = RUN.parent / "119-autodata-103/artifacts/submission-20261029-05.zip"
BASE_SHA = "3e43ad0925f0e46aec0ce2c3cc71f957c47781c7c848a2f87a935984cc7f0a6f"
EVIDENCE = "119 full-14400-maxcore04-01 (local BPB 0.718506, CORE 0.343839)"

MLR = ('\nMATRIX_LR = 0.04375\n',
       '\n# (137 submission) frozen: Muon matrix learning rate 0.04375 x 0.75\nMATRIX_LR = 0.0328125\n',
       '\n# (137) R137_MATRIX_LR_MULT scales the Muon matrix learning rate (run 103/119: 0.04375, multiplier 1).\n'
       'MATRIX_LR = 0.04375 * float(os.environ.get("R137_MATRIX_LR_MULT", "1"))\n',
       'MATRIX_LR', 0.0328125)
WD = ('\nWEIGHT_DECAY = 0.0299\n',
      '\n# (137 submission) frozen: matrix weight decay 0.0299 x 0.5\nWEIGHT_DECAY = 0.01495\n',
      '\n# (137) R137_WD_MULT scales the matrix weight decay (run 103/119: 0.0299, multiplier 1).\n'
      'WEIGHT_DECAY = 0.0299 * float(os.environ.get("R137_WD_MULT", "1"))\n',
      'WEIGHT_DECAY', 0.01495)
ARMS = {
    "mlr075": ([MLR], "the maxcore-04 package's train.py with MATRIX_LR 0.04375 -> 0.0328125 (x0.75, run 129's change)"),
    "mlr075wd050": ([MLR, WD], "the maxcore-04 package's train.py with MATRIX_LR 0.04375 -> 0.0328125 (x0.75, run 129's change) "
                    "and WEIGHT_DECAY 0.0299 -> 0.01495 (x0.5, run 128's change)"),
}
LIMITATIONS = [
    "Blind: no device attempt of this exact source exists; it is the maxcore-04 package (whose configuration scored local BPB "
    "0.718506 and CORE 0.343839 at four hours, full-14400-maxcore04-01) with the listed constants changed.",
    "Each constant's evidence is a one-constant blind variant of sub-58984305 (maxcore02), not of maxcore-04; the two "
    "changes have never run together, so their BPB gains may not add.",
    "Model, checkpoint and inference are run 103's; run 103's four-hour checkpoint stands in for scorer compatibility, "
    "scoring time and stored data, as for sub-58984305.",
]


def main() -> int:
    edits, summary = ARMS[sys.argv[2]]
    archive = package_variant.build_edits(
        RUN, sys.argv[1], edits, summary, LIMITATIONS, base_zip=BASE_ZIP, base_sha=BASE_SHA,
        base_id="none (maxcore-04 package, not yet submitted)", env=package_119.MAXCORE04_ENV,
        configuration_evidence=EVIDENCE, defaults=[(e[2], e[0]) for e in (MLR, WD) if e not in edits])
    print(json.dumps(archive, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
