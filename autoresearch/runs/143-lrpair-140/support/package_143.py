"""Blind package of run 143 (the collaborator’s order 2026-10-31: "Go along with everything!"): the maxcore-04 upload sub-38a38700
(run 119 artifacts/submission-20261029-05.zip, train.py 3e43ad09...; official BPB 0.720008, CORE 0.341636, the team's
board entry) with two constants changed, each of which scored positive alone on that base: SCALAR_LR 0.25 -> 0.125
(x0.5; run 140, sub-e2fa2e01: BPB -0.004468) and MATRIX_LR 0.04375 -> 0.0328125 (x0.75; run 137, sub-50f81947:
BPB -0.001478). The d22x recipe (full-14400-d22x-04-01) ran the same pair with 22 blocks.
Built and checked by run 119's support/package_variant.py build_edits(). It uploads nothing.
Usage (repository root): python3 autoresearch/runs/143-lrpair-140/support/package_143.py LABEL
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
EDITS = [  # in file order (the diff check compares lines in order)
    ("\nMATRIX_LR = 0.04375\n",
     "\n# (143 submission) frozen: Muon matrix learning rate 0.04375 x 0.75\nMATRIX_LR = 0.0328125\n",
     "\n# (143) R143_MATRIX_LR_MULT scales the Muon matrix learning rate (run 103/119: 0.04375, multiplier 1).\n"
     'MATRIX_LR = 0.04375 * float(os.environ.get("R143_MATRIX_LR_MULT", "1"))\n',
     "MATRIX_LR", 0.0328125),
    ("\nSCALAR_LR = 0.25\n",
     "\n# (143 submission) frozen: scalar (AdamW) learning rate 0.25 x 0.5\nSCALAR_LR = 0.125\n",
     "\n# (143) R143_SCALAR_LR_MULT scales the scalar (AdamW) learning rate (run 103/119: 0.25, multiplier 1).\n"
     'SCALAR_LR = 0.25 * float(os.environ.get("R143_SCALAR_LR_MULT", "1"))\n',
     "SCALAR_LR", 0.125),
]
SUMMARY = "sub-38a38700's train.py (the maxcore-04 package) with SCALAR_LR 0.25 -> 0.125 (x0.5) and MATRIX_LR 0.04375 -> 0.0328125 (x0.75)"
LIMITATIONS = [
    "Blind: no device attempt of this source exists; it is sub-38a38700's upload (official BPB 0.720008, CORE 0.341636) "
    "with two constants changed.",
    "Each change scored positive alone on sub-38a38700 (run 140 sub-e2fa2e01: BPB -0.004468; run 137 sub-50f81947: "
    "BPB -0.001478); their sum is not measured. The d22x recipe ran the pair with 22 blocks (local BPB 0.715719).",
    "Model, checkpoint and inference are run 103's; run 103's four-hour checkpoint stands in for scorer compatibility, "
    "scoring time and stored data, as for sub-38a38700.",
]


def main() -> int:
    archive = package_variant.build_edits(
        RUN, sys.argv[1], EDITS, SUMMARY, LIMITATIONS, base_zip=BASE_ZIP, base_sha=BASE_SHA, base_id="sub-38a38700",
        env=package_119.MAXCORE04_ENV, configuration_evidence="sub-38a38700 (official BPB 0.720008, CORE 0.341636)")
    print(json.dumps(archive, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
