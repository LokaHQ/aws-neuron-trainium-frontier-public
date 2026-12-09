"""Blind package of run 142 (the collaborator’s order 2026-10-31: "Go along with everything!"): the maxcore-04 upload sub-38a38700
(run 119 artifacts/submission-20261029-05.zip, train.py 3e43ad09...; official BPB 0.720008, CORE 0.341636, the team's
board entry) with one constant changed: MATRIX_LR 0.04375 -> 0.02625 (x0.6, the Muon matrix learning rate). Evidence for the step: a further step past MATRIX_LR x0.75 (run 129 on maxcore02: BPB -0.0017; run 137 on maxcore-04, sub-50f81947: BPB -0.0015).
Built and checked by run 119's support/package_variant.py build_edits(). It uploads nothing.
Usage (repository root): python3 autoresearch/runs/142-mlr060-119/support/package_142.py LABEL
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
EDIT = ("\nMATRIX_LR = 0.04375\n",
        "\n# (142 submission) frozen: Muon matrix learning rate 0.04375 x 0.6\nMATRIX_LR = 0.02625\n",
        "\n# (142) R142_MATRIX_LR_MULT scales the Muon matrix learning rate (run 103/119: 0.04375, multiplier 1).\n"
        'MATRIX_LR = 0.04375 * float(os.environ.get("R142_MATRIX_LR_MULT", "1"))\n',
        "MATRIX_LR", 0.02625)
SUMMARY = "sub-38a38700's train.py (the maxcore-04 package) with MATRIX_LR 0.04375 -> 0.02625 (x0.6)"
LIMITATIONS = [
    "Blind: no device attempt of this source exists; it is sub-38a38700's upload (official BPB 0.720008, CORE 0.341636) "
    "with one constant changed.",
    "Evidence for the step: a further step past MATRIX_LR x0.75 (run 129 on maxcore02: BPB -0.0017; run 137 on maxcore-04, sub-50f81947: BPB -0.0015).",
    "Model, checkpoint and inference are run 103's; run 103's four-hour checkpoint stands in for scorer compatibility, "
    "scoring time and stored data, as for sub-38a38700.",
]


def main() -> int:
    archive = package_variant.build_edits(
        RUN, sys.argv[1], [EDIT], SUMMARY, LIMITATIONS, base_zip=BASE_ZIP, base_sha=BASE_SHA, base_id="sub-38a38700",
        env=package_119.MAXCORE04_ENV, configuration_evidence="sub-38a38700 (official BPB 0.720008, CORE 0.341636)")
    print(json.dumps(archive, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
