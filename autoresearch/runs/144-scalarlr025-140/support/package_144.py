"""Blind package of run 144 (the collaborator’s order 2026-10-31: "Go along with everything!"): the maxcore-04 upload sub-38a38700
(run 119 artifacts/submission-20261029-05.zip, train.py 3e43ad09...; official BPB 0.720008, CORE 0.341636, the team's
board entry) with one constant changed: SCALAR_LR 0.25 -> 0.0625 (x0.25, the scalar (AdamW) learning rate). Evidence for the step: a further step past SCALAR_LR x0.5 (run 140, sub-e2fa2e01: BPB -0.004468 against sub-38a38700).
Built and checked by run 119's support/package_variant.py build_edits(). It uploads nothing.
Usage (repository root): python3 autoresearch/runs/144-scalarlr025-140/support/package_144.py LABEL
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
EDIT = ("\nSCALAR_LR = 0.25\n",
        "\n# (144 submission) frozen: scalar (AdamW) learning rate 0.25 x 0.25\nSCALAR_LR = 0.0625\n",
        "\n# (144) R144_SCALAR_LR_MULT scales the scalar (AdamW) learning rate (run 103/119: 0.25, multiplier 1).\n"
        'SCALAR_LR = 0.25 * float(os.environ.get("R144_SCALAR_LR_MULT", "1"))\n',
        "SCALAR_LR", 0.0625)
SUMMARY = "sub-38a38700's train.py (the maxcore-04 package) with SCALAR_LR 0.25 -> 0.0625 (x0.25)"
LIMITATIONS = [
    "Blind: no device attempt of this source exists; it is sub-38a38700's upload (official BPB 0.720008, CORE 0.341636) "
    "with one constant changed.",
    "Evidence for the step: a further step past SCALAR_LR x0.5 (run 140, sub-e2fa2e01: BPB -0.004468 against sub-38a38700).",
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
