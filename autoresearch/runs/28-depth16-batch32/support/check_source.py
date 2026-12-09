"""CPU check: 28's source is exactly 26's source plus 24's head-backward diff against 23.

Run from the repository root: python3 autoresearch/runs/28-depth16-batch32/support/check_source.py
Writes artifacts/source-check.json. No device, kernel or compiled island runs here.
"""
import difflib
import hashlib
import json
import re
from pathlib import Path

RUNS = Path(__file__).resolve().parents[2]
RUN = RUNS / "28-depth16-batch32"


def lines(name: str) -> list[str]:
    return (RUNS / name / "train.py").read_text().splitlines(keepends=True)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def changed(a: list[str], b: list[str]) -> list[str]:
    return [x for x in difflib.unified_diff(a, b, n=0) if x[:1] in "+-" and x[:3] not in ("+++", "---")]


base, head, depth, cand = lines("23-proj-fused"), lines("24-head-bwd-fused"), lines("26-depth16-fast"), lines("28-depth16-batch32")
head_changes = changed(base, head)
depth_changes = changed(base, depth)
cand_changes = changed(base, cand)
source = "".join(cand)
result = {
    "candidate_changes_are_union": sorted(cand_changes) == sorted(head_changes + depth_changes),
    "head_change_lines": len(head_changes),
    "depth_change_lines": len(depth_changes),
    "inference_identical_to_26": sha(RUN / "inference.py") == sha(RUNS / "26-depth16-fast/inference.py"),
    "flags": {name: re.search(rf"^{name} = (.*)$", source, re.M).group(1)
              for name in ("DEPTH", "MUON_GRAD_DTYPE", "HEAD_FUSED", "HEAD_BWD_FUSED", "PROJ_FUSED", "PACKED_COMM",
                           "DEVICE_BATCH_SIZE", "TOTAL_BATCH_SIZE")},
    "source_sha256": sha(RUN / "train.py"),
}
result["passed"] = result["candidate_changes_are_union"] and result["inference_identical_to_26"]
(RUN / "artifacts/source-check.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
