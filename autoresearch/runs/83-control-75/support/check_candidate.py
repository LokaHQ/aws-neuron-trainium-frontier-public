"""CPU checks for 83-control-75: the sources are the exact submitted run 75 package and pass the official static check.

Writes artifacts/local-checks.json. No device, no training data and no network are used.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
REPO = RUN.parents[2]
PARENT = REPO / "autoresearch/runs/75-hostmem-4gram"
PACKAGE = PARENT / "artifacts/submission-20261017-01.zip"
LAUNCH = "NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py"

# The submitted package differs from canonical run 75 only by these packaging edits (prepare_submission.py):
EXPECTED_REMOVED = {
    "DEVICE_BATCH_SIZE = 32",
    "TOTAL_BATCH_SIZE = 2_097_152",
    "    COMPUTE_DTYPE = compute_dtype_for(device)",
}
EXPECTED_ADDED = {
    "DEVICE_BATCH_SIZE = 16",
    "TOTAL_BATCH_SIZE = 1_048_576",
    "# Run 75 launch configuration, applied before Neuron runtime imports.",
    'os.environ["TORCH_NEURONX_SEGMENT_ALLOCATOR_CONFIG"] = (',
    '    "kMaxSplitSizeBytes=536870912,kMaxNonSplitRoundingBytes=67108864"',
    ")",
    'os.environ["NEURON_CC_FLAGS"] = (',
    '    os.environ.get("NEURON_CC_FLAGS", "") + " --logical-nc-config=2"',
    ").strip()",
    "",
    "# Frozen inference precision; training retains compute_dtype_for unchanged.",
    "EVAL_COMPUTE_DTYPE = torch.float32",
    "    COMPUTE_DTYPE = EVAL_COMPUTE_DTYPE",
}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> int:
    plan = json.loads((RUN / "artifacts/experiment-plan.json").read_text())
    result: dict = {"run_id": RUN.name, "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "checks": {}}
    source, inference = RUN / "train.py", RUN / "inference.py"
    result["source_sha256"] = sha256(source)
    result["inference_sha256"] = sha256(inference)
    result["prepare_sha256"] = sha256(REPO / "prepare.py")
    result["checks"]["plan_hashes"] = (result["source_sha256"] == plan["source_sha256"]
                                       and result["inference_sha256"] == plan["inference_sha256"]
                                       and result["prepare_sha256"] == plan["prepare_sha256"])
    with tempfile.TemporaryDirectory() as temp:
        with zipfile.ZipFile(PACKAGE) as archive:
            archive.extractall(temp)
        packaged = Path(temp)
        result["package_sha256"] = sha256(PACKAGE)
        result["checks"]["train_equals_submitted_package"] = (packaged / "train.py").read_bytes() == source.read_bytes()
        result["checks"]["inference_equals_submitted_package"] = (packaged / "inference.py").read_bytes() == inference.read_bytes()
        result["package_launch_command"] = (packaged / "launch-command.txt").read_text().strip()
    result["checks"]["inference_equals_parent"] = (PARENT / "inference.py").read_bytes() == inference.read_bytes()
    canonical = (PARENT / "train.py").read_text().splitlines()
    current = source.read_text().splitlines()
    removed = {line[1:] for line in difflib.unified_diff(canonical, current, lineterm="", n=0)
               if line.startswith("-") and not line.startswith("---")}
    added = {line[1:] for line in difflib.unified_diff(canonical, current, lineterm="", n=0)
             if line.startswith("+") and not line.startswith("+++")}
    result["diff_vs_canonical_parent"] = {"parent_source_sha256": sha256(PARENT / "train.py"),
                                          "removed_lines": sorted(removed), "added_lines": sorted(added)}
    result["checks"]["diff_is_exactly_packaging_edits"] = removed == EXPECTED_REMOVED and added == EXPECTED_ADDED
    result["checks"]["launch_command_matches_package"] = result["package_launch_command"] == LAUNCH
    completed = subprocess.run([sys.executable, "prepare.py", "check", "--train-py", str(source.relative_to(REPO)),
                                "--inference-py", str(inference.relative_to(REPO)), "--launch-command", LAUNCH],
                               cwd=REPO, capture_output=True, text=True)
    result["prepare_check"] = {"returncode": completed.returncode, "stdout": completed.stdout[-4000:],
                               "stderr_tail": completed.stderr[-1500:]}
    result["checks"]["prepare_check_passed"] = completed.returncode == 0
    result["status"] = "passed" if all(result["checks"].values()) else "failed"
    (RUN / "artifacts/local-checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], **result["checks"]}, indent=2))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
