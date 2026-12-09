"""Prepare a standalone run 42 submission with its measured launch defaults.

Usage: uv run --locked python autoresearch/runs/42-width1536-fast/support/prepare_submission.py ATTEMPT
The canonical measured source and previous attempt evidence remain unchanged.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


RUN = Path(__file__).resolve().parents[1]
REPO = RUN.parents[2]
COMMAND = "NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py"
CHANGES = (
    ("DEVICE_BATCH_SIZE = 32\n", "DEVICE_BATCH_SIZE = 16\n"),
    ("TOTAL_BATCH_SIZE = 2_097_152\n", "TOTAL_BATCH_SIZE = 1_048_576\n"),
    (
        "import torch\n",
        "# Measured run 42 launch settings, applied before the Neuron runtime imports.\n"
        'os.environ["TORCH_NEURONX_SEGMENT_ALLOCATOR_CONFIG"] = (\n'
        '    "kMaxSplitSizeBytes=536870912,kMaxNonSplitRoundingBytes=67108864"\n'
        ")\n"
        'os.environ["NEURON_CC_FLAGS"] = (\n'
        '    os.environ.get("NEURON_CC_FLAGS", "") + " --logical-nc-config=2"\n'
        ").strip()\n\n"
        "import torch\n",
    ),
)


def main() -> None:
    """Write a unique submission source snapshot and provenance receipt."""
    if len(sys.argv) != 2 or Path(sys.argv[1]).name != sys.argv[1]:
        raise SystemExit("Pass one plain attempt name")
    attempt = sys.argv[1]
    output = RUN / "out" / "full" / attempt
    receipt_path = RUN / "artifacts" / f"{attempt}.json"
    if receipt_path.exists():
        raise SystemExit(f"Submission receipt already exists: {receipt_path}")
    record = json.loads((RUN / "artifacts/probe-1800-02.json").read_text())
    source = (RUN / "train.py").read_bytes()
    inference = (RUN / "inference.py").read_bytes()
    assert hashlib.sha256(source).hexdigest() == record["source_sha256"]
    assert hashlib.sha256(inference).hexdigest() == record["inference_sha256"]
    text = source.decode()
    for old, new in CHANGES:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    compile(text, str(output / "train.py"), "exec")
    output.mkdir(parents=True, exist_ok=False)
    (output / "train.py").write_text(text)
    (output / "inference.py").write_bytes(inference)
    (RUN / "support/submission-launch-command.txt").write_text(COMMAND + "\n")
    receipt = {
        "run_id": RUN.name,
        "attempt_id": attempt,
        "status": "prepared",
        "parent_source_sha256": record["source_sha256"],
        "source_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "inference_sha256": record["inference_sha256"],
        "launch_command": COMMAND,
        "budget_seconds": 14400,
        "changes": "Only launch defaults: batch 16, 1048576 tokens, allocator and compiler LNC2 settings",
        "source": str((output / "train.py").relative_to(REPO)),
        "inference": str((output / "inference.py").relative_to(REPO)),
        "previous_submission": {
            "id": "sub-fd8ddbdc",
            "status": "FAILED",
            "error": "USER_TRAINING_CRASHED: Rank 58 exited with code -6 without a Python traceback: Signal 6 (SIGABRT) received by PID 3874171",
            "cause": "Unconfirmed; the portal exposes no earlier traceback or submitted launch configuration",
        },
    }
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(receipt_path)
    print(COMMAND)


if __name__ == "__main__":
    main()
