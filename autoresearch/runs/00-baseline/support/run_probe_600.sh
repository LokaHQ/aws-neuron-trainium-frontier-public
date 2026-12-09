#!/usr/bin/env bash
# Run from the staged repository root in the supplied native environment.
set -euo pipefail
attempt=probe-600-01
run_root=autoresearch/runs/00-baseline
run_out="$run_root/out/probe/$attempt"
mkdir -p "$run_out"
source /home/ubuntu/workspace/native_venv/bin/activate
export PATH="/opt/aws/neuron/bin:$PATH"
export PYTHONPATH="$PWD/$run_out/runtime-deps:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export NEURON_LOGICAL_NC_CONFIG=2
export NEURON_CC_FLAGS="${NEURON_CC_FLAGS:+$NEURON_CC_FLAGS }--logical-nc-config=2"
export NEURON_COMPETITION_R2_STEP_LOG="$PWD/$run_out/steps.log"
phase=preflight
finish() {
  result=$?
  trap - EXIT
  python3 - "$run_out/status.json" "$phase" "$result" <<'PY'
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({
    "phase": sys.argv[2], "exit_code": int(sys.argv[3]),
    "finished_at_utc": datetime.now(timezone.utc).isoformat(),
}, indent=2) + "\n")
PY
  exit "$result"
}
trap finish EXIT
{
  date -u +%Y-%m-%dT%H:%M:%SZ
  git rev-parse HEAD
  git status --short
  sha256sum "$run_root/train.py" "$run_root/inference.py" prepare.py
  command -v python3 torchrun neuronx-cc
  python3 --version
  neuron-ls
  df -h .
} > "$run_out/preflight.log" 2>&1
python3 autoresearch/runner.py graph >> "$run_out/preflight.log" 2>&1
python3 autoresearch/runner.py validate >> "$run_out/preflight.log" 2>&1
phase=data-setup
/usr/bin/time -v timeout --signal=TERM --kill-after=60s 20m \
  python3 prepare.py setup --num-train-shards 8 --workers 8 \
  > "$run_out/setup.log" 2>&1
python3 - <<'PY' > "$run_out/data-inventory.json"
import hashlib
import json
from prepare import DATA_DIR, PUBLIC_VAL_SHARDS, _row_groups_for_split
inventory = []
for path in sorted(DATA_DIR.glob("shard_*.parquet")):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    inventory.append({"name": path.name, "bytes": path.stat().st_size, "sha256": h.hexdigest()})
groups = _row_groups_for_split("train", 0, 1)
assert len(groups) >= 64, f"Insufficient row groups for 64 ranks: {len(groups)}"
print(json.dumps({"cache": str(DATA_DIR), "train_row_groups": len(groups),
                  "public_validation_shards": PUBLIC_VAL_SHARDS, "files": inventory}, indent=2))
PY
phase=training
date -u +%Y-%m-%dT%H:%M:%SZ > "$run_out/training-started.txt"
/usr/bin/time -v timeout --signal=TERM --kill-after=60s 45m \
  torchrun --standalone --nproc_per_node=64 "$run_root/train.py" \
  --device-type neuron --expected-world-size 64 --device-batch-size 32 \
  --global-batch-tokens 2097152 --max-train-seconds 600 --num-steps 1000000 \
  --no-eval-public --out-dir "$run_out" \
  > "$run_out/train.log" 2>&1
date -u +%Y-%m-%dT%H:%M:%SZ > "$run_out/training-finished.txt"
phase=public-bpb
/usr/bin/time -v timeout --signal=TERM --kill-after=60s 25m \
  python3 prepare.py eval-public --device neuron \
  --train-py "$run_root/train.py" --checkpoint "$run_out/final.pt" \
  --batch-size 1 --seq-len 1024 --eval-tokens 2097152 --timeout-seconds 1200 \
  > "$run_out/eval-public.log" 2>&1
phase=complete
