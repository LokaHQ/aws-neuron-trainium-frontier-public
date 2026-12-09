#!/usr/bin/env bash
# Optional profile capture, then a fresh 24-head-bwd-fused run (600s probe or 14400s full) with both pinned scorers.
# Usage: run_control.sh <attempt-id> [profile-attempt-id] [600|14400]
set -euo pipefail
attempt=${1:?attempt id}
profile_attempt=${2:-}
budget=${3:-600}
case "$budget" in
  600) stage=probe ;;
  14400) stage=full ;;
  *) echo "Unsupported research budget: $budget" >&2; exit 2 ;;
esac
run_root=autoresearch/runs/24-head-bwd-fused
run_out="$run_root/out/$stage/$attempt"
test ! -e "$run_out"
mountpoint -q /mnt/frontier-data
storage_root=/mnt/frontier-data/frontier-attempts/24-head-bwd-fused/$stage/$attempt
export TMPDIR=/mnt/frontier-data/frontier-tmp/24-head-bwd-fused/$attempt
test ! -e "$storage_root"
test ! -e "$TMPDIR"
mkdir -p "$(dirname "$run_out")" "$(dirname "$storage_root")" "$(dirname "$TMPDIR")"
mkdir -m 700 "$storage_root" "$TMPDIR"
ln -s "$storage_root" "$run_out"
cp "$run_root/support/run_control.sh" "$run_out/executed-control.sh"
source /home/ubuntu/workspace/native_venv/bin/activate
export PATH="/opt/aws/neuron/bin:$PATH"
cp -a "autoresearch/runs/00-baseline/out/probe/probe-600-01/runtime-deps" "$run_out/runtime-deps"
export PYTHONPATH="$PWD/$run_out/runtime-deps:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export NEURON_COMPETITION_R2_CACHE_DIR=/mnt/frontier-data/neuron_competition_r2
export NEURON_LOGICAL_NC_CONFIG=2
export NEURON_CC_FLAGS="${NEURON_CC_FLAGS:+$NEURON_CC_FLAGS }--logical-nc-config=2"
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
  sha256sum "$run_root/train.py" "$run_root/inference.py" prepare.py "$run_root/support/profiled_train.py"
  command -v python3 torchrun neuronx-cc
  python3 --version
  neuron-ls
  findmnt /mnt/frontier-data
  printf 'TMPDIR=%s\nOUTPUT_BACKING=%s\n' "$TMPDIR" "$storage_root"
  df -h . "$TMPDIR" "$run_out"
} > "$run_out/preflight.log" 2>&1
phase=data-verification
python3 "$run_root/support/verify_corpus.py" --output "$run_out/data-inventory.json" \
  > "$run_out/data-verification.log" 2>&1
phase=launch-guards
python3 - "$run_root" <<'GUARDS'
import hashlib, json, sys
from pathlib import Path
root = Path(sys.argv[1])
plan = json.loads((root / 'artifacts/experiment-plan.json').read_text())
for name, key in [('train.py', 'source_sha256'), ('inference.py', 'inference_sha256')]:
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == plan[key]
assert hashlib.sha256(Path('prepare.py').read_bytes()).hexdigest() == plan['prepare_sha256']
active = []
for proc in Path('/proc').glob('[0-9]*'):
    try:
        args = (proc / 'cmdline').read_bytes().split(b'\0')
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        continue
    if args and (b'python' in Path(args[0].decode(errors='replace')).name.encode() or b'torchrun' in args[0]):
        if any(arg.endswith(b'/train.py') or arg.endswith(b'/profiled_train.py') or arg == b'core_eval.score' for arg in args):
            active.append(proc.name)
assert not active, f'Accelerator training/scoring already active: {active}'
GUARDS
if [ -n "$profile_attempt" ]; then
  phase=profile
  profile_out="$run_root/out/profile/$profile_attempt"
  profile_root=/mnt/frontier-data/frontier-attempts/24-head-bwd-fused/profile/$profile_attempt
  test ! -e "$profile_out"
  test ! -e "$profile_root"
  mkdir -p "$(dirname "$profile_out")" "$(dirname "$profile_root")"
  mkdir -m 700 "$profile_root"
  ln -s "$profile_root" "$profile_out"
  # Separate unscored capture: 40 updates, ranks 0,13,31,47,63 runtime-profiled (rank 0 also device) at boundaries 21-22.
  PROFILE_LOADER=1 PROFILE_OUT="$PWD/$profile_out" PROFILE_RANKS=0,13,31,47,63 PROFILE_DEVICE_RANKS=0 PROFILE_SKIP=20 PROFILE_ACTIVE=2 \
  NEURON_COMPETITION_R2_STEP_LOG="$PWD/$profile_out/steps.log" \
  timeout --signal=TERM --kill-after=60s 1500s \
    torchrun --standalone --nproc_per_node=64 "$run_root/support/profiled_train.py" "$run_root/train.py" \
    --device-type neuron --expected-world-size 64 --device-batch-size 16 \
    --global-batch-tokens 1048576 --max-train-seconds "$budget" --num-steps 40 \
    --no-eval-public --out-dir "$profile_out" \
    > "$profile_out/train.log" 2>&1 || echo "profile capture failed: $?" >> "$run_out/preflight.log"
  rm -f "$profile_out/final.pt"
fi
phase=training
export NEURON_COMPETITION_R2_STEP_LOG="$PWD/$run_out/steps.log"
date -u +%Y-%m-%dT%H:%M:%SZ > "$run_out/training-started.txt"
/usr/bin/time -v timeout --signal=TERM --kill-after=60s "$((budget + 3600))s" \
  torchrun --standalone --nproc_per_node=64 "$run_root/train.py" \
  --device-type neuron --expected-world-size 64 --device-batch-size 16 \
  --global-batch-tokens 1048576 --max-train-seconds "$budget" --num-steps 1000000 \
  --no-eval-public --out-dir "$run_out" \
  > "$run_out/train.log" 2>&1
date -u +%Y-%m-%dT%H:%M:%SZ > "$run_out/training-finished.txt"
phase=public-bpb
/usr/bin/time -v timeout --signal=TERM --kill-after=60s 25m \
  python3 prepare.py eval-public --device neuron \
  --train-py "$run_root/train.py" --checkpoint "$run_out/final.pt" \
  --batch-size 1 --seq-len 1024 --eval-tokens 2097152 --timeout-seconds 1200 \
  > "$run_out/eval-public.log" 2>&1
phase=core
bash "$run_root/support/evaluate_core.sh" "$run_out" > "$run_out/core-driver.log" 2>&1
phase=complete
