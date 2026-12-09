#!/usr/bin/env bash
# 28-depth16-batch32 on the complete permitted corpus; no shared installs.
# Usage: run_control.sh precheck <capture-id> <device-batch>   unscored 21-update capture, no checkpoint
#        run_control.sh probe <attempt-id> <device-batch>      fresh 1800s probe, then both pinned scorers
#        run_control.sh full <attempt-id> <device-batch>       fresh 14400s run, then both pinned scorers
# The global batch is fixed at 2,097,152 tokens; a device batch of 16 means two accumulation steps.
set -euo pipefail
mode=${1:?precheck or full}
attempt=${2:?attempt id}
device_batch=${3:?device batch (32 or 16)}
case "$device_batch" in 32|16) ;; *) echo "Unsupported device batch: $device_batch" >&2; exit 2 ;; esac
case "$mode" in
  precheck) stage=precheck; budget=1800; steps=21 ;;
  probe) stage=probe; budget=1800; steps=1000000 ;;
  full) stage=full; budget=14400; steps=1000000 ;;
  *) echo "Unsupported mode: $mode" >&2; exit 2 ;;
esac
global_tokens=2097152
run_root=autoresearch/runs/28-depth16-batch32
run_out="$run_root/out/$stage/$attempt"
test ! -e "$run_out"
mountpoint -q /mnt/frontier-data
storage_root=/mnt/frontier-data/frontier-attempts/28-depth16-batch32/$stage/$attempt
export TMPDIR=/mnt/frontier-data/frontier-tmp/28-depth16-batch32/$attempt
test ! -L "$run_out"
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
  findmnt /mnt/frontier-data
  printf 'MODE=%s DEVICE_BATCH=%s GLOBAL_TOKENS=%s\n' "$mode" "$device_batch" "$global_tokens"
  printf 'TMPDIR=%s\nOUTPUT_BACKING=%s\n' "$TMPDIR" "$storage_root"
  df -h . "$TMPDIR" "$run_out"
} > "$run_out/preflight.log" 2>&1
phase=data-verification
python3 "$run_root/support/verify_corpus.py" --output "$run_out/data-inventory.json" \
  > "$run_out/data-verification.log" 2>&1
phase=launch-guards
python3 - "$run_root" <<'GUARDS'
import hashlib, json, sys
from datetime import datetime, timezone
from pathlib import Path
root = Path(sys.argv[1])
plan = json.loads((root / 'artifacts/experiment-plan.json').read_text())
latest = datetime.fromisoformat(plan['latest_launch_utc'].replace('Z', '+00:00'))
assert datetime.now(timezone.utc) < latest, 'Reserve time for training, scoring and export before the instance ends'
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
        if any(arg.endswith(b'/train.py') or arg.endswith(b'/profiled_train.py') or arg.endswith(b'/flag_bisect.py')
               or arg == b'core_eval.score' for arg in args) or (b'prepare.py' in args and b'eval-public' in args):
            active.append(proc.name)
assert not active, f'Accelerator training/scoring already active: {active}'
GUARDS
trainer_args=(--device-type neuron --expected-world-size 64 --device-batch-size "$device_batch"
  --global-batch-tokens "$global_tokens" --max-train-seconds "$budget" --num-steps "$steps"
  --no-eval-public --out-dir "$run_out")
if [ "$mode" = precheck ]; then
  phase=precheck
  # Device memory: one neuron-monitor sample per 20 s while the capture runs.
  ( while sleep 20; do timeout 8 neuron-monitor 2>/dev/null | head -1; done ) > "$run_out/neuron-monitor.jsonl" &
  monitor=$!
  status=0
  timeout --signal=TERM --kill-after=60s 3600s \
    torchrun --standalone --nproc_per_node=64 "$run_root/support/flag_bisect.py" "$run_root/train.py" -- \
    "${trainer_args[@]}" > "$run_out/train.log" 2>&1 || status=$?
  kill "$monitor" 2>/dev/null || true
  echo "capture exit $status" >> "$run_out/preflight.log"
  phase=complete
  exit 0
fi
phase=training
date -u +%Y-%m-%dT%H:%M:%SZ > "$run_out/training-started.txt"
/usr/bin/time -v timeout --signal=TERM --kill-after=60s "$((budget + 3600))s" \
  torchrun --standalone --nproc_per_node=64 "$run_root/train.py" "${trainer_args[@]}" \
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
