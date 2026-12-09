#!/usr/bin/env bash
# Evaluation-only attempt for 57-inference-precision: scores 46-hostmem-rows67m full-14400-01/final.pt (read-only symlink) with this
# run's train.py/inference.py under one EVAL_PRECISION variant: public BPB, then full CORE. No training, no new checkpoint.
# Usage: run_eval.sh <bf16|head32|fp32> <attempt-id>     e.g. run_eval.sh head32 eval-head32-01
set -euo pipefail
variant=${1:?variant}; attempt=${2:?attempt id}
case "$variant" in bf16|head32|fp32) ;; *) echo "Unsupported variant: $variant" >&2; exit 2 ;; esac
run_root=autoresearch/runs/57-inference-precision
ckpt=/mnt/frontier-data/frontier-attempts/46-hostmem-rows67m/full/full-14400-01/final.pt
run_out="$run_root/out/eval/$attempt"
test -f "$ckpt"
test ! -e "$run_out"
mountpoint -q /mnt/frontier-data
storage_root=/mnt/frontier-data/frontier-attempts/57-inference-precision/eval/$attempt
export TMPDIR=/mnt/frontier-data/frontier-tmp/57-inference-precision/$attempt
test ! -e "$storage_root"; test ! -e "$TMPDIR"
mkdir -p "$(dirname "$run_out")" "$(dirname "$storage_root")" "$(dirname "$TMPDIR")"
mkdir -m 700 "$storage_root" "$TMPDIR"
ln -s "$storage_root" "$run_out"
ln -s "$ckpt" "$run_out/final.pt"
cp "$run_root/support/run_eval.sh" "$run_out/executed-control.sh"
source /home/ubuntu/workspace/native_venv/bin/activate
export PATH="/opt/aws/neuron/bin:$PATH"
cp -a "autoresearch/runs/00-baseline/out/probe/probe-600-01/runtime-deps" "$run_out/runtime-deps"
export PYTHONPATH="$PWD/$run_out/runtime-deps:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export NEURON_COMPETITION_R2_CACHE_DIR=/mnt/frontier-data/neuron_competition_r2
export NEURON_LOGICAL_NC_CONFIG=2
export NEURON_CC_FLAGS="${NEURON_CC_FLAGS:+$NEURON_CC_FLAGS }--logical-nc-config=2"
export TRAIN_EVAL_PRECISION="$variant"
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
  sha256sum "$run_root/train.py" "$run_root/inference.py" prepare.py "$ckpt"
  printf 'TRAIN_EVAL_PRECISION=%s\nCHECKPOINT=%s\n' "$variant" "$ckpt"
  neuron-ls
  df -h . /dev/shm
} > "$run_out/preflight.log" 2>&1
phase=launch-guards
python3 - "$run_root" <<'GUARDS'
import hashlib, json, sys
from datetime import datetime, timezone
from pathlib import Path
root = Path(sys.argv[1])
plan = json.loads((root / 'artifacts/experiment-plan.json').read_text())
assert datetime.now(timezone.utc) < datetime.fromisoformat(plan['latest_launch_utc'].replace('Z', '+00:00'))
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
        if any(arg.endswith(b'/train.py') or arg.endswith(b'/profiled_train.py') or arg == b'core_eval.score' for arg in args) or (b'prepare.py' in args and b'eval-public' in args):
            active.append(proc.name)
assert not active, f'Accelerator training/scoring already active: {active}'
GUARDS
phase=public-bpb
/usr/bin/time -v timeout --signal=TERM --kill-after=60s 25m \
  python3 prepare.py eval-public --device neuron \
  --train-py "$run_root/train.py" --checkpoint "$run_out/final.pt" \
  --batch-size 1 --seq-len 1024 --eval-tokens 2097152 --timeout-seconds 1200 \
  > "$run_out/eval-public.log" 2>&1
phase=core
bash "$run_root/support/evaluate_core.sh" "$run_out" > "$run_out/core-driver.log" 2>&1
phase=scratch-cleanup
rm -rf -- "$TMPDIR"/nki_* || true
phase=complete
