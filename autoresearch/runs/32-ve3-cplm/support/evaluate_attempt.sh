#!/usr/bin/env bash
# Evaluation-only attempt: re-score an existing 32-ve3-cplm checkpoint (public BPB, then CORE) with the
# current train.py/inference.py. No training; the checkpoint is linked, never copied or modified.
# Usage: evaluate_attempt.sh <evaluation-id> <training-attempt-id>
set -euo pipefail
eval_id=${1:?evaluation id}
train_attempt=${2:?training attempt id}
run_root=autoresearch/runs/32-ve3-cplm
src_out="$run_root/out/probe/$train_attempt"
run_out="$run_root/out/probe/$eval_id"
test -f "$src_out/final.pt"
test ! -e "$run_out"
mountpoint -q /mnt/frontier-data
storage_root=/mnt/frontier-data/frontier-attempts/32-ve3-cplm/probe/$eval_id
export TMPDIR=/mnt/frontier-data/frontier-tmp/32-ve3-cplm/$eval_id
test ! -e "$storage_root"
test ! -e "$TMPDIR"
mkdir -p "$(dirname "$storage_root")" "$(dirname "$TMPDIR")"
mkdir -m 700 "$storage_root" "$TMPDIR"
ln -s "$storage_root" "$run_out"
cp "$run_root/support/evaluate_attempt.sh" "$run_out/executed-control.sh"
ln -s "$(readlink -f "$src_out/final.pt")" "$run_out/final.pt"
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
  sha256sum "$run_root/train.py" "$run_root/inference.py" prepare.py "$src_out/final.pt"
  printf 'EVALUATION_ONLY=%s TRAINING_ATTEMPT=%s\n' "$eval_id" "$train_attempt"
} > "$run_out/preflight.log" 2>&1
phase=launch-guards
python3 - "$run_root" "$eval_id" "$src_out/final.pt" <<'GUARDS'
import hashlib, json, sys
from pathlib import Path
root, eval_id, ckpt = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
plan = json.loads((root / 'artifacts/experiment-plan.json').read_text())
ev = plan['evaluation_attempts'][eval_id]
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(root / 'train.py') == ev['evaluation_source_sha256']
assert sha(root / 'inference.py') == ev['inference_sha256']
assert sha(Path('prepare.py')) == plan['prepare_sha256']
assert sha(ckpt) == ev['checkpoint_sha256']
active = []
for proc in Path('/proc').glob('[0-9]*'):
    try:
        args = (proc / 'cmdline').read_bytes().split(b'\0')
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        continue
    if args and (b'python' in Path(args[0].decode(errors='replace')).name.encode() or b'torchrun' in args[0]):
        if any(arg.endswith(b'/train.py') or arg.endswith(b'/flag_bisect.py') or arg == b'core_eval.score'
               for arg in args) or (b'prepare.py' in args and b'eval-public' in args):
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
phase=complete
