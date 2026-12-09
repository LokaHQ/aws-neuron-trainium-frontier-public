#!/usr/bin/env bash
# Fresh 71-length-strict run (42's 19 x 1536 model, device batch 16, plus 40's host memory with 2**26 rows per head) on the
# complete permitted corpus, then both pinned scorers; no shared installs.
# The host-memory tables (~344 GB) live under $HOSTMEM_SHM_ROOT in /dev/shm; this script removes that directory
# after training and on any exit, and the run's NKI compile scratch ($TMPDIR/nki_*) after both scorers.
# Usage: run_control.sh [1800|14400] [attempt]   (1800: probe-1800-01; 14400: full-14400-01, only by explicit user order;
# a later attempt id such as full-14400-02 keeps an earlier failed attempt's evidence untouched)
set -euo pipefail
budget=${1:-1800}
case "$budget" in
  1800) stage=probe; attempt=probe-1800-01 ;;
  14400) stage=full; attempt=${2:-full-14400-01} ;;
  *) echo "Unsupported budget: $budget" >&2; exit 2 ;;
esac
run_root=autoresearch/runs/71-length-strict
run_out="$run_root/out/$stage/$attempt"
test ! -e "$run_out"
mountpoint -q /mnt/frontier-data
storage_root=/mnt/frontier-data/frontier-attempts/71-length-strict/$stage/$attempt
export TMPDIR=/mnt/frontier-data/frontier-tmp/71-length-strict/$attempt
test ! -L "$run_out"
test ! -e "$storage_root"
test ! -e "$TMPDIR"
export HOSTMEM_SHM_ROOT=/dev/shm/frontier-71-length-strict-$attempt
test ! -e "$HOSTMEM_SHM_ROOT"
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
# 42's allocator setting: keep >512 MB free blocks unsplit so the 1 GiB head logits and the 1.8 GB Muon pack reuse their
# own blocks each step (at device batch 16 the default allocator fragmented HBM until a 1 GiB request failed; 42 profile
# capture-05). Allocation placement only; training arithmetic is unchanged.
export TORCH_NEURONX_SEGMENT_ALLOCATOR_CONFIG="kMaxSplitSizeBytes=536870912,kMaxNonSplitRoundingBytes=67108864"
phase=preflight
finish() {
  result=$?
  trap - EXIT
  rm -rf -- "$HOSTMEM_SHM_ROOT" || true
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
  printf 'TMPDIR=%s\nOUTPUT_BACKING=%s\n' "$TMPDIR" "$storage_root"
  df -h . "$TMPDIR" "$run_out" /dev/shm
  printf 'HOSTMEM_SHM_ROOT=%s\n' "$HOSTMEM_SHM_ROOT"
} > "$run_out/preflight.log" 2>&1
python3 autoresearch/runner.py graph >> "$run_out/preflight.log" 2>&1
python3 autoresearch/runner.py validate >> "$run_out/preflight.log" 2>&1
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
        if any(arg.endswith(b'/train.py') or arg.endswith(b'/profiled_train.py')
               or arg.endswith(b'/flag_bisect.py') or arg == b'core_eval.score' for arg in args) or (b'prepare.py' in args and b'eval-public' in args):
            active.append(proc.name)
assert not active, f'Accelerator training/scoring already active: {active}'
GUARDS
phase=shm-check
# Host memory needs ~350 GB of /dev/shm (8 x 67.1M x 64: fp32 masters with bf16 Adam moments 275 GB, bf16 copy 69 GB, exchange buffers).
test "$(df --output=avail -B1G /dev/shm | tail -1 | tr -d ' ')" -ge 500
mkdir -m 700 "$HOSTMEM_SHM_ROOT"
phase=training
date -u +%Y-%m-%dT%H:%M:%SZ > "$run_out/training-started.txt"
/usr/bin/time -v timeout --signal=TERM --kill-after=60s "$((budget + 3600))s" \
  torchrun --standalone --nproc_per_node=64 "$run_root/train.py" \
  --device-type neuron --expected-world-size 64 --device-batch-size 16 \
  --global-batch-tokens 1048576 --max-train-seconds "$budget" --num-steps 1000000 \
  --no-eval-public --out-dir "$run_out" \
  > "$run_out/train.log" 2>&1
date -u +%Y-%m-%dT%H:%M:%SZ > "$run_out/training-finished.txt"
rm -rf -- "$HOSTMEM_SHM_ROOT"
phase=public-bpb
/usr/bin/time -v timeout --signal=TERM --kill-after=60s 25m \
  python3 prepare.py eval-public --device neuron \
  --train-py "$run_root/train.py" --checkpoint "$run_out/final.pt" \
  --batch-size 1 --seq-len 1024 --eval-tokens 2097152 --timeout-seconds 1200 \
  > "$run_out/eval-public.log" 2>&1
phase=core
bash "$run_root/support/evaluate_core.sh" "$run_out" > "$run_out/core-driver.log" 2>&1
phase=scratch-cleanup
# Each run leaves ~19 GB of NKI kernel-compile scratch in its TMPDIR; it is never reused.
rm -rf -- "$TMPDIR"/nki_*
phase=complete
