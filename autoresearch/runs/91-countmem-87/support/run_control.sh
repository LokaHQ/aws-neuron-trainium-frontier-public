#!/usr/bin/env bash
# Fresh 91-countmem-87 attempt: run 87c (87-hostmem-out: run 82 plus gated host memory in every block's values) with run
# 81's <= 1 GiB count memory merged in (train.py hash in the plan), 64 LNC2 ranks, device batch 16, 1,048,576-token
# updates, seed 42, all 6,500 permitted shards, host memory and count scratch on, then both pinned scorers whenever a
# checkpoint exists; no shared installs. Host tables and count scratch (~564 GB peak) live under $HOSTMEM_SHM_ROOT in
# /dev/shm; this script removes that directory after training and on any exit, and the run's NKI compile scratch
# ($TMPDIR/nki_*) at the end. It posts started/finished lines to the shared coordination file (wait_and_launch.sh posts
# the CLAIM). Adapted from 87-hostmem-out/support/run_control.sh (same launch) in 85-orders-5gram's style (workspace
# validation preflight, launch guards).
# Usage: [NUM_STEPS=N] run_control.sh [1800|14400] [NN]
#   Attempt probe-1800-NN or full-14400-NN; NN defaults to 01 and must be unused (every attempt keeps its own identity,
#   an interrupted one is never overwritten). NUM_STEPS (1800 s probe only, and equal to the plan's probe.num_steps)
#   bounds the probe by updates: --num-steps N --max-train-seconds 1800. Such a probe ends before the late-EMA window,
#   so after the drain and the count compaction the trainer refuses to finalize ("No tail EMA samples") by design; that
#   exit, after exactly N updates and with no final.pt, completes the probe without scorers (phase
#   complete-no-checkpoint). A checkpoint that does exist is always scored by both pinned scorers.
#   The 14400 s run is refused until the plan names its own source (full_run.source_sha256, set by the reserve rule).
set -euo pipefail
budget=${1:-14400}
attempt_no=${2:-01}
num_steps=${NUM_STEPS:-}
[[ "$attempt_no" =~ ^[0-9][0-9]$ ]] || { echo "attempt number must be two digits: $attempt_no" >&2; exit 2; }
case "$budget" in
  1800) stage=probe; attempt=probe-1800-$attempt_no ;;
  14400) stage=full; attempt=full-14400-$attempt_no ;;
  *) echo "Unsupported budget: $budget" >&2; exit 2 ;;
esac
if [ -n "$num_steps" ]; then
  [[ "$num_steps" =~ ^[1-9][0-9]*$ ]] || { echo "NUM_STEPS must be a positive integer: $num_steps" >&2; exit 2; }
  [ "$budget" = 1800 ] || { echo "NUM_STEPS bounds the 1800 s probe only; the full run uses its whole budget" >&2; exit 2; }
fi
trainer_steps=${num_steps:-1000000}
run_id=91-countmem-87
run_root=autoresearch/runs/$run_id
run_out="$run_root/out/$stage/$attempt"
coord=/tmp/frontier-collaborator-coordination.txt
test ! -e "$run_out"
mountpoint -q /mnt/frontier-data
storage_root=/mnt/frontier-data/frontier-attempts/$run_id/$stage/$attempt
export TMPDIR=/mnt/frontier-data/frontier-tmp/$run_id/$attempt
test ! -L "$run_out"
test ! -e "$storage_root"
test ! -e "$TMPDIR"
export HOSTMEM_SHM_ROOT=/dev/shm/frontier-$run_id-$attempt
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
# The same allocator and compiler values as the run 75 package and every run 82/87 probe on this host (train.py also
# sets them itself before the Neuron imports).
export TORCH_NEURONX_SEGMENT_ALLOCATOR_CONFIG="kMaxSplitSizeBytes=536870912,kMaxNonSplitRoundingBytes=67108864"
src8=$(sha256sum "$run_root/train.py" | cut -c1-8)
phase=preflight
claimed=0
sampler_pid=
finish() {
  result=$?
  trap - EXIT
  if [ -n "$sampler_pid" ]; then kill "$sampler_pid" 2>/dev/null || true; fi
  rm -rf -- "$HOSTMEM_SHM_ROOT" || true
  python3 - "$run_out/status.json" "$phase" "$result" "$trainer_steps" <<'PY'
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({
    "phase": sys.argv[2], "exit_code": int(sys.argv[3]), "num_steps": int(sys.argv[4]),
    "finished_at_utc": datetime.now(timezone.utc).isoformat(),
}, indent=2) + "\n")
PY
  if [ "$claimed" = 1 ]; then
    echo "=== $(date -u +%FT%TZ) Claude (the collaborator session): 91 $attempt finished rc=$result phase=$phase; device idle ===" >> "$coord"
  else
    echo "=== $(date -u +%FT%TZ) Claude (the collaborator session): 91 $attempt not started (stopped in phase $phase, rc=$result); device untouched ===" >> "$coord"
  fi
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
  printf 'HOSTMEM_SHM_ROOT=%s\nBUDGET=%s\nNUM_STEPS=%s\n' "$HOSTMEM_SHM_ROOT" "$budget" "$trainer_steps"
} > "$run_out/preflight.log" 2>&1
# Graph refresh and workspace validation; tolerates only sibling run folders without a ledger row (see the script).
python3 "$run_root/support/validate_workspace.py" "$run_out/preflight-validation.json" "$run_id" >> "$run_out/preflight.log" 2>&1
phase=data-verification
python3 "$run_root/support/verify_corpus.py" --output "$run_out/data-inventory.json" \
  > "$run_out/data-verification.log" 2>&1
phase=launch-guards
# Device-level guard: no process may hold any Neuron device (covers one-core kernel checks and profiles too).
if fuser -s /dev/neuron* 2>/dev/null; then echo "Neuron devices in use" >&2; fuser -v /dev/neuron* >&2 || true; exit 3; fi
python3 - "$run_root" "$budget" "$num_steps" <<'GUARDS'
import hashlib, json, sys
from datetime import datetime, timezone
from pathlib import Path
root, budget, num_steps = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
plan = json.loads((root / 'artifacts/experiment-plan.json').read_text())
latest = datetime.fromisoformat(plan['latest_launch_utc'].replace('Z', '+00:00'))
assert datetime.now(timezone.utc) < latest, 'Reserve time for training, scoring and export before the instance ends'
for name, key in [('train.py', 'source_sha256'), ('inference.py', 'inference_sha256')]:
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == plan[key]
assert hashlib.sha256(Path('prepare.py').read_bytes()).hexdigest() == plan['prepare_sha256']
checks = json.loads((root / 'artifacts/local-checks.json').read_text())
assert checks['status'] == 'passed' and checks['source_sha256'] == plan['source_sha256']
if budget == 14400:
    assert plan['full_run'].get('source_sha256') == plan['source_sha256'], \
        'The four-hour run needs its own predeclared source (reserve rule); this source is the gate probe\'s'
else:
    assert plan['probe']['source_sha256'] == plan['source_sha256'], 'The plan does not declare this source for the probe'
    assert num_steps and int(num_steps) == plan['probe']['num_steps'], 'The probe is step-bounded at the plan\'s num_steps'
active = []
for proc in Path('/proc').glob('[0-9]*'):
    try:
        args = (proc / 'cmdline').read_bytes().split(b'\0')
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        continue
    if args and (b'python' in Path(args[0].decode(errors='replace')).name.encode() or b'torchrun' in args[0]):
        if any(arg.endswith(b'/train.py') or arg.endswith(b'/profiled_train.py') or arg.endswith(b'/profile_wrapper.py')
               or arg.endswith(b'/flag_bisect.py') or arg == b'core_eval.score' for arg in args) or (b'prepare.py' in args and b'eval-public' in args):
            active.append(proc.name)
assert not active, f'Accelerator training/scoring already active: {active}'
GUARDS
phase=shm-check
# Peak /dev/shm ~564 GB: hashed host tables and shadow 343.6, count scratch 206.2 (3 orders x 17.18B int32 slots),
# count-head rows <= 6.4, exchange buffers 5.0, compaction files <= 3. A full tmpfs raises SIGBUS on every rank.
test "$(df --output=avail -B1G /dev/shm | tail -1 | tr -d ' ')" -ge 620
mkdir -m 700 "$HOSTMEM_SHM_ROOT"
# Passive /dev/shm record for the plan's resource gate: whole-tmpfs use and this attempt's own pages every 30 s.
(
  set +e
  while :; do
    printf '%s used_gb=%s avail_gb=%s attempt_gb=%s\n' "$(date -u +%FT%TZ)" \
      "$(df --output=used -B1G /dev/shm | tail -1 | tr -d ' ')" "$(df --output=avail -B1G /dev/shm | tail -1 | tr -d ' ')" \
      "$(du -s -B1G "$HOSTMEM_SHM_ROOT" 2>/dev/null | cut -f1)"
    sleep 30
  done
) > "$run_out/shm-usage.log" 2>&1 &
sampler_pid=$!
phase=training
claimed=1
echo "=== $(date -u +%FT%TZ) Claude (the collaborator session): 91 $attempt started (budget $budget s, $([ -n "$num_steps" ] && echo "$num_steps updates" || echo "full schedule"), source train.py $src8, 64 ranks); device busy ===" >> "$coord"
date -u +%Y-%m-%dT%H:%M:%SZ > "$run_out/training-started.txt"
set +e
/usr/bin/time -v timeout --signal=TERM --kill-after=60s "$((budget + 3600))s" \
  torchrun --standalone --nproc_per_node=64 "$run_root/train.py" \
  --device-type neuron --expected-world-size 64 --device-batch-size 16 \
  --global-batch-tokens 1048576 --max-train-seconds "$budget" --num-steps "$trainer_steps" \
  --no-eval-public --out-dir "$run_out" \
  > "$run_out/train.log" 2>&1
train_rc=$?
set -e
date -u +%Y-%m-%dT%H:%M:%SZ > "$run_out/training-finished.txt"
kill "$sampler_pid" 2>/dev/null || true
sampler_pid=
rm -rf -- "$HOSTMEM_SHM_ROOT"
if [ "$train_rc" != 0 ]; then
  # Only a step-bounded probe may end this way: all N updates recorded, the expected finalize refusal, no checkpoint.
  if [ -n "$num_steps" ] && [ ! -e "$run_out/final.pt" ] \
      && grep -q "No tail EMA samples; refuse an unaveraged result" "$run_out/train.log" \
      && [ "$(tail -n 1 "$run_out/steps.log" 2>/dev/null)" = "$((num_steps - 1))" ]; then
    echo "expected end of a step-bounded probe: $num_steps updates recorded, finalize refused before the late-EMA window" \
      "(rc=$train_rc); no checkpoint, so no scorer is owed" > "$run_out/expected-exit.txt"
  else
    exit "$train_rc"
  fi
fi
if [ -e "$run_out/final.pt" ]; then
  phase=public-bpb
  /usr/bin/time -v timeout --signal=TERM --kill-after=60s 25m \
    python3 prepare.py eval-public --device neuron \
    --train-py "$run_root/train.py" --checkpoint "$run_out/final.pt" \
    --batch-size 1 --seq-len 1024 --eval-tokens 2097152 --timeout-seconds 1200 \
    > "$run_out/eval-public.log" 2>&1
  phase=core
  bash "$run_root/support/evaluate_core.sh" "$run_out" > "$run_out/core-driver.log" 2>&1
  final_phase=complete
else
  test -e "$run_out/expected-exit.txt"
  final_phase=complete-no-checkpoint
fi
phase=scratch-cleanup
# Each run leaves ~19 GB of NKI kernel-compile scratch in its TMPDIR; it is never reused.
rm -rf -- "$TMPDIR"/nki_*
phase=$final_phase
