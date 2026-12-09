#!/usr/bin/env bash
# Manual, single1800s probe only. Preparation/syntax checks never invoke this.
set -euo pipefail
[ "${1:-}" = --launch ] || { echo 'Manual launch only: run_probe.sh --launch 01; nothing started.' >&2; exit 2; }
number=${2:-01}
[[ "$number" =~ ^[0-9][0-9]$ ]] || { echo 'attempt must be two digits' >&2; exit 2; }
repo=/home/ubuntu/aws-neuron-trainium-frontier
cd "$repo"
run_id=158-layouts-only-157
root=autoresearch/runs/$run_id
source /home/ubuntu/frontier-env.sh
python3 "$root/support/verify_prepared.py"
export NEURON_LOGICAL_NC_CONFIG=2
export NEURON_CC_FLAGS="${NEURON_CC_FLAGS:+$NEURON_CC_FLAGS }--logical-nc-config=2"
export PYTHONPATH="$repo/autoresearch/runs/00-baseline/out/probe/probe-600-01/runtime-deps:$repo${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_NEURONX_SEGMENT_ALLOCATOR_CONFIG='kMaxSplitSizeBytes=536870912,kMaxNonSplitRoundingBytes=67108864'
source "$root/support/device_guard.sh"
why=$(device_free)
[ -z "$why" ] || { printf 'Device busy; nothing started:\n%s\n' "$why" >&2; exit 3; }
exec 9>>/mnt/frontier-data/frontier-tmp/148-agents/device.lock
flock -n 9 || { echo 'Shared device lock busy; no waiting or queue.' >&2; exit 3; }
mountpoint -q /mnt/frontier-data
test "$(df --output=avail -B1G /mnt/frontier-data | tail -1 | tr -d ' ')" -ge 250
test "$(df --output=avail -B1G /dev/shm | tail -1 | tr -d ' ')" -ge 800
test "$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)" -ge 1400
attempt=probe-1800-layouts-only-$number
out=$root/out/probe/$attempt
storage=/mnt/frontier-data/frontier-attempts/$run_id/probe/$attempt
test ! -e "$out"
test ! -e "$storage"
mkdir -p "$(dirname "$out")" "$(dirname "$storage")"
mkdir -m 700 "$storage"
ln -s "$storage" "$out"
export HOSTMEM_SHM_ROOT=/dev/shm/frontier-$run_id-$attempt
export TMPDIR=/dev/shm/frontier-tmp-$run_id-$attempt
test ! -e "$HOSTMEM_SHM_ROOT"
test ! -e "$TMPDIR"
mkdir -m 700 "$HOSTMEM_SHM_ROOT" "$TMPDIR"
export NEURON_COMPETITION_R2_STEP_LOG="$PWD/$out/steps.log"
train_sha=$(sha256sum "$root/train.py" | cut -d' ' -f1)
phase=preflight
claimed=0
finish() {
  result=$?
  trap - EXIT
  python3 - "$out/status.json" "$phase" "$result" "$train_sha" <<'PY'
import datetime,json,sys
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({'phase':sys.argv[2],'exit_code':int(sys.argv[3]),
 'train_sha256':sys.argv[4],'budget_seconds':1800,'local_handoff':'pending after actual completion',
 'finished_at':datetime.datetime.now(datetime.timezone.utc).isoformat()},indent=2)+'\n')
PY
  if [ "$claimed" = 1 ]; then
    printf '%s FINISH158 %s rc=%s phase=%s; no follow-on job\n' "$(date -u +%FT%TZ)" "$attempt" "$result" "$phase" >> /tmp/frontier-collaborator-coordination.txt
  fi
  exit "$result"
}
trap finish EXIT
trap 'exit 143' TERM INT HUP
mkdir "$out/source"
cp "$root/train.py" "$root/inference.py" "$out/source/"
cp "$root/support/run_probe.sh" "$out/executed-control.sh"
sha256sum "$out/source/train.py" "$out/source/inference.py" prepare.py core_eval/score.py core_eval/evaluator.py autoresearch/core-bundle.json > "$out/source-manifest.sha256"
python3 autoresearch/runs/00-baseline/support/verify_corpus.py --output "$out/data-inventory.json" > "$out/data-verification.log" 2>&1
why=$(device_free)
[ -z "$why" ] || { printf 'Device became busy; no model started:\n%s\n' "$why" >&2; exit 3; }
printf '%s DEVICE CLAIM158 %s;1800s,64ranks,LNC2,source=%s;single manual probe,no queue\n' "$(date -u +%FT%TZ)" "$attempt" "$train_sha" >> /tmp/frontier-collaborator-coordination.txt
claimed=1
phase=training
date -u +%FT%TZ > "$out/training-started.txt"
if /usr/bin/time -v timeout --signal=TERM --kill-after=60s 5400s \
  torchrun --standalone --nproc_per_node=64 "$out/source/train.py" \
  --device-type neuron --expected-world-size 64 --device-batch-size 16 \
  --global-batch-tokens 1048576 --max-train-seconds 1800 --num-steps 1000000 \
  --no-eval-public --out-dir "$out" > "$out/train.log" 2>&1; then training_result=0; else training_result=$?; fi
date -u +%FT%TZ > "$out/training-finished.txt"
test -f "$out/final.pt" || { phase=no-checkpoint; exit 1; }
wait_released() {
  local deadline=$((SECONDS+600)) reason
  while :; do
    reason=$(device_free)
    [ -z "$reason" ] && return 0
    [ "$SECONDS" -lt "$deadline" ] || { printf '%s\n' "$reason" >&2; return 3; }
    sleep 10
  done
}
phase=release-after-training
wait_released > "$out/release-after-training.log" 2>&1
phase=public-bpb
if /usr/bin/time -v timeout --signal=TERM --kill-after=60s 25m python3 prepare.py eval-public \
  --device neuron --train-py "$out/source/train.py" --checkpoint "$out/final.pt" \
  --batch-size 1 --seq-len 1024 --eval-tokens 2097152 --timeout-seconds 1200 \
  > "$out/eval-public.log" 2>&1; then bpb_result=0; else bpb_result=$?; fi
phase=release-after-bpb
wait_released > "$out/release-after-bpb.log" 2>&1
phase=core
if bash "$root/support/evaluate_core.sh" "$out" "$out/source/inference.py" > "$out/core-driver.log" 2>&1; then core_result=0; else core_result=$?; fi
phase=release-after-core
wait_released > "$out/release-after-core.log" 2>&1
phase=checksum
sha256sum "$out/final.pt" > "$out/final-pt-sha256.txt"
phase=result-validation
python3 "$root/support/check_result.py" "$out"
[ "$training_result" = 0 ] && [ "$bpb_result" = 0 ] && [ "$core_result" = 0 ] || exit 1
phase=complete
# Preserve owned scratch and outputs for explicit inspection/export/cleanup.
