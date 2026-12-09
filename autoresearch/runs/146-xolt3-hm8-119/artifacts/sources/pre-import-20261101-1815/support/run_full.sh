#!/usr/bin/env bash
# 146-xolt3-hm8-119 14,400 s run (the collaborator’s explicit order of 2026-10-28 ~18:30Z: the best configuration of the overnight probe,
# launched by hand after its go/no-go; refuses to start without /mnt/frontier-data/the collaborator-queue/ORDER-119-FULL). Same command,
# guards and scorers as run_probe.sh, at budget 14400 under out/full/. The original probe header follows.
# 146-xolt3-hm8-119 1,800 s probe: run 103's source with whole-pool document selection by one AutoData recipe (R119_MASK,
# one uint8 per document of shards 00000-06499, built at budget 31,000,000 documents with recipe seed 42 on the feature bank
# truncated to those shards); 64 LNC2 ranks, device batch 16, 1,048,576-token updates, seed 42, all 6,500 permitted shards
# verified, then both pinned scorers. Matched control: 114 probe-1800-ctl-01 (run 103's selection, same budget).
# Adapted from run 114's run_control.sh (paths, coordination label and the mask only).
# Usage: run_full.sh LABEL MASK.npy|none [NN]   (attempt full-14400-LABEL-NN; NN defaults to 01, must be unused)
set -euo pipefail
label=${1:?recipe label}
mask=${2:?mask path}
attempt_no=${3:-01}
budget=14400
test -f /mnt/frontier-data/the collaborator-queue/ORDER-119-FULL || { echo "no ORDER-119-FULL: a four-hour run needs the explicit order" >&2; exit 2; }
[[ "$label" =~ ^[a-z0-9_]+$ ]] || { echo "bad label: $label" >&2; exit 2; }
[ "$mask" = none ] || test -f "$mask"   # none: no selection mask (the submission configuration)
attempt=full-14400-${label//_/-}-$attempt_no
run_id=146-xolt3-hm8-119
run_root=autoresearch/runs/$run_id
run_out="$run_root/out/full/$attempt"
coord=/tmp/frontier-collaborator-coordination.txt
test ! -e "$run_out"
mountpoint -q /mnt/frontier-data
storage_root=/mnt/frontier-data/frontier-attempts/$run_id/full/$attempt
export TMPDIR=/mnt/frontier-data/frontier-tmp/$run_id/$attempt
test ! -L "$run_out"
test ! -e "$storage_root"
test ! -e "$TMPDIR"
export HOSTMEM_SHM_ROOT=/dev/shm/frontier-$run_id-$attempt
test ! -e "$HOSTMEM_SHM_ROOT"
mkdir -p "$(dirname "$run_out")" "$(dirname "$storage_root")" "$(dirname "$TMPDIR")"
mkdir -m 700 "$storage_root" "$TMPDIR"
ln -s "$storage_root" "$run_out"
cp "$run_root/support/run_full.sh" "$run_out/executed-control.sh"
source /home/ubuntu/workspace/native_venv/bin/activate
export PATH="/opt/aws/neuron/bin:$PATH"
cp -a "autoresearch/runs/00-baseline/out/probe/probe-600-01/runtime-deps" "$run_out/runtime-deps"
export PYTHONPATH="$PWD/$run_out/runtime-deps:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export NEURON_COMPETITION_R2_CACHE_DIR=/mnt/frontier-data/neuron_competition_r2
export NEURON_LOGICAL_NC_CONFIG=2
export NEURON_CC_FLAGS="${NEURON_CC_FLAGS:+$NEURON_CC_FLAGS }--logical-nc-config=2"
export NEURON_COMPETITION_R2_STEP_LOG="$PWD/$run_out/steps.log"
export TORCH_NEURONX_SEGMENT_ALLOCATOR_CONFIG="kMaxSplitSizeBytes=536870912,kMaxNonSplitRoundingBytes=67108864"
if [ "$mask" = none ]; then export R119_MASK=""; else export R119_MASK="$mask"; fi
phase=preflight
claimed=0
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
  if [ "$claimed" = 1 ]; then
    echo "=== $(date -u +%FT%TZ) Claude (the collaborator session): 119 $attempt finished rc=$result phase=$phase; device idle ===" >> "$coord"
  fi
  exit "$result"
}
trap finish EXIT
{
  date -u +%Y-%m-%dT%H:%M:%SZ
  git rev-parse HEAD
  sha256sum "$run_root/train.py" "$run_root/inference.py" prepare.py; [ "$mask" = none ] || sha256sum "$mask"
  printf 'R119_MASK=%s\n' "$mask"
  command -v python3 torchrun neuronx-cc
  neuron-ls
  findmnt /mnt/frontier-data
  df -h . "$TMPDIR" "$run_out" /dev/shm
  printf 'HOSTMEM_SHM_ROOT=%s\n' "$HOSTMEM_SHM_ROOT"
} > "$run_out/preflight.log" 2>&1
phase=data-verification
python3 "$run_root/support/verify_corpus.py" --output "$run_out/data-inventory.json" \
  > "$run_out/data-verification.log" 2>&1
phase=launch-guards
if fuser -s /dev/neuron* 2>/dev/null; then echo "Neuron devices in use" >&2; fuser -v /dev/neuron* >&2 || true; exit 3; fi
if ps -eo args | grep -E '(/train[^ ]*\.py|profile_wrapper\.py|core_eval\.score|prepare\.py eval-public)' | grep -vq grep; then
  echo "Accelerator training/scoring already active" >&2; exit 3
fi
if env | grep -q '^R9[0-9]_'; then echo "R9x_* probe switches are set; probes use run 103's defaults" >&2; exit 2; fi
test "$(df --output=avail -B1G /dev/shm | tail -1 | tr -d ' ')" -ge 800
test "$(df --output=avail -B1G /mnt/frontier-data | tail -1 | tr -d ' ')" -ge 150
mkdir -m 700 "$HOSTMEM_SHM_ROOT"
phase=training
claimed=1
echo "=== $(date -u +%FT%TZ) Claude (the collaborator session): 119 $attempt started (14400 s FOUR-HOUR, run 103 source + layouts $label, 64 ranks); device busy until both scorers finish ===" >> "$coord"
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
rm -rf -- "$TMPDIR"/nki_*
phase=complete
