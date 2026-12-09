#!/usr/bin/env bash
# Run 61 attempts on the full 64-rank LNC2 allocation: 300 s probe diagnostics (the collaborator’s order, no checkpoint) or the
# fresh 14400 s run with both pinned scorers. No shared installations or cache wipes.
set -euo pipefail
budget=${1:?Use 300 or 14400}
attempt=${2:?Use a new canonical attempt identity}
case "$budget" in
  300) stage=probe ;;
  14400) stage=full ;;
  *) echo 'Unsupported budget' >&2; exit 2 ;;
esac
[[ "$attempt" =~ ^[a-z0-9-]+$ ]]
run_root=autoresearch/runs/61-depth-grow-fast
run_out="$run_root/out/$stage/$attempt"
storage_root="/mnt/frontier-data/frontier-attempts/61-depth-grow-fast/$stage/$attempt"
export TMPDIR="/mnt/frontier-data/frontier-tmp/61-depth-grow-fast/$attempt"
export HOSTMEM_SHM_ROOT="/dev/shm/frontier-61-depth-grow-fast-$attempt"
test ! -e "$run_out"
test ! -e "$storage_root"
test ! -e "$TMPDIR"
test ! -e "$HOSTMEM_SHM_ROOT"
mountpoint -q /mnt/frontier-data
source /home/ubuntu/workspace/native_venv/bin/activate
export PATH="/opt/aws/neuron/bin:$PATH"
python3 - "$run_root" <<'GUARD'
import importlib.util,sys
from pathlib import Path
r=Path(sys.argv[1])
spec=importlib.util.spec_from_file_location('slot_guard',r/'support/wait_slot.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
assert not m.active_jobs(),'Device job already active'
GUARD
mkdir -p "$(dirname "$run_out")" "$(dirname "$storage_root")" "$(dirname "$TMPDIR")"
mkdir -m 700 "$storage_root" "$TMPDIR" "$HOSTMEM_SHM_ROOT"
ln -s "$storage_root" "$run_out"
cp "$run_root/train.py" "$run_out/train.py"
cp "$run_root/inference.py" "$run_out/inference.py"
cp "$run_root/support/run_control.sh" "$run_out/executed-control.sh"
cp -a autoresearch/runs/00-baseline/out/probe/probe-600-01/runtime-deps "$run_out/runtime-deps"
export PYTHONPATH="$PWD/$run_out/runtime-deps:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export NEURON_COMPETITION_R2_CACHE_DIR=/mnt/frontier-data/neuron_competition_r2
export NEURON_LOGICAL_NC_CONFIG=2
export NEURON_CC_FLAGS="${NEURON_CC_FLAGS:+$NEURON_CC_FLAGS }--logical-nc-config=2"
export TORCH_NEURONX_SEGMENT_ALLOCATOR_CONFIG="kMaxSplitSizeBytes=536870912,kMaxNonSplitRoundingBytes=67108864"
phase=preflight
finish() {
  result=$?
  trap - EXIT
  python3 - "$run_out/status.json" "$phase" "$result" <<'PY'
import json,sys
from pathlib import Path
from datetime import datetime,timezone
Path(sys.argv[1]).write_text(json.dumps({'phase':sys.argv[2],'exit_code':int(sys.argv[3]),
 'finished_at_utc':datetime.now(timezone.utc).isoformat()},indent=2)+'\n')
PY
  if [ -d "$HOSTMEM_SHM_ROOT" ]; then rm -rf -- "$HOSTMEM_SHM_ROOT"; fi
  # Compiler scratch of this attempt only (about 19 GB per run, never referenced by records).
  find "$TMPDIR" -maxdepth 1 -name 'nki_*' -type d -exec rm -rf {} + 2>/dev/null || true
  exit "$result"
}
trap finish EXIT
{
  date -u +%Y-%m-%dT%H:%M:%SZ
  git rev-parse HEAD
  sha256sum "$run_root/train.py" "$run_root/inference.py" prepare.py
  command -v python3 torchrun neuronx-cc
  neuron-ls
  df -h /mnt/frontier-data /dev/shm
} > "$run_out/preflight.log" 2>&1
phase=data-verification
python3 "$run_root/support/verify_corpus.py" --output "$run_out/data-inventory.json" > "$run_out/data-verification.log" 2>&1
phase=training
export NEURON_COMPETITION_R2_STEP_LOG="$PWD/$run_out/steps.log"
date -u +%Y-%m-%dT%H:%M:%SZ > "$run_out/training-started.txt"
probe_flag=()
if [ "$budget" = 300 ]; then probe_flag=(--probe-only); fi
/usr/bin/time -v timeout --signal=TERM --kill-after=60s "$((budget + 3600))s" \
  torchrun --standalone --nproc_per_node=64 "$run_out/train.py" \
  --device-type neuron --expected-world-size 64 --device-batch-size 16 \
  --global-batch-tokens 1048576 --max-train-seconds "$budget" --num-steps 1000000 \
  --no-eval-public --out-dir "$run_out" "${probe_flag[@]}" > "$run_out/train.log" 2>&1 || {
    rc=$?
    # A probe that printed PROBE_COMPLETE finished training; only teardown failed (60 probe-600-09).
    if [ "$budget" = 300 ] && grep -q '^PROBE_COMPLETE' "$run_out/train.log"; then echo "teardown rc=$rc" > "$run_out/teardown.txt"; else exit $rc; fi
  }
date -u +%Y-%m-%dT%H:%M:%SZ > "$run_out/training-finished.txt"
if [ "$budget" = 14400 ]; then
  phase=public-bpb
  /usr/bin/time -v timeout --signal=TERM --kill-after=60s 25m \
    python3 prepare.py eval-public --device neuron --train-py "$run_root/train.py" \
    --checkpoint "$run_out/final.pt" --batch-size 1 --seq-len 1024 --eval-tokens 2097152 \
    --timeout-seconds 1200 > "$run_out/eval-public.log" 2>&1
  phase=core
  bash "$run_root/support/evaluate_core.sh" "$run_out" > "$run_out/core-driver.log" 2>&1
fi
phase=complete
