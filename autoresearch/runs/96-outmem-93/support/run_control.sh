#!/usr/bin/env bash
# 96-outmem-93 full run: run 93's build (87c + Engram gate fused into the FP8 QKV kernel, learned U-net skip weights, raw
# s0/s1, no gradient guard, run 87's host-row optimizer; no count features) + a gradient-trained output memory (two tagged
# host-memory heads, orders 6 and 12, 2 x 268M rows x 64, read through a fixed random token codebook into the LM-head
# logits; rows claimed only by contexts whose discarded scratch count reached 3 / 2; 537 MB of row tags saved as stored data)
# + best-fit packing of the training documents; 64 LNC2 ranks, device batch 16, 1,048,576-token updates, seed 42, all 6,500
# permitted shards, then both pinned scorers; no shared installs. Adapted from run 95's control script. Host tables (up to
# ~690 GB with the output memory) and the OM count scratch (~137 GB) live under $HOSTMEM_SHM_ROOT and are removed after
# training and on any exit; NKI compile scratch after both scorers.
# No R96_* probe switch may be set: the full run uses the source's defaults.
# Repository validation runs in the local checkout before staging; this script re-verifies every staged hash.
# Usage: run_control.sh [1800|14400] [NN]   (attempt probe-1800-NN or full-14400-NN; NN defaults to 01, must be unused)
set -euo pipefail
budget=${1:-14400}
attempt_no=${2:-01}
[[ "$attempt_no" =~ ^[0-9][0-9]$ ]] || { echo "attempt number must be two digits: $attempt_no" >&2; exit 2; }
case "$budget" in
  1800) stage=probe; attempt=probe-1800-$attempt_no ;;
  14400) stage=full; attempt=full-14400-$attempt_no ;;
  *) echo "Unsupported budget: $budget" >&2; exit 2 ;;
esac
run_id=96-outmem-93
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
# The same allocator and compiler values as the run 75 package and every run 82/87 probe on this host.
export TORCH_NEURONX_SEGMENT_ALLOCATOR_CONFIG="kMaxSplitSizeBytes=536870912,kMaxNonSplitRoundingBytes=67108864"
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
    echo "=== $(date -u +%FT%TZ) Claude (the user session): 96 $attempt finished rc=$result phase=$phase; device idle ===" >> "$coord"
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
  printf 'HOSTMEM_SHM_ROOT=%s\n' "$HOSTMEM_SHM_ROOT"
} > "$run_out/preflight.log" 2>&1
phase=data-verification
python3 "$run_root/support/verify_corpus.py" --output "$run_out/data-inventory.json" \
  > "$run_out/data-verification.log" 2>&1
phase=launch-guards
# Device-level guard: no process may hold any Neuron device (covers one-core kernel checks and profiles too).
if fuser -s /dev/neuron* 2>/dev/null; then echo "Neuron devices in use" >&2; fuser -v /dev/neuron* >&2 || true; exit 3; fi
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
checks = json.loads((root / 'artifacts/local-checks.json').read_text())
assert checks['status'] == 'passed' and checks['source_sha256'] == plan['source_sha256']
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
# Host memory needs up to ~835 GB of /dev/shm: 8 x 67.1M x 64 hashed rows (fp32 masters with bf16 moments 275 GB, bf16
# copy 69 GB), the output-memory rows (537M x 64; claims touch nearly every page by the end: up to 344 GB), 537 MB of
# tags, the OM count scratch (2 x 17.18B int32 slots, sparse, up to 137 GB) and exchange buffers.
if env | grep -q '^R9[0-9]_'; then echo "R9x_* probe switches are set; the full run uses the source defaults" >&2; exit 2; fi
test "$(df --output=avail -B1G /dev/shm | tail -1 | tr -d ' ')" -ge 800
mkdir -m 700 "$HOSTMEM_SHM_ROOT"
phase=training
claimed=1
echo "=== $(date -u +%FT%TZ) Claude (the user session): 96 $attempt started (budget $budget s, source train.py 96, 64 ranks); device busy ~4.5 h incl. scorers ===" >> "$coord"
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
