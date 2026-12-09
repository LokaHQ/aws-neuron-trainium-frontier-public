#!/usr/bin/env bash
# 101-speed-100 run (run 100's source with R101_WIDTH / R101_DEPTH backbone switches): 64 LNC2 ranks, device batch 16, 1,048,576-token
# updates, seed 42, all 6,500 permitted shards, then both pinned scorers. A 1800 s probe sets R98_PROBE_SAVE=1 (live weights).
# Host tables (~690 GB) and the OM count scratch (128 GiB) live under $HOSTMEM_SHM_ROOT and are removed on any exit.
# The only switches that may be set are R101_WIDTH and R101_DEPTH (arguments 3 and 4); every other R100_* / R101_* / R9x_* switch
# stays at the source's default.
# Usage: run_control.sh [1800|14400] [NN] [WIDTH] [DEPTH]   (attempt probe-1800-NN or full-14400-NN; NN defaults to 01 and must be unused;
#        WIDTH defaults to 1024 and DEPTH to 19, run 100's shape)
set -euo pipefail
budget=${1:-14400}
attempt_no=${2:-01}
width=${3:-1024}
depth=${4:-19}
[[ "$width" =~ ^(1024|1536|2048)$ ]] || { echo "unsupported width: $width (QKV kernel needs 3*C % 512 == 0; 1280 and 1792 violate it)" >&2; exit 2; }
[[ "$depth" =~ ^[0-9]+$ ]] && [ "$depth" -ge 8 ] && [ "$depth" -le 64 ] || { echo "unsupported depth: $depth" >&2; exit 2; }
export R101_WIDTH=$width R101_DEPTH=$depth
[[ "$attempt_no" =~ ^[0-9][0-9]$ ]] || { echo "attempt number must be two digits: $attempt_no" >&2; exit 2; }
case "$budget" in
  1800) stage=probe; attempt=probe-1800-$attempt_no ;;
  14400) stage=full; attempt=full-14400-$attempt_no ;;
  *) echo "Unsupported budget: $budget" >&2; exit 2 ;;
esac
run_id=101-speed-100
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
echo "$width x $depth" > "$run_out/width.txt"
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
    echo "=== $(date -u +%FT%TZ) Claude (the user session): 101 $attempt finished rc=$result phase=$phase; device idle ===" >> "$coord"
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
# Host memory needs up to ~880 GB of /dev/shm: 8 x 67.1M x 64 hashed rows (344 GB), the output-memory rows (1.0B x 64 bf16
# shadow + bf16 moments; claims touch most pages by the end: up to 387 GB), 1.0 GB of tags, the OM count scratch (4 x 8.59B
# int32 slots, up to 137 GB) and exchange buffers.
# A 1800 s probe ends before the late-EMA window of the 14,400 s schedule, which refuses to finish without samples; probes keep the
# live weights (R98_PROBE_SAVE=1, as run 98's probes did). The full run must not set it.
if [ "$budget" = 1800 ]; then export R98_PROBE_SAVE=1; fi
if env | grep '^R9[0-9]_' | grep -qv '^R98_PROBE_SAVE='; then echo "R9x_* probe switches are set; the run uses the source defaults" >&2; exit 2; fi
if [ "$budget" != 1800 ] && [ -n "${R98_PROBE_SAVE:-}" ]; then echo "R98_PROBE_SAVE must not be set for a full run" >&2; exit 2; fi
if env | grep -E '^R10[01]_' | grep -qvE '^R101_(WIDTH|DEPTH)='; then echo "an R100_*/R101_* switch other than R101_WIDTH/R101_DEPTH is set" >&2; exit 2; fi
test "$(df --output=avail -B1G /dev/shm | tail -1 | tr -d ' ')" -ge 800
mkdir -m 700 "$HOSTMEM_SHM_ROOT"
phase=training
claimed=1
echo "=== $(date -u +%FT%TZ) Claude (the user session): 101 $attempt started (width $width depth $depth, budget $budget s, source train.py 101, 64 ranks); device busy until the scorers finish (~1 h for a probe, ~4.5 h for a full run) ===" >> "$coord"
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
