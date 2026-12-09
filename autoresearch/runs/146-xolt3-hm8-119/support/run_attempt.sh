#!/usr/bin/env bash
# Run 146 (146-xolt3-hm8-119) launcher for the XOLT v3 integration attempts. Called through run_probe.sh (1800 s, attempt
# probe-1800-xolt3r-NN) or run_full.sh (14400 s, full-14400-xolt3r-NN). Both modes: the one saved environment file
# support/xolt3r.env (nothing inherited), a frozen source snapshot in the attempt directory that training and both scorers
# run from, a sha256 manifest, all 6,500 permitted shards verified, launch guards (no worker process, no Neuron owner, no
# resident core memory or loaded model, two checks 60 s apart), 64 LNC2 ranks, device batch 16, 1,048,576-token updates,
# sequence length 1024, seed 42 (the source's), then the pinned public BPB scorer and the full 22-task CORE
# (support/evaluate_core.sh, pinned bundle autoresearch/core-bundle.json), with scorer wall times and status.json.
# Mechanics kept from run 119's proven runner: runtime-deps copy, PYTHONPATH, LNC2 flags, TORCH_NEURONX allocator config,
# per-attempt HOSTMEM_SHM_ROOT and TMPDIR, out/ symlink to /mnt/frontier-data/frontier-attempts/<run>/<stage>/<attempt>.
# full mode additionally needs ORDER-146-FULL-20261101T024450Z.md and a written go/no-go file
# artifacts/go-nogo-full-14400-xolt3r-NN.md that contains "DECISION: GO" and the exact train.py and env sha256.
# Usage (any cwd): run_attempt.sh probe|full [NN]     NN defaults to 01 and must be unused. Launches nothing else.
set -euo pipefail
mode=${1:?mode probe|full}
attempt_no=${2:-01}
[[ "$attempt_no" =~ ^[0-9][0-9]$ ]] || { echo "bad attempt number: $attempt_no" >&2; exit 2; }
case $mode in
  probe) budget=1800; stage=probe ;;
  full) budget=14400; stage=full ;;
  *) echo "bad mode: $mode" >&2; exit 2 ;;
esac
repo=/home/ubuntu/aws-neuron-trainium-frontier
cd "$repo"
run_id=146-xolt3-hm8-119
run_root=autoresearch/runs/$run_id
env_file=$run_root/support/xolt3r.env
attempt=$stage-$budget-xolt3r-$attempt_no
run_out=$run_root/out/$stage/$attempt
coord=/tmp/frontier-collaborator-coordination.txt
who="Claude Opus5.5/high run146 runner (tmux run146-xolt-recovery-20261101)"

# ---- refuse anything the saved environment file does not declare ----
leaked=$(env | grep -E '^(R[0-9]+_|XOLT|OLT_|HOSTMEM_|NGRAM_|NEURON_COMPETITION_R2_(NUM_STEPS|MAX_TRAIN_SECONDS|OUT_DIR|EVAL_PUBLIC|EVAL_TOKENS|COMPILE))' | cut -d= -f1 || true)
[ -z "$leaked" ] || { echo "caller environment already sets: $leaked (the env file must be the only source)" >&2; exit 2; }
test -f "$env_file"
if grep -v '^#' "$env_file" | grep -q '<TBD'; then echo "$env_file still has placeholders" >&2; grep -n "^[^#].*<TBD" "$env_file" >&2; exit 2; fi
declare -a env_pairs=()
while IFS= read -r line || [ -n "$line" ]; do
  case $line in ''|'#'*) continue ;; esac
  [[ "$line" =~ ^([A-Z][A-Z0-9_]*)=\'([^\']*)\'$ ]] || { echo "malformed env line: $line" >&2; exit 2; }
  key=${BASH_REMATCH[1]}; val=${BASH_REMATCH[2]}   # capture before the next [[ =~ ]] resets BASH_REMATCH
  [[ "$key" =~ ^R119_ ]] || { echo "env file may only set R119_* switches: $line" >&2; exit 2; }
  env_pairs+=("$key=$val")
done < "$env_file"
[ "${#env_pairs[@]}" -ge 60 ] || { echo "only ${#env_pairs[@]} switches in $env_file" >&2; exit 2; }
probe_env=$run_root/support/xolt3r-probe.env   # probe-only additions (R97_PROBE_SAVE); never read in full mode
if [ "$mode" = probe ] && [ -f "$probe_env" ]; then
  while IFS= read -r line || [ -n "$line" ]; do
    case $line in ''|'#'*) continue ;; esac
    [[ "$line" =~ ^(R97_PROBE_SAVE)=\'([01])\'$ ]] || { echo "probe env may only set R97_PROBE_SAVE: $line" >&2; exit 2; }
    key=${BASH_REMATCH[1]}; val=${BASH_REMATCH[2]}; env_pairs+=("$key=$val")
  done < "$probe_env"
fi
for kv in "${env_pairs[@]}"; do export "${kv?}"; done
[ "$R119_XOLT" = 1 ] && [ "$R119_XOLT_V3" = 1 ] && [ "$R119_XOLT_SCATTER" = planned ] || { echo "XOLT v3 planned not enabled" >&2; exit 2; }
[ "$R119_HOSTMEM_INT8" = 1 ] && [ "$R119_NGRAM" = 1 ] && [ "$R119_DEPTH" = 22 ] || { echo "hm8 / n-gram / d22 not enabled" >&2; exit 2; }
env_sha=$(sha256sum "$env_file" | cut -d' ' -f1)
if [ "$mode" = full ] && env | grep -q '^R97_PROBE_SAVE='; then echo "R97_PROBE_SAVE is probe-only" >&2; exit 2; fi
train_sha=$(sha256sum "$run_root/train.py" | cut -d' ' -f1)

if [ "$mode" = full ]; then
  test -f "$run_root/artifacts/ORDER-146-FULL-20261101T024450Z.md" || { echo "no ORDER-146-FULL" >&2; exit 2; }
  gonogo=$run_root/artifacts/go-nogo-$attempt.md
  test -f "$gonogo" || { echo "no written go/no-go ($gonogo)" >&2; exit 2; }
  grep -q '^DECISION: GO$' "$gonogo" || { echo "$gonogo does not say DECISION: GO" >&2; exit 2; }
  grep -q "$train_sha" "$gonogo" || { echo "$gonogo does not name train.py $train_sha" >&2; exit 2; }
  grep -q "$env_sha" "$gonogo" || { echo "$gonogo does not name $env_file $env_sha" >&2; exit 2; }
  for prev in "$run_root"/out/full/full-14400-xolt3r-*; do   # one four-hour run is authorized: refuse after any that trained
    [ -e "$prev" ] || continue
    [ ! -e "$prev/training-started.txt" ] || { echo "$prev already started training (one four-hour run is authorized)" >&2; exit 2; }
  done
fi

# ---- unique identity ----
mountpoint -q /mnt/frontier-data
storage_root=/mnt/frontier-data/frontier-attempts/$run_id/$stage/$attempt
# NKI/compiler scratch on RAM-backed /dev/shm (measured ~100 GB on the crashed probe; /mnt/frontier-data is 98% full):
# its size and file list are recorded, small logs kept in the attempt dir, the rest freed at exit.
export TMPDIR=/dev/shm/frontier-tmp-$run_id-$attempt
export HOSTMEM_SHM_ROOT=/dev/shm/frontier-$run_id-$attempt
test ! -e "$run_out"; test ! -L "$run_out"
test ! -e "$storage_root"; test ! -e "$TMPDIR"; test ! -e "$HOSTMEM_SHM_ROOT"
mkdir -p "$(dirname "$run_out")" "$(dirname "$storage_root")"
mkdir -m 700 "$storage_root" "$TMPDIR"
ln -s "$storage_root" "$run_out"
phase=setup
claimed=0
t_train0='' t_train1='' t_bpb0='' t_bpb1='' t_core0='' t_core1=''
finish() {
  result=$?
  trap - EXIT
  rm -rf -- "$HOSTMEM_SHM_ROOT" || true
  if [ -d "$TMPDIR" ]; then   # keep the record and small logs of the RAM scratch, then free it
    { du -sb "$TMPDIR"; find "$TMPDIR" -maxdepth 2 -printf '%s %p\n' | sort -n | tail -200; } > "$run_out/tmpdir-final.txt" 2>&1 || true
    mkdir -p "$run_out/tmpdir-logs" && find "$TMPDIR" -type f \( -name '*.log' -o -name '*.txt' -o -name '*.json' \) -size -10M \
      -exec cp --parents -t "$run_out/tmpdir-logs" {} + 2>/dev/null || true
    rm -rf -- "$TMPDIR" || true
  fi
  python3 - "$run_out/status.json" "$phase" "$result" "$attempt" "$mode" "$budget" "$train_sha" "$env_sha" \
    "$t_train0" "$t_train1" "$t_bpb0" "$t_bpb1" "$t_core0" "$t_core1" <<'PY' || true
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
a = sys.argv
def span(t0, t1):
    return {"start_epoch": float(t0) if t0 else None, "end_epoch": float(t1) if t1 else None,
            "wall_seconds": round(float(t1) - float(t0), 1) if t0 and t1 else None}
Path(a[1]).write_text(json.dumps({
    "phase": a[2], "exit_code": int(a[3]), "attempt": a[4], "mode": a[5], "budget_seconds": int(a[6]),
    "train_py_sha256": a[7], "env_sha256": a[8],
    "training": span(a[9], a[10]), "public_bpb": span(a[11], a[12]), "core": span(a[13], a[14]),
    "finished_at_utc": datetime.now(timezone.utc).isoformat(),
}, indent=2) + "\n")
PY
  if [ "$claimed" = 1 ]; then
    { date -u +%FT%TZ; device_free; } > "$run_out/device-state-at-exit.log" 2>&1 || true
    echo "=== $(date -u +%FT%TZ) $who: 146 $attempt finished rc=$result phase=$phase; device idle once no Neuron owner remains ===" >> "$coord"
  fi
  exit "$result"
}
trap finish EXIT
trap 'exit 143' TERM INT HUP

# ---- frozen source snapshot and manifest (training and both scorers run from source/) ----
src=$run_out/source
mkdir "$src"
cp -p "$run_root/train.py" "$run_root/inference.py" "$src/"
cp -p "$env_file" "$run_out/xolt3r.env"
if [ "$mode" = probe ] && [ -f "$probe_env" ]; then cp -p "$probe_env" "$run_out/xolt3r-probe.env"; fi
cp -p "$run_root/support/run_attempt.sh" "$run_out/executed-control.sh"
cp -p "$run_root/support/run_$mode.sh" "$run_out/executed-wrapper.sh"
[ "$(sha256sum "$src/train.py" | cut -d' ' -f1)" = "$train_sha" ] || { echo "train.py changed while copying" >&2; exit 1; }
{
  sha256sum "$src/train.py" "$src/inference.py" "$run_root/train.py" "$run_root/inference.py" prepare.py \
    core_eval/score.py core_eval/evaluator.py autoresearch/core-bundle.json "$run_out/xolt3r.env"
  find "$run_root/support" -type f ! -path '*/__pycache__/*' -print0 | sort -z | xargs -0 sha256sum
} > "$run_out/source-manifest.sha256"

source /home/ubuntu/workspace/native_venv/bin/activate
export PATH="/opt/aws/neuron/bin:$PATH"
cp -a "autoresearch/runs/00-baseline/out/probe/probe-600-01/runtime-deps" "$run_out/runtime-deps"
export PYTHONPATH="$PWD/$run_out/runtime-deps:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export NEURON_COMPETITION_R2_CACHE_DIR=/mnt/frontier-data/neuron_competition_r2
export NEURON_LOGICAL_NC_CONFIG=2
export NEURON_CC_FLAGS="${NEURON_CC_FLAGS:+$NEURON_CC_FLAGS }--logical-nc-config=2"
export NEURON_COMPETITION_R2_STEP_LOG="$PWD/$run_out/steps.log"
export TORCH_NEURONX_SEGMENT_ALLOCATOR_CONFIG="kMaxSplitSizeBytes=536870912,kMaxNonSplitRoundingBytes=67108864"
train_cmd=(torchrun --standalone --nproc_per_node=64 "$src/train.py"
  --device-type neuron --expected-world-size 64 --device-batch-size 16
  --global-batch-tokens 1048576 --max-train-seconds "$budget" --num-steps 1000000
  --no-eval-public --out-dir "$run_out")
bpb_cmd=(python3 prepare.py eval-public --device neuron --train-py "$src/train.py" --checkpoint "$run_out/final.pt"
  --batch-size 1 --seq-len 1024 --eval-tokens 2097152 --timeout-seconds 1200)
{
  printf '%q ' timeout --signal=TERM --kill-after=60s "$((budget + 3600))s" "${train_cmd[@]}"; echo
  printf '%q ' timeout --signal=TERM --kill-after=60s 25m "${bpb_cmd[@]}"; echo
  printf '%q ' bash "$run_root/support/evaluate_core.sh" "$run_out" "$src/inference.py"; echo
} > "$run_out/launch-command.txt"
env | grep -E '^(R119_|NEURON_|TORCH_NEURONX_|HOSTMEM_SHM_ROOT=|TMPDIR=|PYTHONPATH=|PATH=|VIRTUAL_ENV=)' | sort \
  > "$run_out/launch-environment.txt"

phase=preflight
{
  date -u +%Y-%m-%dT%H:%M:%SZ
  git rev-parse HEAD
  git status --short -- "$run_root" | head -50 || true
  printf 'attempt=%s mode=%s budget=%s train_sha256=%s env_sha256=%s\n' "$attempt" "$mode" "$budget" "$train_sha" "$env_sha"
  command -v python3 torchrun neuronx-cc
  neuron-ls
  findmnt /mnt/frontier-data
  df -B1 / /mnt/frontier-data /dev/shm "$TMPDIR"
  grep -E 'MemTotal|MemAvailable|Shmem:' /proc/meminfo
  du -sb /var/tmp/nki-intermediate-cache 2>/dev/null || true
  printf 'HOSTMEM_SHM_ROOT=%s\nTMPDIR=%s\n' "$HOSTMEM_SHM_ROOT" "$TMPDIR"
  echo "--- coordination tail"; tail -n 15 "$coord" 2>/dev/null || echo "(no coordination file)"
} > "$run_out/preflight.log" 2>&1

phase=data-verification
python3 "$run_root/support/verify_corpus.py" --output "$run_out/data-inventory.json" \
  > "$run_out/data-verification.log" 2>&1

# ---- launch guards ----
phase=launch-guards
# Real accelerator workers only: a Claude/Codex session's argv quotes these names, so match on comm, not on argv alone.
workers() {
  ps -eo pid=,stat=,comm=,args= | awk '
    $3 == "torchrun" { print; next }
    $3 ~ /^python/ && $0 ~ /(torchrun|\/train[^ ]*\.py|core_eval\.score|core_traces\.py|prepare\.py eval-public|profile_wrapper\.py|devtest)/ { print; next }
    $3 ~ /^python/ && $2 ~ /[DZ]/ { print }'
}
neuron_owners() {   # processes holding a Neuron device file, or listed by the driver (besides neuron-ls); fails closed
  fuser -v /dev/neuron* 2>&1 | grep -v -E '^ *(USER|$)' | grep -v '/dev/neuron[0-9]*:$' || true
  local listing
  listing=$(neuron-ls -a -j 2>&1 | python3 -c '
import json, sys
for d in json.load(sys.stdin):
    for p in d.get("neuron_processes") or []:
        if "neuron-ls" not in p.get("command", ""):
            print("device", d["neuron_device"], p)
print("owners-check-ok")' 2>&1) || true
  case $listing in *owners-check-ok) printf '%s' "${listing%owners-check-ok}" ;; *) printf 'neuron-ls check failed: %s\n' "$listing" ;; esac
}
core_residue() {    # loaded models, or model-sized resident device memory, on any physical core (a dead owner can leave these)
  # device_mem counters are not a reliable ownership signal: a clean exit leaves 4,096 B per physical core, and the
  # exception exit of probe-1800-xolt3r-02 left 2 MiB under "tensors" on one physical core of each LNC2 pair, with no owner
  # process, nothing in neuron-ls and 0 models loaded (2026-11-01). Ownership is checked by workers/neuron_owners; this
  # check fails on any loaded model or > 64 MiB present on a core, and the counters are logged at every guard pass.
  local f v s=0 m=0 n=0 big=0
  for f in /sys/class/neuron_device/neuron*/neuron_core*/stats/memory_usage/device_mem/present; do
    v=$(cat "$f"); s=$((s + v)); n=$((n + 1)); [ "$v" -le 67108864 ] || big=$((big + 1)); done
  for f in /sys/class/neuron_device/neuron*/neuron_core*/stats/other_info/model_load_count/present; do m=$((m + $(cat "$f"))); done
  [ "$n" -eq 128 ] || { echo "found $n physical core counters, expected 128"; return 0; }
  [ "$big" -eq 0 ] && [ "$m" -eq 0 ] || echo "device_mem present $s B ($big cores above 64 MiB), models loaded $m"
}
topology() {        # 16 devices x 4 logical cores at LNC2 = 64 ranks; fails closed
  local out
  out=$(neuron-ls -j 2>&1 | python3 -c '
import json, sys
d = json.load(sys.stdin)
lnc = sorted({x.get("logical_neuroncore_config") for x in d})
ok = len(d) == 16 and lnc == [2] and sum(x["nc_count"] for x in d) == 64
print("topology-ok" if ok else "topology %d devices lnc %s" % (len(d), lnc))' 2>&1) || true
  [ "$out" = topology-ok ] || printf 'topology check: %s\n' "$out"
}
device_free() {     # prints the reasons the device is not free; empty when free
  local w o r t
  w=$(workers); o=$(neuron_owners); r=$(core_residue); t=$(topology)
  [ -z "$w" ] || printf 'workers:\n%s\n' "$w"
  [ -z "$o" ] || printf 'neuron owners:\n%s\n' "$o"
  [ -z "$r" ] || printf 'core residue: %s\n' "$r"
  [ -z "$t" ] || printf '%s\n' "$t"
}
wait_released() {   # after a device job: up to $1 s for every worker and core to be released; never start on a busy core
  local deadline=$((SECONDS + $1)) why
  while :; do
    why=$(device_free)
    [ -z "$why" ] && return 0
    [ "$SECONDS" -ge "$deadline" ] && { printf 'device not released after %s s:\n%s\n' "$1" "$why" >&2; return 3; }
    sleep 10
  done
}
gib_free() { df --output=avail -B1G "$1" | tail -1 | tr -d ' '; }
{
  for f in /sys/class/neuron_device/neuron*/neuron_core*/stats/memory_usage/device_mem/present; do printf '%s ' "$(cat "$f")"; done; echo "(device_mem present per physical core)"
  why=$(device_free); [ -z "$why" ] || { printf 'device not free:\n%s\n' "$why"; exit 3; }
  sleep 60
  why=$(device_free); [ -z "$why" ] || { printf 'device not free at the 60 s recheck:\n%s\n' "$why"; exit 3; }
  # storage (experiment-plan.json "storage"): final.pt ~87.8 GB on /mnt; NKI scratch (TMPDIR) and hm8 on /dev/shm
  # ~184 GB plus the 14.5 GB XOLT export file; root holds /var/tmp/nki-intermediate-cache
  # /mnt holds final.pt (~87.8 GB = 81.8 GiB) and logs only (scratch is on /dev/shm): 110 GiB keeps ~28 GiB margin
  test "$(gib_free /mnt/frontier-data)" -ge 110 || { echo "/mnt/frontier-data below 110 GiB free"; exit 4; }
  test "$(gib_free /dev/shm)" -ge 800 || { echo "/dev/shm below 800 GiB free"; exit 4; }
  test "$(gib_free /)" -ge 30 || { echo "/ below 30 GiB free"; exit 4; }
  test "$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)" -ge 1400 || { echo "MemAvailable below 1400 GiB"; exit 4; }
  [ "$(sha256sum "$run_root/train.py" | cut -d' ' -f1)" = "$train_sha" ] || { echo "run 146 train.py changed during preflight"; exit 1; }
  echo "guards passed $(date -u +%FT%TZ)"
} > "$run_out/launch-guards.log" 2>&1
mkdir -m 700 "$HOSTMEM_SHM_ROOT"

phase=training
claimed=1
echo "=== $(date -u +%FT%TZ) $who: 146 $attempt started ($budget s, XOLT v3 + hm8 + n-gram + gains lanes, 64 ranks LNC2, train.py ${train_sha:0:8}, env ${env_sha:0:8}); device busy until both scorers finish ===" >> "$coord"
date -u +%Y-%m-%dT%H:%M:%SZ > "$run_out/training-started.txt"
t_train0=$(date +%s.%N)
/usr/bin/time -v timeout --signal=TERM --kill-after=60s "$((budget + 3600))s" "${train_cmd[@]}" \
  > "$run_out/train.log" 2>&1
t_train1=$(date +%s.%N)
date -u +%Y-%m-%dT%H:%M:%SZ > "$run_out/training-finished.txt"
rm -rf -- "$HOSTMEM_SHM_ROOT"
# NKI compile intermediates of the finished training processes: size recorded, then removed before scoring
{ du -sb "$TMPDIR"; for d in "$TMPDIR"/nki_*; do [ -d "$d" ] && printf '%s %s\n' "$(du -sb "$d" | cut -f1)" \
  "$(find "$d" -maxdepth 1 -name '*.json' -printf '%f\n' | head -1)"; done | sort -n | tail -40; } \
  > "$run_out/tmpdir-usage.txt" 2>&1 || true
rm -rf -- "$TMPDIR"/nki_*
df -B1 /mnt/frontier-data /dev/shm / > "$run_out/disk-after-training.txt" 2>&1 || true
phase=release-after-training
wait_released 600 > "$run_out/release-after-training.log" 2>&1

phase=public-bpb
[ "$(sha256sum "$src/train.py" | cut -d' ' -f1)" = "$train_sha" ]
t_bpb0=$(date +%s.%N)
/usr/bin/time -v timeout --signal=TERM --kill-after=60s 25m "${bpb_cmd[@]}" > "$run_out/eval-public.log" 2>&1
t_bpb1=$(date +%s.%N)
phase=release-after-bpb
wait_released 600 > "$run_out/release-after-bpb.log" 2>&1

phase=core
[ "$(sha256sum "$src/train.py" | cut -d' ' -f1)" = "$train_sha" ]
t_core0=$(date +%s.%N)
bash "$run_root/support/evaluate_core.sh" "$run_out" "$src/inference.py" > "$run_out/core-driver.log" 2>&1
t_core1=$(date +%s.%N)
phase=release-after-core
wait_released 600 > "$run_out/release-after-core.log" 2>&1
phase=scratch-cleanup
rm -rf -- "$TMPDIR"/nki_*
phase=complete
