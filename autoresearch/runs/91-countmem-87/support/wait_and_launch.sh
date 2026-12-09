#!/usr/bin/env bash
# Arm 91-countmem-87 under the collaborator’s device-sharing policy (2026-10-21): the user leads device use; this session launches
# only after the device has been continuously idle (no process holding any Neuron device) for IDLE_SECONDS with at
# least 620 GB of /dev/shm free (run_control.sh's guard), then starts run_control.sh BUDGET NN in a detached tmux
# session. Posts the arming notice and the CLAIM in the shared coordination file; a stop notice from the user is
# honoured (stop the tmux session; the attempt is recorded as stopped and relaunched later under a new NN).
# Exits 0 after launching, 2 on timeout or bad arguments, 4 if the tmux session already exists.
# Usage: [NUM_STEPS=N] wait_and_launch.sh BUDGET NN [idle_seconds] [max_wait_seconds]
#   BUDGET 1800 (gate probe, with NUM_STEPS from the plan) or 14400; defaults: 1800 s idle, 24 h max; polls every 30 s.
set -euo pipefail
budget=${1:?budget seconds 1800|14400}
attempt_no=${2:?two-digit attempt number}
idle_needed=${3:-1800}
max_wait=${4:-86400}
num_steps=${NUM_STEPS:-}
case "$budget" in 1800) stage=probe; prefix=probe-1800 ;; 14400) stage=full; prefix=full-14400 ;; *) echo "bad budget $budget" >&2; exit 2 ;; esac
[[ "$attempt_no" =~ ^[0-9][0-9]$ ]] || { echo "attempt number must be two digits: $attempt_no" >&2; exit 2; }
if [ -n "$num_steps" ]; then
  [[ "$num_steps" =~ ^[1-9][0-9]*$ ]] || { echo "NUM_STEPS must be a positive integer: $num_steps" >&2; exit 2; }
  [ "$budget" = 1800 ] || { echo "NUM_STEPS bounds the 1800 s probe only" >&2; exit 2; }
fi
repo=/home/ubuntu/aws-neuron-trainium-frontier
run_id=91-countmem-87
attempt=$prefix-$attempt_no
session=frontier-$run_id-$prefix-$attempt_no
driver=/home/ubuntu/frontier-$run_id-$prefix-$attempt_no-driver.log
coord=/tmp/frontier-collaborator-coordination.txt
shm_needed=620
poll=30
cd "$repo"
test ! -e "autoresearch/runs/$run_id/out/$stage/$attempt"
if tmux has-session -t "$session" 2>/dev/null; then echo "tmux session $session already exists" >&2; exit 4; fi
steps_note=${num_steps:+, $num_steps updates}
echo "=== $(date -u +%FT%TZ) Claude (the collaborator session): 91 waiter armed for $attempt${steps_note} — launches only after $idle_needed s of continuous device idleness with >= $shm_needed GB of /dev/shm free (the collaborator’s policy: the user leads; stops are accepted) ===" >> "$coord"
idle=0
waited=0
while :; do
  shm_free=$(df --output=avail -B1G /dev/shm | tail -1 | tr -d ' ')
  if fuser -s /dev/neuron* 2>/dev/null || [ "$shm_free" -lt "$shm_needed" ]; then idle=0; else idle=$((idle + poll)); fi
  if [ "$idle" -ge "$idle_needed" ]; then break; fi
  if [ "$waited" -ge "$max_wait" ]; then
    echo "=== $(date -u +%FT%TZ) Claude (the collaborator session): 91 waiter for $attempt timed out after ${waited}s without a ${idle_needed}s idle window; not launched ===" >> "$coord"
    echo "timeout after ${waited}s" >&2
    exit 2
  fi
  sleep "$poll"
  waited=$((waited + poll))
done
echo "=== $(date -u +%FT%TZ) Claude (the collaborator session): 91 CLAIM — device idle for ${idle}s, /dev/shm ${shm_free} GB free, launching $attempt${steps_note} (tmux $session, driver $driver); budget $budget s plus both scorers if a checkpoint is produced; a stop notice will be honoured ===" >> "$coord"
launch="cd $repo && ${num_steps:+NUM_STEPS=$num_steps }bash autoresearch/runs/$run_id/support/run_control.sh $budget $attempt_no > $driver 2>&1"
tmux new -d -s "$session" "$launch"
echo "launched $(date -u +%FT%TZ) after ${waited}s; attempt=$attempt tmux=$session driver=$driver${steps_note}"
