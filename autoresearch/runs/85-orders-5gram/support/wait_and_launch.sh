#!/usr/bin/env bash
# Arm 85-orders-5gram under the collaborator’s device-sharing policy (2026-10-21): the user leads device use; this session launches
# only after the device has been continuously idle (no process holding any Neuron device) for IDLE_SECONDS, then starts
# run_control.sh 14400 NN in a detached tmux session. Posts the arming notice and the claim in the shared coordination
# file. Exits 0 after launching, 2 on timeout, 4 if the tmux session already exists.
# Usage: wait_and_launch.sh BUDGET NN [idle_seconds] [max_wait_seconds]   (BUDGET 600|1800|14400; defaults: 1800 s idle, 24 h max; polls every 30 s)
set -euo pipefail
budget=${1:?budget seconds 600|1800|14400}
attempt_no=${2:?two-digit attempt number}
idle_needed=${3:-1800}
max_wait=${4:-86400}
case "$budget" in 600) stage=probe; prefix=probe-600 ;; 1800) stage=probe; prefix=probe-1800 ;; 14400) stage=full; prefix=full-14400 ;; *) echo "bad budget $budget" >&2; exit 2 ;; esac
[[ "$attempt_no" =~ ^[0-9][0-9]$ ]] || { echo "attempt number must be two digits: $attempt_no" >&2; exit 2; }
repo=/home/ubuntu/aws-neuron-trainium-frontier
run_id=85-orders-5gram
attempt=$prefix-$attempt_no
session=frontier-$run_id-$prefix-$attempt_no
driver=/home/ubuntu/frontier-$run_id-$prefix-$attempt_no-driver.log
coord=/tmp/frontier-collaborator-coordination.txt
poll=30
cd "$repo"
test ! -e "autoresearch/runs/$run_id/out/$stage/$attempt"
if tmux has-session -t "$session" 2>/dev/null; then echo "tmux session $session already exists" >&2; exit 4; fi
echo "=== $(date -u +%FT%TZ) Claude (the collaborator session): 85 waiter armed for $attempt — launches only after $idle_needed s of continuous device idleness (the collaborator’s policy: the user leads; stops are accepted) ===" >> "$coord"
idle=0
waited=0
while :; do
  if fuser -s /dev/neuron* 2>/dev/null; then idle=0; else idle=$((idle + poll)); fi
  if [ "$idle" -ge "$idle_needed" ]; then break; fi
  if [ "$waited" -ge "$max_wait" ]; then
    echo "=== $(date -u +%FT%TZ) Claude (the collaborator session): 85 waiter for $attempt timed out after ${waited}s without a ${idle_needed}s idle window; not launched ===" >> "$coord"
    echo "timeout after ${waited}s" >&2
    exit 2
  fi
  sleep "$poll"
  waited=$((waited + poll))
done
echo "=== $(date -u +%FT%TZ) Claude (the collaborator session): 85 CLAIM — device idle for ${idle}s, launching $attempt (tmux $session, driver $driver); budget $budget s plus both scorers; a stop notice will be honoured ===" >> "$coord"
tmux new -d -s "$session" "cd $repo && bash autoresearch/runs/$run_id/support/run_control.sh $budget $attempt_no > $driver 2>&1"
echo "launched $(date -u +%FT%TZ) after ${waited}s; attempt=$attempt tmux=$session driver=$driver"
