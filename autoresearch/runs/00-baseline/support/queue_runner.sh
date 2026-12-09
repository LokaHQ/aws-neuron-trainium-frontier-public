#!/usr/bin/env bash
# Campaign queue runner (the collaborator’s session, 2026-10-21): runs the prepared experiments one after another under the
# device-sharing policy (the user leads; launch only after IDLE seconds of continuous device idleness; stops accepted).
# For each queue entry it arms the run's own wait_and_launch.sh (which posts the claim and starts run_control.sh in a
# detached tmux session), waits for that attempt's status.json, and decides:
#   complete            -> next entry (an entry with a gate runs it first and is skipped when the gate fails)
#   stopped externally  -> same entry again later under the next attempt number (a STOP NOTICE after the start line,
#                          or SIGTERM during training), up to RETRIES times
#   any other failure   -> logged; the entry is abandoned and the queue moves on (evidence stays in the attempt)
# Touch /home/ubuntu/frontier-queue-pause to hold launches; remove it to resume. Log: /home/ubuntu/frontier-queue.log
# Usage: queue_runner.sh   (edit QUEUE below; each line "run_id budget [gate command]")
set -uo pipefail
repo=/home/ubuntu/aws-neuron-trainium-frontier
coord=/tmp/frontier-collaborator-coordination.txt
log=/home/ubuntu/frontier-queue.log
pause=/home/ubuntu/frontier-queue-pause
IDLE=${IDLE:-1800}
RETRIES=${RETRIES:-3}
QUEUE=(
  "83-control-75 14400"
  "84-casemem-75 600"
  "84-casemem-75 14400 python3 $repo/autoresearch/runs/84-casemem-75/support/probe_gate.py"
  "85-orders-5gram 14400"
)
cd "$repo"
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$log"; }
stage_of() { case "$1" in 600) echo probe-600 ;; 1800) echo probe-1800 ;; 14400) echo full-14400 ;; esac; }
dir_of() { case "$1" in 14400) echo full ;; *) echo probe ;; esac; }
next_attempt() {  # run budget -> NN (lowest unused two-digit number for that stage)
  local run=$1 prefix; prefix=$(stage_of "$2"); local d; d=$(dir_of "$2")
  for n in $(seq -w 1 99); do
    [ -e "autoresearch/runs/$run/out/$d/$prefix-$n" ] || [ -e "/mnt/frontier-data/frontier-attempts/$run/$d/$prefix-$n" ] || { echo "$n"; return; }
  done
  echo 99
}
arm() {  # run budget NN -> runs the run's waiter in the foreground (blocks until launched or timeout)
  local run=$1 budget=$2 nn=$3
  if [ "$run" = 83-control-75 ]; then bash "autoresearch/runs/$run/support/wait_and_launch.sh" "$nn" "$IDLE" 86400
  else bash "autoresearch/runs/$run/support/wait_and_launch.sh" "$budget" "$nn" "$IDLE" 86400; fi
}
for entry in "${QUEUE[@]}"; do
  set -- $entry; run=$1; budget=$2; shift 2; gate="$*"
  if [ -n "$gate" ]; then
    if $gate >> "$log" 2>&1; then say "GATE PASS $run $budget"; else say "GATE FAIL $run $budget; entry skipped"; continue; fi
  fi
  tries=0
  while :; do
    while [ -e "$pause" ]; do sleep 60; done
    nn=$(next_attempt "$run" "$budget"); prefix=$(stage_of "$budget"); d=$(dir_of "$budget")
    say "ARM $run $budget attempt $prefix-$nn (try $((tries + 1)))"
    if ! arm "$run" "$budget" "$nn" >> "$log" 2>&1; then say "ARM FAILED/TIMED OUT $run $budget $prefix-$nn; entry abandoned"; break; fi
    out="autoresearch/runs/$run/out/$d/$prefix-$nn"; started=$(date -u +%s)
    while [ ! -e "$out/status.json" ]; do sleep 60; [ $(( $(date -u +%s) - started )) -gt 36000 ] && break; done
    if [ ! -e "$out/status.json" ]; then say "NO STATUS after 10 h for $run $prefix-$nn; entry abandoned"; break; fi
    phase=$(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(d['phase'], d['exit_code'])" "$out/status.json")
    say "ATTEMPT END $run $prefix-$nn phase/exit: $phase"
    case "$phase" in
      "complete 0") say "COMPLETE $run $prefix-$nn"; break ;;
      "training "*)
        start_line=$(grep -n "$run.*$prefix-$nn started" "$coord" | tail -1 | cut -d: -f1)
        if [ -n "$start_line" ] && tail -n +"$start_line" "$coord" | grep -q "STOP NOTICE"; then stopped=1; else stopped=0; fi
        if [ "$stopped" = 1 ] || grep -q "got signal: 15" "$out/train.log" 2>/dev/null; then
          tries=$((tries + 1))
          if [ "$tries" -le "$RETRIES" ]; then say "STOPPED EXTERNALLY $run $prefix-$nn; will retry later (try $tries of $RETRIES)"; sleep 300; continue; fi
          say "STOPPED EXTERNALLY $run $prefix-$nn; retries exhausted; entry abandoned"; break
        fi
        say "TRAINING FAILED $run $prefix-$nn (not an external stop); entry abandoned for manual review"; break ;;
      *) say "FAILED $run $prefix-$nn in phase $phase; entry abandoned for manual review"; break ;;
    esac
  done
  sleep 60
done
say "QUEUE DONE"
