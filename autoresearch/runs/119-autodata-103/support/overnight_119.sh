#!/usr/bin/env bash
# 119 overnight supervisor (the collaborator’s order 2026-10-28 ~18:30Z): after the shared runner starts entry 0150 (the overnight
# probe), create the runner's STOP file so nothing else takes the device; when 0150 ends, choose the four-hour configuration
# (support/decide_119.py: best composite among the healthy regular-data probes), audit how it re-lays the first 365 shards
# (support/audit_first_shards.py; any failed check blocks the launch), then launch the 14,400 s run by hand
# (support/run_full.sh, under the collaborator’s explicit order, recorded in ORDER-119-FULL). If 0150 has not started by 04:00Z and the
# device has been idle for 15 minutes, it proceeds with the probes already measured. Logs to overnight.log.
# Usage (repository root): nohup setsid bash autoresearch/runs/119-autodata-103/support/overnight_119.sh &
set -u
cd /home/ubuntu/aws-neuron-trainium-frontier || exit 1
Q=/mnt/frontier-data/the collaborator-queue
A=/mnt/frontier-data/autodata-analysis
R=autoresearch/runs/119-autodata-103
E=0150-119-relaid-newstack.sh
coord=/tmp/frontier-collaborator-coordination.txt
log() { echo "$(date -u +%FT%TZ) $*"; }
post() { echo "=== $(date -u +%FT%TZ) Claude (the collaborator session, ubuntu-5b): $* ===" >> "$coord"; }
busy() {
  fuser -s /dev/neuron* 2>/dev/null && return 0
  ps -eo args | grep -E '(run_probe\.sh|run_full\.sh|/train[^ ]*\.py|core_eval\.score|prepare\.py eval-public)' | grep -vq grep
}
idle_for() {   # seconds of continuous idleness required; returns once reached
  local quiet=0
  while [ "$quiet" -lt "$1" ]; do if busy; then quiet=0; else quiet=$((quiet + 10)); fi; sleep 10; done
}
source /home/ubuntu/workspace/native_venv/bin/activate
export PYTHONPATH=$PWD/autoresearch/runs/00-baseline/out/probe/probe-600-01/runtime-deps:$PWD
export NEURON_COMPETITION_R2_CACHE_DIR=/mnt/frontier-data/neuron_competition_r2
log "supervisor up (pid $$)"

# 1) 0150 starts -> STOP, so the runner exits after it
deadline=$(date -u -d 2026-10-29T04:00:00Z +%s)
until [ -e "$Q/running/$E" ] || [ -e "$Q/done/$E" ] || [ -e "$Q/failed/$E" ]; do
  if [ "$(date -u +%s)" -ge "$deadline" ]; then
    log "0150 has not started by 04:00Z; waiting for 15 idle minutes, then proceeding with the measured probes"
    idle_for 900
    [ -e "$Q/running/$E" ] || [ -e "$Q/done/$E" ] || [ -e "$Q/failed/$E" ] || { touch "$Q/STOP"; break; }
  fi
  sleep 30
done
if [ -e "$Q/running/$E" ]; then
  touch "$Q/STOP"
  log "0150 started; STOP created (the runner exits after 0150)"
  post "119 overnight: runner entry 0150 (relaid-newstack) started; STOP created so the runner exits after it; then the 14,400 s run of the best configuration (the collaborator’s order)"
fi

# 2) 0150 ends
until [ ! -e "$Q/running/$E" ]; do sleep 60; done
log "0150 ended: $(ls "$Q/done/$E" "$Q/failed/$E" 2>/dev/null)"
python3 $R/support/collect_probes.py > /dev/null 2>&1

# 3) decide
python3 $R/support/decide_119.py > "$A/decision.json" 2> "$A/decision.err" || { log "no eligible configuration; not launching"; post "119 overnight: no eligible configuration (see $A/decision.json); four-hour run NOT launched"; exit 3; }
label=$(python3 -c "import json; print(json.load(open('$A/decision.json'))['label'])")
mapfile -t envs < <(python3 -c "import json; [print(f'{k}={v}') for k, v in json.load(open('$A/decision.json'))['env'].items()]")
log "decision: $label; env: ${envs[*]}"

# 4) audit the first 365 shards under that configuration
if ! timeout 2400 nice -n 5 python3 $R/support/audit_first_shards.py "$A/audit-$label.json" "${envs[@]}" > "$A/audit-$label.log" 2>&1; then
  log "audit failed for $label; not launching"; post "119 overnight: the first-365-shard audit failed for $label ($A/audit-$label.json); four-hour run NOT launched"; exit 3
fi
cp "$A/audit-$label.json" "$R/artifacts/audit-first-shards-$label.json"
log "audit passed for $label"

# 5) launch the four-hour run once the device is idle
idle_for 120
test "$(df --output=avail -B1G /mnt/frontier-data | tail -1 | tr -d ' ')" -ge 200 || { log "less than 200 GB free; not launching"; post "119 overnight: less than 200 GB free on /mnt/frontier-data; four-hour run NOT launched"; exit 3; }
echo "the collaborator’s explicit order 2026-10-28 ~18:30Z: launch a 4h run of the best of the best after the overnight probe ($label)" > "$Q/ORDER-119-FULL"
post "119 overnight: decision $label (composite-best healthy regular-data probe, $A/decision.json); audit passed; launching the 14,400 s run now"
log "launching run_full.sh $label"
env "${envs[@]}" bash $R/support/run_full.sh "${label}" none 01
rc=$?
log "four-hour run ended rc=$rc"
python3 - "$R/out/full/full-14400-${label//_/-}-01" <<'PY' >> "$A/overnight.log" 2>&1
import json, re, sys
from pathlib import Path
d = Path(sys.argv[1])
bpb = re.findall(r'"val_bpb": ([0-9.]+)', (d / "eval-public.log").read_text()) if (d / "eval-public.log").exists() else []
core = json.loads((d / "core.json").read_text())["core_metric"] if (d / "core.json").exists() else None
print("four-hour result:", {"val_bpb": float(bpb[-1]) if bpb else None, "core": core, "status": json.loads((d / "status.json").read_text())})
PY
post "119 overnight: four-hour run ($label) ended rc=$rc; see $A/overnight.log"
