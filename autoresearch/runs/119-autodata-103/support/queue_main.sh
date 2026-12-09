#!/usr/bin/env bash
# 119 single probe queue (replaces queue_next.sh and queue_relaid.sh, whose first attempts hit the device-busy guard while
# another session's followup_probes.sh ran a probe). Waits for that script to exit and for the device to be idle, then runs
# the selection probes and the re-laid probes one after another. The re-laid probes use the best plain selection so far
# (lowest composite change in artifacts/probe-results.json), with R119_MASK_UNTIL=0.75 when the natural-mix probe beat
# core_gemini3pro_step93's plain probe. Run from the repository root.
# Usage: queue_main.sh [PID_TO_WAIT_FOR]
set -u
masks=/mnt/frontier-data/autodata-analysis/masks
wait_pid=${1:-}
if [ -n "$wait_pid" ]; then
  while kill -0 "$wait_pid" 2>/dev/null; do sleep 60; done
fi
idle() { ! fuser -s /dev/neuron* 2>/dev/null && ! ps -eo args | grep -E '(/train[^ ]*\.py|core_eval\.score|prepare\.py eval-public)' | grep -vq grep; }
until idle; do sleep 60; done
probe() {   # label mask attempt_no env...
  local label=$1 mask=$2 no=$3; shift 3
  until idle; do sleep 60; done
  echo "$(date -u +%FT%TZ) start $label ($mask $*)"
  env "$@" bash autoresearch/runs/119-autodata-103/support/run_probe.sh "$label" "$masks/$mask" "$no"
  echo "$(date -u +%FT%TZ) end $label rc=$?"
  python3 autoresearch/runs/119-autodata-103/support/collect_probes.py
}
# Matched control first: 31,000,000 uniformly random documents through the same reader (np.random.default_rng(42)),
# because 114 probe-1800-ctl-01 used prepare's reader on the first shards and the near-uniform valbpb_opus47_step93
# selection already scored CORE +0.0067 against it.
probe uniform_random uniform_random.npy 01
probe core_gemini3pro_step93_until075 core_gemini3pro_step93.npy 02 R119_MASK_UNTIL=0.75
probe pos3_consensus pos3_consensus.npy 02
read -r parent parent_env < <(python3 - <<'PY'
import json
rows = json.load(open("autoresearch/runs/119-autodata-103/artifacts/probe-results.json"))["probes"]
def best_of(label):
    vals = [r["d_composite"] for r in rows if r["attempt"].startswith(f"probe-1800-{label.replace('_', '-')}-")
            and r.get("d_composite") is not None]
    return min(vals) if vals else None
plain = ["core_gemini3pro_step93", "core_gpt55_step105", "valbpb_gemini3pro_step112", "pos3_consensus"]
scored = {k: best_of(k) for k in plain}
best = min((v, k) for k, v in scored.items() if v is not None)[1]
until = best_of("core_gemini3pro_step93_until075")
print(best, "R119_MASK_UNTIL=0.75" if best == "core_gemini3pro_step93" and until is not None and until < scored[best] else "")
PY
)
echo "$(date -u +%FT%TZ) re-laid parent $parent ${parent_env:-(no env)}"
probe relaid_bracketall "$parent.npy" 01 $parent_env R119_BRACKET_ALL=1
probe relaid_bracketall_io "$parent.npy" 01 $parent_env R119_BRACKET_ALL=1 'R119_BRACKET_LABELS=Input:|Output:'
probe relaid_recall20x5 "$parent.npy" 01 $parent_env R119_RECALL_EVERY=20 R119_RECALL_PAIRS=5
echo "$(date -u +%FT%TZ) main done"
