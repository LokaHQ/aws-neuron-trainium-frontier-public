#!/usr/bin/env bash
# 119 follow-up probes, run after queue_probes.sh: each line is LABEL MASK [ENV=VALUE ...]. Run from the repository root.
set -u
until grep -q 'queue done' /mnt/frontier-data/autodata-analysis/queue.log 2>/dev/null; do sleep 60; done
masks=/mnt/frontier-data/autodata-analysis/masks
while read -r label mask envs; do
  [ -z "$label" ] && continue
  echo "$(date -u +%FT%TZ) start $label ($mask $envs)"
  env $envs bash autoresearch/runs/119-autodata-103/support/run_probe.sh "$label" "$masks/$mask" 01
  echo "$(date -u +%FT%TZ) end $label rc=$?"
  python3 autoresearch/runs/119-autodata-103/support/collect_probes.py
done <<'LIST'
core_gemini3pro_step93_until075 core_gemini3pro_step93.npy R119_MASK_UNTIL=0.75
pos3_consensus pos3_consensus.npy
LIST
echo "$(date -u +%FT%TZ) next done"
