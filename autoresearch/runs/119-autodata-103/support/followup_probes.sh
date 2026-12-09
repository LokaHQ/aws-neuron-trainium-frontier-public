#!/usr/bin/env bash
# 119 follow-ups after the six-recipe queue, one after another: (1) replication of core_gpt55_step105 with recipe seed 43
# (5.9% document overlap with seed 42's selection); (2) core_gemini3pro_step93 at AutoData's searched budget
# (14,283,000 documents); (3) the union of core_gemini3pro_step93 and core_gpt55_step105 at 15,500,000 each
# (27,639,636 documents). Training seed 42 throughout. Run from the repository root.
set -u
masks=/mnt/frontier-data/autodata-analysis/masks
until grep -q 'queue done' /mnt/frontier-data/autodata-analysis/queue.log; do sleep 60; done
for label in core_gpt55_step105_seed43 core_gemini3pro_step93_b14m core_gemini_gpt55_union; do
  echo "$(date -u +%FT%TZ) start $label"
  bash autoresearch/runs/119-autodata-103/support/run_probe.sh "$label" "$masks/$label.npy" 01
  echo "$(date -u +%FT%TZ) end $label rc=$?"
  python3 autoresearch/runs/119-autodata-103/support/collect_probes.py
done
echo "$(date -u +%FT%TZ) followup done"
