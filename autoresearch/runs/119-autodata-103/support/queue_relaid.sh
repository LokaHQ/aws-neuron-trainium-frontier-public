#!/usr/bin/env bash
# 119 re-laid text probes (AWS answers of 2026-10-28), run after queue_next.sh, on the best selection so far: the selection
# probe with the lowest composite change in artifacts/probe-results.json, plus R119_MASK_UNTIL=0.75 when the
# core_gemini3pro_step93 natural-mix probe beat its plain probe. Each re-laid probe is judged against that parent probe.
# Run from the repository root.
set -u
until grep -q 'next done' /mnt/frontier-data/autodata-analysis/next.log 2>/dev/null; do sleep 60; done
masks=/mnt/frontier-data/autodata-analysis/masks
read -r parent parent_env < <(python3 - <<'PY'
import json
rows = {r["attempt"]: r for r in json.load(open("autoresearch/runs/119-autodata-103/artifacts/probe-results.json"))["probes"]}
plain = {"core_gemini3pro_step93", "core_gpt55_step105", "valbpb_gemini3pro_step112", "pos3_consensus"}
scored = {k: rows[f"probe-1800-{k.replace('_', '-')}-01"].get("d_composite") for k in plain
          if f"probe-1800-{k.replace('_', '-')}-01" in rows}
best = min((v, k) for k, v in scored.items() if v is not None)[1]
until = rows.get("probe-1800-core-gemini3pro-step93-until075-01", {}).get("d_composite")
env = "R119_MASK_UNTIL=0.75" if best == "core_gemini3pro_step93" and until is not None and until < scored[best] else ""
print(best, env)
PY
)
echo "$(date -u +%FT%TZ) parent $parent ${parent_env:-(no env)}"
while read -r label envs; do
  [ -z "$label" ] && continue
  echo "$(date -u +%FT%TZ) start $label ($parent $parent_env $envs)"
  env $parent_env $envs bash autoresearch/runs/119-autodata-103/support/run_probe.sh "$label" "$masks/$parent.npy" 01
  echo "$(date -u +%FT%TZ) end $label rc=$?"
  python3 autoresearch/runs/119-autodata-103/support/collect_probes.py
done <<'LIST'
relaid_bracketall R119_BRACKET_ALL=1
relaid_bracketall_io R119_BRACKET_ALL=1 R119_BRACKET_LABELS=Input:|Output:
relaid_recall20x5 R119_RECALL_EVERY=20 R119_RECALL_PAIRS=5
LIST
echo "$(date -u +%FT%TZ) relaid done"
