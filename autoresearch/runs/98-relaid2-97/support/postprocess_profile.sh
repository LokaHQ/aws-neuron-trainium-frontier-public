#!/usr/bin/env bash
# CPU-only post-processing of a profile41.sh capture (adapted from the 31 capture's postprocess31.sh); no device.
# Usage: bash postprocess_profile.sh /mnt/frontier-data/frontier-attempts/41-width1536/profile/<attempt>
# Writes <attempt>/analysis/: rankNN-sys.json (neuron-explorer system profile with the merged PyTorch
# trace), timeline.txt (per-update phase timeline, collectives, idle gaps, host-blocking calls, top
# ops), summary.json, update-times.txt (profiled vs unprofiled update wall times).
set -uo pipefail
out=${1:?capture directory}
here=$(cd "$(dirname "$0")" && pwd)
analyzer="$out/analyze_profile.py"
[ -f "$analyzer" ] || analyzer="$here/analyze_profile.py"
source /home/ubuntu/workspace/native_venv/bin/activate
export PATH="/opt/aws/neuron/bin:$PATH"
ana="$out/analysis"
mkdir -p "$ana"
neuron-explorer --version > "$ana/explorer-version.txt" 2>&1
jsons=()
for rankdir in "$out"/profile/rank*; do
  [ -d "$rankdir" ] || continue
  r=$(basename "$rankdir")
  # Session directory = the one holding ntrace.pb (torch_neuronx writes <instance>_pid_<pid>/<session>/).
  session=$(dirname "$(find "$rankdir" -name ntrace.pb -print -quit)")
  if [ ! -f "$session/ntrace.pb" ]; then echo "$r: no ntrace.pb (profile window never became active?)"; continue; fi
  nice -n 10 timeout 900 neuron-explorer view -d "$session" --ignore-device-profile --output-format json \
    --output-file "$ana/$r-sys.json" --disable-ui > "$ana/$r-view.log" 2>&1 || { echo "$r: explorer view failed"; tail -3 "$ana/$r-view.log"; continue; }
  jsons+=("$ana/$r-sys.json")
done
[ ${#jsons[@]} -gt 0 ] || { echo "no processable sessions"; exit 1; }
python3 -I "$analyzer" "${jsons[@]}" --gap-us 200 --top 50 --json "$ana/summary.json" > "$ana/timeline.txt" 2>&1
python3 -I - "$out" > "$ana/update-times.txt" <<'PY'
import json, statistics, sys
from pathlib import Path
out = Path(sys.argv[1])
for window in sorted(out.glob("profile/rank*/profile-window.json")):
    w = json.loads(window.read_text())
    b = w["boundaries"]                       # [step, before record_step_boundary, after]
    dt = {cur[0]: cur[2] - prev[2] for prev, cur in zip(b, b[1:])}
    fsync = [x[2] - x[1] for x in b if x[0] >= 20]
    first, last = w["first_update"], w["first_update"] + w["active"] - 1
    prof = [v for s, v in dt.items() if first <= s <= last]
    base = [v for s, v in dt.items() if 20 <= s < first - w["warmup"] or s > last + 2]
    med = lambda xs: statistics.median(xs) * 1e3 if xs else float("nan")
    print(f"{window.parent.name}: modes {w['modes']}; boundary-to-boundary wall ms: profiled updates {first}-{last} "
          f"median {med(prof):.1f} (n={len(prof)}), unprofiled updates >=20 median {med(base):.1f} (n={len(base)}); "
          f"record_step_boundary (step-log append+fsync) median {med(fsync):.2f} ms; "
          f"export {w.get('export_seconds', float('nan')):.1f} s")
    print("  per-update wall ms around the window: " + ", ".join(
        f"{s}:{dt[s] * 1e3:.0f}" for s in range(first - w["warmup"] - 1, last + 4) if s in dt))
PY
cat "$ana/update-times.txt"
grep -E "^== ProfilerStep|device idle before|launch gaps|^   (all_|reduce_)" "$ana/timeline.txt" | head -60
echo "full timeline: $ana/timeline.txt"
# Optional, device (NTFF) traces only: per-session device summary. On explorer release-2.31-7 this failed for the
# multi-NEFF torch_neuronx sessions of runs 19/24 with "unable to get NEFFs by UID"; kept for a newer explorer.
for ntff in "$out"/profile/rank*/*/*/profile_nc_*_session_*.ntff; do
  [ -f "$ntff" ] || continue
  nice -n 10 timeout 1800 neuron-explorer view -d "$(dirname "$ntff")" --ignore-system-profile --ignore-dma-trace \
    --ignore-nc-buf-usage --ignore-instruction-hierarchy --output-format summary-json --disable-ui \
    > "$ana/device-summary-$(basename "$(dirname "$ntff")").json" 2> "$ana/device-summary.log" \
    || echo "device-profile summary failed (see $ana/device-summary.log); use the system timeline"
done
