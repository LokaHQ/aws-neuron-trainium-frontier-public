#!/usr/bin/env bash
# kprof.sh <sources> <json-cases>: compile each kernel to NEFF on CPU, then profile it on one LNC2 core.
set -uo pipefail
source ~/workspace/native_venv/bin/activate
export PATH=/opt/aws/neuron/bin:$PATH
cd ~/claude-scratch
CHECK_OUT=kprof-compile.json CHECK_NEFF=1 NEURON_RT_VISIBLE_CORES= python3 trace_check2.py "$1" "$2" > /dev/null 2>&1
python3 -c '
import json
for c in json.load(open("kprof-compile.json")): print(c["kernel"], c.get("work") or ("FAIL " + c.get("error","")[-200:].replace(chr(10)," ")))' > kprof-list.txt
while read -r name work; do
  [ -d "$work" ] || { echo "$name compile failed: $work"; continue; }
  neff=$(find "$work" -name "*.neff" | head -1)
  ntff="$work/profile.ntff"
  NEURON_RT_VISIBLE_CORES=0 NEURON_LOGICAL_NC_CONFIG=2 timeout 300 neuron-explorer capture -n "$neff" -s "$ntff" --num-exec 3 --profile-nth-exec 3 > "$work/capture.log" 2>&1 || { echo "$name capture failed"; tail -3 "$work/capture.log"; continue; }
  ntff=$(ls -t "$work"/*.ntff | head -1)
  timeout 300 neuron-explorer view -n "$neff" -s "$ntff" --output-format summary-json --disable-ui 2>/dev/null > "$work/summary.json"
  echo "$name $(python3 ksum.py $work/summary.json)"
done < kprof-list.txt
