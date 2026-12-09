#!/usr/bin/env bash
# run 153 FINAL stacked four-hour run (user's order 2026-11-03: one stacked run with every improvement).
# 1. wait for f5 (both scorers); 2. choose f7 (with qamc) or f7n by the predeclared rule; 3. 1800 s device check of the chosen
# package's own code (probe-reserve copy, both scorers); 4. gate; 5. launch the four-hour run of the chosen package.
set -u
W=/tmp/claude-1000/-home-ubuntu-aws-neuron-trainium-frontier/b5375bf8-01a5-434e-b0ff-dd06a8be5347/scratchpad
R=/home/ubuntu/aws-neuron-trainium-frontier/autoresearch/runs/153-qapack-152
coord=/tmp/frontier-collaborator-coordination.txt
log=$W/final_run.log
F5=$R/out/full/full-14400-f5-20261103-01-01
until [ -f "$F5/status.json" ] && [ -f "$F5/core.json" ]; do sleep 30; done
sleep 30
read -r core bpb < <(python3 - "$F5" <<'EOF'
import json, re, sys
d = sys.argv[1]
core = json.load(open(d + "/core.json"))["core_metric"]
bpb = float(re.findall(r'"val_bpb": ([0-9.]+)', open(d + "/eval-public.log").read())[-1])
print(core, bpb)
EOF
)
v=f7n
python3 -c "import sys; sys.exit(0 if $core >= 0.356563 and $bpb <= 0.697379 else 1)" && v=f7
{ date -u +%FT%TZ; echo "f5 core $core bpb $bpb -> $v (rule: keep qamc iff CORE >= f2 - 0.002 and BPB <= f2 + 0.0015)"; } > "$log"
echo "$(date -u +%FT%TZ) EDIT153 Claude b5375bf8: f5 scored (val_bpb $bpb, CORE $core) -> final stacked candidate $v by the predeclared rule; DEVICE CLAIM 1800 s package device check pkgcheck-1800-$v-probe-20261103-01-01, then (if it passes) the FOUR-HOUR run full-14400-$v-20261103-01-01" >> "$coord"
cd /home/ubuntu/aws-neuron-trainium-frontier
env -u PYTHONPATH BUDGET=1800 CORE=1 flock -x -w 3600 /mnt/frontier-data/frontier-tmp/148-agents/device.lock \
  bash autoresearch/runs/153-qapack-152/support/run_pkgcheck.sh pkgtest-$v-probe-20261103-01 01 >> "$log" 2>&1
P=$R/out/pkgcheck/pkgcheck-1800-$v-probe-20261103-01-01
why=""
python3 -c "import json,sys; d=json.load(open('$P/status.json')); sys.exit(0 if d['phase']=='complete' and d['exit_code']==0 else 1)" || why+="check not complete; "
grep -q "(153) loop exit: live copy via the dead gradient buffer" "$P/train.log" || why+="no loop-exit line; "
bad=$(grep "Failed to allocate DEVICE memory" "$P/train.log" | grep -v "(536870912 bytes)" | wc -l)
[ "$bad" = 0 ] || why+="$bad non-segment allocation failures; "
peak=$(grep -o "reserved peak [0-9.]*" "$P/train.log" | awk '{if ($3 > m) m = $3} END{print m+0}')
awk -v p="$peak" 'BEGIN{exit !(p > 0 && p <= 21.98)}' || why+="reserved peak $peak; "
pb=$(grep -o '"val_bpb": [0-9.]*' "$P/eval-public.log" | tail -1 | awk '{print $2}')
awk -v b="${pb:-9}" 'BEGIN{exit !(b <= 0.8025)}' || why+="probe val_bpb $pb; "
[ -f "$P/core.json" ] || why+="no CORE; "
echo "check: peak $peak, val_bpb $pb, refusal: ${why:-none}" >> "$log"
if [ -n "$why" ]; then
  echo "$(date -u +%FT%TZ) EDIT153 Claude b5375bf8: final four-hour run NOT launched ($v): $why" >> "$coord"
  exit 3
fi
echo "$(date -u +%FT%TZ) EDIT153 Claude b5375bf8: DEVICE CLAIM FINAL stacked FOUR-HOUR run full-14400-$v-20261103-01-01 (package artifacts/submission-$v-20261103-01; device check passed: val_bpb $pb, reserved peak $peak GiB)" >> "$coord"
exec env -u PYTHONPATH flock -x -w 3600 /mnt/frontier-data/frontier-tmp/148-agents/device.lock \
  bash autoresearch/runs/153-qapack-152/support/run_full_pkg.sh submission-$v-20261103-01 01
