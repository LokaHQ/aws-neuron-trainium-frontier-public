#!/usr/bin/env bash
# run 153 FINAL stacked four-hour run f7b (user 2026-11-03 ~15:25Z: make f7 better): CPU gate of the package -> 1800 s package
# device check (probe-reserve copy, both scorers) -> safety gate -> four-hour run of submission-f7b-20261103-01.
set -u
W=/tmp/claude-1000/-home-ubuntu-aws-neuron-trainium-frontier/b5375bf8-01a5-434e-b0ff-dd06a8be5347/scratchpad
R=/home/ubuntu/aws-neuron-trainium-frontier/autoresearch/runs/153-qapack-152
A=$R/artifacts
coord=/tmp/frontier-collaborator-coordination.txt
log=$W/final_run_f7b2.log
v=f7b
until grep -q '^build rc=' "$W/build-$v.out" 2>/dev/null && grep -q '^final' "$W/hash-pkg-$v.out" 2>/dev/null \
      && grep -q '^final' "$W/hash-src-$v.out" 2>/dev/null; do sleep 15; done
P=$A/submission-$v-20261103-01
hp=$(awk '/^final/{print $3}' "$W/hash-pkg-$v.out"); hs=$(awk '/^final/{print $3}' "$W/hash-src-$v.out")
size=$(( $(stat -c %s "$P/train.py") + $(stat -c %s "$P/inference.py") ))
why=""
grep -q '^build rc=0' "$W/build-$v.out" || why+="build failed; "
[ -n "$hp" ] && [ "$hp" = "$hs" ] || why+="stream pkg $hp != src $hs; "
grep -q "[^[:space:]]" "$W/fold-$v.out" && why+="fold check: $(tr '\n' ';' < "$W/fold-$v.out"); "
[ "$size" -le 1048576 ] || why+="size $size; "
{ date -u +%FT%TZ; echo "CPU gate: stream $hp vs $hs, size $size, refusal: ${why:-none}"; } > "$log"
if [ -n "$why" ]; then echo "$(date -u +%FT%TZ) EDIT153 Claude b5375bf8: f7b NOT launched (CPU gate: $why)" >> "$coord"; exit 2; fi
T=$A/pkgtest-$v-probe-20261103-01
mkdir -p "$T" && cp "$P/train.py" "$P/inference.py" "$T/"
python3 - "$T/train.py" <<'EOF'
import sys
p = sys.argv[1]; t = open(p).read()
old = "_FROZEN_ENV = {'R119_ANS_CASE'"
assert t.count(old) == 1
open(p, "w").write(t.replace(old, "_FROZEN_ENV = {'R119_HOSTMEM_RESERVE': '100', 'R119_NGRAM_BUILD_AT': '0.83', 'R119_ANS_CASE'"))
EOF
(cd "$T" && sha256sum train.py inference.py > SHA256SUMS)
echo "# pkgtest copy of submission-$v-20261103-01: + R119_HOSTMEM_RESERVE='100', R119_NGRAM_BUILD_AT='0.83' (q2's probe values). Device check before the final four-hour run. Never submit." > "$T/README.md"
until [ "$(df --output=avail -B1G /mnt/frontier-data | tail -1 | tr -d ' ')" -ge 620 ]; do sleep 30; done
echo "$(date -u +%FT%TZ) EDIT153 Claude b5375bf8: DEVICE CLAIM 1800 s package device check pkgcheck-1800-$v-probe-20261103-01-01 (final stacked candidate f7b; CPU gate passed: stream $hp), then (if it passes) the FOUR-HOUR run full-14400-$v-20261103-01-01" >> "$coord"
cd /home/ubuntu/aws-neuron-trainium-frontier
env -u PYTHONPATH BUDGET=1800 CORE=1 flock -x -w 3600 /mnt/frontier-data/frontier-tmp/148-agents/device.lock \
  bash autoresearch/runs/153-qapack-152/support/run_pkgcheck.sh pkgtest-$v-probe-20261103-01 01 >> "$log" 2>&1
Q=$R/out/pkgcheck/pkgcheck-1800-$v-probe-20261103-01-01
why=""
python3 -c "import json,sys; d=json.load(open('$Q/status.json')); sys.exit(0 if d['phase']=='complete' and d['exit_code']==0 else 1)" || why+="check not complete; "
grep -q "(153) loop exit: live copy via the dead gradient buffer" "$Q/train.log" || why+="no loop-exit line; "
bad=$(grep "Failed to allocate DEVICE memory" "$Q/train.log" | grep -v "(536870912 bytes)" | wc -l)
[ "$bad" = 0 ] || why+="$bad non-segment allocation failures; "
peak=$(grep -o "reserved peak [0-9.]*" "$Q/train.log" | awk '{if ($3 > m) m = $3} END{print m+0}')
awk -v p="$peak" 'BEGIN{exit !(p > 0 && p <= 21.98)}' || why+="reserved peak $peak; "
pb=$(grep -o '"val_bpb": [0-9.]*' "$Q/eval-public.log" | tail -1 | awk '{print $2}')
awk -v b="${pb:-9}" 'BEGIN{exit !(b <= 0.8025)}' || why+="probe val_bpb $pb; "
[ -f "$Q/core.json" ] || why+="no CORE; "
echo "check: peak $peak, val_bpb $pb, refusal: ${why:-none}" >> "$log"
if [ -n "$why" ]; then echo "$(date -u +%FT%TZ) EDIT153 Claude b5375bf8: final four-hour run NOT launched ($v): $why" >> "$coord"; exit 3; fi
echo "$(date -u +%FT%TZ) EDIT153 Claude b5375bf8: DEVICE CLAIM FINAL stacked FOUR-HOUR run full-14400-$v-20261103-01-01 (package artifacts/submission-$v-20261103-01; device check passed: val_bpb $pb, reserved peak $peak GiB)" >> "$coord"
exec env -u PYTHONPATH flock -x -w 3600 /mnt/frontier-data/frontier-tmp/148-agents/device.lock \
  bash autoresearch/runs/153-qapack-152/support/run_full_pkg.sh submission-$v-20261103-01 01
