#!/usr/bin/env bash
# (153) f5r 1800 s package device check, predeclared 2026-11-03 ~21:55Z (session b5375bf8). f5r = f5 (sub-3cabeb85, stopped
# officially at the 14,400 s charged budget before final.pt was written) + section 22 adaptive end-of-run reserve + section
# 20 zero-byte mask. CPU gate first: package stream == source+env == f5's own stream (846cb22d..., 1,200 batches), fold
# check clean, size <= 1 MiB. Device check of a probe-reserve copy (R119_HOSTMEM_RESERVE 100, R119_NGRAM_BUILD_AT 0.83 as
# every probe; R153_SAVE_FIXED 0 / R153_SAVE_SAFETY 0.5 so the measured reserve stays below the 1800 s probe's late-EMA
# limit while the probe code path runs). PASS iff all phases complete rc 0, the "(153) save probe:" line is printed by rank 0
# with a finite speed, no device allocation failure other than 512 MiB refills, HBM reserved peak <= 21.98 GiB,
# val_bpb <= 0.8025, CORE scored. No four-hour run follows (the training stream is f5's). Launch detached.
set -u
S=/tmp/claude-1000/-home-ubuntu-aws-neuron-trainium-frontier/b5375bf8-01a5-434e-b0ff-dd06a8be5347/scratchpad
R=/home/ubuntu/aws-neuron-trainium-frontier/autoresearch/runs/153-qapack-152
A=$R/artifacts
coord=/tmp/frontier-collaborator-coordination.txt
log=$R/out/score/f5r-check-20261103-01.log
v=f5r
f5=846cb22db51119a3426ea9dfe9bb2af45c99dc846bc9e58fd832efd55bdbbd1c
until grep -q '^done' "$S/build_f5r.out" 2>/dev/null; do sleep 15; done
P=$A/submission-$v-20261103-01
hp=$(awk '/^final/{print $3}' "$S/hash-pkg-$v.out"); hs=$(awk '/^final/{print $3}' "$S/hash-src-$v.out")
size=$(( $(stat -c %s "$P/train.py") + $(stat -c %s "$P/inference.py") ))
why=""
grep -q '^build rc=0' "$S/build-$v.out" || why+="build failed; "
[ -n "$hp" ] && [ "$hp" = "$hs" ] || why+="stream pkg $hp != src $hs; "
[ "$hp" = "$f5" ] || why+="stream $hp != f5's $f5; "
grep -q "[^[:space:]]" "$S/fold-$v.out" && why+="fold check: $(tr '\n' ';' < "$S/fold-$v.out"); "
[ "$size" -le 1048576 ] || why+="size $size; "
grep -q "_FROZEN_ENV.get('R153_SAVE_FIXED'" "$P/train.py" || why+="R153_SAVE_FIXED not read from the frozen table; "
{ date -u +%FT%TZ; echo "CPU gate: stream $hp (src $hs, f5 $f5), size $size, refusal: ${why:-none}"; } > "$log"
if [ -n "$why" ]; then echo "$(date -u +%FT%TZ) EDIT153 Claude b5375bf8: f5r device check NOT launched (CPU gate: $why)" >> "$coord"; exit 2; fi
T=$A/pkgtest-$v-probe-20261103-01
mkdir -p "$T" && cp "$P/train.py" "$P/inference.py" "$T/"
python3 - "$T/train.py" <<'EOF'
import sys
p = sys.argv[1]; t = open(p).read()
old = "_FROZEN_ENV = {'R119_ANS_CASE'"
assert t.count(old) == 1
open(p, "w").write(t.replace(old, "_FROZEN_ENV = {'R119_HOSTMEM_RESERVE': '100', 'R119_NGRAM_BUILD_AT': '0.83', 'R153_SAVE_FIXED': '0', 'R153_SAVE_SAFETY': '0.5', 'R119_ANS_CASE'"))
EOF
(cd "$T" && sha256sum train.py inference.py > SHA256SUMS)
echo "# pkgtest copy of submission-$v-20261103-01: + R119_HOSTMEM_RESERVE='100', R119_NGRAM_BUILD_AT='0.83' (probe values), R153_SAVE_FIXED='0', R153_SAVE_SAFETY='0.5' (the probe path runs; the 1800 s reserve stays below the late-EMA limit). Device check only. Never submit." > "$T/README.md"
echo "$(date -u +%FT%TZ) EDIT153 Claude b5375bf8: DEVICE CLAIM 1800 s package device check pkgcheck-1800-$v-probe-20261103-01-01 (f5r = f5 + adaptive end-of-run reserve + zero-byte mask; CPU gate passed: stream == f5's)" >> "$coord"
cd /home/ubuntu/aws-neuron-trainium-frontier
env -u PYTHONPATH BUDGET=1800 CORE=1 flock -x -w 3600 /mnt/frontier-data/frontier-tmp/148-agents/device.lock \
  bash autoresearch/runs/153-qapack-152/support/run_pkgcheck.sh pkgtest-$v-probe-20261103-01 01 >> "$log" 2>&1
Q=$R/out/pkgcheck/pkgcheck-1800-$v-probe-20261103-01-01
why=""
python3 -c "import json,sys; d=json.load(open('$Q/status.json')); sys.exit(0 if d['phase']=='complete' and d['exit_code']==0 else 1)" || why+="not complete; "
probe=$(grep -m1 "(153) save probe:" "$Q/train.log")
[ -n "$probe" ] || why+="no save-probe line; "
bad=$(grep "Failed to allocate DEVICE memory" "$Q/train.log" | grep -v "(536870912 bytes)" | wc -l)
[ "$bad" = 0 ] || why+="$bad non-segment allocation failures; "
peak=$(grep -o "reserved peak [0-9.]*" "$Q/train.log" | awk '{if ($3 > m) m = $3} END{print m+0}')
awk -v p="$peak" 'BEGIN{exit !(p > 0 && p <= 21.98)}' || why+="reserved peak $peak; "
pb=$(grep -o '"val_bpb": [0-9.]*' "$Q/eval-public.log" | tail -1 | awk '{print $2}')
awk -v b="${pb:-9}" 'BEGIN{exit !(b <= 0.8025)}' || why+="val_bpb $pb; "
core=$(python3 -c "import json; print(json.load(open('$Q/core.json'))['core_metric'])" 2>/dev/null)
[ -n "$core" ] || why+="no CORE; "
echo "$(date -u +%FT%TZ) check: $probe | peak $peak, val_bpb $pb, CORE $core -> ${why:+FAIL: }${why:-PASS}" >> "$log"
echo "$(date -u +%FT%TZ) EDIT153 Claude b5375bf8: f5r device check finished: val_bpb $pb, CORE $core -> ${why:+FAIL: }${why:-PASS}; device released" >> "$coord"
