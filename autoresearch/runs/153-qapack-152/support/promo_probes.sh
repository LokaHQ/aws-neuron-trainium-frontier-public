#!/usr/bin/env bash
# (153) Section 21 promo probes, predeclared 2026-11-03 ~20:20Z (session b5375bf8): two 1800 s package device checks of
# f7b + R153_PROMO, paired with f7b's own check pkgcheck-1800-f7b-probe-20261103-01-01 (val_bpb 0.798370, CORE 0.249611;
# identical stream up to charged progress 0.25, stream gate passed for both packages):
#   p0  idea 0: whole fresh far-end question->answer / question-title documents, 20% of kept characters from progress 0.25
#   p1  idea 1: fiction / narrative / story / how-to / question-title documents, 3% of kept characters from progress 0.25
# Decision (per candidate, against the f7b check): PASS iff val_bpb <= 0.802370 (+0.004) and CORE >= 0.257611 (+0.008),
# all phases complete, no device allocation failure other than 512 MiB refills, HBM reserved peak <= 21.98 GiB.
# Starts after f7b's four-hour run, the zero-byte measurement and the multi-variant scoring have released the device.
# Disk: each check writes a 211 GB final.pt; below 300 GiB free the scored f7b check's final.pt is pruned (standing rule,
# SHA receipt first). Launch detached (setsid nohup).
set -u
SESS=${SESS:-b5375bf8}
repo=/home/ubuntu/aws-neuron-trainium-frontier
R=$repo/autoresearch/runs/153-qapack-152
coord=/tmp/frontier-collaborator-coordination.txt
F=$R/out/full/full-14400-f7b-20261103-01-02
Z=$R/out/score/zb-f7b-20261103-01
log=$R/out/score/promo-probes-20261103-01.log
mkdir -p "$R/out/score"
until [ -f "$F/status.json" ] && grep -q '"phase": "complete"' "$F/status.json" && [ -f "$Z/summary.txt" ] \
      && ! pgrep -f "[s]core_variants.sh" > /dev/null; do sleep 30; done
sleep 20
prune_ref() {
  local d=$R/out/pkgcheck/pkgcheck-1800-f7b-probe-20261103-01-01 rc=$R/artifacts/final-pt-sha256-pkgcheck-1800-f7b-probe-20261103-01-01.txt
  [ -f "$d/final.pt" ] && [ -f "$d/core.json" ] || return 0
  local sz sum; sz=$(stat -c %s "$d/final.pt"); sum=$(sha256sum "$d/final.pt" | cut -d' ' -f1)
  printf '%s  %s  %s bytes (pruned 2026-11-03 by session b5375bf8 after both scorers; standing prune rule)\n' "$sum" \
    "out/pkgcheck/pkgcheck-1800-f7b-probe-20261103-01-01/final.pt" "$sz" > "$rc"
  rm -f -- "$d/final.pt" && echo "$(date -u +%FT%TZ) EDIT153 Claude $SESS: PRUNED scored probe checkpoint 153-qapack-152 out/pkgcheck/pkgcheck-1800-f7b-probe-20261103-01-01/final.pt ($sz B, sha256 $sum; standing prune rule; disk for the promo probes)" >> "$coord"
}
for v in p0 p1; do
  free=$(df --output=avail -B1G /mnt/frontier-data | tail -1 | tr -d ' ')
  [ "$free" -ge 300 ] || prune_ref
  free=$(df --output=avail -B1G /mnt/frontier-data | tail -1 | tr -d ' ')
  if [ "$free" -lt 300 ]; then echo "$(date -u +%FT%TZ) $v NOT launched: $free GiB free" >> "$log"; exit 2; fi
  echo "$(date -u +%FT%TZ) EDIT153 Claude $SESS: DEVICE CLAIM 1800 s promo probe pkgcheck-1800-$v-probe-20261103-01-01 (f7b + section 21 R153_PROMO; package artifacts/submission-$v-20261103-01, stream gate passed)" >> "$coord"
  cd "$repo"
  env -u PYTHONPATH BUDGET=1800 CORE=1 flock -x -w 3600 /mnt/frontier-data/frontier-tmp/148-agents/device.lock \
    bash autoresearch/runs/153-qapack-152/support/run_pkgcheck.sh pkgtest-$v-probe-20261103-01 01 >> "$log" 2>&1
  Q=$R/out/pkgcheck/pkgcheck-1800-$v-probe-20261103-01-01
  why=""
  python3 -c "import json,sys; d=json.load(open('$Q/status.json')); sys.exit(0 if d['phase']=='complete' and d['exit_code']==0 else 1)" || why+="not complete; "
  bad=$(grep "Failed to allocate DEVICE memory" "$Q/train.log" | grep -v "(536870912 bytes)" | wc -l)
  [ "$bad" = 0 ] || why+="$bad non-segment allocation failures; "
  peak=$(grep -o "reserved peak [0-9.]*" "$Q/train.log" | awk '{if ($3 > m) m = $3} END{print m+0}')
  awk -v p="$peak" 'BEGIN{exit !(p > 0 && p <= 21.98)}' || why+="reserved peak $peak; "
  pb=$(grep -o '"val_bpb": [0-9.]*' "$Q/eval-public.log" | tail -1 | awk '{print $2}')
  core=$(python3 -c "import json; print(json.load(open('$Q/core.json'))['core_metric'])" 2>/dev/null)
  awk -v b="${pb:-9}" 'BEGIN{exit !(b <= 0.802370)}' || why+="val_bpb $pb > 0.802370; "
  awk -v c="${core:-0}" 'BEGIN{exit !(c >= 0.257611)}' || why+="CORE $core < 0.257611; "
  steps=$(grep -c "^step" "$Q/train.log")
  echo "$(date -u +%FT%TZ) $v: val_bpb $pb (f7b check 0.798370), CORE $core (0.249611), peak $peak, step lines $steps -> ${why:+FAIL: }${why:-PASS}" >> "$log"
  echo "$(date -u +%FT%TZ) EDIT153 Claude $SESS: promo probe $v finished: val_bpb $pb, CORE $core -> ${why:+FAIL: }${why:-PASS}; device released" >> "$coord"
done
