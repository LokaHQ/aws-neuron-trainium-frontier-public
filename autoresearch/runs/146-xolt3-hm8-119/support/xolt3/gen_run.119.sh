#!/usr/bin/env bash
# 119 generic driver (the collaborator 2026-10-31 ~12:05Z: n-gram + fp8 host-table probes, then a 4 h run if they are OK):
# gen_run.sh MODE BUILD HASH8 LABEL NN   (BUILD = name of taskmix/train_<BUILD>.py: a path on the command line would match
# the idle check's /train*.py pattern and the driver would wait for itself)   MODE = probe (1800 s, run_probe_nocore.sh: BPB only, the collaborator 12:10Z) | full (14400 s, run_full.sh)
# Copies TRAIN_FILE (sha256 prefix HASH8) into the run directory as train.py after the device is idle, runs the gains-only
# lanes + d22 model switches + $RUN_ENV, and restores train_lanes4 14971a54 afterwards. No push, no submission.
set -u
mode=${1:?mode probe|full}
X=/mnt/frontier-data/autodata-analysis/taskmix/train_${2:?build name}.py
[[ "$2" =~ ^[a-z0-9_]+$ ]] || { echo "bad build name"; exit 2; }
xh=${3:?hash8}
label=${4:?label}
nn=${5:-01}
case $mode in probe) runner=run_probe_nocore.sh; pre=probe-1800 ;; full) runner=run_full.sh; pre=full-14400 ;; *) echo "bad mode"; exit 2 ;; esac
[[ "$xh" =~ ^[0-9a-f]{8}$ ]] || { echo "bad hash"; exit 2; }
[[ "$nn" =~ ^[0-9][0-9]$ ]] || { echo "bad attempt number: $nn"; exit 2; }
case " ${RUN_ENV:-} " in *R9[0-9]_*) echo "RUN_ENV must not set R9x_ switches"; exit 2 ;; esac
[[ "$label" =~ ^[a-z0-9_]+$ ]] || { echo "bad label: $label"; exit 2; }
cd /home/ubuntu/aws-neuron-trainium-frontier || exit 1
R=autoresearch/runs/119-autodata-103
L12=/mnt/frontier-data/autodata-analysis/taskmix/train_lanes4.py
attempt=$pre-${label//_/-}-$nn
[ ! -e "$R/out/$mode/$attempt" ] || { echo "$attempt exists"; exit 2; }
[ "$(sha256sum $X | cut -c1-8)" = $xh ] || { echo "$X hash mismatch"; exit 1; }
[ "$(sha256sum $L12 | cut -c1-8)" = 14971a54 ] || { echo "train_lanes4.py hash mismatch"; exit 1; }
# gains-only lane line (d22w common + the kept switches); model switches = d22x/d22z
KEEP="R119_SPD1_KEEP_R=all R119_SPD1_WGRAD_ROWS=4096 R119_SPD2_SCHED_NB=1 R119_SPD2_H2D=nb R119_SPD2_EARLY_PREP=1 R119_SPDC_WGRAD_INTO=1 R119_SPDC_PROJ_INTO=1"
common="R119_BRACKET_ALL=1 R119_BRACKET_LABELS=Input:|Output: R119_BRACKET_FULL=1 R119_BVALID=1 R119_CLEAN=1 R119_TASKMIX=1 R119_TASKMIX_KINDS=yesno,mc,shortqa,extqa,qa2,arith R119_YESNO_LOWER=1 R119_MC_NO_NEGATED=1 R119_TASKMIX_DROPPED_BYTE=128 R119_RELAID_EXTRA=16 R119_RELAID_EXTRA_PROC=1 R119_YESNO_NATURAL=1 R119_YESNO_NOECHO=1 R119_MIXED=qa2short:0.65,qa2longx:0.10,yesno:0.25 R119_MC_FORMS=1 R119_MC_ROTATE=1 R119_QA_LABELLED=1 R119_EXTQA_EXACT=1 R119_LANE_CAPS=mixedqa:0.035,arith:0.002,qa2long:0 R119_BRACKET_TRAIL=1 R119_BVALID_MID=1 R119_MINER_NICE=5 R119_QA2LONG_EXACT=1 R119_ANS_CASE=2 R119_ANS_SPAN=2 R119_ANS_SPAN_KEEP=112 R119_ANS_TRIM=1 R119_ANS_STOP=1 R119_BRACKET_NEST=1 R119_MC_LETTERSESS=1 R119_MC_ALLROT=1 R119_MC_LETTER_IID=1"
D22X="R119_DEPTH=22 R119_MATRIX_LR_MULT=0.75 R119_SCALAR_LR_MULT=0.5 $KEEP R119_HBM_ATTN_T=1 R119_HBM_CE_INPLACE=1 R119_HBM_HEAD_SCRATCH=1 R119_HBM_MIX_RECOMPUTE=1 R119_HBM_REPORT=1 R119_MEM_HASH=xor R119_CANON_FULL=1 R119_MEM_SPAN=7 R119_MEM_SPAN_PREV=7"
# Idle device: nothing holds /dev/neuron* and no training / scoring / driver process runs (lines starting with "claude"
# excluded: a Claude session's prompt can quote these names), for 120 s in a row.
busy() {
  fuser -s /dev/neuron* 2>/dev/null && return 0
  ps -eo args | grep -E '(run_probe\.sh|run_probe_nocore\.sh|run_full\.sh|run_traces\.sh|after_d22x\.sh|d22x_full\.sh|torchrun|/train[^ ]*\.py|profile_wrapper\.py|core_eval\.score|core_traces\.py|prepare\.py eval-public)' | grep -v '^claude' | grep -vq grep
}
wait_idle() {
  local quiet=0 n=0
  while [ "$quiet" -lt 120 ]; do
    if busy; then quiet=0; else quiet=$((quiet + 10)); fi
    n=$((n + 1)); [ $((n % 60)) -eq 0 ] && echo "$(date -u +%FT%TZ) waiting for an idle device"
    sleep 10
  done
}

echo "$(date -u +%FT%TZ) $attempt: waiting for an idle device"
wait_idle
cur=$(sha256sum $R/train.py | cut -c1-8)
case $cur in
  $xh) ;;
  06efdf34|2a09ee2d|a1ca6c8c|6b1d1e90|14971a54|4d402639|b5f4f60b|36ea8244|7aa49f6d|2f25465e|3d086db4|08d13654|ad5252bc|6fad01ad|4ad67790|f1f9ed8f|34640ec7|ee8d9144|da02f085|edfab3b1|d25e883e|0e5475f4|9ac1985e|de5e7b15|070fce29|d3f33e43|545ba913|05d536db|485ed290|f1919b06|7b386622|957bcbad|be177422|e7e28ba6|82e62676|33e79c73|9cf47cf3|e37408a4|a6f6ec1b|4d3fbc7f|cab2bad3|70fe37ff|e027680d|61904172|b6b4b658|62a215d2|65b5bef9|c2281eb2|7cc4a243|4bf6faa5|8f911add)
    cp $X $R/train.py.ngram4tmp && mv $R/train.py.ngram4tmp $R/train.py
    [ "$(sha256sum $R/train.py | cut -c1-8)" = $xh ] || { echo "copy failed"; exit 1; }
    echo "=== $(date -u +%FT%TZ) Claude (the collaborator session): 119 train.py $cur -> $xh ($label build $X) ===" >> /tmp/frontier-collaborator-coordination.txt ;;
  *) echo "unexpected train.py $cur"; exit 1 ;;
esac
echo "$(date -u +%FT%TZ) start $attempt (train.py $xh) ${RUN_ENV:-}"
env $common $D22X ${RUN_ENV:-} bash $R/support/$runner $label none $nn
rc=$?
echo "$(date -u +%FT%TZ) end $attempt rc=$rc"
out=$R/out/$mode/$attempt
grep -a "^ngram\|num_steps:\|training_seconds:" $out/train.log 2>/dev/null | head -4
grep -a '"val_bpb"' $out/eval-public.log 2>/dev/null | head -1
if [ "${RESTORE:-1}" = 1 ] && [ "$(sha256sum $R/train.py | cut -c1-8)" = $xh ]; then
  cp $L12 $R/train.py.l12tmp && mv $R/train.py.l12tmp $R/train.py
  echo "=== $(date -u +%FT%TZ) Claude (the collaborator session): 119 train.py $xh -> 14971a54 (lanes4 restored after $attempt) ===" >> /tmp/frontier-collaborator-coordination.txt
fi
python3 $R/support/collect_probes.py > /dev/null 2>&1
echo "$(date -u +%FT%TZ) gen_run $mode $label done"
exit $rc
