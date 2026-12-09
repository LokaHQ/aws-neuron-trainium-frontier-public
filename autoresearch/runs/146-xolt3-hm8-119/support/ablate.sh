#!/usr/bin/env bash
# (run 146 note) Kept as run 119's provenance: it reads only run 119 checkpoints and paths and is not a run 146 launcher.
# 119 4 h ablation re-scores (diagnostic only, the collaborator 2026-10-31 ~19:40Z "Yea also the fp8 tables"): after
# full-14400-fp8x2ng-01 completes (BPB + CORE) and the device has been idle 120 s, scores public val BPB (same prepare.py
# eval-public command and flags as run_full.sh) on three derivative checkpoints, one at a time, deleting each copy after:
#   A  fp8x2ng-01 ngram_off   -> official - A = the 1 GiB n-gram store's value at 4 h
#   B  fp8x2ng-01 both off    -> A - B = the fp8 2x host tables' value (inside their own trained model)
#   C  d22x-04-01 tables_off  -> 0.715719 - C = the bf16 1x host tables' value (same depth, d22x lanes)
# Source checkpoints are only read. No training, no CORE, no push, no submission.
set -u
cd /home/ubuntu/aws-neuron-trainium-frontier || exit 1
R=autoresearch/runs/119-autodata-103
A=/mnt/frontier-data/autodata-analysis/ablate
OUT=$A/results.log
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUT; }
busy() {
  fuser -s /dev/neuron* 2>/dev/null && return 0
  ps -eo args | grep -E '(gen_run\.sh|run_probe\.sh|run_probe_nocore\.sh|run_full\.sh|run_traces\.sh|torchrun|/train[^ ]*\.py|profile_wrapper\.py|core_eval\.score|core_traces\.py|prepare\.py eval-public)' | grep -v '^claude' | grep -vq grep
}
log "ablate: waiting for full-14400-fp8x2ng-01 to finish and an idle device"
quiet=0; while [ "$quiet" -lt 120 ]; do if busy; then quiet=0; else quiet=$((quiet + 10)); fi; sleep 10; done
grep -q complete $R/out/full/full-14400-fp8x2ng-01/status.json 2>/dev/null || { log "fp8x2ng-01 status not complete; stop"; exit 1; }
[ "$(sha256sum /mnt/frontier-data/autodata-analysis/taskmix/train_fp8n.py | cut -c1-8)" = 06efdf34 ] || { log "fp8n hash"; exit 1; }
[ "$(sha256sum /mnt/frontier-data/autodata-analysis/taskmix/train_lanes12.py | cut -c1-8)" = b5f4f60b ] || { log "lanes12 hash"; exit 1; }
KEEP="R119_SPD1_KEEP_R=all R119_SPD1_WGRAD_ROWS=4096 R119_SPD2_SCHED_NB=1 R119_SPD2_H2D=nb R119_SPD2_EARLY_PREP=1 R119_SPDC_WGRAD_INTO=1 R119_SPDC_PROJ_INTO=1"
D22X="R119_DEPTH=22 R119_MATRIX_LR_MULT=0.75 R119_SCALAR_LR_MULT=0.5 $KEEP R119_HBM_ATTN_T=1 R119_HBM_CE_INPLACE=1 R119_HBM_HEAD_SCRATCH=1 R119_HBM_MIX_RECOMPUTE=1 R119_HBM_REPORT=1 R119_MEM_HASH=xor R119_CANON_FULL=1 R119_MEM_SPAN=7 R119_MEM_SPAN_PREV=7"
eval "$(grep -m1 '^common=' /mnt/frontier-data/autodata-analysis/gen_run.sh)"; GAINS=$common
eval "$(grep -m1 '^common=' /mnt/frontier-data/autodata-analysis/d22x_full.sh)"; D22XLANES=$common
FP8ENV="R119_HOSTMEM_FP8=1 R119_HOSTMEM_ROWS_MULT=2 R119_NGRAM=1 R119_NGRAM_FIT_START=0.80"
source /home/ubuntu/workspace/native_venv/bin/activate
export PATH="/opt/aws/neuron/bin:$PATH"
export PYTHONPATH="$PWD/$R/out/full/full-14400-fp8x2ng-01/runtime-deps:$PWD"
export NEURON_COMPETITION_R2_CACHE_DIR=/mnt/frontier-data/neuron_competition_r2
export NEURON_LOGICAL_NC_CONFIG=2
export NEURON_CC_FLAGS="--logical-nc-config=2"
export TORCH_NEURONX_SEGMENT_ALLOCATOR_CONFIG="kMaxSplitSizeBytes=536870912,kMaxNonSplitRoundingBytes=67108864"
export R119_MASK=""
score() {   # name src build mode envstring
  local name=$1 src=$2 build=$3 mode=$4 envs=$5 ck=$A/ckpt/$1.pt
  log "$name: making $mode copy of $src"
  nice -n 5 python3 $A/make_variant.py "$src" "$ck" "$mode" >> $OUT 2>&1 || { log "$name: make_variant failed"; return 1; }
  echo "=== $(date -u +%FT%TZ) Claude (the collaborator session): 119 ablation eval-public $name (diagnostic, device busy ~6 min) ===" >> /tmp/frontier-collaborator-coordination.txt
  export HOSTMEM_SHM_ROOT=/dev/shm/frontier-119-ablate-$name TMPDIR=/mnt/frontier-data/frontier-tmp/119-ablate-$name
  mkdir -p "$TMPDIR"
  log "$name: eval-public"
  env $envs /usr/bin/time -v timeout --signal=TERM --kill-after=60s 25m \
    python3 prepare.py eval-public --device neuron --train-py "$build" --checkpoint "$ck" \
    --batch-size 1 --seq-len 1024 --eval-tokens 2097152 --timeout-seconds 1200 > $A/eval-$name.log 2>&1
  log "$name: rc=$? $(grep -a -m1 '"val_bpb"' $A/eval-$name.log)"
}
score fp8x2ng_ngram_off $R/out/full/full-14400-fp8x2ng-01/final.pt /mnt/frontier-data/autodata-analysis/taskmix/train_fp8n.py ngram_off "$GAINS $D22X $FP8ENV"
rm -f /mnt/frontier-data/autodata-analysis/ablate/ckpt/fp8x2ng_ngram_off.pt; rm -rf /dev/shm/frontier-119-ablate-fp8x2ng_ngram_off /mnt/frontier-data/frontier-tmp/119-ablate-fp8x2ng_ngram_off
score fp8x2ng_both_off $R/out/full/full-14400-fp8x2ng-01/final.pt /mnt/frontier-data/autodata-analysis/taskmix/train_fp8n.py both "$GAINS $D22X $FP8ENV"
rm -f /mnt/frontier-data/autodata-analysis/ablate/ckpt/fp8x2ng_both_off.pt; rm -rf /dev/shm/frontier-119-ablate-fp8x2ng_both_off /mnt/frontier-data/frontier-tmp/119-ablate-fp8x2ng_both_off
score d22x_tables_off $R/out/full/full-14400-d22x-04-01/final.pt /mnt/frontier-data/autodata-analysis/taskmix/train_lanes12.py tables_off "$D22XLANES $D22X"
rm -f /mnt/frontier-data/autodata-analysis/ablate/ckpt/d22x_tables_off.pt; rm -rf /dev/shm/frontier-119-ablate-d22x_tables_off /mnt/frontier-data/frontier-tmp/119-ablate-d22x_tables_off
echo "=== $(date -u +%FT%TZ) Claude (the collaborator session): 119 ablation re-scores done; device idle ===" >> /tmp/frontier-collaborator-coordination.txt
log "ablate done"
