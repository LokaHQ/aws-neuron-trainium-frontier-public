#!/usr/bin/env bash
# 119 queue11 (the collaborator 2026-11-01: ONE full Them Bones-stack probe; skip remaining kernel variants). 30-min probe, BPB only.
# train_xolt3h cde399a3 = hm8 int8 host tables + n-gram store + XOLT v3 (prev + skip t-2..t-4 + 90,736 ctx rows, interleaved
# layout, acc=3 fetch from a bf16 copy, planned scatter v2 'tight'; 64-rank devtests: fetch acc3 K5 49.2 ms bitwise,
# scatter tight K5 59.5 ms PASS). No 4 h, no push, no submission.
set -u
A=/mnt/frontier-data/autodata-analysis
cd $A
H="R119_HOSTMEM_FP8=1 R119_HOSTMEM_ROWS_MULT=2 R119_NGRAM=1 R119_NGRAM_FIT_START=0.80 R119_HOSTMEM_INT8=1 R119_HOSTMEM_PRIVATE_MOM=1 R119_HOSTMEM_RESERVE=75 R119_HOSTMEM_MEMLOG=1"
X="R119_XOLT=1 R119_XOLT_V3=1 R119_XOLT_SKIP=2,3,4 R119_XOLT_CTX=90736 R119_XOLT_LAYOUT=interleaved R119_XOLT_SCATTER=planned R119_XOLT_PLAN_TCAP=tight"
RUN_ENV="$H $X" bash $A/gen_run.sh probe xolt3h cde399a3 xolt3h_full 01
echo "$(date -u +%FT%TZ) queue11: probe rc=$?"
echo "$(date -u +%FT%TZ) queue11 done"
