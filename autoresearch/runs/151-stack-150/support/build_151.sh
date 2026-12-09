#!/usr/bin/env bash
# (151) Build the stacked run-151 source from FM3 by chaining the anchored patch scripts (CPU only, no device):
#   fm3 (6a182aee) -> patch_live -> patch_xfer -> patch_codes   (speed2: lazy Muon live copy, chunked H2D, D2H without stage
#   copy, hm8 rows as 1-byte codes)  -> patch_kern (speed3: attention/MLP kernels) -> patch_anneal (format anneal L1+L3)
#   -> patch_lr (AdamW-group LR multipliers). Every new switch is default off, so the output with no new switch set
#   behaves as fm3. Usage (repo root): build_151.sh OUT_PY      prints each stage's sha256
set -euo pipefail
out=${1:?output path}
S=autoresearch/runs/150-fast-148/support   # patches and base source live in run 150
w=$(mktemp -d /dev/shm/frontier-151-build-XXXX)
cp $S/speed/train_150s_fm3.py $w/s0.py
python3 $S/patches/patch_live.py  $w/s0.py $w/s1.py
python3 $S/patches/patch_xfer.py  $w/s1.py $w/s2.py
python3 $S/patches/patch_codes.py $w/s2.py $w/s3.py
python3 $S/patches/patch_kern.py  $w/s3.py $w/s4.py
python3 $S/patches/patch_anneal.py $w/s4.py $w/s5.py
python3 $S/patches/patch_lr.py    $w/s5.py $w/s6.py
cp $w/s6.py "$out"; rm -rf "$w"
sha256sum "$out"
