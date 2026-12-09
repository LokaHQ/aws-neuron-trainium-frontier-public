#!/usr/bin/env bash
# (152) Build the run-152 source (CPU only, no device): run 151's chain with the installed patch_kern v4
# (build_151.sh stages: fm3 -> patch_live -> patch_xfer -> patch_codes -> patch_kern v4 -> patch_anneal -> patch_lr)
# followed by the run-152 patches in support/patches/ (each default off; unset = the input bit for bit).
# Usage (repo root): build_152.sh OUT_PY [PATCH ...]   PATCH = basename in support/patches/, applied in the given order.
set -euo pipefail
out=${1:?output path}; shift
S=autoresearch/runs/150-fast-148/support
P=autoresearch/runs/152-speed-151/support/patches
w=$(mktemp -d /dev/shm/frontier-152-build-XXXX)
cp $S/speed/train_150s_fm3.py $w/s0.py
python3 $S/patches/patch_live.py   $w/s0.py $w/s1.py
python3 $S/patches/patch_xfer.py   $w/s1.py $w/s2.py
python3 $S/patches/patch_codes.py  $w/s2.py $w/s3.py
python3 $S/patches/patch_kern.py   $w/s3.py $w/s4.py
python3 $S/patches/patch_anneal.py $w/s4.py $w/s5.py
python3 $S/patches/patch_lr.py     $w/s5.py $w/s6.py
cur=$w/s6.py; i=7
for p in "$@"; do python3 "$P/$p" "$cur" "$w/s$i.py"; cur=$w/s$i.py; i=$((i + 1)); done
cp "$cur" "$out"; rm -rf "$w"
sha256sum "$out"
