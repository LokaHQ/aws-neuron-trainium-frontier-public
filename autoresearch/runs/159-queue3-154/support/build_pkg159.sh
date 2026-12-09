#!/usr/bin/env bash
# (159, session 89da461a) copy of run 156 support/build_pkg156.sh writing to run 159 artifacts/submission-NAME-DATE-01
# (154 copy of run 153 build_pkg153.sh, 2026-11-04: builder in run 154 support/pkg with R154_ in PREFIXES, package in run 154 artifacts/)
# (154, 02:30Z) BUILD_XB_DEPTH (default 5) sets the CPU-check model depth: growth packages need 22 (R154_GROW 4-11 is invalid below);
# BUILD_THREADS (default 16) caps the CPU-check threads while device screens run
# (153 copy of run 152 speed4-pkg build_pkg152.sh: builder in this run's support/pkg (R153_ prefix added), package in artifacts/, work in /dev/shm)
# (151) Build + check one blind submission package from a run-150 source and a four-hour env file (CPU only).
# Usage (repo root): build_pkg.sh NAME SOURCE_PY ENV_FILE [RUN_DIR_NAME, default 150-fast-148]
#   -> autoresearch/runs/150-fast-148/artifacts/submission-NAME-20261102-01/{train.py,inference.py,manifest.json,checks/,NAME.zip,SHA256SUMS}
# Steps: package_150b.py (text-preserving freeze + strip + dead-code fold, config == source+env), package_150c.py (compact),
# then a tiny CPU main() (depth 5, width 1024, all hm8 heads at 8,192 rows, 12 updates) of source+env and of the package,
# whose per-step losses must be identical. Nothing is uploaded or submitted.
set -euo pipefail
name=${1:?name}; src=${2:?source}; envf=${3:?env file}
repo=/home/ubuntu/aws-neuron-trainium-frontier; cd /dev/shm
sup=autoresearch/runs/150-fast-148/support
me=$repo/autoresearch/runs/154-stack-153/support
out=$repo/autoresearch/runs/159-queue3-154/artifacts/submission-$name-${PKG_DATE:-20261105}-${PKG_ATTEMPT:-01}
work=/dev/shm/frontier-154-pkgwork/$name
test ! -e "$out"; rm -rf "$work"; mkdir -p "$work"
source /home/ubuntu/workspace/native_venv/bin/activate
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 NEURON_PLATFORM_TARGET_OVERRIDE=trn2 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
export PYTHONPATH="$repo/autoresearch/runs/00-baseline/out/probe/probe-600-01/runtime-deps:$repo"
nice -n 19 python3 $me/pkg/package_152b.py "$src" "$envf" "$work/text" > "$work/build-b.log" 2>&1
nice -n 19 python3 $me/pkg/package_150c.py "$work/text" "$src" "$envf" "$out" > "$work/build-c.log" 2>&1
mkdir -p "$out/checks"
cp "$work/build-b.log" "$work/build-c.log" "$out/checks/"
# source+env run: export the env file's switches (minus screen-only ones) into a clean child env
envargs=()
while IFS= read -r line || [ -n "$line" ]; do
  case $line in ''|'#'*) continue ;; esac
  [[ "$line" =~ ^([A-Z][A-Z0-9_]*)=\'([^\']*)\'$ ]] || { echo "bad env line $line"; exit 2; }
  case ${BASH_REMATCH[1]} in R149_SCREEN_STEPS|R150_TIMING|R150_PYPROF) continue ;; esac
  envargs+=("${BASH_REMATCH[1]}=${BASH_REMATCH[2]}")
done < "$envf"
common=(XB_DEPTH=${BUILD_XB_DEPTH:-5} XB_EMBD=1024 XB_HOSTMEM=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 NEURON_PLATFORM_TARGET_OVERRIDE=trn2
        OMP_NUM_THREADS=${BUILD_THREADS:-16} MKL_NUM_THREADS=${BUILD_THREADS:-16} PYTHONPATH="$PYTHONPATH" PATH="$PATH" HOME="$HOME"
        HOSTMEM_SHM_ROOT=/dev/shm/frontier-154-pkgcheck-$name TMPDIR=/dev/shm/frontier-154-pkgcheck-tmp-$name)
mkdir -p /dev/shm/frontier-154-pkgcheck-tmp-$name
# a 12-update CPU run ends in late_ema.finalize's "No tail EMA samples" refusal (the late EMA samples only from 0.9 of
# the 3000 s budget), so the exit status is not checked; the per-step losses and the host-table hash after the last
# update (HMSTATE, printed by the runner) are compared instead
( cd "$work" && env -i "${common[@]}" "${envargs[@]}" XB_SRC="$src" nice -n 19 python3 "$repo/$sup/tests/cpu_main_runner.py" "$work/run-src" 12 ) > "$work/cpu-src.log" 2>&1 || true
( cd "$work" && env -i "${common[@]}" XB_SRC="$out/train.py" nice -n 19 python3 "$repo/$sup/tests/cpu_main_runner.py" "$work/run-pkg" 12 ) > "$work/cpu-pkg.log" 2>&1 || true
for f in cpu-src cpu-pkg; do grep -q "^HMSTATE " "$work/$f.log" || { echo "$f: no HMSTATE line"; tail -20 "$work/$f.log"; exit 1; }; done
rm -rf /dev/shm/frontier-154-pkgcheck-$name /dev/shm/frontier-154-pkgcheck-tmp-$name
{ grep '^step ' "$work/cpu-src.log" | awk '{print $2, $5}'; grep '^HMSTATE ' "$work/cpu-src.log"; } > "$out/checks/cpu-main-source+env.txt"
{ grep '^step ' "$work/cpu-pkg.log" | awk '{print $2, $5}'; grep '^HMSTATE ' "$work/cpu-pkg.log"; } > "$out/checks/cpu-main-package.txt"
[ "$(grep -c '^0' "$out/checks/cpu-main-package.txt")" -ge 6 ] && cmp "$out/checks/cpu-main-source+env.txt" "$out/checks/cpu-main-package.txt" \
  || { echo "CPU losses differ between source+env and package"; exit 1; }
( cd "$out" && sha256sum train.py inference.py > SHA256SUMS && zip -q "$name.zip" train.py inference.py )
echo "OK $name: $(cat "$out/SHA256SUMS" | head -1)"; wc -c "$out/train.py"
