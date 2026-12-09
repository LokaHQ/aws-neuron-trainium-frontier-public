#!/usr/bin/env bash
# (154) copy of run 153's submission_gate.sh (2026-11-04): stream_hash.py from run 154 support
# (153) Pre-submission gate for a frozen package (CPU checks + the evidence of a device package run). Exit 0 only if
# every check passes. Built after two failures on 2026-11-03:
#  1. the official 152c run died on a 990 MiB device allocation at the loop exit (`nrt_tensor_allocate Failed to allocate
#     nrt tensor UNNAMED`), which our own runs had survived only through the allocator's retry on 63 of 64 ranks;
#  2. every package from the run-150..153 builder trained on a different stream than source+env (R119_BRACKET_ALL's
#     dropped-document bracket spans folded away), invisible to the builder's 12-update tiny-model CPU check.
# Usage (repo root): submission_gate.sh PACKAGE_DIR SOURCE_PY ENV_FILE PKGCHECK_ATTEMPT_DIR
#   PACKAGE_DIR: artifacts/submission-*/ (train.py, inference.py)   SOURCE_PY + ENV_FILE: what the probes validated
#   PKGCHECK_ATTEMPT_DIR: out/pkgcheck/<attempt>/ of a device run of the same package (or its probe-reserve copy)
set -uo pipefail
pkg=$(readlink -f "${1:?package dir}"); src=$(readlink -f "${2:?source}"); envf=$(readlink -f "${3:?env file}")
run=$(readlink -f "${4:?pkgcheck attempt dir}")
repo=/home/ubuntu/aws-neuron-trainium-frontier; me=$repo/autoresearch/runs/154-stack-153/support
cd "$repo"
work=$(mktemp -d /dev/shm/frontier-154-gate-XXXXXX); trap 'rm -rf -- "$work"' EXIT
fail=0
say() { printf '%-58s %s\n' "$1" "$2"; [ "$2" = PASS ] || fail=1; }
source /home/ubuntu/workspace/native_venv/bin/activate
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 NEURON_PLATFORM_TARGET_OVERRIDE=trn2 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
export PYTHONPATH="$repo/autoresearch/runs/00-baseline/out/probe/probe-600-01/runtime-deps:$repo"
: > "$work/empty.env"
cp "$pkg/train.py" "$work/pkg.py"; cp "$src" "$work/src.py"   # copies: no train*.py path in any argv

# 1. size limit and the full-size stream: package (no env) == source+env over 1,200 rank-0 batches to progress 0.9
sz=$(( $(stat -c %s "$pkg/train.py") + $(stat -c %s "$pkg/inference.py") ))
[ "$sz" -le 1048576 ] && say "package size $sz B <= 1 MiB" PASS || say "package size $sz B <= 1 MiB" FAIL
for side in pkg src; do
  e=$work/empty.env; [ $side = src ] && e=$envf
  AUDIT_SRC=$work/$side.py AUDIT_ENV=$e HOSTMEM_SHM_ROOT=$work/shm-$side TMPDIR=$work \
    nice -n 10 python3 "$me/stream_hash.py" 1200 0.9 > "$work/hash-$side.out" 2>&1 &
done
wait
hp=$(grep '^final' "$work/hash-pkg.out"); hs=$(grep '^final' "$work/hash-src.out")
[ -n "$hp" ] && [ "$hp" = "$hs" ] && say "stream package == source+env (1,200 batches)" PASS \
  || say "stream package == source+env (1,200 batches): ${hp:-none} vs ${hs:-none}" FAIL

# 2. the builder may only fold true constants: no `if X:` on a module-level container mutated in place
python3 - "$work/src.py" "$pkg/train.py" > "$work/fold.out" 2>&1 <<'EOF'
import ast, sys
src, pkg = (ast.parse(open(p).read()) for p in sys.argv[1:3])
# module-level containers only (top-level `X = []` / `X: list = []` / `{}`), mutated in place anywhere
top = set()
for n in src.body:
    tg = n.targets if isinstance(n, ast.Assign) else [n.target] if isinstance(n, ast.AnnAssign) and n.value is not None else []
    if tg and isinstance(n.value, (ast.List, ast.Dict, ast.Set)) and not getattr(n.value, "elts", getattr(n.value, "keys", [1])):
        top |= {t.id for t in tg if isinstance(t, ast.Name)}
mut = top & {n.func.value.id for n in ast.walk(src) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and isinstance(n.func.value, ast.Name)
             and n.func.attr in {"append", "extend", "clear", "pop", "add", "update", "insert", "setdefault"}}
def tests(tree):
    return {ast.unparse(n.test) for n in ast.walk(tree) if isinstance(n, (ast.If, ast.While))
            and {x.id for x in ast.walk(n.test) if isinstance(x, ast.Name)} & mut}
gone = sorted(t for t in tests(src) - tests(pkg) if not any(c in t for c in ("XOLT", "GCM", "COUNT", "OM_")))
if gone: print("\n".join(gone))  # (fixed 2026-11-03 23:00Z: an empty list printed a blank line, read as a refusal)
EOF
# tests on mutated containers that exist in the source but not in the package (an inactive branch may legitimately go)
if [ -s "$work/fold.out" ]; then say "mutated-container tests kept (review: $(tr '\n' ';' < "$work/fold.out"))" FAIL
else say "mutated-container tests kept" PASS; fi

# 3. device evidence of the same package: all phases, no device allocation failure after startup, HBM at the proven level
st=$run/status.json
[ -f "$st" ] && python3 -c "import json,sys; d=json.load(open('$st')); sys.exit(0 if d['phase']=='complete' and d['exit_code']==0 else 1)" \
  && say "device package run: all phases complete, rc 0" PASS || say "device package run: all phases complete, rc 0" FAIL
L=$run/train.log
# only the allocator's 512 MiB segment refills are tolerated (run 119 fp8x2ng-01, scored officially, had 66 of them after
# update 10); any other failed size (the 152c line's 1,038,090,240 B loop-exit clone) is what crashed officially
late=$(grep "Failed to allocate DEVICE memory" "$L" | grep -v "(536870912 bytes)" | wc -l)
[ "$late" = 0 ] && say "no device allocation failure other than 512 MiB refills" PASS \
  || say "device allocation failures other than 512 MiB refills: $late" FAIL
peak=$(grep -o "reserved peak [0-9.]*" "$L" | awk '{if ($3 > m) m = $3} END{print m+0}')
awk -v p="$peak" 'BEGIN{exit !(p > 0 && p <= 21.98)}' && say "HBM reserved peak $peak GiB <= 21.98 (sub-411229e3 level)" PASS \
  || say "HBM reserved peak $peak GiB <= 21.98 (sub-411229e3 level)" FAIL
cmp -s "$run/source/inference.py" "$pkg/inference.py" && say "device run used this inference.py" PASS || say "device run used this inference.py" FAIL
d=$(diff <(grep -v "^_FROZEN_ENV = " "$run/source/train.py") <(grep -v "^_FROZEN_ENV = " "$pkg/train.py") | wc -l)
[ "$d" = 0 ] && say "device run train.py == package (outside the frozen table)" PASS || say "device run train.py differs from package ($d lines)" FAIL
[ "$fail" = 0 ] && echo "GATE PASS" || echo "GATE FAIL"
exit "$fail"
