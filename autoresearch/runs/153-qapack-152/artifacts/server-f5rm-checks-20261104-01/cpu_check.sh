#!/usr/bin/env bash
# (session 89da461a) CPU check of the f5rm package vs the f5r package: builder's tiny CPU main (depth 5, 12 updates).
repo=/home/ubuntu/aws-neuron-trainium-frontier; B=$repo/autoresearch/runs/153-qapack-152/artifacts; A=/mnt/frontier-data/frontier-tmp/154-agents/f5rm
sup=$repo/autoresearch/runs/150-fast-148/support
source /home/ubuntu/workspace/native_venv/bin/activate
PYTHONPATH="$repo/autoresearch/runs/00-baseline/out/probe/probe-600-01/runtime-deps:$repo"
run() { # name src
  W=/dev/shm/frontier-f5rm-$1; rm -rf $W; mkdir -p $W/tmp
  ( cd $W && env -i XB_DEPTH=5 XB_EMBD=1024 XB_HOSTMEM=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 NEURON_PLATFORM_TARGET_OVERRIDE=trn2 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
      PYTHONPATH="$PYTHONPATH" PATH="$PATH" HOME="$HOME" HOSTMEM_SHM_ROOT=$W/shm TMPDIR=$W/tmp XB_SRC="$2" nice -n 19 python3 $sup/tests/cpu_main_runner.py $W/run 12 ) > $A/cpu-$1.log 2>&1
  echo "$1 rc=$?" >> $A/cpu.done; rm -rf $W
}
: > $A/cpu.done
run f5r $B/submission-f5r-20261103-01/train.py &
run f5rm $B/submission-f5rm-20261104-01/train.py &
wait
for f in f5r f5rm; do { grep '^step ' $A/cpu-$f.log | awk '{print $2, $5}'; grep '^HMSTATE ' $A/cpu-$f.log; } > $A/$f.txt; done
cmp -s $A/f5r.txt $A/f5rm.txt && echo "LOSSES+HMSTATE EQUAL" >> $A/cpu.done || echo "DIFFER" >> $A/cpu.done
grep -c '^0' $A/f5rm.txt >> $A/cpu.done
grep -E "f5rm|EMA FALLBACK|No tail EMA|Traceback|Error" $A/cpu-f5rm.log | head -12 >> $A/cpu.done
grep -E "No tail EMA|Traceback" $A/cpu-f5r.log | head -3 >> $A/cpu.done
echo ALLDONE >> $A/cpu.done
