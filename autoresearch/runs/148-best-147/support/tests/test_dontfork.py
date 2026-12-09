#!/usr/bin/env python3
"""(148) CPU check of the DONTFORK fix: _hm8_private from a source file, first touch, fork a child (multiprocessing
'fork', as _mined_in_process), parent writes every page, compare system anon growth (base doubles, patched does not);
child exits cleanly; values read back. Usage: test_dontfork.py TRAIN_PY"""
import importlib.util, sys, time, json, multiprocessing as mp, os
spec = importlib.util.spec_from_file_location("t148x", sys.argv[1]); m = importlib.util.module_from_spec(spec)
sys.modules["t148x"] = m; spec.loader.exec_module(m)
import torch
def anon_kb():
    with open("/proc/self/smaps_rollup") as f:
        return {l.split(":")[0]: int(l.split()[1]) for l in f if l.split(":")[0] in ("Anonymous", "AnonHugePages", "Rss")}
def child(q):
    q.put(os.getpid()); time.sleep(20); os._exit(0)
keep = []
n = 1 << 31   # 2 GiB
t = m._hm8_private((n,), torch.int8, keep)
t.zero_()
a0 = anon_kb()
ctx = mp.get_context("fork"); q = ctx.Queue(); p = ctx.Process(target=child, args=(q,), daemon=True); p.start(); cpid = q.get()
time.sleep(0.5)
t[::4096].fill_(7)   # the owner writes every page after the fork
a1 = anon_kb()
with open(f"/proc/{cpid}/smaps_rollup") as f:
    child_anon = {l.split(":")[0]: int(l.split()[1]) for l in f if l.split(":")[0] in ("Anonymous", "Rss")}
ok_vals = bool((t[::4096] == 7).all()) and int(t[1].item()) == 0
p.terminate(); p.join(5)
res = {"source": sys.argv[1], "parent_before_fork_kb": a0, "parent_after_writes_kb": a1, "child_kb": child_anon,
       "child_exit": p.exitcode, "values_ok": ok_vals}
print(json.dumps(res))
