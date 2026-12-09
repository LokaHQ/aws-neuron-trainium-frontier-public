"""(150 speed2) CPU check of the speed2 stack (patch_live + patch_xfer on fm3 6a182aee). Never on the device.
F1 all switches off: per-step losses == 6a182aee's (tiny main(), 21 updates)
F2 R150_LIVE_LAZY=1 + EARLY_PREP on CPU: not engaged, losses == base with EARLY_PREP
F3 host memory + pinned stand-ins + D2H_CHUNKS=2: H2D_CHUNKS=2 / 4, D2H_TEMP=1, both -> losses and trained host tables == base
F4 host memory unpinned: H2D_CHUNKS=4 (+ D2H_TEMP, inert without the stage) == base
"""
import re, subprocess, sys, tempfile
sys.path.insert(0, "/mnt/frontier-data/frontier-tmp/150-speed/tests")
import test_patch150 as t
from pathlib import Path
BASE = Path("/home/ubuntu/aws-neuron-trainium-frontier/autoresearch/runs/150-fast-148/support/speed/train_150s_fm3.py")
src = Path(sys.argv[1]).resolve()
scr = tempfile.mkdtemp(prefix="150s2-fm4-", dir="/dev/shm")
ok_all = True
def rep(name, ok, detail=""):
    global ok_all
    ok_all = ok_all and ok
    print(("[PASS] " if ok else "[FAIL] ") + name + ("  " + detail if detail else ""), flush=True)
ema = "No tail EMA samples"
def same(ra, rb, la, lb):
    return (ra == rb == 0) or (ra in (1, -6) and rb in (1, -6) and ema in la and ema in lb)
ra, la, loga, _ = t.run_main(BASE, f"{scr}/base", {}, 21, scr)
rb, lb, logb, _ = t.run_main(src, f"{scr}/off", {}, 21, scr)
rep("F1 all off == 6a182aee", same(ra, rb, loga, logb) and la == lb and len(la) >= 7, f"rc {ra}/{rb}")
rd, ld, logd, _ = t.run_main(BASE, f"{scr}/base_ep", {"R119_SPD2_EARLY_PREP": "1"}, 21, scr)
rc, lc, logc, _ = t.run_main(src, f"{scr}/lazy", {"R150_LIVE_LAZY": "1", "R119_SPD2_EARLY_PREP": "1"}, 21, scr)
rep("F2 LIVE_LAZY on CPU: not engaged, == base", same(rd, rc, logd, logc) and lc == ld and "R150_LIVE_LAZY: not engaged" in logc, f"rc {rd}/{rc}")
hm = {"XB_HOSTMEM": "1", "R149_SCREEN_STEPS": "12", "XB_DEPTH": "5", "XB_PIN": "1", "R149_PIN": "1", "R150_D2H_CHUNKS": "2"}
for label, extra, cases in (("pinned", {}, ({"R150_H2D_CHUNKS": "2"}, {"R150_H2D_CHUNKS": "4"}, {"R150_D2H_TEMP": "1"},
                                              {"R150_H2D_CHUNKS": "2", "R150_D2H_TEMP": "1"})),
                            ("unpinned", {"XB_PIN": "0", "R149_PIN": "0"}, ({"R150_H2D_CHUNKS": "4", "R150_D2H_TEMP": "1"},))):
    e0 = dict(hm, **extra)
    ru, lu, logu, _ = t.run_main(BASE, f"{scr}/hm_base_{label}", e0, 100, scr)
    su = re.findall(r"^HMSTATE (\w+) nonzero (\d+)", logu, re.M)
    for i, c in enumerate(cases):
        rq, lq, logq, _ = t.run_main(src, f"{scr}/hm_{label}_{i}", dict(e0, **c), 100, scr)
        sq = re.findall(r"^HMSTATE (\w+) nonzero (\d+)", logq, re.M)
        good = ru == 0 and rq == 0 and lu == lq and len(lu) >= 6 and len(su) == 1 and su == sq and int(su[0][1]) > 0
        rep(f"F3/4 {label} {c} == base", good, f"rc {ru}/{rq} tables {su} vs {sq}" + ("" if good else logq[-1500:]))
subprocess.run(["rm", "-rf", scr])
print("ALL PASS" if ok_all else "FAILURES")
