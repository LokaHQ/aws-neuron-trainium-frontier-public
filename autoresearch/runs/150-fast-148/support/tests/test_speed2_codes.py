"""(150 speed2) CPU check of patch_codes (R150_H2D_CODES) on f78a0239. Never on the device.
C1 all off == 6a182aee (tiny main())
C2 hm8 int8 host memory (+ fp8 export), pinned stand-ins: R150_H2D_CODES=1 (+ H2D_CHUNKS=4, D2H_TEMP) -> losses and tables == base
C3 native: gather_e4m3_codes -> fp8h decode == gather_e4m3 bitwise on random int8 rows (AVX path and the d != 64 scalar path)
"""
import importlib.util, re, subprocess, sys, tempfile
sys.path.insert(0, "/mnt/frontier-data/frontier-tmp/150-speed/tests")
import test_patch150 as t
from pathlib import Path
import torch
BASE = Path("/home/ubuntu/aws-neuron-trainium-frontier/autoresearch/runs/150-fast-148/support/speed/train_150s_fm3.py")
src = Path(sys.argv[1]).resolve()
scr = tempfile.mkdtemp(prefix="150s2-codes-", dir="/dev/shm")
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
rep("C1 all off == 6a182aee", same(ra, rb, loga, logb) and la == lb and len(la) >= 7, f"rc {ra}/{rb}")
hm = {"XB_HOSTMEM": "1", "R149_SCREEN_STEPS": "12", "XB_DEPTH": "5", "XB_PIN": "1", "R149_PIN": "1", "R150_D2H_CHUNKS": "2",
      "R119_HOSTMEM_INT8": "1", "R119_HOSTMEM_FP8": "1"}
ru, lu, logu, _ = t.run_main(BASE, f"{scr}/hm_base", hm, 100, scr)
su = re.findall(r"^HMSTATE (\w+) nonzero (\d+)", logu, re.M)
for i, c in enumerate(({"R150_H2D_CODES": "1"}, {"R150_H2D_CODES": "1", "R150_H2D_CHUNKS": "4", "R150_D2H_TEMP": "1"})):
    rq, lq, logq, _ = t.run_main(src, f"{scr}/hm_{i}", dict(hm, **c), 100, scr)
    sq = re.findall(r"^HMSTATE (\w+) nonzero (\d+)", logq, re.M)
    good = ru == 0 and rq == 0 and lu == lq and len(lu) >= 6 and len(su) == 1 and su == sq and int(su[0][1]) > 0 \
        and "R150_H2D_CODES: hm8 rows" in logq and "hostmem hm8" in logu
    rep(f"C2 int8 {c} == base", good, f"rc {ru}/{rq} tables {su} vs {sq}" + ("" if good else (logu[-800:] + logq[-1500:])))
spec = importlib.util.spec_from_file_location("cmod", str(src))
m = importlib.util.module_from_spec(spec); sys.modules["cmod"] = m; spec.loader.exec_module(m)
nat = m._native_ext()
g = torch.Generator().manual_seed(5)
bad = []
for d, E in ((64, -6), (64, 0), (48, -4)):
    R, n = 5000, 40000
    wq = torch.randint(-128, 128, (R, d), generator=g, dtype=torch.int32).to(torch.int8)
    ws = (torch.rand(R, generator=g) * 0.05 * 2.0 ** E).float()
    ws[:7] = 0.0; ws[7:20] *= 1e4   # zero rows and saturating rows
    keys = torch.randint(0, R, (n,), generator=g, dtype=torch.int64)
    ref = torch.zeros((n, d), dtype=torch.bfloat16)
    nat.gather_e4m3(keys, wq, ws, ref, 2.0 ** -E, 2.0 ** E)
    b = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).to(torch.float32)
    lut16 = (b * (2.0 ** -E)).to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
    codes = torch.zeros((n, d), dtype=torch.uint8)
    nat.gather_e4m3_codes(keys, wq, ws, lut16, codes, 2.0 ** -E, 2.0 ** E)
    dec = m.hostmem_fp8_decode(codes, m.hostmem_fp8_lut(E))
    eq = torch.equal(dec.view(torch.int16), ref.view(torch.int16))
    if not eq:
        bad.append((d, E, int((dec.view(torch.int16) != ref.view(torch.int16)).sum())))
rep("C3 native codes -> decode == bf16 gather (bit patterns)", not bad, f"mismatches {bad}")
subprocess.run(["rm", "-rf", scr])
print("ALL PASS" if ok_all else "FAILURES")
