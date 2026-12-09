"""(150 speed2) CPU check of patch_live (R150_LIVE_LAZY) on top of patch_push. Never on the device.
L1 all switches off: per-step losses == 6a182aee's (tiny main())
L2 R150_LIVE_LAZY=1 + R119_SPD2_EARLY_PREP=1 on CPU: not engaged (message), losses == 6a182aee's
L3 _fp8_prep_all_bf16(bf16 views) == _fp8_prep_all(fp32 live) bitwise, outputs never alias the inputs
L4 refresh_fp8_preps from gathered views == from live (cache contents bitwise), cache-miss / invalid guards raise
L5 R150_LIVE_LAZY=1 without R119_SPD2_EARLY_PREP on CPU: still runs (guard applies only when engaged? no: refuses)
"""
import importlib.util, os, re, subprocess, sys, tempfile
sys.path.insert(0, "/mnt/frontier-data/frontier-tmp/150-speed/tests")
import test_patch150 as t
from pathlib import Path
import torch
BASE = Path("/home/ubuntu/aws-neuron-trainium-frontier/autoresearch/runs/150-fast-148/support/speed/train_150s_fm3.py")
src = Path(sys.argv[1]).resolve()
scr = tempfile.mkdtemp(prefix="150s2-live-", dir="/dev/shm")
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
rep("L1 all off == 6a182aee", same(ra, rb, loga, logb) and la == lb and len(la) >= 7, f"rc {ra}/{rb}")
rc, lc, logc, _ = t.run_main(src, f"{scr}/lazy", {"R150_LIVE_LAZY": "1", "R119_SPD2_EARLY_PREP": "1"}, 21, scr)
rd, ld, logd, _ = t.run_main(BASE, f"{scr}/base_ep", {"R119_SPD2_EARLY_PREP": "1"}, 21, scr)
rep("L2 LIVE_LAZY on CPU: not engaged, losses == base", same(rd, rc, logd, logc) and lc == ld and len(lc) >= 7
    and "R150_LIVE_LAZY: not engaged" in logc, f"rc {rd}/{rc}" + ("" if lc == ld else logc[-1500:]))
re_, le, loge, _ = t.run_main(src, f"{scr}/lazy_noep", {"R150_LIVE_LAZY": "1"}, 21, scr)
rep("L5 LIVE_LAZY without EARLY_PREP refuses", re_ != 0 and "needs R119_SPD2_EARLY_PREP" in loge, f"rc {re_}")
# unit checks on the module
spec = importlib.util.spec_from_file_location("livemod", str(src))
m = importlib.util.module_from_spec(spec); sys.modules["livemod"] = m; spec.loader.exec_module(m)
g = torch.Generator().manual_seed(3)
shapes = [(4608, 1536), (1536, 1536), (1536, 4608)]
L = 3
live_parts = []
for i in range(L):
    for sh in [(4608, 1536), (6144, 1536), (1536, 6144), (1536, 1536)]:
        live_parts.append((torch.randn(sh, generator=g) * 0.02).to(torch.bfloat16).float())
live = torch.cat([p.reshape(-1) for p in live_parts])
gathered = live.to(torch.bfloat16)
views, ws, off = [], [], 0
for p in live_parts:
    n = p.numel(); ws.append(live[off:off + n].view(p.shape)); views.append(gathered[off:off + n].view(p.shape)); off += n
q, fc, pr, ap = ws[0::4], ws[1::4], ws[2::4], ws[3::4]
qb, fcb, prb, apb = views[0::4], views[1::4], views[2::4], views[3::4]
A = m._fp8_prep_all(q, fc, pr, ap); B = m._fp8_prep_all_bf16(qb, fcb, prb, apb)
fa = [x for grp in A for item in grp for x in (item if isinstance(item, tuple) else (item,))]
fb = [x for grp in B for item in grp for x in (item if isinstance(item, tuple) else (item,))]
eq = len(fa) == len(fb) and all(a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b) for a, b in zip(fa, fb))
gp = gathered.untyped_storage().data_ptr()
alias = any(x.untyped_storage().data_ptr() == gp for x in fb)
rep("L3 bf16 prep == fp32 prep bitwise, no alias", eq and not alias, f"{len(fa)} tensors, alias {alias}")
# L4: refresh_fp8_preps with fake blocks
class W:  # holder with .weight
    def __init__(self, w): self.weight = w
class Blk:
    def __init__(self, i):
        self.attn = type("A", (), {})(); self.mlp = type("M", (), {})()
        self.attn.c_qkv, self.mlp.c_fc, self.mlp.c_proj, self.attn.c_proj = W(q[i]), W(fc[i]), W(pr[i]), W(ap[i])
blocks = [Blk(i) for i in range(L)]
m._COMPILED_FP8_PREP_ALL = m._fp8_prep_all
m.refresh_fp8_preps(blocks); ref = {k: v for k, v in m._FP8_PREP_CACHE.items()}
vmap = {}
for wl, vl in ((q, qb), (fc, fcb), (pr, prb), (ap, apb)):
    for w, v in zip(wl, vl): vmap[id(w)] = v
m._LIVE150.update(views=vmap, stale=True, valid=True)
m._COMPILED_FP8_PREP_ALL_BF16 = m._fp8_prep_all_bf16
m.refresh_fp8_preps(blocks); new = {k: v for k, v in m._FP8_PREP_CACHE.items()}
def flat(v): return list(v) if isinstance(v, tuple) else [v]
eq4 = ref.keys() == new.keys() and all(all(torch.equal(a, b) for a, b in zip(flat(ref[k]), flat(new[k]))) for k in ref)
miss = False
try:
    m._FP8_PREP_CACHE.get(12345)
except RuntimeError:
    miss = True
m._LIVE150["valid"] = False
inval = False
try:
    m.refresh_fp8_preps(blocks)
except RuntimeError:
    inval = True
m._LIVE150.update(stale=False)
nomiss = m._FP8_PREP_CACHE.get(12345) is None
rep("L4 refresh from gathered == from live; guards", eq4 and miss and inval and nomiss, f"eq {eq4} miss {miss} inval {inval} nomiss {nomiss}")
subprocess.run(["rm", "-rf", scr])
print("ALL PASS" if ok_all else "FAILURES")
