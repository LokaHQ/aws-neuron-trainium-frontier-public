#!/usr/bin/env python3
"""(149 ngram21) CPU checks of store v2.1 in a patched train.py (refuses to run without the CPU guard env; run it under
nodev.sh, which also refuses any /dev/neuron* open). Usage: test_ngram21.py TRAIN_PY
M1  two-choice round trip under capacity: every row placed; stored contexts hit with their token and count code; no zero
    fingerprint; b2 in b1's superblock; positions t < L-1 never hit; unrelated contexts (almost) never hit
M2  over capacity (1.5 x slots): load > 0.97; all rows ranked inside the top 0.7 x slots placed; placed rows hit
M3  worker split: the table built range by range (ngram21_part / ngram21_range, 1-5 parts, partial last superblock)
    equals the whole-table build bitwise; ranges tile the buckets
M4  ngram21_threshold: offers the whole crossing bin (rows >= cap), the lowest edge when everything is short
M5  ngram21_prev equals a brute-force loop and reads idx[.. t] only
M6  mixture (2c+prev, 2c+cc, prev only): normalised, equals the reference (1 - w) p + w onehot, misses keep log_softmax
M7  causal: tokens after a cut changed -> every earlier output bit-identical (all variants)
M8  batch-independent: rows scored alone equal rows scored in the batch (bitwise)
M9  prev fit: trust follows the row history (w[prev right] > w[prev wrong]), lowers BPB; a wrong store gets w < 0.05
M10 switches off: ngram21_lookup(two_choice=False) / ngram21_mix_logits(False, False) / NgramStore2(fmt "v2") are store
    v2's functions bitwise; NgramStore2 variants read their flags; meta build + assign adoption; bytes == v2, <= 1 GiB
M11 module switches and saved config for every combination; R149_NGRAM_2C without R119_NGRAM_V2 refused
M12 ngram_finalize end to end (fake counter + fit ring) for v2+2c+prev and v2+2c+cc
M13 the real counting workers (NgramCounter on a synthetic one-shard corpus, doorkeeper, dump, merge, threshold, fill):
    v2 / 2C / overfill tables are identical for 1 and 3 workers; 2C and overfill fill more than v2 and hit more
M11 also: R149_NGRAM_OVERFILL keeps ngram_format "v2" (scoring unchanged); the new switches without v2 are refused"""
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile

if os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD") != "0" or os.environ.get("NEURON_PLATFORM_TARGET_OVERRIDE") != "trn2":
    sys.exit("set TORCH_DEVICE_BACKEND_AUTOLOAD=0 NEURON_PLATFORM_TARGET_OVERRIDE=trn2")
import numpy as np  # noqa: E402
import torch  # noqa: E402

FAIL = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)
    if not cond:
        FAIL.append(name)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


if len(sys.argv) > 2 and sys.argv[2] == "switches":   # M11 child
    try:
        T = load(sys.argv[1], "t")
    except ValueError as e:
        print("VALUEERROR", str(e)[:60])
        sys.exit(0)
    cd = T._fp8h_config_dict(T.build_config()) if T.NGRAM else {}
    print("CONFIGKEY", cd.get("ngram_format", "absent"))
    print("SWITCHES", T.NGRAM_V2, T.NGRAM_2C, T.NGRAM_OVERFILL, T.NGRAM_GATE, T.NGRAM_FILL, T.build_config().ngram_format if T.NGRAM else "-")
    sys.exit(0)

if len(sys.argv) > 2 and sys.argv[2] == "counter":   # M13 child: one real NgramCounter run on the synthetic shard
    import prepare
    shard = sys.argv[3]
    prepare._paths_for_split = lambda split, shard_ids=None: [__import__("pathlib").Path(shard)]
    T = load(sys.argv[1], "t")
    _prio, rows_dir = T.ngram2_priority, sys.argv[5]

    def _save(rows, tie=0.0):   # every worker saves its candidate rows (the parent rebuilds the whole table from them)
        np.savez(f"{rows_dir}/rows_{os.getpid()}.npz", **rows)
        return _prio(rows, tie)
    T.ngram2_priority = _save
    c = T.NgramCounter(64, f"t{os.getpid()}")
    c.go()
    try:
        import time
        t0 = time.monotonic()
        while not (c.shared.ctl[8:8 + T.NGRAM_WORKERS] != 0).all() and time.monotonic() - t0 < 600:
            time.sleep(0.2)   # the workers read every row group, then start the build on their own
        table, st = c.finalize(timeout=600)
    finally:
        c.close()
    np.save(sys.argv[4], table.numpy())
    print("STATS", json.dumps(st))
    sys.exit(0)

os.environ.update({"R119_NGRAM": "1", "R119_NGRAM_V2": "1", "R149_NGRAM_2C": "1", "R119_NGRAM_GATE": "prev"})
T = load(sys.argv[1], "t149")
rng = np.random.default_rng(149)
L, WAYS, SB = 12, 16, T.NG21_SB


def rows_from(x, cmin=3):
    hs, _v = T.ngram_hashes(x, (L,))
    keys = ((hs[L][:, L - 1:-1] >> np.uint64(15)) << np.uint64(15)) | x[:, L:].astype(np.uint64)
    u, m = np.unique(keys.reshape(-1), return_counts=True)
    p = m >= cmin
    return T.ngram2_select(u[p], (m[p] - 2).astype(np.uint32), cmin, 0.5)


# M1
NB = 2 * SB + 1000          # a partial last superblock
base_rows = rng.integers(0, 200, (40, 400))
x = base_rows[rng.integers(0, 40, 128)].copy()
flip = rng.random(x.shape) < 0.02
x[flip] = rng.integers(0, 200, int(flip.sum()))
rows = rows_from(x)
pr = T.ngram2_priority(rows)
tab, st = T.ngram21_build_table(NB, rows["ctx"], rows["tok"], rows["occ"], pr)
hit, tok, cc = T.ngram21_lookup(tab, x, L)
hs, _v = T.ngram_hashes(x, (L,))
ctx_of = {int(c >> np.uint64(15)): (int(t), int(o)) for c, t, o in zip(rows["ctx"], rows["tok"], rows["occ"])}
ok, nh = True, 0
for r in range(x.shape[0]):
    for t in range(L - 1, x.shape[1]):
        k = int(hs[L][r, t] >> np.uint64(15))
        if k in ctx_of:
            nh += 1
            ok &= bool(hit[r, t]) and tok[r, t] == ctx_of[k][0] and cc[r, t] == T.ngram2_cc(ctx_of[k][1])
b1, b2, _fp = T.ngram21_buckets(rows["ctx"], NB)
tu = tab.view(np.uint32)
check("M1 round trip", ok and nh > 0 and st["entries_kept"] == rows["ctx"].shape[0] and not hit[:, :L - 1].any()
      and (tu[tu != 0] >> 17).min() > 0 and tab.shape == (NB, WAYS) and bool(((b1 // SB) == (b2 // SB)).all())
      and int(b2.max()) < NB and float((b1 != b2).mean()) > 0.99,
      f"{nh} stored-context positions, {st['entries_kept']} rows placed, load {st['load']:.3f}")
miss = rng.integers(1000, 30000, (16, 512))
check("M1 misses", float(T.ngram21_lookup(tab, miss, L)[0].mean()) < 0.002,
      f"false hits {float(T.ngram21_lookup(tab, miss, L)[0].mean()):.5f}")

# M2 over capacity
NB2 = 3 * SB
n = int(1.5 * NB2 * WAYS)
ctx2 = (rng.integers(0, 2 ** 64, n, dtype=np.uint64) >> np.uint64(15)) << np.uint64(15)
tok2 = rng.integers(0, 32768, n)
occ2 = rng.integers(3, 100, n)
pri2 = np.log2(occ2) + rng.random(n) * 1e-3
tab2, st2 = T.ngram21_build_table(NB2, ctx2, tok2, occ2, pri2)
order = np.argsort(-pri2, kind="stable")
sbs = T.ngram21_buckets(ctx2, NB2)[0] // SB
rank_sb = np.empty(n, np.int64)
for s in range(3):   # rank inside its superblock by priority
    ix = order[sbs[order] == s]
    rank_sb[ix] = np.arange(ix.size)
top = rank_sb < int(0.7 * SB * WAYS)


def placed(table, ctxs, toks, occs, nb):
    t = table.view(np.uint32)
    a, b, fp = T.ngram21_buckets(ctxs, nb)
    ent = ((fp << np.uint64(17)) | (toks.astype(np.uint64) << np.uint64(2)) | T.ngram2_cc(occs).astype(np.uint64)) \
        .astype(np.uint32)
    return (t[a] == ent[:, None]).any(1) | (t[b] == ent[:, None]).any(1)


pl = placed(tab2, ctx2, tok2, occ2, NB2)
check("M2 over capacity", st2["load"] > 0.97 and bool(pl[top].all()) and int(pl.sum()) == st2["entries_kept"],
      f"load {st2['load']:.4f}, top-0.7 placed {pl[top].mean():.4f}, kept {st2['entries_kept']} of {n}")
v2tab, v2st = T.ngram2_build_table(NB2, ctx2, tok2, occ2, pri2)
pl1 = (lambda t, a, fp, ent: (t[a] == ent[:, None]).any(1))(
    v2tab.view(np.uint32), *T.ngram2_bucket_fp(ctx2, NB2),
    ((T.ngram2_bucket_fp(ctx2, NB2)[1] << np.uint64(17)) | (tok2.astype(np.uint64) << np.uint64(2))
     | T.ngram2_cc(occ2).astype(np.uint64)).astype(np.uint32))
check("M2 vs single choice (overfill)", v2st["load"] > 0.99 and pl[top].mean() > pl1[top].mean(),
      f"v2 load {v2st['load']:.4f} (top-0.7 kept {pl1[top].mean():.4f}) -> v2.1 {st2['load']:.4f} ({pl[top].mean():.4f})")

# M3 worker split
for NBx in (NB, NB2, 5 * SB - 7):
    m = int(1.2 * NBx * WAYS)
    cx = (rng.integers(0, 2 ** 64, m, dtype=np.uint64) >> np.uint64(15)) << np.uint64(15)
    tx, ox = rng.integers(0, 32768, m), rng.integers(3, 40, m)
    px = np.log2(ox)
    whole, _s = T.ngram21_build_table(NBx, cx, tx, ox, px)
    good = True
    for parts in (1, 2, 3, 5):
        part = T.ngram21_part(cx, NBx, parts)
        out = np.zeros_like(whole)
        prev_hi = 0
        for w in range(parts):
            lo, hi = T.ngram21_range(w, NBx, parts)
            good &= lo == prev_hi
            prev_hi = hi
            sel = part == w
            sub, _s = T.ngram21_build_table(NBx, cx[sel], tx[sel], ox[sel], px[sel], lo, hi)
            out[lo:hi] = sub
        good &= prev_hi == NBx and bool((out == whole).all())
    check(f"M3 worker split NB={NBx}", good)

# M4 threshold
cfg = {"hist_range": (-16.0, 48.0), "hist_bins": 4096, "fill": 1.0, "buckets": 100, "ways": 16}
edges = np.linspace(-16, 48, 4097)
hist = np.zeros(4096, np.int64)
hist[1000], hist[1100], hist[1200] = 1000, 900, 300          # cap 1600: top bin 300 < cap, +900 = 1200 < cap, +1000 >= cap
thr = T.ngram21_threshold(hist, cfg)
check("M4 threshold reach", thr == float(edges[1000]) and T.ngram_threshold(hist, dict(cfg, fill=0.92)) > thr,
      f"thr {thr} (v2's {T.ngram_threshold(hist, dict(cfg, fill=0.92))})")
check("M4 threshold short", T.ngram21_threshold(hist, dict(cfg, buckets=1000)) == float(edges[0]))

# M5 prev
hb = rng.random((8, 300)) < 0.3
tb_ = rng.integers(0, 5, (8, 300))
xb = rng.integers(0, 5, (8, 300))
pv = T.ngram21_prev(hb, tb_, xb)
ref = np.zeros_like(pv)
for r in range(8):
    last = -1
    for t in range(300):
        ref[r, t] = 0 if last < 0 else (1 if tb_[r, last] == xb[r, last + 1] else 2)
        if hb[r, t]:
            last = t
xb2 = xb.copy()
xb2[:, 151:] = rng.integers(0, 5, (8, 149))
hb2, tb2 = hb.copy(), tb_.copy()
hb2[:, 151:] = rng.random((8, 149)) < 0.5
tb2[:, 151:] = 0
check("M5 prev reference + causal", bool((pv == ref).all()) and set(np.unique(pv)) <= {0, 1, 2}
      and bool((T.ngram21_prev(hb2, tb2, xb2)[:, :152] == pv[:, :152]).all()))

# M6-M8 mixture
NBm = 4096
xm = base_rows[rng.integers(0, 8, 48)][:, :300].copy() % 64
rows_m = rows_from(xm)
tabm, _s = T.ngram21_build_table(NBm, rows_m["ctx"], rows_m["tok"], rows_m["occ"], T.ngram2_priority(rows_m))
G = torch.tensor(rng.normal(0, 1.5, (4, 16)), dtype=torch.float32)
logits = torch.tensor(rng.normal(0, 3, (48, 300, 64)), dtype=torch.float32)
idx = torch.as_tensor(xm)
for name, two, gp in (("2c+prev", True, True), ("2c+cc", True, False), ("prev", False, True)):
    out = T.ngram21_mix_logits(logits, idx, tabm, G, L, two, gp)
    hit, tok, cc = T.ngram21_lookup(tabm, xm, L, two)
    lp = torch.log_softmax(logits, -1).double()
    p = lp.exp()
    if gp:
        gl = G.double().numpy().reshape(-1)[cc * 16 + T.ngram21_prev(hit, tok, xm)]
    else:
        pmax, am = p.max(-1)
        gl = G.double().numpy().reshape(-1)[T.ngram2_gate_index(cc, am.numpy() == tok, pmax.numpy())]
    w = torch.as_tensor(1 / (1 + np.exp(-gl)) * hit)
    q = (1 - w)[..., None] * p
    q[torch.arange(48)[:, None], torch.arange(300)[None], torch.as_tensor(tok)] += w
    check(f"M6 {name} normalised + reference + misses", hit.mean() > 0.2
          and float(torch.logsumexp(out.double(), -1).abs().max()) < 1e-5
          and float((out.double() - torch.log(q)).abs().max()) < 1e-4
          and float((out.double() - lp)[~torch.as_tensor(hit)].abs().max()) < 1e-6,
          f"hits {hit.mean():.3f}, max err {float((out.double() - torch.log(q)).abs().max()):.2e}")
    cut = 150
    x2 = xm.copy()
    x2[:, cut:] = x2[:, cut:][:, ::-1]
    lg2 = logits.clone()
    lg2[:, cut:] = torch.flip(lg2[:, cut:], [1])
    out2 = T.ngram21_mix_logits(lg2, torch.as_tensor(x2), tabm, G, L, two, gp)
    check(f"M7 {name} causal", float((out[:, :cut] - out2[:, :cut]).abs().max()) == 0.0)
    one = torch.cat([T.ngram21_mix_logits(logits[r:r + 1], idx[r:r + 1], tabm, G, L, two, gp) for r in range(0, 48, 5)])
    check(f"M8 {name} batch-independent", float((one - out[0:48:5]).abs().max()) == 0.0)

# M9 prev fit
nf = 300000
R9, J9 = 300, 1000
hitf = rng.random((R9, J9)) < 0.05
tokf = rng.integers(0, 100, (R9, J9))
rel = rng.random(R9) < 0.6                         # rows whose hints are reliable (the "duplicate document" rows)
pr_right = np.where(rel[:, None], 0.97, 0.3)
yf = np.where(hitf & (rng.random((R9, J9)) < pr_right), tokf, rng.integers(0, 100, (R9, J9)))
xf = np.concatenate([np.zeros((R9, 1), np.int64), yf[:, :-1]], 1)   # idx[t + 1] = y[t]
pv9 = T.ngram21_prev(hitf, tokf, xf)
pyf = np.where(yf == tokf, 0.2, 0.3)
nbf = np.full((R9, J9), 4.0)
ccf = rng.integers(0, 4, (R9, J9))
Gp, fs = T.ngram21_fit_prev(hitf, tokf, ccf, pv9, yf, pyf, nbf)
wv = torch.sigmoid(Gp[:, :3]).numpy()
check("M9 prev fit trust", fs["fit_bpb_mixed"] < fs["fit_bpb_model"] - 0.005 and bool((wv[:, 1] > wv[:, 2] + 0.2).all())
      and bool((Gp[:, 3:] == Gp[:, 3:4]).all()),
      f"{fs['fit_bpb_model']:.4f} -> {fs['fit_bpb_mixed']:.4f}; w[cc, none/right/wrong] {np.round(wv, 2).tolist()}")
Gc, fsc = T.ngram2_fit(hitf, tokf, ccf, yf, pyf, pyf, tokf, nbf, gate="cc")
check("M9 prev beats cc on row-structured trust", fs["fit_bpb_mixed"] < fsc["fit_bpb_mixed"] - 0.001,
      f"cc {fsc['fit_bpb_mixed']:.4f} vs prev {fs['fit_bpb_mixed']:.4f}")
Gb, fsb = T.ngram21_fit_prev(hitf, tokf, ccf, pv9, rng.integers(100, 200, (R9, J9)), np.full((R9, J9), 0.3), nbf)
check("M9 wrong store", fsb["fit_bpb_mixed"] - fsb["fit_bpb_model"] < 1e-4 and float(torch.sigmoid(Gb).max()) < 0.05,
      f"{fsb['fit_bpb_model']:.5f} -> {fsb['fit_bpb_mixed']:.5f}")

# M10 switches off / store variants / bytes
tab1, _s = T.ngram2_build_table(NBm, rows_m["ctx"], rows_m["tok"], rows_m["occ"], T.ngram2_priority(rows_m))
a1 = T.ngram2_lookup(tab1, xm, L)
a2 = T.ngram21_lookup(tab1, xm, L, False)
o1 = T.ngram2_mix_logits(logits, idx, tab1, G, L)
o2 = T.ngram21_mix_logits(logits, idx, tab1, G, L, False, False)
s_v2 = T.NgramStore2(NBm, L)
s_v2.table.copy_(torch.from_numpy(tab1.copy()))
s_v2.weights.copy_(G)
o3 = s_v2.mix(logits, idx, (L,), 1)
s_all = T.NgramStore2(NBm, L, "v2+2c+prev")
s_all.table.copy_(torch.from_numpy(tabm.copy()))
s_all.weights.copy_(G)
o4 = s_all.mix(logits, idx, (L,), 1)
check("M10 switches off = store v2 (bitwise)", all(bool((u == v).all()) for u, v in zip(a1, a2))
      and bool(torch.equal(o1, o2)) and bool(torch.equal(o1, o3)) and (s_v2.two_choice, s_v2.gate_prev) == (False, False))
check("M10 store variant flags", (s_all.two_choice, s_all.gate_prev) == (True, True)
      and T.ngram21_flags("v2+2c") == (True, False) and T.ngram21_flags("v2+prev") == (False, True)
      and T.ngram21_flags("v2") == (False, False)
      and bool(torch.equal(o4, T.ngram21_mix_logits(logits, idx, tabm, G, L, True, True))))
T._HOSTMEM_BUILD_DEVICE = "meta"
s2 = T.NgramStore2(T.NGRAM_BUCKETS, 12, "v2+2c+prev")
T._HOSTMEM_BUILD_DEVICE = "cpu"
s2.load_state_dict({"table": torch.zeros((T.NGRAM_BUCKETS, 16), dtype=torch.int32), "weights": Gp}, strict=True,
                   assign=True)
nbytes = sum(v.numel() * v.element_size() for v in s2.state_dict().values())
other = 262_144   # the 148 model's other non-parameter buffers (run 148's log: 1,072,955,648 - store v2's 1,072,693,504)
check("M10 adopt + bytes", s2.ready() and nbytes == 16760832 * 16 * 4 + 4 * 16 * 4
      and nbytes + other + T.NGRAM_SIZE_MARGIN <= T.NGRAM_ALLOWANCE,
      f"store {nbytes:,} (= v2) + other {other:,} + margin {T.NGRAM_SIZE_MARGIN:,} = "
      f"{nbytes + other + T.NGRAM_SIZE_MARGIN:,} <= {T.NGRAM_ALLOWANCE:,}")

# M11 module switches
env0 = {k: v for k, v in os.environ.items() if not k.startswith(("R119_", "R149_"))}


def child(**kw):
    o = subprocess.run([sys.executable, __file__, sys.argv[1], "switches"], env=dict(env0, **kw), capture_output=True,
                       text=True)
    lines = [s for s in o.stdout.splitlines() if s.startswith(("SWITCHES", "CONFIGKEY", "VALUEERROR"))]
    return lines or [o.stderr[-500:]]


V = {"R119_NGRAM": "1", "R119_NGRAM_V2": "1"}
exp = [(V, ["CONFIGKEY v2", "SWITCHES True False False cc 0.92 v2"]),
       (dict(V, R149_NGRAM_2C="1"), ["CONFIGKEY v2+2c", "SWITCHES True True False cc 1.0 v2+2c"]),
       (dict(V, R149_NGRAM_OVERFILL="1"), ["CONFIGKEY v2", "SWITCHES True False True cc 1.0 v2"]),
       (dict(V, R119_NGRAM_GATE="prev"), ["CONFIGKEY v2+prev", "SWITCHES True False False prev 0.92 v2+prev"]),
       (dict(V, R149_NGRAM_OVERFILL="1", R119_NGRAM_GATE="prev"),
        ["CONFIGKEY v2+prev", "SWITCHES True False True prev 1.0 v2+prev"]),
       (dict(V, R149_NGRAM_2C="1", R119_NGRAM_GATE="prev", R119_NGRAM_FILL="1.1"),
        ["CONFIGKEY v2+2c+prev", "SWITCHES True True False prev 1.1 v2+2c+prev"]),
       ({"R119_NGRAM": "1"}, ["CONFIGKEY absent", "SWITCHES False False False cc 0.92 v1"])]
for e, want in exp:
    got = child(**e)
    check(f"M11 switches {sorted(e.items())}", got == want, str(got))
for e in ({"R119_NGRAM": "1", "R149_NGRAM_2C": "1"}, {"R119_NGRAM": "1", "R149_NGRAM_OVERFILL": "1"},
          {"R119_NGRAM": "1", "R119_NGRAM_GATE": "prev"}, dict(V, R149_NGRAM_2C="1", R119_NGRAM_FILL="0")):
    got = child(**e)
    check(f"M11 refused {sorted(e.items())}", len(got) == 1 and got[0].startswith("VALUEERROR (ngram21)"), str(got))

# M12 finalize end to end
import torch.nn as nn  # noqa: E402
from types import SimpleNamespace  # noqa: E402


class _M(nn.Module):
    def __init__(self, fmt):
        super().__init__()
        self.config = SimpleNamespace(ngram_orders=(L,), ngram_topm=1, ngram_format=fmt)
        self.ngram = T.NgramStore2(NBm, L, fmt)


class _C:
    def finalize(self):
        return torch.from_numpy(tabm.copy()), {"tokens_counted": 0}


xb = torch.as_tensor(xm[:32]).to(torch.int32)
yb = torch.as_tensor(np.concatenate([xm[:32, 1:], xm[:32, :1]], 1))
lg = torch.tensor(rng.normal(0, 2, (32 * 300, 64)), dtype=torch.float32)
for gate, fmt in (("prev", "v2+2c+prev"), ("cc", "v2+2c")):
    T.NGRAM_GATE = gate
    fit = T.NgramFit()
    fit.add((xb, yb), T._ngram_cap_eager(T.LOGIT_SOFTCAP * torch.tanh(lg / T.LOGIT_SOFTCAP), yb.reshape(-1)))
    m = _M(fmt)
    stt = T.ngram_finalize(m, _C(), fit)
    check(f"M12 finalize {fmt}", m.ngram.ready() and stt["fit_hit_positions"] > 0
          and stt["fit_bpb_mixed"] < stt["fit_bpb_model"] and (gate != "prev" or len(stt["fit_prev_hits"]) == 3),
          f"{stt['fit_bpb_model']:.4f} -> {stt['fit_bpb_mixed']:.4f}, hits {stt['fit_hits']}")
T.NGRAM_GATE = "prev"

# M13 the real counting workers on a synthetic shard
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

work = tempfile.mkdtemp(prefix="m13-", dir=os.environ.get("M13_DIR", "/mnt/frontier-data/frontier-tmp/149-research/store21"))
words = [f"w{i}" for i in range(3000)]
docs_base = [" ".join(rng.choice(words, 120)) for _ in range(1500)]
docs = [docs_base[i] for i in rng.integers(0, 1500, 6000)]         # each base document ~4 times
shard = f"{work}/shard_06499.parquet"
pq.write_table(pa.table({"text": docs}), shard, row_group_size=500)
res13 = {}
for name, extra in (("v2_w1", {}), ("v2_w3", {}), ("v2c_w1", {"R149_NGRAM_2C": "1"}), ("v2c_w3", {"R149_NGRAM_2C": "1"}),
                    ("ovf_w1", {"R149_NGRAM_OVERFILL": "1"}), ("ovf_w3", {"R149_NGRAM_OVERFILL": "1"})):
    e = dict(env0, R119_NGRAM="1", R119_NGRAM_V2="1", R119_NGRAM_WORKERS=name[-1], R119_NGRAM_BUCKETS=str(SB + 77),
             R119_NGRAM_BITS1="24", R119_NGRAM_BITS2="22", R119_NGRAM_SHM_ROOT=work, R119_NGRAM_NICE="0", **extra)
    os.makedirs(f"{work}/rows_{name}")
    o = subprocess.run([sys.executable, __file__, sys.argv[1], "counter", shard, f"{work}/{name}.npy",
                        f"{work}/rows_{name}"], env=e, capture_output=True, text=True, timeout=900)
    st = [s for s in o.stdout.splitlines() if s.startswith("STATS")]
    res13[name] = json.loads(st[0][6:]) if st else {"error": (o.stdout + o.stderr)[-800:]}
    print(name, res13[name], flush=True)
ok13 = all("error" not in v for v in res13.values())
if ok13:
    t = {k: np.load(f"{work}/{k}.npy") for k in res13}
    import prepare  # noqa: E402
    import pickle  # noqa: E402
    with open(prepare.TOKENIZER_DIR / "tokenizer.pkl", "rb") as fh:
        enc = pickle.load(fh)
    bos = enc.encode_single_token("<|bos|>")
    toks = [np.asarray([bos] + enc.encode_ordinary(d)) for d in docs_base[:200]]
    hits2c = np.mean(np.concatenate([T.ngram21_lookup(t["v2c_w1"], z[None], L)[0][0] for z in toks]))
    hitsv2 = np.mean(np.concatenate([T.ngram2_lookup(t["v2_w1"], z[None], L)[0][0] for z in toks]))
    hitso = np.mean(np.concatenate([T.ngram2_lookup(t["ovf_w1"], z[None], L)[0][0] for z in toks]))
    # the doorkeeper bitsets admit by arrival order across workers (bloom false positives), so 1 and 3 workers count
    # slightly different candidates; the check: each counter table equals the whole-table build from the candidate rows
    # its workers selected (worker ranges, threshold, fill and the shared-table writes end to end)
    same = {}
    for k in res13:
        parts = [np.load(f"{work}/rows_{k}/{f}") for f in sorted(os.listdir(f"{work}/rows_{k}"))]
        rw = {key: np.concatenate([q[key] for q in parts]) for key in ("ctx", "tok", "occ", "total")}
        pr_ = T.ngram2_priority(rw, 0.0)
        kp = pr_ >= res13[k]["threshold"]
        nbk = SB + 77
        if k.startswith("v2c"):
            ref_t = T.ngram21_build_table(nbk, rw["ctx"][kp], rw["tok"][kp], rw["occ"][kp], pr_[kp])[0]
        else:
            ref_t = T.ngram2_build_table(nbk, rw["ctx"][kp], rw["tok"][kp], rw["occ"][kp], pr_[kp])[0]
        same[k] = bool((ref_t == t[k]).all()) and len(parts) == int(k[-1]) and int(kp.sum()) == res13[k]["offered"]
    check("M13 counter tables = whole-table builds of their rows (1 and 3 workers)", all(same.values()),
          f"{same}; stored v2 {res13['v2_w1']['stored']} / 2C {res13['v2c_w1']['stored']} / overfill "
          f"{res13['ovf_w1']['stored']} of {(SB + 77) * 16} slots")
    check("M13 counter: 2C and overfill fill more, hit more", res13["v2c_w1"]["stored"] > res13["v2_w1"]["stored"]
          and res13["ovf_w1"]["stored"] > res13["v2_w1"]["stored"]
          and res13["v2c_w1"]["tokens_counted"] == res13["v2_w1"]["tokens_counted"] > 0 and hits2c > hitsv2 > 0
          and hitso > hitsv2, f"load v2 {res13['v2_w1']['load']:.3f} -> 2C {res13['v2c_w1']['load']:.3f} / overfill "
          f"{res13['ovf_w1']['load']:.3f}; repeated-doc hit rate v2 {hitsv2:.3f} -> 2C {hits2c:.3f} / overfill {hitso:.3f}")
else:
    check("M13 counter runs", False, json.dumps(res13)[:1500])
for root, dirs, files in os.walk(work, topdown=False):   # the test's own scratch only
    for f in files:
        os.unlink(os.path.join(root, f))
    for dd in dirs:
        os.rmdir(os.path.join(root, dd))
os.rmdir(work)
print("ALL PASS" if not FAIL else f"FAILED: {FAIL}")
sys.exit(1 if FAIL else 0)
