#!/usr/bin/env python3
"""(148 ngram2) CPU checks of store v2 in a patched train.py (never opens /dev/neuron*). Usage: test_ngram2.py TRAIN_PY
N1 select -> build -> lookup round trip (stored contexts hit with their token and count code; others miss; no zero entry)
N2 the mixture is normalised and equals q = (1 - w) p + w onehot(cand); misses keep log_softmax
N3 causal: changing tokens after a cut leaves every earlier position's output unchanged
N4 batch-independent: a row scored inside a batch equals the row scored alone
N5 the fit: a reliable store gets a large weight and lowers BPB; a wrong store gets a small weight and costs < 1e-4 BPB
N6 the device capture (_head_tok_nll2 on raw logits) equals the eager capture (_ngram_cap_eager on softcapped logits)
N7 NgramStore2 builds on meta and adopts a checkpoint's tensors (load_for_eval's path); stored bytes within 1 GiB
N8 the module's v2 switches (R119_NGRAM_V2=1) and the unchanged defaults (unset)"""
import importlib.util
import math
import os
import subprocess
import sys

if os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD") != "0" or os.environ.get("NEURON_PLATFORM_TARGET_OVERRIDE") != "trn2":
    sys.exit("set TORCH_DEVICE_BACKEND_AUTOLOAD=0 NEURON_PLATFORM_TARGET_OVERRIDE=trn2")
import numpy as np  # noqa: E402
import torch  # noqa: E402

FAIL = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)
    if not cond:
        FAIL.append(name)


if len(sys.argv) > 2:   # N8 child: print the switches
    spec = importlib.util.spec_from_file_location("t", sys.argv[1])
    T = importlib.util.module_from_spec(spec)
    sys.modules["t"] = T
    spec.loader.exec_module(T)
    cd = T._fp8h_config_dict(T.build_config()) if T.NGRAM else {}
    print("CONFIGKEY", cd.get("ngram_format", "absent"))
    print("SWITCHES", T.NGRAM_V2, T.NGRAM_ORDERS, T.NGRAM_TOPM, T.NGRAM_BUCKETS, T.NGRAM_SRC_TOP, T.NGRAM_DOM,
          T.NGRAM_GATE, T.build_config().ngram_format if T.NGRAM else "-")
    sys.exit(0)

os.environ["R119_NGRAM"] = "1"
os.environ["R119_NGRAM_V2"] = "1"
spec = importlib.util.spec_from_file_location("t148", sys.argv[1])
T = importlib.util.module_from_spec(spec)
sys.modules["t148"] = T
spec.loader.exec_module(T)
_np = np
rng = np.random.default_rng(1)
L, NB = 12, 4096

# N1
base_rows = rng.integers(0, 50, (6, 300))
x = base_rows[rng.integers(0, 6, 64)].copy()
flip = rng.random(x.shape) < 0.02
x[flip] = rng.integers(0, 50, int(flip.sum()))
hs, valid = T.ngram_hashes(x, (L,))
nxt = x[:, 1:]
keys = ((hs[L][:, L - 1:-1] >> np.uint64(15)) << np.uint64(15)) | nxt[:, L - 1:].astype(np.uint64)
u, m = np.unique(keys.reshape(-1), return_counts=True)
pass_ = m >= 3
rows = T.ngram2_select(u[pass_], (m[pass_] - 2).astype(np.uint32), 3, 0.5)
tab, st = T.ngram2_build_table(NB, rows["ctx"], rows["tok"], rows["occ"], T.ngram2_priority(rows))
hit, tok, cc = T.ngram2_lookup(tab, x, L)
ctx_of = {int(c >> np.uint64(15)): (int(t), int(o)) for c, t, o in zip(rows["ctx"], rows["tok"], rows["occ"])}
ok = True
nh = 0
for r in range(x.shape[0]):
    for t in range(L - 1, x.shape[1]):
        k = int(hs[L][r, t] >> np.uint64(15))
        if k in ctx_of:
            nh += 1
            ok &= bool(hit[r, t]) and tok[r, t] == ctx_of[k][0] and cc[r, t] == T.ngram2_cc(ctx_of[k][1])
check("N1 round trip", ok and nh > 0 and st["entries_kept"] == rows["ctx"].shape[0] and not hit[:, :L - 1].any()
      and (tab.view(np.uint32)[tab.view(np.uint32) != 0] >> 17).min() > 0, f"{nh} stored-context positions")
miss_ctx = rng.integers(1000, 2000, (8, 64))
check("N1 misses", not T.ngram2_lookup(tab, miss_ctx, L)[0].any())

# N2
G = torch.tensor(rng.normal(0, 1.5, (4, 16)), dtype=torch.float32)
logits = torch.tensor(rng.normal(0, 3, (64, 300, 64)), dtype=torch.float32)
idx = torch.as_tensor(x)
out = T.ngram2_mix_logits(logits, idx, tab, G, L)
lp = torch.log_softmax(logits, -1).double()
p = lp.exp()
pmax, am = p.max(-1)
gi = T.ngram2_gate_index(cc, am.numpy() == tok, pmax.numpy())
w = torch.as_tensor(1 / (1 + np.exp(-G.double().reshape(-1).numpy()[gi])) * hit)
q = (1 - w)[..., None] * p
q[torch.arange(64)[:, None], torch.arange(300)[None], torch.as_tensor(tok)] += w
check("N2 normalised", float(torch.logsumexp(out.double(), -1).abs().max()) < 1e-5)
check("N2 equals reference", float((out.double() - torch.log(q)).abs().max()) < 1e-4,
      f"max {float((out.double() - torch.log(q)).abs().max()):.2e}")
check("N2 misses unchanged", float((out.double() - lp)[~torch.as_tensor(hit)].abs().max()) < 1e-6)

# N3
cut = 150
x2 = x.copy()
x2[:, cut:] = x2[:, cut:][:, ::-1]
lg2 = logits.clone()
lg2[:, cut:] = torch.flip(lg2[:, cut:], [1])
out2 = T.ngram2_mix_logits(lg2, torch.as_tensor(x2), tab, G, L)
check("N3 causal", float((out[:, :cut] - out2[:, :cut]).abs().max()) == 0.0)

# N4
one = torch.cat([T.ngram2_mix_logits(logits[r:r + 1], idx[r:r + 1], tab, G, L) for r in range(0, 64, 7)])
check("N4 batch-independent", float((one - out[0:64:7]).abs().max()) == 0.0)

# N5
n = 200000
hitf = rng.random(n) < 0.05
tokf = rng.integers(0, 100, n)
yf = np.where(hitf & (rng.random(n) < 0.95), tokf, rng.integers(0, 100, n))
pyf = np.where(yf == tokf, 0.2, 0.3)
pmf = np.full(n, 0.4)
amf = rng.integers(0, 100, n)
ccf = rng.integers(0, 4, n)
nbf = np.full(n, 4.0)
Gf, fs = T.ngram2_fit(hitf, tokf, ccf, yf, pyf, pmf, amf, nbf)
check("N5 reliable store", fs["fit_bpb_mixed"] < fs["fit_bpb_model"] - 0.01 and float(torch.sigmoid(Gf).mean()) > 0.5,
      f"{fs['fit_bpb_model']:.4f} -> {fs['fit_bpb_mixed']:.4f}")
yb = rng.integers(100, 200, n)
Gb, fsb = T.ngram2_fit(hitf, tokf, ccf, yb, np.full(n, 0.3), pmf, amf, nbf)
check("N5 wrong store", fsb["fit_bpb_mixed"] - fsb["fit_bpb_model"] < 1e-4 and float(torch.sigmoid(Gb).max()) < 0.05,
      f"{fsb['fit_bpb_model']:.5f} -> {fsb['fit_bpb_mixed']:.5f}")

# N6
raw = torch.tensor(rng.normal(0, 8, (512, 64)), dtype=torch.float32)
tg = torch.as_tensor(rng.integers(0, 64, 512))
sc = T.LOGIT_SOFTCAP * torch.tanh(raw / T.LOGIT_SOFTCAP)
lse = torch.logsumexp(sc, -1)
a = T._head_tok_nll2(raw, lse, tg)
T.NGRAM_GATE = "full"
b = T._ngram_cap_eager(sc, tg)
T.NGRAM_GATE = "cc"
b0 = T._ngram_cap_eager(sc, tg)
check("N6 cc capture is the plain NLL", b0.shape == (512,) and float((b0 - b[0]).abs().max()) == 0.0)
check("N6 capture", a.shape == (3, 512) and float((a - b).abs().max()) < 1e-4, f"max {float((a - b).abs().max()):.2e}")

# N7
T._HOSTMEM_BUILD_DEVICE = "meta"
s2 = T.NgramStore2(T.NGRAM_BUCKETS, 12)
T._HOSTMEM_BUILD_DEVICE = "cpu"
sd = {"table": torch.zeros((T.NGRAM_BUCKETS, 16), dtype=torch.int32), "weights": Gf}
s2.load_state_dict(sd, strict=True, assign=True)
nbytes = sum(v.numel() * v.element_size() for v in s2.state_dict().values())
other = 1_072_956_032 - 16760832 * 8 * 8 - 5 * 32 * 4   # fp8x2ng-01's non-store buffers (its measured total)
check("N7 adopt + bytes", s2.ready() and s2.table.dtype == torch.int32 and
      nbytes + other + T.NGRAM_SIZE_MARGIN <= T.NGRAM_ALLOWANCE,
      f"store {nbytes:,} + other {other:,} + margin {T.NGRAM_SIZE_MARGIN:,} = {nbytes + other + T.NGRAM_SIZE_MARGIN:,} "
      f"<= {T.NGRAM_ALLOWANCE:,}")

# N8
env = {k: v for k, v in os.environ.items() if not k.startswith("R119_")}
o1 = subprocess.run([sys.executable, __file__, sys.argv[1], "child"], env=dict(env, R119_NGRAM="1", R119_NGRAM_V2="1"),
                    capture_output=True, text=True)
print(o1.stderr[-2000:]) if "SWITCHES" not in o1.stdout else None
o1 = o1.stdout
o0 = subprocess.run([sys.executable, __file__, sys.argv[1], "child"], env=dict(env, R119_NGRAM="1"),
                    capture_output=True, text=True).stdout
l1 = [s for s in o1.splitlines() if s.startswith("SWITCHES")]
o0, o1 = o0, o1
l0 = [s for s in o0.splitlines() if s.startswith("SWITCHES")]
check("N8 v2 switches", l1 == ["SWITCHES True (12,) 1 16760832 6499 0.5 cc v2"], str(l1))
check("N8 saved config", [s for s in o1.splitlines() if s.startswith("CONFIGKEY")] == ["CONFIGKEY v2"]
      and [s for s in o0.splitlines() if s.startswith("CONFIGKEY")] == ["CONFIGKEY absent"])
check("N8 v1 defaults", l0 == ["SWITCHES False (6, 8, 12, 16, 24) 2 16760832 6499 0.5 cc v1"], str(l0))
# N9 ngram_finalize end to end (fake counter, fit ring of captured batches), both gates
import torch.nn as nn  # noqa: E402
from types import SimpleNamespace  # noqa: E402


class _M(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(ngram_orders=(L,), ngram_topm=1)
        self.ngram = T.NgramStore2(NB, L)


class _C:
    def finalize(self):
        return torch.from_numpy(tab.copy()), {"tokens_counted": 0}


xb = torch.as_tensor(x[:32]).to(torch.int32)
yb = torch.as_tensor(np.concatenate([x[:32, 1:], x[:32, :1]], 1))
lg = torch.tensor(rng.normal(0, 2, (32 * 300, 64)), dtype=torch.float32)
for gate in ("cc", "full"):
    T.NGRAM_GATE = gate
    fit = T.NgramFit()
    capv = T._ngram_cap_eager(T.LOGIT_SOFTCAP * torch.tanh(lg / T.LOGIT_SOFTCAP), yb.reshape(-1))
    fit.add((xb, yb), capv)
    m = _M()
    stt = T.ngram_finalize(m, _C(), fit)
    check(f"N9 finalize gate={gate}", m.ngram.ready() and stt["fit_hit_positions"] > 0 and stt["fit_bpb_mixed"] < stt["fit_bpb_model"]
          and (gate == "full" or float(m.ngram.weights.std(1).max()) == 0.0),
          f"{stt['fit_bpb_model']:.4f} -> {stt['fit_bpb_mixed']:.4f}, hits {stt['fit_hits']}, nonparam {stt['nonparam_bytes']:,}")
T.NGRAM_GATE = "cc"
print("ALL PASS" if not FAIL else f"FAILED: {FAIL}")
sys.exit(1 if FAIL else 0)
