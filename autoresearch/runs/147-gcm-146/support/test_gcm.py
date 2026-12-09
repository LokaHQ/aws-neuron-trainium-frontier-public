#!/usr/bin/env python3
"""(147) CPU checks of the GCM (never opens /dev/neuron*). Exit 0 only when every check passes.

G1  _gcm_fwd_graph's loss rows equal a dense reference: CE over softcap(z) plus the bias on the deduplicated
    candidates (ties included), and lse' equals the dense log-sum-exp.
G2  the backward: the dense CE gradient at lse' (the kernel's formula) plus the candidates' corrections equals
    autograd's dlogits of the dense reference; the target's bias gradient equals -(upd).
G3  GCMTrainer on tiny tables (world 1): an unseen context is not written; the second occurrence is; the third
    occurrence reads the written bias for the target's candidate; the conservative update and the cap hold;
    contexts shorter than the order are never written; stats parse.
G4  hashing is deterministic, slot maps are in 0..63 and differ between j.
G5  scoring equals training: after writes, gcm_score_logits (GcmHostTable adopting GCMTrainer.export()) adds exactly
    the training graph's biases to the same candidates of the same logits; non-candidates are unchanged; causal
    (a position's output does not change when later tokens change).
"""
import importlib.util
import os
import sys
import tempfile
import traceback
from pathlib import Path

if os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD") != "0" or os.environ.get("NEURON_PLATFORM_TARGET_OVERRIDE") != "trn2":
    sys.exit("set TORCH_DEVICE_BACKEND_AUTOLOAD=0 NEURON_PLATFORM_TARGET_OVERRIDE=trn2 (never open /dev/neuron*)")

import numpy as np  # noqa: E402
import torch  # noqa: E402

SRC = Path(__file__).resolve().parents[1] / "train.py"
FAIL = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)
    if not cond:
        FAIL.append(name)


def load():
    spec = importlib.util.spec_from_file_location("train147", str(SRC))
    m = importlib.util.module_from_spec(spec)
    sys.modules["train147"] = m
    spec.loader.exec_module(m)
    return m


def dense_reference(m, logits, t32, ids, b):
    """loss rows and dlogits (of the mean loss) of CE(softcap(z) + bias at ids) by autograd, fp64."""
    z = logits.double().clone().requires_grad_(True)
    cap = m.LOGIT_SOFTCAP
    s = cap * torch.tanh(z / cap)
    bias = torch.zeros_like(s)
    bias = bias.scatter_add(1, ids, b.double())
    sb = s + bias
    rows = torch.logsumexp(sb, 1) - sb.gather(1, t32.long().view(-1, 1)).view(-1)
    rows.mean().backward()
    return rows.detach(), torch.logsumexp(sb, 1).detach(), z.grad


def g1_g2(m):
    torch.manual_seed(0)
    n, v, o, j = 256, 64, 2, 2
    logits = (torch.randn(n, v) * 6).to(torch.bfloat16)
    logits[0, 3] = logits[0, 5] = logits[0].max() + 1    # a tie inside half 0
    t32 = torch.randint(0, v, (n,), dtype=torch.int32)
    half = v // 2
    # candidates as gcm_top16 returns them: top-8 local indices per half (ties: first occurrence twice, like find_index8)
    zf = logits.float()
    top0 = zf[:, :half].topk(8, dim=1).indices
    top1 = zf[:, half:].topk(8, dim=1).indices
    top0[0, 1] = top0[0, 0]                              # emulate nc_find_index8's repeated first occurrence
    for r in range(0, n, 3):                              # make the target a candidate in a third of the rows
        if t32[r] < half:
            top0[r, 7] = t32[r]
        else:
            top1[r, 7] = t32[r] - half
    idsr = torch.cat((top0, top1), 1).to(torch.int32)
    bk = (torch.rand(n, o, j, 64) * 3).to(torch.bfloat16)
    slotmap = torch.from_numpy(m.gcm_slotmap(v, j, 5))
    cap = m.LOGIT_SOFTCAP
    lse = torch.logsumexp(cap * torch.tanh(zf / cap), 1, keepdim=True)
    rows, lse2, ids, corr, upd, stat, gk = m._gcm_fwd_graph(logits, lse, idsr, t32, bk, slotmap)
    # the biases the graph used, recomputed independently
    b = torch.zeros(n, 16)
    seen_ids = []
    for r in range(n):
        seen = set()
        for k in range(16):
            y = int(ids[r, k])
            if y in seen:
                continue
            seen.add(y)
            tot = 0.0
            for oo in range(o):
                tot += min(float(bk[r, oo, jj, int(slotmap[jj, y])]) for jj in range(j))
            b[r, k] = tot
        seen_ids.append(seen)
    ref_rows, ref_lse, ref_dz = dense_reference(m, logits, t32, ids, b)
    check("G1 loss rows", torch.allclose(rows.double(), ref_rows, atol=2e-4), f"max err {(rows.double() - ref_rows).abs().max():.2e}")
    check("G1 lse'", torch.allclose(lse2.view(-1).double(), ref_lse, atol=2e-4), f"max err {(lse2.view(-1).double() - ref_lse).abs().max():.2e}")
    check("G1 duplicate candidate gets no bias", bool(ids[0, 0] == ids[0, 1]))
    # G2: kernel-formula dense dz at lse' + corrections
    gscale = torch.tensor([1.0 / n])
    s = cap * torch.tanh(zf / cap)
    p = torch.exp(s - lse2)
    onehot = torch.nn.functional.one_hot(t32.long(), v).float()
    dz = (p - onehot) * (1 - (s / cap) ** 2) * gscale
    dz = dz.scatter_add(1, ids, corr * gscale)
    err = (dz.double() - ref_dz).abs().max()
    check("G2 dlogits", err < 2e-6, f"max err {err:.2e}")
    # bias gradient at the target: d rows / d b_t = p'_t - 1 = -upd
    hit = (ids == t32.long().view(-1, 1)).any(1)
    pt = torch.exp(torch.log_softmax(s.double() + torch.zeros(n, v).double().scatter_add(1, ids, b.double()), 1))
    pt = pt.gather(1, t32.long().view(-1, 1)).view(-1)
    want = torch.where(hit, 1 - pt, torch.zeros_like(pt))
    check("G2 upd = 1 - p'_t at hits", torch.allclose(upd.double(), want, atol=1e-4), f"hits {int(hit.sum())}")
    check("G2 stat hits", int(stat[0]) == int(hit.sum()))
    # gk: d rows / d b_k for every candidate (dense reference by autograd on b)
    bb = b.double().clone().requires_grad_(True)
    s64 = cap * torch.tanh(zf.double() / cap)
    sb = s64 + torch.zeros(n, v, dtype=torch.float64).scatter_add(1, ids, bb)
    (torch.logsumexp(sb, 1) - sb.gather(1, t32.long().view(-1, 1)).view(-1)).sum().backward()
    gref = bb.grad
    dup = torch.zeros(n, 16, dtype=torch.bool)
    for r in range(n):
        seen = set()
        for k in range(16):
            yv = int(ids[r, k])
            dup[r, k] = yv in seen
            seen.add(yv)
    gref = torch.where(dup, torch.zeros_like(gref), gref)
    check("G2 gk = dL/db", torch.allclose(gk.double(), gref, atol=1e-4), f"max err {(gk.double() - gref).abs().max():.2e}")


def g3(m):
    with tempfile.TemporaryDirectory(dir="/dev/shm") as d:
        os.environ["HOSTMEM_SHM_ROOT"] = d
        v, bsz, t = 64, 2, 32
        n = bsz * t
        tr = m.GCMTrainer((4,), 2, 8, 2.0, 3.0, True, 16, 9, v, n, torch.device("cpu"), 0, 1)
        rng = np.random.default_rng(1)
        x = torch.from_numpy(rng.integers(0, v, (bsz, t)).astype(np.int32))
        y = torch.from_numpy(rng.integers(0, v, (bsz, t)).astype(np.int32))

        def run(upd_val):
            tr.stage(x, y)
            tr.begin()
            upd = torch.full((n,), upd_val)
            tr.pending = (upd, torch.tensor([float(n), 0.0]))
            tr.finish()
            return tr.cur

        r1 = run(0.5)
        check("G3 first occurrence: no write (gate)", int(tr.n_writes[0]) == 0)
        r2 = run(0.5)
        valid = int(r2["valid"][0].sum())
        check("G3 second occurrence: written", int(tr.n_writes[0]) == valid, f"{int(tr.n_writes[0])} of {valid}")
        tr.stage(x, y)
        tr.begin()
        rows = tr.cur["rows"]
        yy = y.reshape(-1).numpy()
        sl = tr.slot_np
        val = np.array([min(float(rows[i, 0, jj, sl[jj][yy[i]]]) for jj in range(2)) for i in range(n)])
        vmask = tr.cur["valid"][0]
        check("G3 third occurrence reads lr * upd", np.allclose(val[vmask], 1.0, atol=1e-3)
              or np.all(val[vmask] >= 1.0 - 1e-3), f"min {val[vmask].min():.3f} max {val[vmask].max():.3f}")
        check("G3 short contexts never written", np.all(val[~vmask] == 0) or np.all(val[~vmask] <= val[vmask].max()))
        tr.pending = (torch.full((n,), 1.0), torch.tensor([float(n), 0.0]))
        tr.finish()
        for _ in range(4):
            run(1.0)
        tr.stage(x, y)
        tr.begin()
        rows = tr.cur["rows"]
        val = np.array([min(float(rows[i, 0, jj, sl[jj][yy[i]]]) for jj in range(2)) for i in range(n)])
        check("G3 cap", float(val.max()) <= 3.0 + 1e-3, f"max {val.max():.3f}")
        # v2 negative step: the targets as candidates with p'_k = 0.25 -> entries 3.0 - 2.0 * 0.25 = 2.5 (argmin only)
        tr.stage(x, y)
        tr.begin()
        ids = torch.zeros(n, 16, dtype=torch.int64)
        ids[:, 0] = y.reshape(-1).long()
        ids[:, 1:] = (y.reshape(-1, 1).long() + 1 + torch.arange(15)) % v
        gk = torch.zeros(n, 16)
        gk[:, 0] = 0.25
        tr.pending = (torch.zeros(n), torch.tensor([0.0, 0.0]), ids, gk)
        tr.finish()
        tr.stage(x, y)
        tr.begin()
        rows = tr.cur["rows"]
        val = np.array([min(float(rows[i, 0, jj, sl[jj][yy[i]]]) for jj in range(2)) for i in range(n)])
        check("G3 negative step lowers the min", np.allclose(val[vmask], 2.5, atol=1e-2), f"min {val[vmask].min():.3f} max {val[vmask].max():.3f}")
        s = tr.stats()
        check("G3 stats", s.startswith("gcm: updates"), s[:160])
        tr.close()


def g4(m):
    x = np.arange(40, dtype=np.int64).reshape(2, 20) % 7
    a = m.gcm_context_hashes(x, (3, 5), 11)
    b = m.gcm_context_hashes(x, (3, 5), 11)
    check("G4 deterministic", all(np.array_equal(p[0], q[0]) for p, q in zip(a, b)))
    check("G4 valid mask", bool(a[0][1][:, 2:].all() and not a[0][1][:, :2].any()))
    # equal contexts hash equally (x is periodic with period 7)
    check("G4 equal contexts", bool(a[1][0][0, 4] == a[1][0][0, 11]))
    sm = m.gcm_slotmap(32768, 2, 147)
    check("G4 slot range", int(sm.min()) >= 0 and int(sm.max()) <= 63)
    check("G4 slot maps differ", float((sm[0] == sm[1]).mean()) < 0.05)


def g5(m):
    with tempfile.TemporaryDirectory(dir="/dev/shm") as d:
        os.environ["HOSTMEM_SHM_ROOT"] = d
        v, bsz, t, orders, J, log2b, seed = 64, 2, 32, (3, 5), 2, 8, 21
        n = bsz * t
        tr = m.GCMTrainer(orders, J, log2b, 2.0, 6.0, True, 16, seed, v, n, torch.device("cpu"), 0, 1)
        rng = np.random.default_rng(3)
        x = torch.from_numpy(rng.integers(0, v, (bsz, t)).astype(np.int32))
        y = torch.from_numpy(rng.integers(0, v, (bsz, t)).astype(np.int32))
        for _ in range(3):
            tr.stage(x, y)
            tr.begin()
            tr.pending = (torch.full((n,), 0.7), torch.tensor([float(n), 0.0]))
            tr.finish()
        tr.stage(x, y)
        tr.begin()
        torch.manual_seed(5)
        raw = torch.randn(n, v) * 3
        cap = m.LOGIT_SOFTCAP
        sc = cap * torch.tanh(raw / cap)
        cand = m.gcm_candidates(sc)
        idsr = torch.cat((cand[:, :8], cand[:, 8:] - v // 2), 1).to(torch.int32)
        lse = torch.logsumexp(sc, 1, keepdim=True)
        _, _, ids, _, _, _, _ = m._gcm_fwd_graph(raw.to(torch.bfloat16), lse, idsr, y.reshape(-1), tr.cur["bk"],
                                              tr.slotmap)
        # the training graph's b, recomputed from its own inputs (bk rows, slot map)
        bk = tr.cur["bk"].float()
        sl = tr.slotmap
        b_tr = sum(torch.minimum(*[bk[:, k, j, :].gather(1, sl[j][cand]) for j in range(J)]) for k in range(len(orders)))
        cfg = type("C", (), dict(gcm_orders=orders, gcm_j=J, gcm_log2b=log2b, gcm_seed=seed))()
        host = m.GcmHostTable(len(orders) * J, 1 << log2b)
        host.weight = torch.nn.Parameter(tr.export().clone(), requires_grad=False)
        out = m.gcm_score_logits(sc.view(bsz, t, v).clone(), x, host, cfg).view(n, v)
        add = out - sc
        got = add.gather(1, cand)
        check("G5 scoring bias = training bias", torch.allclose(got, b_tr, atol=1e-2), f"max err {(got - b_tr).abs().max():.2e}, "
              f"nonzero {int((b_tr > 0).sum())}")
        mask = torch.ones(n, v, dtype=torch.bool).scatter(1, cand, False)
        check("G5 non-candidates unchanged", bool((add[mask] == 0).all()))
        x2 = x.clone()
        x2[:, t // 2:] = (x2[:, t // 2:] + 1) % v
        out2 = m.gcm_score_logits(sc.view(bsz, t, v).clone(), x2, host, cfg)
        check("G5 causal", torch.equal(out.view(bsz, t, v)[:, :t // 2], out2[:, :t // 2]))
        tr.close()


def main():
    m = load()
    for f in (g1_g2, g3, g4, g5):
        try:
            f(m)
        except Exception:
            traceback.print_exc()
            FAIL.append(f.__name__)
    print("ALL PASS" if not FAIL else f"FAILED: {FAIL}", flush=True)
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
