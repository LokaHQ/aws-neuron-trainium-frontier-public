"""Single-core device check of run 96's intra-document attention kernels (DOC_MASK): _FastAttentionPM with document ids
(fa_attn_fwd_pm_doc[2] / fa_attn_bwd_pm2_doc[2]) at the training shape B=16, H=12, S=1024, D=128, bf16 q, k, v in the PM
layout the fused QKV kernel writes.

Usage (repository root, native venv, runtime-deps on PYTHONPATH, one visible LNC2 core, device otherwise idle):
    NEURON_RT_VISIBLE_CORES=0 python3 autoresearch/runs/96-outmem-93/support/check_attn96.py OUT.json
plain: _FastAttentionPM without ids returns the existing kernels' (fa_attn_fwd_pm[2], fa_attn_bwd_pm2[2]) o, dq, dk, dv
exactly.
one-doc: the masked kernels with one document per row return the unmasked kernels' o, lse, Q^T, K^T, V^T, dq, dk, dv exactly.
reference: masked o, dq, dk, dv against fp32 CPU autograd of masked attention on the same bf16 inputs (relative L2 < 2e-2;
lse within 2e-2), with realistic ids: several documents per row (lognormal lengths), a row without BOS, a row with a BOS at
position 0 only, boundaries on 128/512 tile edges, many short documents.
Times per fwd+bwd call (pipelined medians) of the unmasked and masked kernels. Unscored diagnostic.
"""
from __future__ import annotations

import importlib.util
import json
import random
import statistics
import sys
import time
from pathlib import Path

import torch

RUN = Path(__file__).resolve().parents[1]
B, H, S, D = 16, 12, 1024, 128
BH, NT = B * H, S // 128


def load():
    spec = importlib.util.spec_from_file_location("t96a", RUN / "train.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["t96a"] = m
    spec.loader.exec_module(m)
    return m


def rel(a, b):
    a, b = a.float().cpu(), b.float().cpu()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def timed(fn, sync, n=5, warm=2, reps=3):
    for _ in range(warm):
        fn()
    sync()
    out = []
    for _ in range(reps):
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        sync()
        out.append((time.perf_counter() - t0) / n)
    return statistics.median(out) * 1e3


def doc_ids() -> torch.Tensor:
    """fp32 [B, S] document ids (cumulative BOS count) with realistic and edge-case document layouts."""
    rng = random.Random(96)
    bos = torch.zeros(B, S, dtype=torch.int64)
    for r in range(B):
        if r == 0:
            continue                                   # no BOS: one document 0
        if r == 1:
            bos[r, 0] = 1                              # one document from position 0
            continue
        if r == 2:
            bos[r, [p for p in (0, 127, 128, 511, 512, 513, 640, 1023) if p < S]] = 1   # tile edges
            continue
        if r == 3:
            p = 0
            while p < S:                               # many short documents (2-8 tokens)
                bos[r, p] = 1
                p += rng.randint(2, 8)
            continue
        p = 0 if r % 4 else rng.randint(1, 300)        # every fourth row starts mid-document (a split piece)
        while p < S:
            bos[r, p] = 1
            p += max(1, int(rng.lognormvariate(5.0, 0.9)))
    return bos.cumsum(1).to(torch.float32)


def pm_lse(lse):   # [BH, S] in the kernels' PM order (p * NT + t) -> natural positions
    return lse.view(BH, 128, NT).transpose(1, 2).reshape(BH, S)


def main() -> int:
    import torch_neuronx  # noqa: F401
    dev = torch.device("neuron")
    t = load()
    sync = lambda: t.synchronize(dev)  # noqa: E731
    bf = torch.bfloat16
    scale = t.QK_SOFTMAX_GAIN / D ** 0.5
    g0 = torch.Generator().manual_seed(0)

    def normed():   # RMS-normed rows, as q and k leave the fused QK norm
        x = torch.randn(B, H, S, D, generator=g0)
        return (x / x.pow(2).mean(-1, keepdim=True).sqrt()).to(bf)

    q_c, k_c = normed(), normed()
    v_c = torch.randn(B, H, S, D, generator=g0).to(bf)
    dy_c = torch.randn(B, H, S, D, generator=g0).to(bf)
    doc_c = doc_ids()
    q, k, v, dy = (t.to_pm(x).to(dev) for x in (q_c, k_c, v_c, dy_c))
    doc = doc_c.to(dev)
    one = torch.zeros(B, S, dtype=torch.float32, device=dev)
    q3, k3, v3, dy3 = (x.view(BH, S, D) for x in (q, k, v, dy))
    res, ok = {"doc_counts": [int(d.max()) + 1 for d in doc_c]}, True

    # unmasked kernels, called directly
    o0, l0, qT0, kT0, vT0 = t.fa_attn_fwd_pm[2](q3, k3, v3, scale)
    dq0, dk0, dv0 = t.fa_attn_bwd_pm2[2](q3, k3, v3, o0, dy3, l0, scale, qT0, kT0, vT0)
    plain = [x.cpu() for x in (o0, l0, qT0, kT0, vT0, dq0, dk0, dv0)]

    # plain: the autograd Function without ids
    qd, kd, vd = (x.detach().clone().requires_grad_(True) for x in (q, k, v))
    o = t._FastAttentionPM.apply(qd, kd, vd, scale)
    o.backward(dy)
    got = [o.detach().view(BH, S, D).cpu(), *(x.grad.view(BH, S, D).cpu() for x in (qd, kd, vd))]
    res["plain_bitwise"] = {n: bool(torch.equal(a, b)) for n, a, b in zip(("o", "dq", "dk", "dv"), got,
                                                                          (plain[0], *plain[5:]))}
    ok &= all(res["plain_bitwise"].values())

    # one-doc: masked kernels with one document per row == unmasked kernels
    o1, l1, qT1, kT1, vT1 = t.fa_attn_fwd_pm_doc[2](q3, k3, v3, scale, one)
    dq1, dk1, dv1 = t.fa_attn_bwd_pm2_doc[2](q3, k3, v3, o1, dy3, l1, scale, qT1, kT1, vT1, one)
    names = ("o", "lse", "qT", "kT", "vT", "dq", "dk", "dv")
    res["one_doc_bitwise"] = {n: bool(torch.equal(a.cpu(), b)) for n, a, b in
                              zip(names, (o1, l1, qT1, kT1, vT1, dq1, dk1, dv1), plain)}
    ok &= all(res["one_doc_bitwise"].values())
    print(json.dumps(res), flush=True)

    # reference: masked kernels through the autograd Function vs fp32 CPU autograd
    qd, kd, vd = (x.detach().clone().requires_grad_(True) for x in (q, k, v))
    o = t._FastAttentionPM.apply(qd, kd, vd, scale, doc)
    o.backward(dy)
    _, lse_m, *_ = t.fa_attn_fwd_pm_doc[2](q3, k3, v3, scale, doc)
    qr, kr, vr = (x.float().view(BH, S, D).clone().requires_grad_(True) for x in (q_c, k_c, v_c))
    dd = doc_c.repeat_interleave(H, 0)
    pos = torch.arange(S)
    keep = (dd[:, :, None] == dd[:, None, :]) & (pos[None, None, :] <= pos[None, :, None])
    sc = (scale * (qr @ kr.transpose(1, 2))).masked_fill(~keep, float("-inf"))
    o_ref = torch.softmax(sc, -1) @ vr
    o_ref.backward(dy_c.float().view(BH, S, D))
    lse_ref = torch.logsumexp(sc.detach(), -1)
    nat = [t.from_pm(x.view(B, H, S, D)).view(BH, S, D) for x in (o.detach(), qd.grad, kd.grad, vd.grad)]
    r = {"o_rel": rel(nat[0], o_ref.detach()), "dq_rel": rel(nat[1], qr.grad), "dk_rel": rel(nat[2], kr.grad),
         "dv_rel": rel(nat[3], vr.grad), "lse_max_abs": float((pm_lse(lse_m.cpu()) - lse_ref).abs().max()),
         "o_rel_vs_unmasked": rel(nat[0], t.from_pm(plain[0].view(B, H, S, D)).view(BH, S, D))}
    res["reference"] = r
    ok &= (r["o_rel"] < 2e-2 and r["dq_rel"] < 2e-2 and r["dk_rel"] < 2e-2 and r["dv_rel"] < 2e-2
           and r["lse_max_abs"] < 2e-2 and r["o_rel_vs_unmasked"] > 1e-2)
    print(json.dumps(res), flush=True)

    def run(ids):
        def fn():
            qq, kk, vv = (x.detach().requires_grad_(True) for x in (q, k, v))
            out = t._FastAttentionPM.apply(qq, kk, vv, scale) if ids is None else t._FastAttentionPM.apply(qq, kk, vv, scale, ids)
            out.backward(dy)
        return fn

    res["ms_fwd_bwd"] = {"unmasked (fa_attn_fwd_pm + fa_attn_bwd_pm2)": timed(run(None), sync),
                         "masked (fa_attn_fwd_pm_doc + fa_attn_bwd_pm2_doc)": timed(run(doc), sync)}
    res["pass"] = bool(ok)
    print(json.dumps(res, indent=1), flush=True)
    Path(sys.argv[1]).write_text(json.dumps(res, indent=2) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
