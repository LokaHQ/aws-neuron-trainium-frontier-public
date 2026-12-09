#!/usr/bin/env python3
"""(147) One-process device test of the GCM device pieces on the exact run 147 train.py (LNC2, one logical core).

D1  gcm_top16[2] on bf16 logits [16384, 32768]: per row and half, the returned 8 indices hold the 8 largest values of
    that half (as a multiset of values; ties may repeat an index, which the graph deduplicates). Timed.
D2  _gcm_fwd_graph compiled on the device equals the same graph on the CPU (loss rows, lse', corr, upd).
D3  _gcm_bwd_graph compiled on the device: dz2 = dz + scatter(corr * gscale) equals the CPU, and dx/dw are finite.
Prints ALL PASS or FAIL; exit code 0 only on ALL PASS.
"""
import importlib.util
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

SRC = Path(__file__).resolve().parents[1] / "train.py"
for k in [k for k in os.environ if k.startswith(("R119_", "R97_", "R147_"))]:
    del os.environ[k]
spec = importlib.util.spec_from_file_location("train147", str(SRC))
m = importlib.util.module_from_spec(spec)
sys.modules["train147"] = m
spec.loader.exec_module(m)
FAIL = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
    if not ok:
        FAIL.append(name)


def main():
    dev = torch.device("neuron")
    torch.manual_seed(0)
    n, v = 16384, 32768
    half = v // 2
    logits_c = (torch.randn(n, v) * 4).to(torch.bfloat16)
    logits = logits_c.to(dev)
    # D1
    idsr = m.gcm_top16[2](logits)
    t0 = time.monotonic()
    for _ in range(5):
        idsr = m.gcm_top16[2](logits)
    got = idsr.cpu()
    dt = (time.monotonic() - t0) / 5
    zf = logits_c.float()
    ok = True
    bad = 0
    for h in range(2):
        part = zf[:, h * half:(h + 1) * half]
        want = part.topk(8, dim=1).values.sort(1).values
        idx = got[:, h * 8:(h + 1) * 8].long()
        if int(idx.min()) < 0 or int(idx.max()) >= half:
            ok = False
            print("index out of range", int(idx.min()), int(idx.max()))
            break
        vals = part.gather(1, idx).sort(1).values
        # a tie can repeat an index: then the multiset differs only in repeated values; require the 8 values to be
        # >= the 8th largest and the max to match
        kth = want[:, 0:1]
        rowbad = ~((vals >= kth).all(1) & (vals[:, -1] == want[:, -1]))
        bad += int(rowbad.sum())
    check("D1 gcm_top16 values", ok and bad == 0, f"bad rows {bad} of {2 * n}; {1000 * dt:.2f} ms per call (incl. sync)")
    # D2
    t32_c = torch.randint(0, v, (n,), dtype=torch.int32)
    idsr_c = got.to(torch.int32)
    for r in range(0, n, 3):   # make the target a candidate in a third of the rows
        tt = int(t32_c[r])
        if tt < half:
            idsr_c[r, 7] = tt
        else:
            idsr_c[r, 15] = tt - half
    cap = m.LOGIT_SOFTCAP
    lse_c = torch.logsumexp(cap * torch.tanh(zf / cap), 1, keepdim=True)
    bk_c = (torch.rand(n, 2, 2, 64) * 3).to(torch.bfloat16)
    slot_c = torch.from_numpy(m.gcm_slotmap(v, 2, 147))
    ref = m._gcm_fwd_graph(logits_c, lse_c, idsr_c, t32_c, bk_c, slot_c)
    out = m._compiled("gcm_fwd", m._gcm_fwd_graph)(logits, lse_c.to(dev), idsr_c.to(dev), t32_c.to(dev), bk_c.to(dev),
                                                   slot_c.to(dev))
    names = ["loss_rows", "lse2", "ids", "corr", "upd", "stat"]
    for name, a, b in zip(names, out, ref):
        a = a.cpu()
        if a.dtype in (torch.int64, torch.int32):
            check(f"D2 {name}", torch.equal(a.long(), b.long()))
        else:
            err = float((a.float() - b.float()).abs().max())
            tol = 2e-3 * max(1.0, float(b.float().abs().max())) if name == "stat" else 2e-3
            check(f"D2 {name}", err <= tol, f"max err {err:.2e}")
    # D3
    _, _, ids_c, corr_c, _, _ = ref
    gscale = torch.tensor([1.0 / n])
    dz_c = (torch.randn(n, v) * 1e-6).to(torch.bfloat16)
    x_c = torch.randn(n // 1024, 1024, 1536).to(torch.bfloat16)
    w_c = (torch.randn(v, 1536) * 0.01)
    dz2_ref = dz_c.scatter_add(1, ids_c, (corr_c * gscale).to(dz_c.dtype))
    out = m._compiled("gcm_bwd", m._gcm_bwd_graph)(dz_c.to(dev), ids_c.to(dev), corr_c.to(dev), gscale.to(dev),
                                                   x_c.to(dev), w_c.to(dev))
    dx, dw = (t.cpu() for t in out)
    dx_ref, dw_ref = m._head_bwd(dz2_ref, x_c, w_c)
    for name, a, b in (("dx", dx, dx_ref), ("dw", dw, dw_ref)):
        rel = float((a.float() - b.float()).norm() / max(1e-30, float(b.float().norm())))
        check(f"D3 {name}", bool(torch.isfinite(a.float()).all()) and rel < 2e-2, f"rel err {rel:.2e}")
    print("ALL PASS" if not FAIL else f"FAIL {FAIL}", flush=True)
    sys.exit(0 if not FAIL else 1)


if __name__ == "__main__":
    main()
