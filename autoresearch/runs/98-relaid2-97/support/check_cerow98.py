"""Single-core device check of run 98's CE_ROW_SCALE: the answer-weighted LM-head backward with the loss weights folded
into softcap_ce_bwd3's per-row scale, against the current path (unweighted kernel, then dz * w in the head graph).

Usage (repository root, native venv, runtime-deps on PYTHONPATH, one visible LNC2 core, device otherwise idle):
    NEURON_RT_VISIBLE_CORES=0 python3 autoresearch/runs/98-relaid2-97/support/check_cerow98.py OUT.json
dz: the folded kernel's dlogits equal bf16(dz * w) of the current path bitwise (weights 0 / 1 / 8, run 98's layout mix).
grads: dx, dW and dom of _HeadCEOM.backward with CE_ROW_SCALE on equal those with it off bitwise.
Times one weighted backward each way (pipelined medians). Unscored diagnostic.
"""
from __future__ import annotations

import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path

import torch

RUN = Path(__file__).resolve().parents[1]
B, T, C, V, M = 16, 1024, 1536, 32768, 256
N = B * T


def load():
    spec = importlib.util.spec_from_file_location("t98c", RUN / "train.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["t98c"] = m
    spec.loader.exec_module(m)
    return m


def bits(x):
    return x.cpu().contiguous().view(torch.int16 if x.dtype == torch.bfloat16 else torch.int32)


def main() -> int:
    import torch_neuronx  # noqa: F401
    dev = torch.device("neuron")
    t = load()
    sync = lambda: t.synchronize(dev)  # noqa: E731
    bf = torch.bfloat16
    g0 = torch.Generator().manual_seed(0)
    x = (torch.randn(B, T, C, generator=g0) * 3.0).to(bf).to(dev)
    w = (torch.randn(V, C, generator=g0) * 0.02).to(dev)
    om = (torch.randn(B, T, M, generator=g0) * 0.8).to(bf).to(dev)
    tgt = torch.randint(0, V, (B, T), generator=g0, dtype=torch.int32).to(dev)
    code = t.om_codebook(V, M, t.OM_CODE_SEED).to(dev)
    u = torch.rand(B, T, generator=g0)
    lw = torch.where(u < 0.03, 8.0, torch.where(u < 0.06, 0.0, 1.0)).to(dev)   # answers x8, setups 0, ordinary 1
    res, ok = {}, True

    def run(flag):
        t.CE_ROW_SCALE = flag
        xd, wd, od = (v.detach().clone().requires_grad_(True) for v in (x, w, om))
        loss = t._HeadCEOM.apply(xd, wd, tgt, od, code, lw)
        loss.backward()
        return loss.detach(), xd.grad, wd.grad, od.grad

    l0, dx0, dw0, do0 = run(False)
    l1, dx1, dw1, do1 = run(True)
    res["grads_equal"] = {"loss": bool(torch.equal(l0.cpu(), l1.cpu())), "dx": bool(torch.equal(bits(dx0), bits(dx1))),
                          "dW": bool(torch.equal(bits(dw0), bits(dw1))), "dom": bool(torch.equal(bits(do0), bits(do1)))}
    ok &= all(res["grads_equal"].values())
    # the kernel outputs themselves
    xa, waT = t._compiled("head_prep_om", t._head_prep_om)(x, w, om, code)
    logits, lse = t.head_ce_fwd[2](xa, waT, t.LOGIT_SOFTCAP)
    t32 = tgt.reshape(-1)
    gscale = torch.full((1,), 1.0 / N, dtype=torch.float32, device=dev)
    dz = t.softcap_ce_bwd3[2](logits, t32, lse, gscale, t.LOGIT_SOFTCAP, chunk=2048)
    ref = (dz * lw.reshape(-1, 1).to(bf)).cpu()
    dzr = t.softcap_ce_bwd3[2](logits, t32, lse, gscale, t.LOGIT_SOFTCAP, chunk=2048,
                               grow=t._compiled("ce_row_scale", t._ce_row_scale)(gscale, lw.reshape(-1))).cpu()
    mism = int((bits(dzr) != bits(ref)).sum())
    res["dz_equal"], res["dz_mismatch"] = mism == 0, mism
    ok &= mism == 0
    print(json.dumps(res), flush=True)

    def timed(flag, n=5, reps=3):
        t.CE_ROW_SCALE = flag
        out = []
        for _ in range(2):
            run(flag)
        sync()
        for _ in range(reps):
            t0 = time.perf_counter()
            for _ in range(n):
                run(flag)
            sync()
            out.append((time.perf_counter() - t0) / n)
        return statistics.median(out) * 1e3

    res["ms_fwd_bwd_weighted"] = {"dz * w in the head graph": timed(False), "CE_ROW_SCALE": timed(True)}
    res["pass"] = bool(ok)
    print(json.dumps(res, indent=1), flush=True)
    Path(sys.argv[1]).write_text(json.dumps(res, indent=2) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
