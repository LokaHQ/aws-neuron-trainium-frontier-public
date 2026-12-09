"""Single-core device check of run 97's fused LM head with the output memory (_HeadCEOM: head_ce_fwd over 1536 + 256
input columns, softcap_ce_bwd3, compiled _head_prep_om / _head_bwd_om) at the training shape.

Usage (repository root, native venv, runtime-deps on PYTHONPATH, one visible LNC2 core, device otherwise idle):
    NEURON_RT_VISIBLE_CORES=0 python3 autoresearch/runs/98-relaid2-97/support/check_head96.py OUT.json
zero: with zero OM columns the 1664-column kernel returns run 93's 1536-column logits and lse exactly.
reference: loss, dx, dW and dom of _HeadCEOM against an fp32 CPU autograd reference of the same bf16 inputs
(relative L2 < 2e-2; loss within 2e-3).
Times per fwd+bwd call (pipelined medians) for _HeadCE and _HeadCEOM. Unscored diagnostic.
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
B, T, C, V = 16, 1024, 1536, 32768
M = int(sys.argv[2]) if len(sys.argv) > 2 else 256   # OM columns: 256 (run 97/98), 384 (98 tier)
N = B * T


def load():
    spec = importlib.util.spec_from_file_location("t98h", RUN / "train.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["t98h"] = m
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


def main() -> int:
    import torch_neuronx  # noqa: F401
    dev = torch.device("neuron")
    t = load()
    sync = lambda: t.synchronize(dev)  # noqa: E731
    bf = torch.bfloat16
    g0 = torch.Generator().manual_seed(0)
    x_c = (torch.randn(B, T, C, generator=g0) * 3.0).to(bf)
    w_c = torch.randn(V, C, generator=g0) * 0.02
    om_c = (torch.randn(B, T, M, generator=g0) * 0.8).to(bf)
    tgt_c = torch.randint(0, V, (B, T), generator=g0, dtype=torch.int32)
    code_c = t.om_codebook(V, M, t.OM_CODE_SEED)
    x, w, om, tgt, code = (v.to(dev) for v in (x_c, w_c, om_c, tgt_c, code_c))
    res, ok = {}, True

    xn, wT = t._compiled("head_prep", t._head_prep)(x, w)
    l0, s0 = t.head_ce_fwd[2](xn, wT, t.LOGIT_SOFTCAP)
    xa, waT = t._compiled("head_prep_om", t._head_prep_om)(x, w, torch.zeros_like(om), code)
    l1, s1 = t.head_ce_fwd[2](xa, waT, t.LOGIT_SOFTCAP)
    l0c, l1c, s0c, s1c = l0.cpu().float(), l1.cpu().float(), s0.cpu(), s1.cpu()
    res["zero_om"] = {"logits_equal": bool(torch.equal(l0c, l1c)), "lse_equal": bool(torch.equal(s0c, s1c))}
    ok &= res["zero_om"]["logits_equal"] and res["zero_om"]["lse_equal"]
    # diagnostics only (the pass condition above stays bitwise): size and spread of any zero-OM mismatch
    dl = (l0c - l1c).abs()
    res["zero_om_diff"] = {"logits_mismatch_frac": float((dl > 0).float().mean()), "logits_max_abs": float(dl.max()),
                           "logits_max_rel": float((dl / l0c.abs().clamp_min(1e-3)).max()),
                           "rows_with_mismatch_frac": float((dl.amax(1) > 0).float().mean()),
                           "lse_max_abs": float((s0c - s1c).abs().max()),
                           "l1_vs_l0_rel": rel(l1c, l0c),
                           # are the kernel inputs already different (prep graphs) or only the GEMM outputs?
                           "xn_equal": bool(torch.equal(xn.cpu(), xa[:, :C].cpu())),
                           "wT_equal": bool(torch.equal(wT.cpu(), waT[:C].cpu())),
                           "om_cols_zero": bool((xa[:, C:].cpu() == 0).all())}
    # the plain 1536-column kernel's own error against fp32, for scale
    zref = torch.nn.functional.linear(t.norm(x_c.float()), w_c.to(bf).float())
    res["zero_om_diff"]["plain_vs_fp32_rel"] = rel(l0c, zref)
    res["zero_om_diff"]["om_vs_fp32_rel"] = rel(l1c, zref)
    print(json.dumps(res), flush=True)

    xd, wd, omd = (v.detach().clone().requires_grad_(True) for v in (x, w, om))
    loss = t._HeadCEOM.apply(xd, wd, tgt, omd, code)
    loss.backward()
    xr, wr, omr = (v.float().clone().requires_grad_(True) for v in (x_c, w_c.to(bf), om_c))
    z = torch.nn.functional.linear(t.norm(xr), wr) + torch.nn.functional.linear(omr, code_c)
    cap = t.LOGIT_SOFTCAP
    ref = torch.nn.functional.cross_entropy((cap * torch.tanh(z / cap)).reshape(-1, V), tgt_c.reshape(-1).long())
    ref.backward()
    r = {"loss": float(loss), "loss_ref": float(ref), "dx_rel": rel(xd.grad, xr.grad), "dw_rel": rel(wd.grad, wr.grad),
         "dom_rel": rel(omd.grad, omr.grad)}
    res["reference"] = r
    ok &= abs(r["loss"] - r["loss_ref"]) < 2e-3 and r["dx_rel"] < 2e-2 and r["dw_rel"] < 2e-2 and r["dom_rel"] < 2e-2
    print(json.dumps(res), flush=True)

    def run_plain():
        xx = x.detach().requires_grad_(True)
        t._HeadCE.apply(xx, w, tgt).backward()

    def run_om():
        xx, oo = x.detach().requires_grad_(True), om.detach().requires_grad_(True)
        t._HeadCEOM.apply(xx, w, tgt, oo, code).backward()

    res["ms_fwd_bwd"] = {"_HeadCE (1536 columns)": timed(run_plain, sync), f"_HeadCEOM (1536 + {M})": timed(run_om, sync)}
    res["pass"] = bool(ok)
    print(json.dumps(res, indent=1), flush=True)
    Path(sys.argv[1]).write_text(json.dumps(res, indent=2) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
