"""One-core device check of run 88's memory levers (unchanged in 89) at the training shape (16 x 1024 rows, width 1536, 12 heads).

Usage (repository root, native venv, runtime-deps on PYTHONPATH, one visible LNC2 core, device idle):
    NEURON_RT_VISIBLE_CORES=0 python3 autoresearch/runs/89-depth24-scalefix/support/check_89_device.py OUT.json
1. fa_attn_fwd_pm2 / fa_attn_bwd_pm3 (transposes rebuilt in SBUF) against fa_attn_fwd_pm / fa_attn_bwd_pm2: bitwise.
2. _renorm(r, rstd) against the h of mix_norm_fwd and the h2 of proj_addnorm_pm_fwd: bitwise.
3. _HeadCEChunked against _HeadCE: loss and fp32 dW within rel 1e-3 (summation order). The bf16 dx is not bitwise
   (the chunk-shaped compiled graph tiles differently and the RMSNorm backward cancels near zero), so both are
   compared with an fp64 CPU ground truth: the chunked max error may not exceed 1.25x the reference's.
CHECK89_ONLY=head runs section 3 alone.
Unscored diagnostic: no training, checkpoint or scorer.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import torch

RUN = Path(__file__).resolve().parents[1]
B, T, C, NH, D, V = 16, 1024, 1536, 12, 128, 32768
M = B * T


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main() -> int:
    import torch_neuronx  # noqa: F401
    dev = torch.device("neuron")
    t = load("candidate89", RUN / "train.py")
    g = torch.Generator().manual_seed(0)
    out = {}

    only = os.environ.get("CHECK89_ONLY", "")
    out["attention"], out["norm_recompute"] = {}, {}
    if only and only != "head":
        raise SystemExit(f"unknown CHECK89_ONLY {only!r}")
    if not only:
        sections_1_2(t, g, dev, out)
    head(t, g, dev, out)

    h = out["head"]
    ok = (all(out["attention"].values()) and all(out["norm_recompute"].values())
          and max(h["loss_rel"], h["dw_rel"]) < 1e-3
          and h["dx_err_chunked"] <= 1.25 * h["dx_err_ref"] and h["dw_err_chunked"] <= 1.25 * h["dw_err_ref"])
    out["status"] = "passed" if ok else "failed"
    Path(sys.argv[1]).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"status": out["status"]}))
    return 0 if ok else 1


def bf16_ulp_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Elementwise distance in bf16 representable steps (sign-magnitude bits mapped to a monotone integer line)."""
    def line(x):
        i = x.contiguous().view(torch.int16).to(torch.int32)
        return torch.where(i < 0, -(i & 0x7FFF), i)
    return (line(a) - line(b)).abs()


def sections_1_2(t, g, dev, out) -> None:
    bf = torch.bfloat16
    # 1. attention
    q = torch.nn.functional.normalize(torch.randn(B * NH, T, D, generator=g), dim=-1).to(bf).to(dev)
    k = torch.nn.functional.normalize(torch.randn(B * NH, T, D, generator=g), dim=-1).to(bf).to(dev)
    v = torch.randn(B * NH, T, D, generator=g).to(bf).to(dev)
    dy = (torch.randn(B * NH, T, D, generator=g) * 1e-2).to(bf).to(dev)
    scale = 0.1875
    o1, lse1, qT, kT, vT = t.fa_attn_fwd_pm[2](q, k, v, scale)
    o2, lse2 = t.fa_attn_fwd_pm2[2](q, k, v, scale)
    b1 = t.fa_attn_bwd_pm2[2](q, k, v, o1, dy, lse1, scale, qT, kT, vT)
    b2 = t.fa_attn_bwd_pm3[2](q, k, v, o2, dy, lse2, scale)
    out["attention"] = {"o": torch.equal(o1.cpu(), o2.cpu()), "lse": torch.equal(lse1.cpu(), lse2.cpu()),
                        **{n: torch.equal(a.cpu(), b.cpu()) for n, a, b in zip(("dq", "dk", "dv"), b1, b2)}}
    print(json.dumps({"attention": out["attention"]}), flush=True)

    # 2. norm recompute
    x = torch.randn(M, C, generator=g).to(bf).to(dev)
    x0 = torch.randn(M, C, generator=g).to(bf).to(dev)
    s = torch.tensor([0.9, 0.07]).float().to(dev)
    r, h, rstd = t.mix_norm_fwd[2](x, x0, None, s)
    yk = (torch.randn(B, NH, T, D, generator=g) * 0.5).to(bf).to(dev)
    wp = (torch.randn(C, C, generator=g) * 0.02).to(bf).to(dev)
    r2, h2, rstd2 = t.proj_addnorm_pm_fwd[2](yk, wp, r)
    renorm = torch.compile(t._renorm, backend="neuron", dynamic=False)
    out["norm_recompute"] = {"h": torch.equal(renorm(r, rstd).cpu(), h.cpu()),
                             "h2": torch.equal(renorm(r2, rstd2).cpu(), h2.cpu())}
    print(json.dumps({"norm_recompute": out["norm_recompute"]}), flush=True)


def head(t, g, dev, out) -> None:
    bf = torch.bfloat16
    # 3. chunked head
    xh = torch.randn(B, T, C, generator=g).to(bf).to(dev).requires_grad_(True)
    w = (torch.randn(V, C, generator=g) * 0.02).to(dev).requires_grad_(True)
    tgt = torch.randint(0, V, (B, T), generator=g).to(torch.int32).to(dev)
    res = {}
    for name, fn in (("ref", t._HeadCE), ("chunked", t._HeadCEChunked)):
        xh.grad = w.grad = None
        loss = fn.apply(xh, w, tgt)
        loss.backward()
        res[name] = (loss.detach().float().cpu(), xh.grad.cpu(), w.grad.float().cpu())
    rel = lambda a, b: float((a - b).abs().max() / b.abs().max().clamp_min(1e-30))  # noqa: E731
    out["head"] = {"loss_ref": float(res["ref"][0]), "loss_chunked": float(res["chunked"][0]),
                   "loss_rel": rel(res["chunked"][0], res["ref"][0]),
                   "dx_rel": rel(res["chunked"][1].float(), res["ref"][1].float()),
                   "dw_rel": rel(res["chunked"][2], res["ref"][2])}
    ulp = bf16_ulp_distance(res["chunked"][1], res["ref"][1])
    out["head"].update(dx_max_ulp=int(ulp.max()), dx_frac_differ=float((ulp > 0).float().mean()))
    # fp64 ground truth: mean softcapped CE of norm(x) @ w.T with F.rms_norm's bf16-input eps
    x64 = xh.detach().cpu().double().reshape(M, C).requires_grad_(True)
    w64 = w.detach().cpu().double().requires_grad_(True)
    eps = torch.finfo(bf).eps
    xn = x64 * torch.rsqrt(x64.square().mean(-1, keepdim=True) + eps)
    z = t.LOGIT_SOFTCAP * torch.tanh((xn @ w64.t()) / t.LOGIT_SOFTCAP)
    torch.nn.functional.cross_entropy(z, tgt.cpu().reshape(-1).long()).backward()
    for key, i, truth in (("dx", 1, x64.grad.reshape(B, T, C)), ("dw", 2, w64.grad)):
        scale = float(truth.abs().max())
        for name in ("ref", "chunked"):
            out["head"][f"{key}_err_{name}"] = float((res[name][i].double() - truth).abs().max()) / scale
    print(json.dumps({"head": out["head"]}), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
