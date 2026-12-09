"""Native single-core parity of 61's _MixNorm32 NKI kernel pair against run 60's eager fp32 mix + RMS.

Usage (repository root, native venv, LNC2 env, one visible core):
    NEURON_RT_VISIBLE_CORES=0 python3 autoresearch/runs/61-depth-grow-fast/support/check_mix32.py SOURCE OUT.json
Shape 16384 x 1536 (one rank's training rows). Reference: run 60's eager expressions on the same device, fp32.
Bounds are run 60's fixed native bounds (forward 0.004, dx 1e-4, dscale 1e-4 relative RMS) plus finiteness.
"""
import importlib.util
import json
import sys
from pathlib import Path

import torch
import torch_neuronx  # noqa: F401

source, out_path = Path(sys.argv[1]), Path(sys.argv[2])
spec = importlib.util.spec_from_file_location("cand", source)
t = importlib.util.module_from_spec(spec)
sys.modules["cand"] = t
spec.loader.exec_module(t)
dev = torch.device("neuron")
B, T, C = 16, 1024, 1536
g = torch.Generator().manual_seed(3)
x = (torch.randn(B, T, C, generator=g) * 3).to(dev)
x0 = t.norm(torch.randn(B, T, C, generator=g)).bfloat16().to(dev)
s = torch.tensor([0.93, 0.07]).to(dev)
dr = torch.randn(B, T, C, generator=g).to(dev)
dh = torch.randn(B, T, C, generator=g).bfloat16().to(dev)


def eager():
    xi, x0i, si = (v.detach().clone().requires_grad_() for v in (x, x0, s))
    r = si[0].float() * xi.float() + si[1].float() * x0i.float()
    h = t.norm(r).to(torch.bfloat16)
    torch.autograd.backward([r, h], [dr, dh])
    return r, h, xi.grad, x0i.grad, si.grad


def fused():
    xi, x0i, si = (v.detach().clone().requires_grad_() for v in (x, x0, s))
    r, h = t._MixNorm32.apply(xi, x0i, si)
    torch.autograd.backward([r, h], [dr, dh])
    return r, h, xi.grad, x0i.grad, si.grad


def rel(a, b):
    a, b = a.float().cpu(), b.float().cpu()
    return float((a - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt().clamp_min(1e-30))


ref, got = eager(), fused()
names = ("r", "h", "dx", "dx0", "dscale")
bounds = {"r": 1e-6, "h": 0.004, "dx": 1e-4, "dx0": 0.004, "dscale": 1e-4}
errors = {n: rel(a, b) for n, a, b in zip(names, got, ref)}
finite = all(bool(torch.isfinite(v.float()).all()) for v in got)
result = {"errors": errors, "bounds": bounds, "finite": finite,
          "dscale": {"fused": got[4].cpu().tolist(), "eager": ref[4].cpu().tolist()}}
passed = finite and all(errors[n] <= bounds[n] for n in names)
if hasattr(t, "_AddNorm32"):
    # Attention-residual add + RMS: run 60's compiled expression versus the NKI pair.
    a = torch.randn(B, T, C, generator=g).bfloat16().to(dev)

    def add_ref():
        ri, ai = x.detach().clone().requires_grad_(), a.detach().clone().requires_grad_()
        r2, h2 = t._compiled("add_norm32", t._add_norm32)(ri, ai, 0.75)
        torch.autograd.backward([r2, h2], [dr, dh])
        return r2, h2, ri.grad, ai.grad

    def add_nki():
        ri, ai = x.detach().clone().requires_grad_(), a.detach().clone().requires_grad_()
        r2, h2 = t._AddNorm32.apply(ri, ai, 0.75)
        torch.autograd.backward([r2, h2], [dr, dh])
        return r2, h2, ri.grad, ai.grad

    aref, agot = add_ref(), add_nki()
    anames = ("add_r2", "add_h", "add_dr", "add_da")
    abounds = {"add_r2": 1e-6, "add_h": 0.004, "add_dr": 1e-4, "add_da": 0.004}
    errors.update({n: rel(u, v) for n, u, v in zip(anames, agot, aref)})
    bounds.update(abounds)
    afinite = all(bool(torch.isfinite(v.float()).all()) for v in agot)
    passed = passed and afinite and all(errors[n] <= abounds[n] for n in anames)
if "skip" in t._MixNorm32.forward.__code__.co_varnames:
    # U-skip folded into the kernel: eager reference adds it in fp32 first, as run 60's forward_glue did.
    sk = (torch.randn(B, T, C, generator=g) * 2).to(dev)

    def skip_ref():
        xi, x0i, si, ski = (v.detach().clone().requires_grad_() for v in (x, x0, s, sk))
        xs = xi.float() + ski.float()
        r = si[0].float() * xs + si[1].float() * x0i.float()
        h = t.norm(r).to(torch.bfloat16)
        torch.autograd.backward([r, h], [dr, dh])
        return r, h, xi.grad, x0i.grad, si.grad, ski.grad

    def skip_nki():
        xi, x0i, si, ski = (v.detach().clone().requires_grad_() for v in (x, x0, s, sk))
        r, h = t._MixNorm32.apply(xi, x0i, si, ski)
        torch.autograd.backward([r, h], [dr, dh])
        return r, h, xi.grad, x0i.grad, si.grad, ski.grad

    sref, sgot = skip_ref(), skip_nki()
    snames = ("skip_r", "skip_h", "skip_dx", "skip_dx0", "skip_dscale", "skip_dskip")
    sbounds = {"skip_r": 1e-6, "skip_h": 0.004, "skip_dx": 1e-4, "skip_dx0": 0.004, "skip_dscale": 1e-4,
               "skip_dskip": 1e-4}
    errors.update({n: rel(u, v) for n, u, v in zip(snames, sgot, sref)})
    bounds.update(sbounds)
    passed = passed and all(bool(torch.isfinite(v.float()).all()) for v in sgot) and all(
        errors[n] <= sbounds[n] for n in snames)
result["status"] = "PASS" if passed else "FAIL"
out_path.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
