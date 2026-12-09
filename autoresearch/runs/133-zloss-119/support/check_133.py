"""CPU checks for 133-zloss-119 (no device: run it through a guard with TORCH_DEVICE_BACKEND_AUTOLOAD=0).
source:   train.py is exactly run 119's source f0bf1ecf (train_v14.py) with support/port133.py's edits; inference.py is
          run 119's byte for byte.
switch:   R133_ZLOSS unset reads 0.0, R133_ZLOSS=1e-4 reads 1e-4 (module imports with each environment).
numeric:  the real _HeadCE autograd function on tiny CPU tensors, with head_ce_fwd replaced by a float64 reference that
          returns the same outputs (bf16 logits, fp32 lse), _compiled by eager calls, and softcap_ce_bwd3 run in NKI's CPU
          simulator (nki.simulate, the unchanged device kernel):
          unset: loss, dz, dx and dw bitwise equal to the parent source's _HeadCE;
          set:   loss == CE + c * mean(lse^2) computed by hand; the kernel's dz with the adjusted lse equals the
                 float64 autograd gradient of that hand loss to bf16 rounding (at c = 1e-4 and at c = 0.05, where the
                 z-term is large); _HeadCEOM's forward/backward use the same z-term; every other head path refuses it.
runner:   support/run_probe.sh exports exactly package_119.MAXCORE02_ENV.
prepare:  prepare.py's submission check passes for the plain launch command (00-baseline's torch-free lift of it); ruff.
Writes artifacts/local-checks.json only when every check passes.
Usage (repository root, guarded): run_guarded.sh autoresearch/runs/133-zloss-119/support/check_133.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "autoresearch/runs/133-zloss-119"
PARENT_RUN = ROOT / "autoresearch/runs/119-autodata-103"
LAUNCH = "NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py"
sys.path.insert(0, str(RUN / "support"))
sys.path.insert(0, str(PARENT_RUN / "support"))
import package_119  # noqa: E402
import port133  # noqa: E402

CAP = 10.0


def check_source() -> str:
    parent = port133.PARENT.read_text()
    assert hashlib.sha256(parent.encode()).hexdigest().startswith(port133.PARENT_SHA), "parent changed since the port"
    assert (RUN / "train.py").read_text() == port133.render(parent), "train.py is not the port of the parent"
    assert (RUN / "inference.py").read_bytes() == (PARENT_RUN / "inference.py").read_bytes()
    return f"train.py = run 119 {port133.PARENT_SHA} + {len(port133.EDITS)} port133 edits; inference.py = run 119's"


def load(path: Path, name: str, zloss: str | None):
    saved = os.environ.pop("R133_ZLOSS", None)
    if zloss is not None:
        os.environ["R133_ZLOSS"] = zloss
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    finally:
        os.environ.pop("R133_ZLOSS", None)
        if saved is not None:
            os.environ["R133_ZLOSS"] = saved
    return mod


def check_numeric() -> dict:
    # nki.simulate otherwise detects the target by running neuron-ls, which opens /dev/neuron*; trn2 is this host's
    os.environ["NEURON_PLATFORM_TARGET_OVERRIDE"] = "trn2"
    import ml_dtypes
    import nki
    import numpy as np
    import torch

    parent = load(port133.PARENT, "parent119", None)
    off = load(RUN / "train.py", "t133_off", None)
    on = load(RUN / "train.py", "t133_on", "1e-4")
    assert not hasattr(parent, "ZLOSS") and off.ZLOSS == 0.0 and on.ZLOSS == 1e-4, (off.ZLOSS, on.ZLOSS)
    assert off._NKI_AVAILABLE and off.HEAD_FUSED and off.LOGIT_SOFTCAP == CAP

    def ref_fwd(xn, wT, cap):   # head_ce_fwd's outputs: raw bf16 logits and fp32 lse of the softcapped logits
        z = xn.double() @ wT.double()
        lse = torch.logsumexp(cap * torch.tanh(z / cap), dim=-1, keepdim=True)
        return z.to(torch.bfloat16), lse.float()

    def sim_bwd(kernel):
        def run(logits, t32, lse, gscale, cap, chunk=2048):
            out = nki.simulate(kernel)(logits.float().numpy().astype(ml_dtypes.bfloat16), t32.numpy(),
                                       lse.float().contiguous().numpy(), gscale.float().numpy(), cap, chunk=chunk)
            return torch.from_numpy(out.astype(np.float32)).to(torch.bfloat16)
        return run

    for mod in (parent, off, on):
        mod._compiled = lambda name, fn: fn
        mod.head_ce_fwd = {2: ref_fwd}
        mod.softcap_ce_bwd3 = {2: sim_bwd(mod.softcap_ce_bwd3[2])}

    N, C, V = 256, 128, 4096
    g = torch.Generator().manual_seed(133)
    x0 = torch.randn(N // 32, 32, C, generator=g).to(torch.bfloat16)
    w0 = (torch.randn(V, C, generator=g) * 0.6).to(torch.bfloat16)
    t0 = torch.randint(0, V, (N // 32, 32), generator=g)

    def run(mod):
        x = x0.clone().requires_grad_(True)
        w = w0.clone().requires_grad_(True)
        loss = mod._HeadCE.apply(x, w, t0)
        dz = {}
        inner = mod.softcap_ce_bwd3[2]
        mod.softcap_ce_bwd3 = {2: lambda *a, **k: dz.setdefault("dz", inner(*a, **k))}
        loss.backward()
        mod.softcap_ce_bwd3 = {2: inner}
        return loss.detach(), dz["dz"], x.grad, w.grad

    def hand(c):   # float64 from the same bf16 logits the kernels see
        xn = parent.norm(x0).reshape(-1, C)
        z = (xn.double() @ w0.to(torch.bfloat16).t().double()).to(torch.bfloat16).double().requires_grad_(True)
        s = CAP * torch.tanh(z / CAP)
        lse = torch.logsumexp(s, dim=-1)
        ce = torch.nn.functional.cross_entropy(s, t0.reshape(-1))
        loss = ce + c * lse.square().mean()
        loss.backward()
        return float(ce.detach()), float(lse.detach().square().mean()), float(loss.detach()), z.grad, lse.detach()

    def ulp_ok(dz, ref):   # dz is the bf16 rounding of ref (allowing kernel fp32 noise at rounding ties)
        r = ref.to(torch.bfloat16).double()
        ulp = (r.abs().clamp_min(1e-30) * 2.0 ** -7)
        err = (dz.double() - ref).abs()
        return float((err <= 0.5 * ulp + 1e-12 + 1e-6 * ref.abs()).double().mean()), float((err / ulp).max())

    res = {}
    lp, dzp, dxp, dwp = run(parent)
    lo, dzo, dxo, dwo = run(off)
    assert torch.equal(lp, lo) and torch.equal(dzp, dzo) and torch.equal(dxp, dxo) and torch.equal(dwp, dwo)
    res["unset"] = f"loss {float(lo):.6f}, dz, dx, dw bitwise equal to the parent's _HeadCE"
    ce0, _, l0, ref0, _ = hand(0.0)
    assert abs(float(lo) - l0) < 1e-5, (float(lo), l0)

    for c in (1e-4, 0.05):
        on.ZLOSS = c
        ln, dzn, dxn, dwn = run(on)
        ce, z2, lh, ref, lse = hand(c)
        assert abs(float(ln) - lh) < 1e-5 * max(1.0, lh), (float(ln), lh)
        assert abs((float(ln) - float(lo)) - c * z2) < 2e-6 + 1e-5 * c * z2, (float(ln) - float(lo), c * z2)
        frac, worst = ulp_ok(dzn, ref)
        frac_off, _ = ulp_ok(dzo, ref)
        assert frac >= 0.999 and worst <= 1.01, (c, frac, worst)
        dw_ref = ref.t() @ parent.norm(x0).reshape(-1, C).double()
        rel = float((dwn.double() - dw_ref).norm() / dw_ref.norm())
        rel_off = float((dwo.double() - dw_ref).norm() / dw_ref.norm())
        assert rel < 5e-3, rel
        res[f"c={c:g}"] = {
            "loss": float(ln), "loss_hand_ce_plus_c_mean_lse2": lh, "ce": ce, "mean_lse2": z2,
            "mean_lse": float(lse.mean()), "added_term": float(ln) - float(lo),
            "dz_within_half_ulp_of_float64_gradient": frac, "dz_worst_err_in_ulps": worst,
            "dz_unset_within_half_ulp_of_this_gradient": frac_off,
            "dw_rel_err_vs_float64": rel, "dw_rel_err_if_unset": rel_off}
        if c == 0.05:
            assert frac_off < 0.9 and rel_off > 10 * rel, (frac_off, rel_off, rel)
    on.ZLOSS = 1e-4

    # _HeadCEOM: same z-term (om = zeros, codebook zeros: the logits equal the plain head's)
    M = 16
    x = x0.clone().requires_grad_(True)
    w = w0.clone().requires_grad_(True)
    om = torch.zeros(N // 32, 32, M, dtype=torch.bfloat16, requires_grad=True)
    code = torch.zeros(V, M, dtype=torch.bfloat16)
    lom = on._HeadCEOM.apply(x, w, t0, om, code)
    lom.backward()
    lpl, _, dxpl, dwpl = run(on)
    assert torch.equal(lom.detach(), lpl) and torch.equal(x.grad, dxpl) and torch.equal(w.grad, dwpl)
    res["om_path"] = "_HeadCEOM (zero memory) loss/dx/dw equal _HeadCE's with the z-term"

    # the other head paths refuse a non-zero switch; unset they are the parent's
    src = (RUN / "train.py").read_text()
    assert src.count("if ZLOSS and targets is not None:\n            raise RuntimeError") == 1
    fwd = src[src.index("            return _HeadCE.apply(x, self.lm_head.weight, targets)\n"):]
    fwd = fwd[:fwd.index("return _loss_tail_eager(logits, targets)")]
    assert fwd.index("if ZLOSS and targets is not None") < fwd.index("_SoftcapCE.apply") < fwd.index("compiled_tail(")
    res["other_paths"] = "the refusal precedes _SoftcapCE, the compiled tail and the eager loss in GPT.forward"
    assert src.count("ZLOSS") == 14 and "ZLOSS" not in (RUN / "inference.py").read_text()
    return res


def check_runner() -> str:
    text = (RUN / "support/run_probe.sh").read_text()
    exports = [ln for ln in text.splitlines() if ln.startswith("export R119_")]
    assert len(exports) == 1, exports
    got = dict(tok.split("=", 1) for tok in shlex.split(exports[0][len("export "):]))
    assert got == package_119.MAXCORE02_ENV, (got, package_119.MAXCORE02_ENV)
    assert 'export R133_ZLOSS="$zloss"' in text and "budget=1800" in text
    return f"run_probe.sh exports the {len(got)} maxcore02 switches exactly, R133_ZLOSS from its argument, budget 1800"


def check_prepare() -> str:
    lifted = ROOT / "autoresearch/runs/00-baseline/support/submission_check_static_2026_10_25.py"
    out = subprocess.run([sys.executable, "-I", str(lifted), str(ROOT / "prepare.py"), str(RUN / "train.py"),
                          str(RUN / "inference.py"), LAUNCH], capture_output=True, text=True)
    assert out.returncode == 0 and "check passed" in out.stdout, out.stdout + out.stderr
    return "check passed (prepare.check_submission, lifted without torch)"


def check_ruff() -> str:
    out = subprocess.run(["/home/ubuntu/workspace/native_venv/bin/ruff", "check", str(RUN / "train.py"),
                          str(RUN / "inference.py"), str(RUN / "support")], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout
    return out.stdout.strip()


def main() -> int:
    started = time.time()
    checks = {"source": check_source(), "numeric": check_numeric(), "runner": check_runner(),
              "prepare.py check": check_prepare(), "ruff": check_ruff()}
    result = {"status": "passed", "source_sha256": hashlib.sha256((RUN / "train.py").read_bytes()).hexdigest(),
              "inference_sha256": hashlib.sha256((RUN / "inference.py").read_bytes()).hexdigest(),
              "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "seconds": round(time.time() - started, 1), "checks": checks,
              "not_checked": "The device path: head_ce_fwd ran as a float64 reference (its lse is unchanged), the "
                             "neuron-compiled helpers ran eagerly, softcap_ce_bwd3 ran in nki.simulate, not on hardware; "
                             "speed and memory of the extra [N, 1] ops are not measured."}
    (RUN / "artifacts" / "local-checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
