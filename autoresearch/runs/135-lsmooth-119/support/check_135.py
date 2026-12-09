"""CPU checks for 135-lsmooth-119 (no device: run it through a guard with TORCH_DEVICE_BACKEND_AUTOLOAD=0).
source:   train.py is exactly run 119's source f0bf1ecf (train_v14.py) with support/port135.py's edits; inference.py is
          run 119's byte for byte.
switch:   R135_LABEL_SMOOTH unset reads 0.0, =0.01 reads 0.01 (module imports with each environment).
numeric:  the real _HeadCE autograd function on tiny CPU tensors, with head_ce_fwd replaced by a float64 reference that
          returns the same outputs (bf16 logits, fp32 lse), _compiled by eager calls, and softcap_ce_bwd3 run in NKI's CPU
          simulator (nki.simulate, the unchanged device kernel); LS_ROW_BLOCK lowered to 64 so the row blocks are exercised:
          unset: loss, dz, dx and dw bitwise equal to the parent source's _HeadCE;
          set:   loss == F.cross_entropy(softcapped logits, targets, label_smoothing=eps) in float64, i.e.
                 (1 - eps) CE + eps mean_v(-log p_v), and == the hand formula; the stashed CE == the unset loss bitwise; the
                 dz fed to the head GEMMs equals the float64 autograd gradient of that loss to bf16 rounding (eps 0.01 and
                 0.2); dx and dw match float64; one block (no blocking) gives the same dz; _HeadCEOM uses the same loss and
                 gradient; every other head path refuses the switch; the "ls step" log line only runs with the switch on.
runner:   support/run_probe.sh exports exactly package_119.MAXCORE02_ENV and R135_LABEL_SMOOTH from its argument.
prepare:  prepare.py's submission check passes for the plain launch command (00-baseline's torch-free lift of it); ruff.
Writes artifacts/local-checks.json only when every check passes.
Usage (repository root, guarded): run_guarded.sh autoresearch/runs/135-lsmooth-119/support/check_135.py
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
RUN = ROOT / "autoresearch/runs/135-lsmooth-119"
PARENT_RUN = ROOT / "autoresearch/runs/119-autodata-103"
LAUNCH = "NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py"
sys.path.insert(0, str(RUN / "support"))
sys.path.insert(0, str(PARENT_RUN / "support"))
import package_119  # noqa: E402
import port135  # noqa: E402

CAP = 10.0
SWITCH = "R135_LABEL_SMOOTH"


def check_source() -> str:
    parent = port135.PARENT.read_text()
    assert hashlib.sha256(parent.encode()).hexdigest().startswith(port135.PARENT_SHA), "parent changed since the port"
    assert (RUN / "train.py").read_text() == port135.render(parent), "train.py is not the port of the parent"
    assert (RUN / "inference.py").read_bytes() == (PARENT_RUN / "inference.py").read_bytes()
    return f"train.py = run 119 {port135.PARENT_SHA} + {len(port135.EDITS)} port135 edits; inference.py = run 119's"


def load(path: Path, name: str, value: str | None):
    saved = os.environ.pop(SWITCH, None)
    if value is not None:
        os.environ[SWITCH] = value
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    finally:
        os.environ.pop(SWITCH, None)
        if saved is not None:
            os.environ[SWITCH] = saved
    return mod


def check_numeric() -> dict:
    # nki.simulate's target auto-detection runs neuron-ls, which opens /dev/neuron0 (another session's run may hold the
    # device): name the target instead, before nki is imported (also by the train.py modules loaded below).
    os.environ["NEURON_PLATFORM_TARGET_OVERRIDE"] = "trn2"
    import ml_dtypes
    import nki
    import numpy as np
    import torch
    import torch.nn.functional as F

    parent = load(port135.PARENT, "parent119", None)
    off = load(RUN / "train.py", "t135_off", None)
    on = load(RUN / "train.py", "t135_on", "0.01")
    assert not hasattr(parent, "LABEL_SMOOTH") and off.LABEL_SMOOTH == 0.0 and on.LABEL_SMOOTH == 0.01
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
    g = torch.Generator().manual_seed(135)
    x0 = torch.randn(N // 32, 32, C, generator=g).to(torch.bfloat16)
    w0 = (torch.randn(V, C, generator=g) * 0.6).to(torch.bfloat16)
    t0 = torch.randint(0, V, (N // 32, 32), generator=g)

    def run(mod, om_path=False):
        """loss, the dz the head GEMMs read (concatenated over row blocks), dx, dw."""
        x = x0.clone().requires_grad_(True)
        w = w0.clone().requires_grad_(True)
        seen = []
        inner = mod._head_bwd

        def spy(dz, xb, weight):
            seen.append(dz)
            return inner(dz, xb, weight)

        mod._head_bwd = spy
        try:
            if om_path:
                om = torch.zeros(N // 32, 32, 16, dtype=torch.bfloat16, requires_grad=True)
                code = torch.zeros(V, 16, dtype=torch.bfloat16)
                loss = mod._HeadCEOM.apply(x, w, t0, om, code)
            else:
                loss = mod._HeadCE.apply(x, w, t0)
            loss.backward()
        finally:
            mod._head_bwd = inner
        return loss.detach(), torch.cat(seen), x.grad, w.grad, len(seen)

    def hand(eps):   # float64 from the same bf16 logits the kernels see
        xn = parent.norm(x0).reshape(-1, C)
        z = (xn.double() @ w0.t().double()).to(torch.bfloat16).double().requires_grad_(True)
        s = CAP * torch.tanh(z / CAP)
        tt = t0.reshape(-1)
        loss = F.cross_entropy(s, tt, label_smoothing=eps)
        logp = torch.log_softmax(s, dim=-1)
        by_hand = (1 - eps) * (-logp.gather(1, tt[:, None])).mean() + eps * (-logp).mean(dim=1).mean()
        loss.backward()
        # the kernel's own term gscale (p - (1 - eps) onehot) (1 - t^2), before the dense -gscale eps / V (1 - t^2)
        with torch.no_grad():
            p = torch.softmax(s, dim=-1)
            onehot = torch.nn.functional.one_hot(tt, V).double()
            kern = (p - (1 - eps) * onehot) * (1 - torch.tanh(z / CAP) ** 2) / N
        return float(loss.detach()), float(by_hand.detach()), z.grad, xn, kern

    def two_round_ok(dz, ref, kern):
        """dz = bf16(bf16(kern) + dense): within half a bf16 spacing of the kernel term plus half of the result
        (where p ~ eps / V the two terms cancel, so only this absolute bound holds there)."""
        err = (dz.double() - ref).abs()
        bound = 2.0 ** -8 * (kern.abs() + ref.abs()) * 1.01 + 1e-6 * ref.abs() + 1e-12
        return float((err <= bound).double().mean()), float((err / bound).max())

    def ulp_ok(dz, ref, tol):   # dz is a bf16 rounding of ref (tol in units of the bf16 spacing)
        r = ref.to(torch.bfloat16).double()
        ulp = (r.abs().clamp_min(1e-30) * 2.0 ** -7)
        err = (dz.double() - ref).abs()
        return float((err <= tol * ulp + 1e-12 + 1e-6 * ref.abs()).double().mean()), float((err / ulp).max())

    res = {}
    lp, dzp, dxp, dwp, _ = run(parent)
    lo, dzo, dxo, dwo, nb_off = run(off)
    assert torch.equal(lp, lo) and torch.equal(dzp, dzo) and torch.equal(dxp, dxo) and torch.equal(dwp, dwo)
    assert nb_off == 1 and not off._LS_LAST
    res["unset"] = f"loss {float(lo):.6f}, dz, dx, dw bitwise equal to the parent's _HeadCE"
    l0, _, _, _, _ = hand(0.0)
    assert abs(float(lo) - l0) < 2e-6 * max(1.0, l0), (float(lo), l0)

    on.LS_ROW_BLOCK = 64
    for eps in (0.01, 0.2):
        on.LABEL_SMOOTH = eps
        ln, dzn, dxn, dwn, nb = run(on)
        assert nb == N // 64, nb
        assert torch.equal(on._LS_LAST["ce"], lo), (on._LS_LAST["ce"], lo)
        lh, lbh, ref, xn, kern = hand(eps)
        assert abs(lh - lbh) < 1e-12, (lh, lbh)
        assert abs(float(ln) - lh) < 2e-6 * max(1.0, lh), (float(ln), lh)
        frac, worst = ulp_ok(dzn, ref, 1.0)
        frac_off, _ = ulp_ok(dzo, ref, 1.0)
        frac2, worst2 = two_round_ok(dzn, ref, kern)
        assert frac >= 0.97 and frac2 >= 0.9999 and worst2 <= 1.05, (eps, frac, frac2, worst2)
        dw_ref = ref.t() @ xn.double()
        rel = float((dwn.double() - dw_ref).norm() / dw_ref.norm())
        rel_off = float((dwo.double() - dw_ref).norm() / dw_ref.norm())
        assert rel < 5e-3, rel
        # one block: same dz bitwise (the block split only changes which rows go together into the GEMMs)
        on.LS_ROW_BLOCK = 4096
        l1, dz1, dx1, dw1, nb1 = run(on)
        on.LS_ROW_BLOCK = 64
        assert nb1 == 1 and torch.equal(l1, ln) and torch.equal(dz1, dzn) and torch.equal(dx1, dxn)
        dw_blk = float((dw1.double() - dwn.double()).abs().max() / dwn.double().abs().max())
        assert dw_blk < 1e-2, dw_blk
        res[f"eps={eps:g}"] = {
            "loss": float(ln), "loss_float64_label_smoothing": lh, "plain_ce": float(lo),
            "added_term": float(ln) - float(lo), "row_blocks": nb,
            "dz_within_1_ulp_of_float64_gradient": frac, "dz_worst_err_in_ulps": worst,
            "dz_within_two_rounding_bound": frac2, "dz_worst_err_over_two_rounding_bound": worst2,
            "dz_unset_within_1_ulp_of_this_gradient": frac_off,
            "dw_rel_err_vs_float64": rel, "dw_rel_err_if_unset": rel_off,
            "one_block_vs_blocks": "loss, dz, dx bitwise; dw max rel diff %.2e (bf16 GEMM outputs summed)" % dw_blk}
        if eps == 0.2:
            assert frac_off < 0.9 and rel_off > 10 * rel, (frac_off, rel_off, rel)

        # _HeadCEOM (zero memory, zero codebook: same logits) gives the same loss and gradients
        lom, dzom, dxom, dwom, _ = run(on, om_path=True)
        assert torch.equal(lom, ln) and torch.equal(dzom, dzn) and torch.equal(dxom, dxn) and torch.equal(dwom, dwn)
    on.LABEL_SMOOTH = 0.01
    res["om_path"] = "_HeadCEOM (zero memory) loss/dz/dx/dw equal _HeadCE's with smoothing (eps 0.01 and 0.2)"

    src = (RUN / "train.py").read_text()
    assert src.count("if LABEL_SMOOTH and targets is not None:\n            raise RuntimeError") == 1
    fwd = src[src.index("            return _HeadCE.apply(x, self.lm_head.weight, targets)\n"):]
    fwd = fwd[:fwd.index("return _loss_tail_eager(logits, targets)")]
    assert fwd.index("if LABEL_SMOOTH and targets is not None") < fwd.index("_SoftcapCE.apply") < fwd.index("compiled_tail(")
    res["other_paths"] = "the refusal precedes _SoftcapCE, the compiled tail and the eager loss in GPT.forward"
    bad = 'control_host[0] = 1 if (math.isnan(train_loss) or train_loss > 100) else 0'
    assert src.count(bad) == 1 and port135.PARENT.read_text().count(bad) == 1
    assert src.count('raise RuntimeError(f"bad loss detected: {train_loss}")') == 1
    assert src.count("if LABEL_SMOOTH and rank == 0:") == 1
    assert src.count("LABEL_SMOOTH") == 18 and "LABEL_SMOOTH" not in (RUN / "inference.py").read_text()
    res["bad_loss_check"] = "unchanged (NaN or > 100 on train_loss = the returned, smoothed loss)"
    return res


def check_runner() -> str:
    text = (RUN / "support/run_probe.sh").read_text()
    exports = [ln for ln in text.splitlines() if ln.startswith("export R119_")]
    assert len(exports) == 1, exports
    got = dict(tok.split("=", 1) for tok in shlex.split(exports[0][len("export "):]))
    assert got == package_119.MAXCORE02_ENV, (got, package_119.MAXCORE02_ENV)
    assert 'export R135_LABEL_SMOOTH="$eps"' in text and "budget=1800" in text and "run_id=135-lsmooth-119" in text
    return f"run_probe.sh exports the {len(got)} maxcore02 switches exactly, R135_LABEL_SMOOTH from its argument, budget 1800"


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
              "not_checked": "The device path: head_ce_fwd ran as a float64 reference, the neuron-compiled helpers ran "
                             "eagerly, softcap_ce_bwd3 ran in nki.simulate, not on hardware. Speed (two extra passes "
                             "over the 1 GiB logits, eight row-blocked head-backward GEMM calls instead of one) and "
                             "device memory (one 2048-row block of the smoothed dz, ~128 MiB, plus one fp32 dw "
                             "partial, ~201 MB, at the backward peak) are estimates, not measurements."}
    (RUN / "artifacts" / "local-checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
