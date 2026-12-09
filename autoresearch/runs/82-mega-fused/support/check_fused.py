"""Single-core device check of 82's fused block kernels against the kernel chains they replace.

Usage (repository root, native venv, runtime-deps on PYTHONPATH, one visible LNC2 core):
    NEURON_RT_VISIBLE_CORES=0 python3 autoresearch/runs/82-mega-fused/support/check_fused.py OUT.json [NAME ...]
Each case runs the original chain and the fused kernel on identical inputs at the training shape (16 x 1024
rows, width 1536, MLP 4608, 12 heads of 128) and requires every output to be torch.equal (rstd compared
after mapping the fused tile-major layout back to rows). Time per call is the median over 5 repeats of 20 back-to-back
queued calls with one sync (pipelined device time, as in training), after 3 warm-ups. Unscored diagnostic: no training, checkpoint or scorer.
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
B, T, C, H, NH, D = 16, 1024, 1536, 4608, 12, 128
M = B * T


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def timed(fn, sync, n=20, warm=3, reps=5):
    """Median over `reps` of (n back-to-back queued calls, one sync) / n: pipelined device time per call, as
    in training, where launches are queued ahead of the device."""
    for _ in range(warm):
        out = fn()
    sync()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        for _ in range(n):
            out = fn()
        sync()
        times.append((time.perf_counter() - t0) / n)
    return out, statistics.median(times) * 1e3


def compare(names, a, b) -> dict:
    out = {}
    for name, u, v in zip(names, a, b):
        u, v = u.cpu(), v.cpu()
        diff = (u.float() - v.float()).abs()
        out[name] = {"equal": bool(torch.equal(u, v)), "max_abs_diff": float(diff.max()),
                     "mismatches": int((diff > 0).sum())}
    return out


def main() -> int:
    import torch_neuronx  # noqa: F401
    dev = torch.device("neuron")
    t = load("candidate82", RUN / "train.py")
    sync = lambda: t.synchronize(dev)  # noqa: E731
    g = torch.Generator().manual_seed(0)
    bf = torch.bfloat16
    y = (torch.randn(B, NH, T, D, generator=g) * 0.5).to(bf).to(dev)          # PM attention output
    r = torch.randn(M, C, generator=g).to(bf).to(dev)                           # residual stream
    wp = (torch.randn(C, C, generator=g) * 0.02).to(bf).to(dev)
    w1 = (torch.randn(H, C, generator=g) * 0.02).to(dev)
    w2 = (torch.randn(C, H, generator=g) * 0.02).to(dev)
    w1b, w2b, sc = t._fp8_mlp_prep(w1, w2)
    dy = (torch.randn(M, C, generator=g) * 1e-3).to(bf).to(dev)
    wanted = set(sys.argv[2:])
    result = {"shape": {"batch": B, "seq": T, "width": C, "hidden": H}, "cases": {}}

    def record(name, ref_fn, new_fn, names, adapt=lambda o: o):
        if wanted and name not in wanted:
            return None
        ref, t_ref = timed(ref_fn, sync)
        new, t_new = timed(new_fn, sync)
        ref = ref if isinstance(ref, (tuple, list)) else (ref,)
        case = {"outputs": compare(names, ref, adapt(new)), "ref_ms": t_ref, "fused_ms": t_new,
                "saved_ms": t_ref - t_new}
        case["bitwise"] = all(o["equal"] for o in case["outputs"].values())
        result["cases"][name] = case
        print(json.dumps({name: case}), flush=True)
        return new

    def ref_post_fwd():
        a = t.proj_pm_fwd[2](y, wp)
        return t.add_norm_fwd[2](r, a)

    record("proj_addnorm_fwd", ref_post_fwd, lambda: t.proj_addnorm_pm_fwd[2](y, wp, r), ["r2", "h2", "rstd"])
    # mix-norm + FP8 QKV + RoPE + QK-norm (fused prologue), with/without U-skip and value embedding
    x = torch.randn(M, C, generator=g).to(bf).to(dev)
    x0 = torch.randn(M, C, generator=g).to(bf).to(dev)
    skip = torch.randn(M, C, generator=g).to(bf).to(dev)
    ve = torch.randn(M, C, generator=g).to(bf).to(dev)
    s = torch.tensor([0.9, 0.07]).float().to(dev)
    lam = torch.tensor([0.6, 0.45]).float().to(dev)
    wq = (torch.randn(3 * C, C, generator=g) * 0.02).to(dev)
    wqb, wqs = t._fp8_lin_prep(wq)
    inv = 1.0 / (100000 ** (torch.arange(0, D, 2).float() / D))
    tab = torch.outer(torch.arange(T).float(), inv)
    cos2d = torch.cat((tab.cos(), tab.cos()), -1).to(bf).contiguous().to(dev)
    sin2d = torch.cat((tab.sin(), -tab.sin()), -1).to(bf).contiguous().to(dev)
    for name, sk, v_e in [("mix_qkv_fwd", None, None), ("mix_qkv_fwd_skip", skip, None), ("mix_qkv_fwd_ve", None, ve)]:
        lm = lam if v_e is not None else None

        def ref_pre(sk=sk, v_e=v_e, lm=lm):
            r_, h_, rs_ = t.mix_norm_fwd[2](x, x0, sk, s)
            return (r_, h_, rs_, *t.lin8rope_fwd_pm[2](h_, wqb, wqs, cos2d, sin2d, v_e, lm))

        record(name, ref_pre, lambda sk=sk, v_e=v_e, lm=lm: t.mix_lin8rope_fwd_pm[2](x, x0, sk, s, wqb, wqs, cos2d, sin2d, v_e, lm),
               ["r", "h", "rstd_mix", "q", "k", "v", "rstd_qk"])
    result["all_bitwise"] = all(c["bitwise"] for c in result["cases"].values())
    Path(sys.argv[1]).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"all_bitwise": result["all_bitwise"]}))
    return 0 if result["all_bitwise"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
