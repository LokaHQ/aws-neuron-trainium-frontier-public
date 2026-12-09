#!/usr/bin/env python3
"""(149) CPU checks of patch149's train.py (never opens /dev/neuron*: TORCH_DEVICE_BACKEND_AUTOLOAD=0 and
NEURON_PLATFORM_TARGET_OVERRIDE=trn2 are required; NKI kernels run in nki.simulate). Exit 0 only if every check passes.
Usage: test_patch149.py [--main]   (--main also runs the tiny-CPU main() checks M1-M3, a few minutes)

S0  the patched source is patch149.render(run 148's 3f6ec9bd) and its generated kernels exist
T1  all switches unset: tiny CPU GPT (build_config(depth=4, n_embd=128), HOSTMEM_HEADS=()) loss, gradients, eval logits,
    state_dict, saved config bitwise equal to run 148's; also with every R149_* switch set to its off value
T2  fused head, switches unset: _HeadCE (head_ce_fwd and softcap_ce_bwd3 / softcap_ce_bwd3_ip in nki.simulate) loss, dz,
    dx, dw bitwise equal to run 148's
M*  MTP: schedule; masks and targets; fused term == the eager term == a hand loop; fused loss and dx / dw against a
    float64 autograd reference of CE(t1) + sum_j w_j m_j CE(t_1+j) on the softcapped bf16 logits (rel. error no worse than
    the plain head's own); dense dz + sparse delta == the float64 dlogits to bf16 rounding; repeated targets; w = 0 equals
    the plain head; K = 1; the eager path's gradient == autograd of the reference; refusals (OM head)
K*  softcap offset kernels in nki.simulate: *_sh(shift=0) == the originals bitwise; shift=b: head lse == float64
    logsumexp(C tanh((z + b) / C)), bwd dz == float64 dlogits to bf16 rounding, in-place variants == out-of-place, spdd
    dz == bwd3_sh's dz and dxn == dz_dense @ W
O*  offset in the model: scoring logits == C tanh((raw + b) / C); training head (_HeadCE, simulated *_sh kernels) loss ==
    scoring CE to bf16 rounding (and a training head without the offset does NOT agree); causal; batch independent; saved
    config carries softcap_shift only when nonzero and a reloaded model scores identically; n-gram capture uses the offset
N*  NUMA: subprocess imports with R149_NUMA_LOCAL=1: get_mempolicy == MPOL_LOCAL in the main thread, a new thread and a
    forked child; a 512 MiB re-touch loop takes no NUMA hinting faults; unset: default policy; failure path is a no-op
P*  pin: CPU device -> no pinned buffers (None, None); the R149_PIN value check
X*  prepare.py check on the patched train.py with run 148's inference.py; static warnings unchanged
M1 (--main)  main() tiny CPU: all-off per-step losses == run 148's main()
M2 (--main)  R149_SCREEN_STEPS=4 + R149_MTP=1 + R149_SOFTCAP_OFFSET=5 + R149_NUMA_LOCAL=1: screen exit after 4 updates, no
             final.pt, mtp lines with the plain CE, startup lines
M3 (--main)  small host memory (2 heads x 8192 rows): R149_PIN=1 with CPU stand-in "pinned" buffers (parity rows + staging)
             gives per-step losses bitwise equal to the unpinned run
"""
import os

for _k, _v in (("TORCH_DEVICE_BACKEND_AUTOLOAD", "0"), ("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")):
    if os.environ.get(_k) != _v:
        raise SystemExit(f"set {_k}={_v} (never on the device)")

import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

import ml_dtypes  # noqa: E402
import nki  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

torch.set_num_threads(4)
REPO = Path("/home/ubuntu/aws-neuron-trainium-frontier")
HERE = Path(__file__).resolve().parents[1]
SRC = HERE / "train.py"
BASE = REPO / "autoresearch/runs/148-best-147/train.py"
INF = REPO / "autoresearch/runs/148-best-147/inference.py"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
RESULTS = {}
CAP = 10.0


def check(name, ok, detail=""):
    RESULTS[name] = {"pass": bool(ok), "detail": str(detail)}
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)


def load(path, name, env=None):
    for k in [k for k in os.environ if k.startswith(("R119_", "R97_", "R147_", "R149_"))]:
        del os.environ[k]
    os.environ.update(env or {})
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        spec.loader.exec_module(m)
    finally:
        for k in (env or {}):
            os.environ.pop(k, None)
    return m


def bf(a):
    return np.asarray(a, dtype=np.float32).astype(ml_dtypes.bfloat16)


def t2np(t):
    return t.float().numpy().astype(ml_dtypes.bfloat16) if t.dtype == torch.bfloat16 else t.numpy()


def np2t(a):
    a = np.asarray(a)
    return torch.from_numpy(a.astype(np.float32)).to(torch.bfloat16) if a.dtype == ml_dtypes.bfloat16 else torch.from_numpy(a)


def sim_wrap(kernel, inplace_arg=None):
    """A {2: fn} stand-in for kernel[2] running nki.simulate on numpy copies; in-place kernels write back into the torch
    tensor at position `inplace_arg`."""
    sim = nki.simulate(kernel)

    def run(*args, **kw):
        nargs = [t2np(a.detach().contiguous()) if isinstance(a, torch.Tensor) else a for a in args]
        out = sim(*nargs, **kw)
        if inplace_arg is not None:
            args[inplace_arg].copy_(np2t(nargs[inplace_arg]))
        if isinstance(out, tuple):
            return tuple(np2t(o) for o in out)
        return np2t(out)
    return {2: run}


def install_sims(m):
    """Every head kernel of module m (and its *_sh variant when present) on nki.simulate; _compiled is eager."""
    m._compiled = lambda name, fn: fn
    for name, ip in (("head_ce_fwd", None), ("head_ce_fwd_into", 2), ("softcap_ce_bwd3", None), ("softcap_ce_bwd3_ip", 0),
                     ("head_ce_bwd_dx_spdd", None)):
        for suffix in ("", "_sh"):
            k = getattr(m, name + suffix, None)
            if k is not None and not isinstance(k, dict):
                setattr(m, name + suffix, sim_wrap(k, ip))


def tiny(m, depth=4, seq=None):
    m.HOSTMEM_HEADS = ()
    cfg = m.build_config(depth=depth, n_embd=128)
    if seq is not None:
        cfg.sequence_len = seq
    return cfg


# ----------------------------------------------------------------------------------------------------------- S0
def s0():
    import patch149
    base = BASE.read_text()
    check("S0 base is run 148 3f6ec9bd", hashlib.sha256(base.encode()).hexdigest() == patch149.BASE_SHA)
    out = patch149.render(base)
    src = SRC.read_text()
    check("S0 train.py == render(base)", out == src, hashlib.sha256(src.encode()).hexdigest())
    names = re.findall(r"def (\w+_sh)\(", src)
    check("S0 generated kernels", names == ["softcap_ce_bwd3_sh", "softcap_ce_bwd3_ip_sh", "head_ce_fwd_sh",
                                            "head_ce_fwd_into_sh", "head_ce_bwd_dx_spdd_sh"], names)


# ----------------------------------------------------------------------------------------------------------- T1
def model_outputs(m, cfg, seed=0):
    torch.manual_seed(seed)
    model = m.GPT(cfg)
    model.init_weights()
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        model.lm_head.weight.normal_(0, 0.3, generator=g)   # non-trivial logits (the init is std 0.001)
    x = torch.randint(0, 32768, (2, 64), generator=g)
    y = torch.randint(0, 32768, (2, 64), generator=g)
    loss = model(x, y)
    loss.backward()
    grads = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
    model.eval()
    with torch.no_grad():
        lg = model(x)
    sd = model.state_dict()
    return loss.detach(), grads, lg, sd, m._fp8h_config_dict(cfg)


def t1(a, b, b_off):
    oa = model_outputs(a, tiny(a, seq=64))
    for label, mb in (("unset", b), ("R149_*=off values", b_off)):
        ob = model_outputs(mb, tiny(mb, seq=64))
        same = (torch.equal(oa[0], ob[0]) and torch.equal(oa[1], ob[1]) and torch.equal(oa[2], ob[2])
                and list(oa[3]) == list(ob[3]) and all(torch.equal(oa[3][k], ob[3][k]) for k in oa[3]) and oa[4] == ob[4])
        check(f"T1 all off ({label}) == run 148 bitwise (loss, grads, eval logits, state_dict, saved config)", same,
              f"loss {float(oa[0]):.6f} vs {float(ob[0]):.6f}")
    check("T1 switch values off", b.SOFTCAP_SHIFT == 0.0 and not b.MTP149 and b.PIN149 == "0" and b._NUMA149 == "off"
          and b.XOLT_SCREEN_STEPS == 0 and "softcap_shift" not in b._fp8h_config_dict(tiny(b)))
    # one optimizer step (state after the update)
    states = []
    for m in (a, b):
        try:
            torch.manual_seed(0)
            model = m.GPT(tiny(m, seq=64))
            model.init_weights()
            opt = model.setup_optimizer()
            g = torch.Generator().manual_seed(4)
            x = torch.randint(0, 32768, (2, 64), generator=g)
            y = torch.randint(0, 32768, (2, 64), generator=g)
            model(x, y).backward()
            if hasattr(opt, "set_schedule"):
                opt.set_schedule(1.0, m.anvil_momentum(0, 0.0))
            opt.step()
            states.append({k: v.clone() for k, v in model.state_dict().items()})
        except Exception as exc:   # noqa: BLE001
            states.append(f"{type(exc).__name__}: {exc}")
    if isinstance(states[0], dict) and isinstance(states[1], dict):
        check("T1 one optimizer step: state_dict bitwise equal", all(torch.equal(states[0][k], states[1][k]) for k in states[0]))
    else:
        check("T1 one optimizer step (same outcome in both builds)", str(states[0]) == str(states[1]), str(states[0])[:200])


# ----------------------------------------------------------------------------------------------------------- T2
def head_inputs(N=2048, C=128, V=4096, seed=149, scale=0.7):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(2, N // 2, C, generator=g).to(torch.bfloat16)
    w = (torch.randn(V, C, generator=g) * scale).to(torch.bfloat16)
    t = torch.randint(0, V, (2, N // 2), generator=g).to(torch.int32)
    return x, w, t


def run_head(m, x0, w0, t0, inplace=False, spy=False):
    m.HBM_CE_INPLACE = inplace
    x = x0.clone().requires_grad_(True)
    w = w0.clone().requires_grad_(True)
    seen, orig = {}, {}
    if spy:
        for nm in ("_head_bwd", "_head_bwd_mtp"):
            f = getattr(m, nm, None)
            if f is None:
                continue
            orig[nm] = f

            def wrap(dz, *rest, _f=f, _nm=nm):
                seen[_nm] = dz.clone()
                return _f(dz, *rest)
            setattr(m, nm, wrap)
    try:
        loss = m._HeadCE.apply(x, w, t0)
        loss.backward()
    finally:
        for nm, f in orig.items():
            setattr(m, nm, f)
    return loss.detach(), x.grad, w.grad, seen


def t2(a, b):
    install_sims(a)
    install_sims(b)
    x0, w0, t0 = head_inputs()
    for inplace in (False, True):
        la, dxa, dwa, _ = run_head(a, x0, w0, t0, inplace)
        lb, dxb, dwb, _ = run_head(b, x0, w0, t0, inplace)
        check(f"T2 fused head off == run 148 bitwise (CE_INPLACE={inplace})",
              torch.equal(la, lb) and torch.equal(dxa, dxb) and torch.equal(dwa, dwb), f"loss {float(la):.6f}")
    a.HBM_CE_INPLACE = b.HBM_CE_INPLACE = False


# ----------------------------------------------------------------------------------------------------------- MTP
def dense_ref(m, x0, w0, t0, wts, shift=0.0):
    """float64 autograd of mean_n [CE(t1) + sum_j w_j m_j CE(t_{1+j})] on C tanh((z + b)/C), z the bf16 logits of the
    bf16 normed x and bf16 W (the kernels' operands): (loss, dlogits, xn [N, C] f64, dx f64, dw f64)."""
    B, T = t0.shape
    xf = x0.reshape(-1, x0.shape[-1]).double().requires_grad_(True)
    xn = F.rms_norm(xf, (xf.shape[-1],), eps=torch.finfo(torch.bfloat16).eps)
    xnb = xn.to(torch.bfloat16).double()
    xnb = xn + (xnb - xn).detach()          # bf16 operand values, straight-through gradient
    z = (xnb @ w0.double().t())
    zb = z + (z.to(torch.bfloat16).double() - z).detach()
    zb.retain_grad()
    s = CAP * torch.tanh((zb + shift) / CAP)
    lse = torch.logsumexp(s, 1)
    tt = t0.reshape(-1).long()
    loss = (lse - s.gather(1, tt[:, None]).squeeze(1)).mean()
    for j, wj in enumerate(wts, start=1):
        tj = torch.cat((t0[:, j:], t0[:, :j]), 1).reshape(-1).long()
        mj = torch.zeros(B, T, dtype=torch.float64)
        mj[:, :T - j] = 1
        loss = loss + (wj * mj.reshape(-1) * (lse - s.gather(1, tj[:, None]).squeeze(1))).mean()
    loss.backward()
    # dw = dz^T @ xn (the GEMM operand)
    dw = zb.grad.t() @ xnb.detach()
    return float(loss), zb.grad, xnb.detach(), xf.grad.reshape(x0.shape), dw


def rel(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm())


def ulp_frac(dz, ref, tol=1.0):
    r = ref.to(torch.bfloat16).double()
    ulp = r.abs().clamp_min(1e-30) * 2.0 ** -7
    err = (dz.double() - ref).abs()
    return float((err <= tol * ulp + 1e-12 + 1e-6 * ref.abs()).double().mean())


def mtp_tests(b):
    # schedule
    b.MTP149_W, b.MTP149_MID, b.MTP149_END, b.MTP149_LEVELS = (0.5, 0.25), 0.15, 0.35, 8
    ps = np.linspace(0, 1, 2001)
    ws = np.array([b.mtp149_weights(float(p)) for p in ps])
    w1, w2 = ws[:, 0], ws[:, 1]
    lin1 = np.clip(np.where(ps < 0.15, 1.0, (0.35 - ps) / 0.2), 0, 1) * 0.5
    lin2 = np.clip(1 - ps / 0.15, 0, 1) * 0.25
    check("M0 schedule: w1 = 0.5 to 0.15, linear to 0 at 0.35; w2 = 0.25 -> 0 at 0.15; snapped up to 8 levels",
          float(w1[0]) == 0.5 and float(w2[0]) == 0.25 and np.all(w1[ps >= 0.35] == 0) and np.all(w1[ps < 0.35] > 0)
          and np.all(w2[ps >= 0.15] == 0) and np.all(w2[ps < 0.15] > 0) and np.all(np.diff(w1) <= 0) and np.all(np.diff(w2) <= 0)
          and np.all(w1 >= lin1 - 1e-12) and np.all(w1 - lin1 <= 0.5 / 8 + 1e-12) and np.all(w2 >= lin2 - 1e-12)
          and np.all(w2 - lin2 <= 0.25 / 8 + 1e-12) and len(set(w1)) <= 9 and len(set(w2)) <= 9,
          f"distinct w1 {len(set(w1))}, w2 {len(set(w2))}; w(0.2)={b.mtp149_weights(0.2)} w(0.34)={b.mtp149_weights(0.34)}")
    # targets / masks
    t0 = torch.arange(2 * 8, dtype=torch.int32).reshape(2, 8)
    tk, mk = b._mtp_targets(t0, 2)
    check("M0 targets t_j[b, i] = y[b, i + j], masks 0 at the last j positions of each row",
          torch.equal(tk[0].reshape(2, 8)[:, :7], t0[:, 1:].long()) and torch.equal(tk[1].reshape(2, 8)[:, :6], t0[:, 2:].long())
          and torch.equal(mk[0].reshape(2, 8), torch.tensor([[1.] * 7 + [0.]] * 2))
          and torch.equal(mk[1].reshape(2, 8), torch.tensor([[1.] * 6 + [0.] * 2] * 2)))
    t_ign = t0.clone()
    t_ign[0, 3] = -1
    tk2, mk2 = b._mtp_targets(t_ign, 1)
    check("M0 ignored ids (-1) get weight 0 and a valid index", float(mk2[0, 2]) == 0 and int(tk2[0, 2]) == 0)

    x0, w0, t0 = head_inputs()
    # repeated tokens: a third of the rows repeat t1 at t2 and t3
    t0 = t0.clone()
    t0[0, 100:400] = 7
    t0[1, 0:50] = torch.arange(50) % 3
    install_sims(b)
    wts = (0.5, 0.25)
    b._MTP["w"] = torch.tensor(wts, dtype=torch.float32)
    for inplace in (False, True):
        lm, dxm, dwm, seen = run_head(b, x0, w0, t0, inplace, spy=True)
        ref_l, ref_dz, xnb, ref_dx, ref_dw = dense_ref(b, x0, w0, t0, wts)
        b._MTP["w"] = None
        lo, dxo, dwo, _ = run_head(b, x0, w0, t0, inplace)
        r0_l, r0_dz, _, r0_dx, r0_dw = dense_ref(b, x0, w0, t0, ())
        b._MTP["w"] = torch.tensor(wts, dtype=torch.float32)
        e_dx, e_dw, o_dx, o_dw = rel(dxm, ref_dx), rel(dwm, ref_dw), rel(dxo, r0_dx), rel(dwo, r0_dw)
        check(f"M1 fused MTP loss == float64 reference (CE_INPLACE={inplace})", abs(float(lm) - ref_l) < 2e-3 * max(1, ref_l),
              f"{float(lm):.6f} vs {ref_l:.6f} (plain {float(lo):.6f} vs {r0_l:.6f}; added {float(lm) - float(lo):.4f})")
        check(f"M1 fused MTP dx, dw vs float64 (no worse than 1.5x the plain head's own error) (CE_INPLACE={inplace})",
              e_dx <= 1.5 * o_dx + 1e-4 and e_dw <= 1.5 * o_dw + 1e-4,
              f"dx {e_dx:.2e} (plain {o_dx:.2e}), dw {e_dw:.2e} (plain {o_dw:.2e})")
        # dense + sparse == dlogits, on the kernels' own logits and lse (float64 from those)
        dz_dense = seen["_head_bwd_mtp"].double()
        b._MTP["w"] = None
        _, _, _, seen0 = run_head(b, x0, w0, t0, inplace, spy=True)
        b._MTP["w"] = torch.tensor(wts, dtype=torch.float32)
        dz_plain = seen0["_head_bwd"].double()
        tk_, mk_ = b._mtp_targets(t0, 2)
        n_ = dz_dense.shape[0]
        g = 1.0 / n_
        xn = b.norm(x0.reshape(-1, x0.shape[-1]))
        z, lse_k = b.head_ce_fwd[2](xn, w0.t().contiguous(), CAP)
        s = CAP * torch.tanh(z.double() / CAP)
        sp = 1 - (s / CAP) ** 2
        p = torch.exp(s - lse_k.double())
        rows = torch.arange(n_)
        onehot = torch.zeros_like(p)
        onehot[rows, t0.reshape(-1).long()] = 1
        ref_plain = g * (p - onehot) * sp
        wsum = (torch.tensor(wts, dtype=torch.float64).reshape(-1, 1) * mk_.double()).sum(0)
        ref_dense = g * ((1 + wsum).reshape(-1, 1) * p - onehot) * sp
        ref_full = ref_dense.clone()
        delta = -(g * torch.tensor(wts, dtype=torch.float64).reshape(-1, 1) * mk_.double())
        for j in range(2):
            ref_full.index_put_((rows, tk_[j]), delta[j] * sp[rows, tk_[j]], accumulate=True)
        zt = z.gather(1, tk_.t()).t().float()
        dl = -(g * torch.tensor(wts).reshape(-1, 1) * mk_) * (1 - torch.tanh(zt / CAP) ** 2)
        full = dz_dense.clone()
        for j in range(2):
            full.index_put_((rows, tk_[j]), dl[j].double(), accumulate=True)
        f_plain = ulp_frac(dz_plain, ref_plain, 1.0)
        f_dense = ulp_frac(dz_dense, ref_dense, 1.0)
        f_full = float(((full - ref_full).abs() <= (2.0 ** -7) * ref_dense.abs() + 1e-12).double().mean())
        check(f"M1 dense dz == g((1 + W) p - onehot(t1)) s' to bf16 rounding (as the plain kernel's own dz); dense + sparse"
              f" == the float64 MTP dlogits (CE_INPLACE={inplace})", f_dense >= f_plain - 0.005 and f_full >= f_dense - 0.005,
              f"within 1 ulp: dense {f_dense:.4f} (plain kernel {f_plain:.4f}), full {f_full:.4f}")
    # the fused term == the eager term == a hand loop
    b.HBM_CE_INPLACE = False
    xn = b.norm(x0.reshape(-1, x0.shape[-1])).to(torch.bfloat16)
    logits, lse = b.head_ce_fwd[2](xn, w0.t().contiguous(), CAP)
    w_t = torch.tensor(wts)
    term, zk, tk3, wm3 = b._mtp_fwd(logits, lse, t0, w_t)
    sc = CAP * torch.tanh(logits.float() / CAP)
    eager = b._mtp_eager(sc.view(2, -1, sc.shape[-1]), t0, w_t)
    hand = 0.0
    lsed = torch.logsumexp(sc.double(), 1)
    tt = t0.long()
    for bb in range(2):
        for i in range(t0.shape[1]):
            n = bb * t0.shape[1] + i
            for j, wj in enumerate(wts, start=1):
                if i + j < t0.shape[1]:
                    hand += wj * float(lsed[n] - sc[n, tt[bb, i + j]].double())
    hand /= t0.numel()
    check("M2 fused term == eager term == hand loop over valid positions",
          abs(float(term) - hand) < 2e-4 * max(1, abs(hand)) and abs(float(eager) - hand) < 2e-5 * max(1, abs(hand)),
          f"fused {float(term):.6f} (kernel lse) eager {float(eager):.6f} hand {hand:.6f}")
    check("M2 wm zero exactly at the last j positions", float(wm3[0].view(2, -1)[:, -1].abs().sum()) == 0
          and float(wm3[1].view(2, -1)[:, -2:].abs().sum()) == 0 and bool((wm3[0].view(2, -1)[:, :-1] == 0.5).all())
          and bool((wm3[1].view(2, -1)[:, :-2] == 0.25).all()))
    # w = 0 equals the plain head
    for inplace in (False, True):
        b._MTP["w"] = torch.zeros(2)
        lz, dxz, dwz, _ = run_head(b, x0, w0, t0, inplace)
        b._MTP["w"] = None
        lo, dxo, dwo, _ = run_head(b, x0, w0, t0, inplace)
        check(f"M3 w = 0 equals the plain head (loss, dx, dw) (CE_INPLACE={inplace})",
              torch.equal(lz, lo) and torch.equal(dxz, dxo) and torch.equal(dwz, dwo))
    # K = 1
    b._MTP["w"] = torch.tensor([0.5])
    l1, dx1, dw1, _ = run_head(b, x0, w0, t0, True)
    r1 = dense_ref(b, x0, w0, t0, (0.5,))
    check("M4 K = 1 (next-but-one only) vs float64", abs(float(l1) - r1[0]) < 2e-3 * max(1, r1[0]) and rel(dx1, r1[3]) < 2e-2
          and rel(dw1, r1[4]) < 2e-2, f"loss {float(l1):.5f} vs {r1[0]:.5f}, dx {rel(dx1, r1[3]):.2e}, dw {rel(dw1, r1[4]):.2e}")
    # the stashed plain CE is the plain head's loss
    b._MTP["w"] = torch.tensor(wts)
    run_head(b, x0, w0, t0, True)
    b._MTP["w"] = None
    lo, _, _, _ = run_head(b, x0, w0, t0, True)
    b._MTP["w"] = torch.tensor(wts)
    run_head(b, x0, w0, t0, True)
    check("M5 stashed plain CE == the plain head's loss", torch.equal(b._MTP["ce"], lo))
    # no-grad forwards (evaluation) never add the term
    with torch.no_grad():
        ln = b._HeadCE.apply(x0, w0, t0)
    check("M5 no-grad forward has no MTP term", torch.equal(ln, lo))
    # the OM head refuses
    try:
        om = torch.zeros(2, x0.shape[1], 16, dtype=torch.bfloat16, requires_grad=True)
        b._HeadCEOM.apply(x0.clone().requires_grad_(True), w0, t0, om, torch.zeros(w0.shape[0], 16, dtype=torch.bfloat16))
        check("M6 OM head refuses MTP", False)
    except RuntimeError as exc:
        check("M6 OM head refuses MTP", "R149_MTP" in str(exc))
    # eager path: the CPU model with MTP equals autograd of CE + term on its own logits
    cfg = tiny(b, seq=64)
    torch.manual_seed(0)
    model = b.GPT(cfg)
    model.init_weights()
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        model.lm_head.weight.normal_(0, 0.3, generator=g)
    x = torch.randint(0, 32768, (2, 64), generator=g)
    y = torch.randint(0, 32768, (2, 64), generator=g)
    b._MTP["w"] = torch.tensor(wts)
    lmtp = model(x, y)
    b._MTP["w"] = None
    with torch.no_grad():
        lg = model(x).float()
    ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))
    tm = 0.0
    lsd = torch.logsumexp(lg.double(), -1)
    for j, wj in enumerate(wts, start=1):
        tm += wj * float((lsd[:, :-j] - lg.double()[:, :-j].gather(-1, y[:, j:, None]).squeeze(-1)).sum()) / y.numel()
    check("M7 eager (CPU) path loss == CE + sum_j w_j mean(m_j CE_j)", abs(float(lmtp) - (float(ce) + tm)) < 1e-4,
          f"{float(lmtp):.6f} vs {float(ce) + tm:.6f}")
    b._MTP["w"] = None
    b.HBM_CE_INPLACE = False


# ----------------------------------------------------------------------------------------------------------- kernels
def kernel_tests(b):
    rng = np.random.default_rng(7)
    N, C, V, b_ = 2048, 128, 4096, 5.0
    xn = bf(rng.normal(0, 1, (N, C)))
    wT = bf(rng.normal(0, 0.7, (C, V)))
    f0 = nki.simulate(b.head_ce_fwd)
    fs = nki.simulate(b.head_ce_fwd_sh)
    lg0, lse0 = f0(xn, wT, CAP)
    lgs0, lses0 = fs(xn, wT, CAP, shift=0.0)
    check("K1 head_ce_fwd_sh(shift=0) == head_ce_fwd bitwise", np.array_equal(np.asarray(lg0, np.float32), np.asarray(lgs0, np.float32))
          and np.array_equal(lse0, lses0))
    lgs, lses = fs(xn, wT, CAP, shift=b_)
    z = xn.astype(np.float64) @ wT.astype(np.float64)
    s = CAP * np.tanh((z + b_) / CAP)
    ref = (np.log(np.exp(s - s.max(1, keepdims=True)).sum(1)) + s.max(1)).reshape(-1, 1)
    err = float(np.abs(lses - ref).max())
    err0 = float(np.abs(lse0 - (lambda s0: np.log(np.exp(s0 - s0.max(1, keepdims=True)).sum(1)) + s0.max(1))(CAP * np.tanh(z / CAP)).reshape(-1, 1)).max())
    check("K1 head_ce_fwd_sh(shift=5): raw logits unchanged, lse == float64 logsumexp(C tanh((z + 5)/C))",
          np.array_equal(np.asarray(lgs, np.float32), np.asarray(lg0, np.float32)) and err < max(1e-4, 3 * err0),
          f"max |lse err| {err:.2e} (shift 0 kernel's own {err0:.2e})")
    fi = nki.simulate(b.head_ce_fwd_into_sh)
    buf = np.zeros((N, V), dtype=ml_dtypes.bfloat16)
    lse_i = fi(xn, wT, buf, CAP, shift=b_)
    check("K1 head_ce_fwd_into_sh == head_ce_fwd_sh (logits written into the buffer, same lse)",
          np.array_equal(np.asarray(buf, np.float32), np.asarray(lgs, np.float32)) and np.array_equal(lse_i, lses))
    # backward kernels on the bf16 logits
    logits = np.asarray(lgs)
    t = rng.integers(0, V, N).astype(np.int32)
    t[:64] = t[64:128]
    g = np.array([1.0 / N], np.float32)
    zb = torch.from_numpy(logits.astype(np.float64)).requires_grad_(True)
    sb = CAP * torch.tanh((zb + b_) / CAP)
    lse_b = torch.logsumexp(sb, 1, keepdim=True)
    (lse_b.squeeze(1) - sb.gather(1, torch.from_numpy(t).long()[:, None]).squeeze(1)).mean().backward()
    ref_dz = zb.grad
    lse32 = lse_b.detach().float().numpy()
    d0 = nki.simulate(b.softcap_ce_bwd3)(logits, t, lse32, g, CAP, chunk=2048)
    d0s = nki.simulate(b.softcap_ce_bwd3_sh)(logits, t, lse32, g, CAP, shift=0.0, chunk=2048)
    check("K2 softcap_ce_bwd3_sh(shift=0) == softcap_ce_bwd3 bitwise", np.array_equal(np.asarray(d0, np.float32), np.asarray(d0s, np.float32)))
    ds = nki.simulate(b.softcap_ce_bwd3_sh)(logits, t, lse32, g, CAP, shift=b_, chunk=2048)
    frac = ulp_frac(torch.from_numpy(np.asarray(ds, np.float32)), ref_dz, 1.0)
    frac0 = ulp_frac(torch.from_numpy(np.asarray(d0, np.float32)), ref_dz, 1.0)
    check("K2 softcap_ce_bwd3_sh(shift=5) dz == float64 dlogits of the offset cap to bf16 rounding (the unshifted kernel not)",
          frac >= 0.97 and frac0 < 0.9, f"within 1 ulp: {frac:.4f} (unshifted kernel {frac0:.4f})")
    ip = logits.copy()
    nki.simulate(b.softcap_ce_bwd3_ip_sh)(ip, t, lse32, g, CAP, shift=b_, chunk=2048)
    ip0 = logits.copy()
    nki.simulate(b.softcap_ce_bwd3_ip_sh)(ip0, t, lse32, g, CAP, shift=0.0, chunk=2048)
    ipo = logits.copy()
    nki.simulate(b.softcap_ce_bwd3_ip)(ipo, t, lse32, g, CAP, chunk=2048)
    check("K2 softcap_ce_bwd3_ip_sh == softcap_ce_bwd3_sh (in place), shift=0 == softcap_ce_bwd3_ip bitwise",
          np.array_equal(np.asarray(ip, np.float32), np.asarray(ds, np.float32)) and np.array_equal(np.asarray(ip0, np.float32), np.asarray(ipo, np.float32)))
    # spdd
    w = np.ascontiguousarray(wT.T)
    sp = nki.simulate(b.head_ce_bwd_dx_spdd)
    sps = nki.simulate(b.head_ce_bwd_dx_spdd_sh)
    o0 = sp(logits, t, lse32, g, w, CAP, tb=8, vb=1024, inplace=False)
    o0s = sps(logits, t, lse32, g, w, CAP, shift=0.0, tb=8, vb=1024, inplace=False)
    check("K3 head_ce_bwd_dx_spdd_sh(shift=0) == head_ce_bwd_dx_spdd bitwise",
          all(np.array_equal(np.asarray(p, np.float32), np.asarray(q, np.float32)) for p, q in zip(o0, o0s)))
    dzs, dxn, delta = sps(logits, t, lse32, g, w, CAP, shift=b_, tb=8, vb=1024, inplace=False)
    dz_np = np.asarray(dzs, np.float32)
    dense = dz_np.copy()
    dense[np.arange(N), t] -= np.asarray(delta, np.float32).reshape(-1)
    dxn_ref = dense.astype(np.float64) @ w.astype(np.float64)
    e = float(np.abs(np.asarray(dxn) - dxn_ref).max() / np.abs(dxn_ref).max())
    check("K3 spdd_sh(shift=5): dz == softcap_ce_bwd3_sh's dz bitwise; dxn == dz_dense @ W",
          np.array_equal(dz_np, np.asarray(ds, np.float32)) and e < 1e-2, f"dxn max rel err {e:.2e}")


# ----------------------------------------------------------------------------------------------------------- offset model
def offset_tests(bo, b0):
    cfg = tiny(bo, depth=2)
    check("O0 build_config carries the offset; saved config has it; off build's does not",
          cfg.softcap_shift == 5.0 and bo._fp8h_config_dict(cfg).get("softcap_shift") == 5.0
          and "softcap_shift" not in b0._fp8h_config_dict(tiny(b0, depth=2)))
    torch.manual_seed(0)
    model = bo.GPT(cfg)
    model.init_weights()
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        model.lm_head.weight.normal_(0, 0.5, generator=g)
    model.eval()
    x = torch.randint(0, 32768, (2, 1024), generator=g)
    y = torch.randint(0, 32768, (2, 1024), generator=g)
    cap_in = []
    hk = model.lm_head.register_forward_pre_hook(lambda mod, inp: cap_in.append(inp[0].detach()))
    with torch.no_grad():
        lg = model(x).float()
    hk.remove()
    xn = cap_in[0]
    raw = F.linear(xn, model.lm_head.weight.to(xn.dtype)).float()
    if model.needs_vocab_slice:
        raw = raw[..., :cfg.vocab_size]
    check("O1 scoring logits == C tanh((raw + 5) / C)", torch.allclose(lg, CAP * torch.tanh((raw + 5.0) / CAP), atol=1e-5, rtol=0),
          f"max err {float((lg - CAP * torch.tanh((raw + 5.0) / CAP)).abs().max()):.2e}")
    score_ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))
    # the training head on the same hidden state (bf16 operands, simulated *_sh kernels)
    install_sims(bo)
    bo.HBM_CE_INPLACE = True
    W = model.lm_head.weight.detach()[:cfg.vocab_size].to(torch.bfloat16)
    xb = xn.to(torch.bfloat16)
    lt, dx, dw, _ = run_head(bo, xb, W, y.to(torch.int32), True)
    d = abs(float(lt) - float(score_ce))
    bo.SOFTCAP_SHIFT = 0.0
    lt0, _, _, _ = run_head(bo, xb, W, y.to(torch.int32), True)
    bo.SOFTCAP_SHIFT = 5.0
    d0 = abs(float(lt0) - float(score_ce))
    check("O2 training head (offset kernels) loss == scoring CE to bf16 rounding; an unshifted head does not agree",
          d < 5e-3 and d0 > 20 * d, f"train {float(lt):.5f} score {float(score_ce):.5f} (|d| {d:.1e}); unshifted head "
          f"{float(lt0):.5f} (|d| {d0:.1e})")
    # training eager loss (CPU) == scoring CE (the same path)
    model.train()
    le = model(x, y)
    check("O2 CPU training loss == scoring CE", abs(float(le) - float(score_ce)) < 1e-5, f"{float(le):.6f}")
    model.eval()
    # gradient of the offset training head vs float64
    xs, ws_, ts = head_inputs(scale=0.7)
    ref = dense_ref(bo, xs, ws_, ts, (), shift=5.0)
    l5, dx5, dw5, _ = run_head(bo, xs, ws_, ts, True)
    bo.SOFTCAP_SHIFT = 0.0
    ref0 = dense_ref(bo, xs, ws_, ts, (), shift=0.0)
    l0_, dx0_, dw0_, _ = run_head(bo, xs, ws_, ts, True)
    bo.SOFTCAP_SHIFT = 5.0
    check("O3 offset training head loss / dx / dw vs float64 of the offset loss (as accurate as the plain head vs its own)",
          abs(float(l5) - ref[0]) < 2e-3 * max(1, ref[0]) and rel(dx5, ref[3]) <= 1.5 * rel(dx0_, ref0[3]) + 1e-4
          and rel(dw5, ref[4]) <= 1.5 * rel(dw0_, ref0[4]) + 1e-4,
          f"loss {float(l5):.5f}/{ref[0]:.5f}; dx {rel(dx5, ref[3]):.2e} (plain {rel(dx0_, ref0[3]):.2e}); dw "
          f"{rel(dw5, ref[4]):.2e} (plain {rel(dw0_, ref0[4]):.2e})")
    # MTP + offset together
    bo._MTP["w"] = torch.tensor([0.5, 0.25])
    lmo, dxmo, dwmo, _ = run_head(bo, xs, ws_, ts, True)
    refm = dense_ref(bo, xs, ws_, ts, (0.5, 0.25), shift=5.0)
    bo._MTP["w"] = None
    check("O3 MTP + offset vs float64", abs(float(lmo) - refm[0]) < 2e-3 * max(1, refm[0]) and rel(dxmo, refm[3]) < 2e-2
          and rel(dwmo, refm[4]) < 2e-2, f"loss {float(lmo):.5f}/{refm[0]:.5f} dx {rel(dxmo, refm[3]):.2e} dw {rel(dwmo, refm[4]):.2e}")
    # causality / batch independence (seq 64)
    cfg64 = tiny(bo, depth=2, seq=64)
    torch.manual_seed(0)
    m64 = bo.GPT(cfg64)
    m64.init_weights()
    with torch.no_grad():
        m64.lm_head.weight.normal_(0, 0.5, generator=g)
    m64.eval()
    xx = torch.randint(0, 32768, (4, 64), generator=g)
    with torch.no_grad():
        full = m64(xx)
        x2 = xx.clone()
        x2[:, 40:] = torch.randint(0, 32768, (4, 24), generator=g)
        pert = m64(x2)
        single = torch.cat([m64(xx[i:i + 1]) for i in range(4)])
    check("O4 offset scoring causal (prefix unchanged when later tokens change)", torch.equal(full[:, :40], pert[:, :40]))
    check("O4 offset scoring batch independent", torch.allclose(full, single, atol=1e-6, rtol=0),
          f"max {float((full - single).abs().max()):.1e}")
    # saved config round trip -> identical scoring
    cd = bo._fp8h_config_dict(cfg64)
    m2 = b0.GPT(b0.GPTConfig(**cd))   # the scoring process: R149_SOFTCAP_OFFSET unset there, config carries b
    m2.load_state_dict(m64.state_dict(), strict=True)
    m2.eval()
    with torch.no_grad():
        again = m2(xx)
    check("O5 reload from the saved config (scoring env without the switch) scores identically", torch.equal(again, full))
    # n-gram capture uses the offset
    raw_l = torch.randn(256, 512) * 8
    tg = torch.randint(0, 512, (256,))
    lse = torch.logsumexp(CAP * torch.tanh((raw_l + 5) / CAP), 1)
    a2 = bo._head_tok_nll2(raw_l, lse, tg)
    ref_nll = F.cross_entropy(CAP * torch.tanh((raw_l + 5) / CAP), tg, reduction="none")
    a1 = bo._head_tok_nll(raw_l, lse, tg)
    check("O6 n-gram captures (v1, v2) use the offset cap", float((a2[0] - ref_nll).abs().max()) < 1e-4
          and float((a1 - ref_nll).abs().max()) < 1e-4)
    # refusals
    try:
        bo._XOLT_TRAIN = object()
        m64.train()
        m64(xx, xx)
        ok = False
    except RuntimeError as exc:
        ok = "R149_SOFTCAP_OFFSET" in str(exc)
    finally:
        bo._XOLT_TRAIN = None
    check("O7 offset refuses the XOLT/GCM training heads", ok)
    bo.HBM_CE_INPLACE = False


# ----------------------------------------------------------------------------------------------------------- NUMA
NUMA_CHILD = r'''
import ctypes, importlib.util, json, mmap, os, sys, threading, time
spec = importlib.util.spec_from_file_location("t149n", sys.argv[1])
m = importlib.util.module_from_spec(spec); sys.modules["t149n"] = m; spec.loader.exec_module(m)
libc = ctypes.CDLL(None, use_errno=True)
def policy():
    mode = ctypes.c_int(-1)
    rc = libc.syscall(239, ctypes.byref(mode), None, ctypes.c_ulong(0), None, ctypes.c_ulong(0))   # get_mempolicy
    return mode.value if rc == 0 else f"err {ctypes.get_errno()}"
out = {"status": m._NUMA149, "main": policy()}
r = {}
th = threading.Thread(target=lambda: r.setdefault("t", policy())); th.start(); th.join()
out["thread"] = r["t"]
rd, wr = os.pipe()
pid = os.fork()
if pid == 0:
    os.write(wr, str(policy()).encode()); os._exit(0)
os.waitpid(pid, 0); out["fork"] = os.read(rd, 64).decode()
out["fail_path"] = m._r149_numa_local(nr=-1)
if len(sys.argv) > 2:
    n = 512 << 20
    buf = mmap.mmap(-1, n, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    for off in range(0, n, 4096):
        buf[off] = 1
    f0 = int(open("/proc/self/stat").read().rsplit(")", 1)[1].split()[7]); t0 = time.time(); k = 0
    while time.time() - t0 < float(sys.argv[2]):
        for off in range(0, n, 4096 * 16):
            buf[off] = k & 0xFF
        k += 1; time.sleep(0.2)
    out["faults"] = int(open("/proc/self/stat").read().rsplit(")", 1)[1].split()[7]) - f0
print("NUMA", json.dumps(out))
'''


def numa_tests():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "numa_child.py"
        p.write_text(NUMA_CHILD)
        base_env = {k: v for k, v in os.environ.items() if not k.startswith("R149_")}
        base_env["PYTHONPATH"] = str(REPO) + ":" + base_env.get("PYTHONPATH", "")
        res = {}
        for label, extra in (("on", {"R149_NUMA_LOCAL": "1"}), ("off", {})):
            o = subprocess.run([sys.executable, str(p), str(SRC), "20"], env=dict(base_env, **extra), capture_output=True,
                               text=True, timeout=600)
            line = [ln for ln in o.stdout.splitlines() if ln.startswith("NUMA ")]
            res[label] = json.loads(line[0][5:]) if line else {"error": o.stderr[-1500:]}
            print(label, res[label], flush=True)
    on, off = res["on"], res["off"]
    check("N1 R149_NUMA_LOCAL=1: MPOL_LOCAL (4) in the main thread, a new thread and a forked child",
          on.get("status") == "MPOL_LOCAL set" and on.get("main") == 4 and on.get("thread") == 4 and on.get("fork") == "4", on)
    check("N1 unset: default policy (0), status off", off.get("status") == "off" and off.get("main") == 0 and off.get("fork") == "0", off)
    check("N2 failure path is a no-op status (bad syscall number)", str(on.get("fail_path", "")).startswith("failed (errno"),
          on.get("fail_path"))
    check("N3 re-touching 512 MiB for 20 s: no NUMA hinting faults with MPOL_LOCAL (<= 50 minor faults of any kind)",
          isinstance(on.get("faults"), int) and on["faults"] <= 50, f"on {on.get('faults')} faults, off {off.get('faults')}")
    return res


# ----------------------------------------------------------------------------------------------------------- pin, prepare
def pin_tests(b):
    check("P1 CPU device: no pinned buffers", b._pin149_buffers(16, 8, torch.device("cpu")) == (None, None))
    try:
        load(SRC, "t149_badpin", {"R149_PIN": "2"})
        check("P2 R149_PIN value check", False)
    except ValueError as exc:
        check("P2 R149_PIN value check", "R149_PIN" in str(exc))
    m = load(SRC, "t149_nrtpin", {"R149_PIN": "nrt"})
    check("P3 R149_PIN=nrt sets TORCH_NEURONX_USE_PINNED_MALLOC=1 before torch", m.PIN149 == "nrt"
          and os.environ.get("TORCH_NEURONX_USE_PINNED_MALLOC") == "1")
    os.environ.pop("TORCH_NEURONX_USE_PINNED_MALLOC", None)


def prepare_tests():
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO}/autoresearch/runs/00-baseline/out/probe/probe-600-01/runtime-deps:{REPO}"
    o = subprocess.run([sys.executable, str(REPO / "prepare.py"), "check", "--train-py", str(SRC), "--inference-py", str(INF),
                        "--launch-command", "NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py"],
                       env=env, capture_output=True, text=True, cwd=str(REPO), timeout=600)
    check("X1 prepare.py check passes (patched train.py, run 148 inference.py, launch command)",
          o.returncode == 0 and "check passed" in o.stdout, (o.stdout + o.stderr)[-400:])
    import prepare
    wa = [w.split(": ", 1)[-1] for w in prepare._python_submission_warnings(BASE)]
    wb = [w.split(": ", 1)[-1] for w in prepare._python_submission_warnings(SRC)]
    check("X2 static submission warnings equal run 148's", wa == wb, f"{wb}")


# ----------------------------------------------------------------------------------------------------------- main()
RUNNER = r'''
import importlib.util, os, sys, torch
src, out, steps = os.environ["XB_SRC"], sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location("trainmod", src)
m = importlib.util.module_from_spec(spec); sys.modules["trainmod"] = m; spec.loader.exec_module(m)
orig = m.build_config
m.build_config = lambda depth=None, n_embd=None: orig(depth=int(os.environ.get("XB_DEPTH", "2")), n_embd=128)
if os.environ.get("XB_HOSTMEM") == "1":   # 2 small hashed heads (bigram, trigram) of 8192 rows
    m.HOSTMEM_HEADS = m.HOSTMEM_HEADS[:2]; m.HOSTMEM_ROWS = 8192; m.HOSTMEM_PRIME = 8179
else:
    m.HOSTMEM_HEADS = ()
if os.environ.get("XB_HOSTMEM") == "1":   # the host tables after the last update, before close (pin vs unpinned)
    import hashlib
    _drain = m.HostMemory.drain
    def _drain_and_hash(self):
        _drain(self)
        h, nz = hashlib.sha256(), 0
        for t in (self._state, self._shadow, self._mirror, self._wq, self._ws):   # every table tensor of this mode
            if t is not None:
                f = t.contiguous().view(-1).view(torch.uint8)
                h.update(f.numpy().tobytes())
                nz += int((f != 0).sum())
        print(f"HMSTATE {h.hexdigest()} nonzero {nz} pinned {self._stage is not None}", flush=True)
    m.HostMemory.drain = _drain_and_hash
    _init = m.GPT.init_weights
    def _init_gain(self):   # zero-initialised gains give the rows no gradient: start them at 0.5 so the tables train
        _init(self)
        with torch.no_grad():
            for blk in self.transformer.h:
                if blk.attn.mem_gain is not None:
                    blk.attn.mem_gain.fill_(0.5)
    m.GPT.init_weights = _init_gain
if os.environ.get("XB_PIN") == "1":   # CPU stand-ins for the pinned buffers (the parity / staging logic is the same)
    m.PIN149 = "1"
    m._pin149_buffers = lambda e_, d_, device: ([torch.zeros((e_, d_), dtype=torch.bfloat16) for _ in range(2)],
                                                [torch.zeros((e_, d_), dtype=torch.bfloat16) for _ in range(m.HOSTMEM_SLOTS)])
sys.argv = ["train.py", "--device-type", "cpu", "--expected-world-size", "1", "--device-batch-size", "2",
            "--global-batch-tokens", str(2 * m.SEQ_LEN), "--num-steps", steps, "--max-train-seconds", "3000", "--out-dir", out]
m.main()
'''


def run_main(src, out, env, steps, scr):
    os.makedirs(out, exist_ok=True)
    rp = os.path.join(scr, "runner.py")
    open(rp, "w").write(RUNNER)
    e = {k: v for k, v in os.environ.items() if not k.startswith(("R119_", "R97_", "R147_", "R149_"))}
    e.update(env)
    e["PYTHONPATH"] = str(REPO) + ":" + e.get("PYTHONPATH", "")
    e["XB_SRC"] = str(src)
    e["HOSTMEM_SHM_ROOT"] = scr
    t0 = time.time()
    p = subprocess.run([sys.executable, rp, out, str(steps)], env=e, capture_output=True, text=True, cwd=str(REPO), timeout=3000)
    log = p.stdout + p.stderr
    open(os.path.join(out, "stdout.log"), "w").write(log)
    losses = {int(a): b for a, b in re.findall(r"^step (\d+) \| loss ([\d.]+)", log, re.M)}
    return p.returncode, losses, log, time.time() - t0


def main_tests():
    scr = tempfile.mkdtemp(prefix="149-main-", dir="/dev/shm")
    rc_a, la, loga, ta = run_main(BASE, f"{scr}/base", {}, 21, scr)
    rc_b, lb, logb, tb = run_main(SRC, f"{scr}/off", {}, 21, scr)
    # a 21-update run never reaches the late EMA window (progress 0.9): both builds refuse the unaveraged result after the
    # loop, identically; the loop's losses are what is compared
    # (a teardown abort "terminate called without an active exception", rc -6, was seen once after that refusal in the
    # base build: a daemon-thread race at interpreter exit, not part of the compared loop)
    ema = "RuntimeError: No tail EMA samples; refuse an unaveraged result"
    same_end = (rc_a == rc_b == 0) or (rc_a in (1, -6) and rc_b in (1, -6) and ema in loga and ema in logb)
    check("M1 main() all off: per-step losses == run 148's (21 updates; same post-loop outcome)",
          same_end and la == lb and len(la) >= 7, f"rc {rc_a}/{rc_b}, {len(la)} logged steps, {ta:.0f}+{tb:.0f} s; {la}"
          + ("" if same_end else (loga[-800:] + logb[-800:])))
    rc, l2, log2, t2_ = run_main(SRC, f"{scr}/screen", {"R149_SCREEN_STEPS": "4", "R149_MTP": "1", "R149_SOFTCAP_OFFSET": "5",
                                                       "R149_NUMA_LOCAL": "1"}, 100, scr)
    mtp_lines = re.findall(r"^mtp step (\d+) \| ce ([\d.]+) \| w (\S+)", log2, re.M)
    check("M2 R149_SCREEN_STEPS=4 + MTP + offset + NUMA: screen exit after 4 updates, no final.pt, mtp / startup lines",
          rc == 0 and "stopped after 4 updates" in log2 and not list(Path(f"{scr}/screen").rglob("final.pt"))
          and len(mtp_lines) == 4 and all(w == "0.5,0.25" for _, _, w in mtp_lines) and "(149) mtp: weights" in log2
          and "(149) softcap offset" in log2 and "(149) numa: MPOL_LOCAL set" in log2
          and all(float(c) < float(l2[int(s)]) for s, c, _ in mtp_lines),
          f"rc {rc}, {t2_:.0f} s, mtp {mtp_lines}, loss {l2}" + ("" if rc == 0 else log2[-1500:]))
    # depth 5: the memory gates sit on blocks 3..n-1 (none at depth 2); gains start at 0.5 so the tables train
    hm = {"XB_HOSTMEM": "1", "R149_SCREEN_STEPS": "12", "XB_DEPTH": "5"}
    _, l_nohm, _, _ = run_main(SRC, f"{scr}/nohm5", {"R149_SCREEN_STEPS": "12", "XB_DEPTH": "5"}, 100, scr)
    rc_u, lu, logu, tu = run_main(SRC, f"{scr}/hm", hm, 100, scr)
    rc_p, lp, logp, tp = run_main(SRC, f"{scr}/hmpin", dict(hm, XB_PIN="1"), 100, scr)
    su = re.findall(r"^HMSTATE (\w+) nonzero (\d+) pinned (\w+)", logu, re.M)
    sp_ = re.findall(r"^HMSTATE (\w+) nonzero (\d+) pinned (\w+)", logp, re.M)
    check("M3 host memory (2 heads x 8192 rows, 12 updates) with R149_PIN parity rows + staging (CPU stand-ins): per-step "
          "losses and the trained host tables bitwise == unpinned",
          rc_u == 0 and rc_p == 0 and lu == lp and len(lu) >= 6 and "pinned hostmem buffers" in logp and len(su) == 1
          and len(sp_) == 1 and su[0][0] == sp_[0][0] and int(su[0][1]) > 0 and su[0][2] == "False" and sp_[0][2] == "True"
          and lu != l_nohm,
          f"rc {rc_u}/{rc_p}, {tu:.0f}+{tp:.0f} s, {lu} vs {lp} (no host memory {l_nohm}); tables {su} vs {sp_}"
          + ("" if rc_u == 0 and rc_p == 0 else (logu[-1200:] + logp[-1200:])))
    subprocess.run(["rm", "-rf", scr])


def main():
    t0 = time.time()
    a = load(BASE, "t148")
    b = load(SRC, "t149_off")
    b_off = load(SRC, "t149_offvals", {"R149_MTP": "0", "R149_SOFTCAP_OFFSET": "0", "R149_PIN": "0",
                                      "R149_NUMA_LOCAL": "0", "R149_SCREEN_STEPS": "0"})
    for f, args in ((s0, ()), (t1, (a, b, b_off)), (t2, (a, b)), (mtp_tests, (b,)), (kernel_tests, (load(SRC, "t149_k"),)),
                    (offset_tests, (load(SRC, "t149_sh5", {"R149_SOFTCAP_OFFSET": "5"}), load(SRC, "t149_off2"))),
                    (numa_tests, ()), (pin_tests, (b,)), (prepare_tests, ())) + (((main_tests, ()),) if "--main" in sys.argv else ()):
        try:
            print(f"--- {f.__name__} ({time.time() - t0:.0f} s)", flush=True)
            f(*args)
        except Exception:   # noqa: BLE001
            traceback.print_exc()
            check(f"{f.__name__} raised", False)
    fails = [k for k, v in RESULTS.items() if not v["pass"]]
    out = HERE / "logs" / ("test_patch149" + ("_main" if "--main" in sys.argv else "") + ".json")
    out.write_text(json.dumps({"source_sha256": hashlib.sha256(SRC.read_bytes()).hexdigest(), "seconds": time.time() - t0,
                               "results": RESULTS, "failed": fails}, indent=1))
    print("ALL PASS" if not fails else f"FAILED: {fails}", flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
