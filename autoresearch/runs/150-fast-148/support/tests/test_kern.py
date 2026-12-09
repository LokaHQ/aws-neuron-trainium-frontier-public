#!/usr/bin/env python3
"""(150 speed3) CPU checks of patch_kern.py (R150_KATTN_FWD / R150_KATTN_BWD). Never on the device:
needs TORCH_DEVICE_BACKEND_AUTOLOAD=0 NEURON_PLATFORM_TARGET_OVERRIDE=trn2 and PYTHONPATH with the repo root.

K0  patch_kern.py applied to speed/train_150s_fm3.py reproduces speed/train_150s_k1.py exactly (each anchor once)
K1  main() tiny CPU (depth 2, width 128, 21 updates), switches unset: per-step losses == train_150s_fm3.py's
K2  same with R150_KATTN_FWD=12 and k1.env's R150_KATTN_BWD / R150_KMLP_BWD / R150_KMLP_FWD (CPU never runs NKI:
    inert) == train_150s_fm3.py's
K3  a bad mask (R150_KATTN_BWD=128) refuses at import
K5  NKI simulator (M=512 tokens, C=1536, H=4608): mlp8_bwd_lean_k150 == mlp8_bwd_lean (dx, dh) and mlp8_fwd_k150 ==
    mlp8_fwd (y, r), bitwise
K6  NKI simulator: lin8_bwd_v_k150 == lin8_bwd_v (M=512, N=4608, K=1536); softcap_ce_bwd3_ip_k150 ==
    softcap_ce_bwd3_ip and softcap_ce_bwd3_ip_k150(shift=5) == softcap_ce_bwd3_ip_sh (shift 5) in place (N=256, V=32768)
K4  NKI simulator (BH=2, S=1024, D=128, normed q/k): fa_attn_fwd_k150 (cfg 0, 4, 8, 12) == fa_attn_fwd_pm_not and
    fa_attn_bwd_k150 (cfg 0, 1, 2, 3, 63, 127 and the k1.env value) == fa_attn_bwd_pm2_t, bitwise on every output
Usage: python3 test_kern.py [--sim-only]
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

for _k, _v in (("TORCH_DEVICE_BACKEND_AUTOLOAD", "0"), ("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")):
    if os.environ.get(_k) != _v:
        raise SystemExit(f"set {_k}={_v} (never on the device)")
SUP = Path(__file__).resolve().parents[1]
REPO = SUP.parents[3]
BASE = SUP / "speed/train_150s_fm3.py"
SRC = SUP / "speed/train_150s_k1.py"
ENV = SUP / "speed/k1.env"
RUNNER = SUP / "tests/cpu_main_runner.py"
RES = {}
sys.path.insert(0, str(REPO))
EMA = "No tail EMA samples; refuse an unaveraged result"   # tiny CPU runs end before the tail EMA (same in fm3)


def same_end(ra, rb, la, lb):
    # the EMA refusal ends with rc 1 or -6 (abort during teardown), either way in both sources
    return (ra == rb == 0) or (ra in (1, -6) and rb in (1, -6) and EMA in la and EMA in lb)


def check(name, ok, detail=""):
    RES[name] = {"pass": bool(ok), "detail": detail[-2000:]}
    print(("[PASS] " if ok else "[FAIL] ") + name + (f"  ({detail[:500]})" if detail else ""), flush=True)


def env_value(key):
    for line in ENV.read_text().splitlines():
        m = re.match(rf"^{key}='([^']*)'$", line)
        if m:
            return m.group(1)
    return None


def run_main(src, out, env, steps):
    e = {k: v for k, v in os.environ.items() if not k.startswith(("R119_", "R97_", "R147_", "R149_", "R150_"))}
    e.update(env)
    e["XB_SRC"] = str(src)
    e["PYTHONPATH"] = str(REPO) + ":" + e.get("PYTHONPATH", "")
    e["HOSTMEM_SHM_ROOT"] = out
    os.makedirs(out, exist_ok=True)
    p = subprocess.run([sys.executable, str(RUNNER), out, str(steps)], env=e, capture_output=True, text=True,
                       cwd=str(REPO), timeout=3000)
    log = p.stdout + p.stderr
    losses = {int(a): b for a, b in re.findall(r"^step (\d+) \| loss ([\d.]+)", log, re.M)}
    return p.returncode, losses, log


def sim_checks(bwd_extra):
    import importlib.util
    import ml_dtypes
    import numpy as np
    import nki
    spec = importlib.util.spec_from_file_location("trainmod_k1", SRC)
    m = importlib.util.module_from_spec(spec)
    sys.modules["trainmod_k1"] = m
    spec.loader.exec_module(m)
    bf = ml_dtypes.bfloat16
    BH, S, D = 2, 1024, 128
    rng = np.random.default_rng(3)
    rms = lambda x: x / np.sqrt((x * x).mean(-1, keepdims=True) + 1.2e-7)  # noqa: E731
    q = rms(rng.standard_normal((BH, S, D))).astype(np.float32).astype(bf)
    k = rms(rng.standard_normal((BH, S, D))).astype(np.float32).astype(bf)
    v = rng.standard_normal((BH, S, D)).astype(np.float32).astype(bf)
    dy = (rng.standard_normal((BH, S, D)) * 1e-3).astype(np.float32).astype(bf)
    scale = 1.5 / np.sqrt(D)
    bits = lambda a: np.asarray(a).view(np.uint16 if np.asarray(a).dtype == bf else np.uint32)  # noqa: E731
    o_ref, lse_ref = nki.simulate(m.fa_attn_fwd_pm_not)(q, k, v, scale)
    fwd = {}
    for cfg in (0, 4, 8, 12):
        o2, l2 = nki.simulate(m.fa_attn_fwd_k150)(q, k, v, scale, cfg)
        fwd[cfg] = bool(np.array_equal(bits(o2), bits(o_ref)) and np.array_equal(bits(l2), bits(lse_ref)))
    ref = nki.simulate(m.fa_attn_bwd_pm2_t)(q, k, v, o_ref, dy, lse_ref, scale)
    bwd = {}
    for cfg in sorted({0, 1, 2, 3, 63, 127} | set(bwd_extra)):
        got = nki.simulate(m.fa_attn_bwd_k150)(q, k, v, o_ref, dy, lse_ref, scale, cfg)
        bwd[cfg] = [int((bits(a) != bits(b)).sum()) for a, b in zip(ref, got)]
    ok = all(fwd.values()) and all(n == [0, 0, 0] for n in bwd.values())
    check("K4 NKI simulator: K1 kernels bitwise == FM3 kernels", ok, json.dumps({"fwd": fwd, "bwd_ndiff": bwd}))
    M, C, H = 512, 1536, 4608
    r = np.random.default_rng(9)
    g = lambda *s_, sc=1.0: (r.standard_normal(s_) * sc).astype(np.float32).astype(bf)  # noqa: E731
    dy, xx, res = g(M, C, sc=1e-3), g(M, C), g(M, C)
    rr = np.maximum(r.standard_normal((M, H)), 0).astype(np.float32).astype(bf)
    w1, w2 = g(H, C, sc=0.02), g(C, H, sc=0.02)
    scl = np.array([240 / 0.1, 0.1 / 240, 240 / 0.1, 0.1 / 240], dtype=np.float32)
    nd = {}
    for name, ref_k, new_k, args in (("mlp8_bwd_lean", m.mlp8_bwd_lean, m.mlp8_bwd_lean_k150, (dy, rr, w1, w2, scl)),
                                     ("mlp8_fwd", m.mlp8_fwd, m.mlp8_fwd_k150, (xx, res, w1, w2, scl))):
        a = nki.simulate(ref_k)(*args)
        b = nki.simulate(new_k)(*args)
        nd[name] = [int((bits(u) != bits(v)).sum()) for u, v in zip(a, b)]
    check("K5 NKI simulator: K3 MLP kernels bitwise == FM3 kernels", all(v == [0, 0] for v in nd.values()), json.dumps(nd))
    dyl = g(512, 4608, sc=1e-3)
    wl = g(4608, 1536, sc=0.02)
    scl2 = np.array([240 / 0.1, 0.1 / 240], dtype=np.float32)
    n6 = {"lin8_bwd_v": int((bits(nki.simulate(m.lin8_bwd_v)(dyl, wl, scl2)) !=
                             bits(nki.simulate(m.lin8_bwd_v_k150)(dyl, wl, scl2))).sum())}
    N, V = 256, 32768
    z = g(N, V, sc=3.0)
    t = r.integers(0, V, N).astype(np.int32)
    lse = np.log(np.exp(10 * np.tanh(z.astype(np.float32) / 10)).sum(1, keepdims=True)).astype(np.float32)
    gs = np.array([1.0 / (N * 64)], dtype=np.float32)
    for name, a_k, b_k, kw in (("ce", m.softcap_ce_bwd3_ip, m.softcap_ce_bwd3_ip_k150, {}),
                               ("ce_sh", m.softcap_ce_bwd3_ip_sh, m.softcap_ce_bwd3_ip_k150, {"shift": 5.0})):
        a, b = z.copy(), z.copy()
        nki.simulate(a_k)(a, t, lse, gs, 10.0, chunk=2048, **kw)
        nki.simulate(b_k)(b, t, lse, gs, 10.0, chunk=2048, **kw)
        n6[name] = int((bits(a) != bits(b)).sum()) if bool((bits(a) != bits(z)).any()) else -1
    check("K6 NKI simulator: K5 QKV dgrad and K4 CE backwards bitwise == FM3 kernels", all(v == 0 for v in n6.values()),
          json.dumps(n6))


def main():
    kenv = env_value("R150_KATTN_BWD")
    fenv = env_value("R150_KATTN_FWD")
    bwd_extra = [int(kenv)] if kenv else []
    if "--sim-only" not in sys.argv:
        with tempfile.TemporaryDirectory(prefix="150-kern-", dir="/dev/shm") as scr:
            out = Path(scr) / "k1.py"
            p = subprocess.run([sys.executable, str(SUP / "patches/patch_kern.py"), str(BASE), str(out)],
                               capture_output=True, text=True)
            check("K0 patch_kern.py(fm3) == train_150s_k1.py", p.returncode == 0 and out.read_bytes() == SRC.read_bytes(),
                  p.stdout + p.stderr + " k1 " + hashlib.sha256(SRC.read_bytes()).hexdigest())
            ra, la, loga = run_main(BASE, f"{scr}/base", {}, 21)
            rb, lb, logb = run_main(SRC, f"{scr}/off", {}, 21)
            check("K1 main() switches unset: losses == fm3", same_end(ra, rb, loga, logb) and la == lb and len(la) >= 7,
                  f"rc {ra}/{rb} {la} vs {lb}" + ("" if same_end(ra, rb, loga, logb) else loga[-800:] + logb[-800:]))
            on = {"R150_KATTN_FWD": fenv or "12", "R150_KATTN_BWD": kenv or "3",
                  "R150_KMLP_BWD": env_value("R150_KMLP_BWD") or "1", "R150_KMLP_FWD": env_value("R150_KMLP_FWD") or "1",
                  "R150_KCE_BWD": env_value("R150_KCE_BWD") or "1", "R150_KLIN_BWD": env_value("R150_KLIN_BWD") or "1"}
            rc, lc, logc = run_main(SRC, f"{scr}/on", on, 21)
            check("K2 main() switches set (inert on CPU): losses == fm3", same_end(ra, rc, loga, logc) and la == lc,
                  f"rc {rc} {lc}" + ("" if same_end(ra, rc, loga, logc) else logc[-1200:]))
            rd, _, logd = run_main(SRC, f"{scr}/bad", {"R150_KATTN_BWD": "128"}, 3)
            check("K3 bad mask refuses", rd != 0 and "(150 K1) R150_KATTN_BWD" in logd, f"rc {rd}")
    sim_checks(bwd_extra)
    ok = all(r["pass"] for r in RES.values())
    print("ALL PASS" if ok else "FAILURES", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
