"""nki.simulate check (CPU only: numpy, no torch, no device) of run 96's masked PM attention kernels
fa_attn_fwd_pm_doc / fa_attn_bwd_pm2_doc on a [2] grid at a reduced shape (default B=4, H=2, S=1024, D=128: two batch rows
per program, so the per-row document-id loads and the (row, head) loop split are exercised).

Usage:
    python3 sim_attn96.py --extract train.py kernels.py     # anywhere with Python: write the kernel sources only
    python3 sim_attn96.py kernels.py OUT.json [B H S]       # NKI environment: simulate and compare
reference: a numpy port of check_docmask96.kernel_fwd_ref / kernel_bwd_ref with the kernels' bf16 rounding of P and dS
(bwd fed the simulated o and lse), and float64 masked attention on the same bf16 inputs.
bitwise: with one document per row the masked kernels return the unmasked kernels' o, lse, Q^T, K^T, V^T, dq, dk, dv
exactly.
device guard: the simulator imports torch (through neuronxcc), and torch's backend autoload then imports torch_neuronx, which
maps libnrt and opens /dev/neuron0 (observed 2026-10-24 on the server, no core attach). Simulation mode therefore sets
TORCH_DEVICE_BACKEND_AUTOLOAD=0 and blocks torch_neuronx / libneuronxla imports before anything is imported, and fails if a
Neuron device file is open or libnrt is mapped at the end.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.abc
import json
import os
import sys
import textwrap
import time
from pathlib import Path

BLOCKED = ("torch_neuronx", "libneuronxla")


class _NoNeuronRuntime(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BLOCKED:
            raise ImportError(f"{name} is blocked in the CPU-only simulation (it would load the Neuron runtime)")
        return None


def device_touched() -> dict:
    fds = []
    for f in os.listdir("/proc/self/fd"):
        try:
            fds.append(os.readlink(f"/proc/self/fd/{f}"))
        except OSError:
            pass
    maps = Path("/proc/self/maps").read_text() if Path("/proc/self/maps").exists() else ""
    return {"neuron_fds": [f for f in fds if "/dev/neuron" in f], "libnrt_mapped": "libnrt" in maps,
            "blocked_modules_loaded": sorted(m for m in sys.modules if m.split(".")[0] in BLOCKED)}

NAMES = ("kernel_assert", "_pm_te_transpose", "_pm_store_T", "fa_attn_fwd_pm", "fa_attn_bwd_pm2", "fa_attn_fwd_pm_doc",
         "fa_attn_bwd_pm2_doc")
JIT = ("fa_attn_fwd_pm", "fa_attn_bwd_pm2", "fa_attn_fwd_pm_doc", "fa_attn_bwd_pm2_doc")


def extract(train_py: Path) -> str:
    src = train_py.read_text()
    found = {}
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.FunctionDef) and node.name in NAMES and node.name not in found:
            found[node.name] = textwrap.dedent(ast.get_source_segment(src, node, padded=True))
    assert set(found) == set(NAMES), sorted(set(NAMES) - set(found))
    head = f"# extracted from {train_py.name} sha256 {hashlib.sha256(src.encode()).hexdigest()}\n_FA_P = 128\n_PM_P = 128\n\n"
    return head + "\n\n".join(found[n] for n in NAMES) + "\n"


def main() -> int:
    if sys.argv[1] == "--extract":
        Path(sys.argv[3]).write_text(extract(Path(sys.argv[2])))
        return 0
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    sys.meta_path.insert(0, _NoNeuronRuntime())
    import ml_dtypes
    import nki
    import nki.isa as nisa
    import nki.language as nl
    import numpy as np

    bf16 = ml_dtypes.bfloat16
    src = Path(sys.argv[1]).read_text()
    ns = dict(nki=nki, nl=nl, nisa=nisa)
    exec(compile(src, sys.argv[1], "exec"), ns)
    for name in JIT:
        ns[name] = nki.jit(ns[name])
    B, H, S = (int(a) for a in sys.argv[3:6]) if len(sys.argv) > 3 else (4, 2, 1024)
    D, P = 128, 128
    BH, NT = B * H, S // P
    scale = 1.5 / D ** 0.5
    rng = np.random.default_rng(0)

    def pm(x):        # natural [BH, S, D] -> PM memory: row p * NT + t holds position t * 128 + p
        return np.ascontiguousarray(x.reshape(BH, NT, P, -1).transpose(0, 2, 1, 3).reshape(x.shape))

    def nat(x):
        return np.ascontiguousarray(x.reshape(BH, P, NT, -1).transpose(0, 2, 1, 3).reshape(x.shape))

    def normed(*shape):
        x = rng.normal(size=shape)
        return x / np.sqrt((x ** 2).mean(-1, keepdims=True))

    qn, kn = normed(BH, S, D).astype(bf16), normed(BH, S, D).astype(bf16)
    vn = rng.normal(size=(BH, S, D)).astype(bf16)
    dyn = rng.normal(size=(BH, S, D)).astype(bf16)
    starts = [[0], [0, 37, 128, 129, 300, 511, 512, 700, 1023], [300, 640], sorted(set(rng.integers(0, S, 120).tolist()))]
    starts = [[s for s in row if s < S] for row in (starts * B)[:B]]
    bos = np.zeros((B, S))
    for r, row in enumerate(starts):
        bos[r, row] = 1
    doc = np.cumsum(bos, 1).astype(np.float32)
    one = np.zeros((B, S), dtype=np.float32)
    q, k, v, dy = pm(qn), pm(kn), pm(vn), pm(dyn)
    out, t0 = {"shape": [B, H, S, D], "doc_counts": [int(d.max()) + 1 for d in doc]}, time.time()

    fwd_doc = nki.simulate(ns["fa_attn_fwd_pm_doc"][2])
    bwd_doc = nki.simulate(ns["fa_attn_bwd_pm2_doc"][2])
    o, lse, qT, kT, vT = fwd_doc(q, k, v, scale, doc)
    dq, dk, dv = bwd_doc(q, k, v, o, dy, lse, scale, qT, kT, vT, doc)
    out["sim_seconds_masked"] = round(time.time() - t0, 1)

    # references in natural order
    f64 = np.float64
    qf, kf, vf, dyf = (x.astype(f64) for x in (qn, kn, vn, dyn))
    dd = np.repeat(doc.astype(f64), H, 0)
    pos = np.arange(S)
    keep = (dd[:, :, None] == dd[:, None, :]) & (pos[None, None, :] <= pos[None, :, None])   # [BH, query, key]
    o_s, lse_s = nat(o).astype(f64), nat(lse.reshape(BH, S, 1))[..., 0].astype(f64)
    # kernels' arithmetic with bf16 P / dS
    pt = np.exp(scale * kf @ qf.transpose(0, 2, 1)).astype(bf16).astype(f64) * keep.transpose(0, 2, 1)
    acc = pt.transpose(0, 2, 1) @ np.concatenate((vf, np.ones((BH, S, 1))), -1)
    o_e, lse_e = acc[..., :D] / acc[..., D:], np.log(acc[..., D])
    p = np.exp(scale * qf @ kf.transpose(0, 2, 1) - lse_s[..., None]).astype(bf16).astype(f64) * keep
    ds = ((dyf @ vf.transpose(0, 2, 1) - (dyf * o_s).sum(-1, keepdims=True)) * p).astype(bf16).astype(f64)
    g_e = (scale * ds @ kf, scale * ds.transpose(0, 2, 1) @ qf, p.transpose(0, 2, 1) @ dyf)
    # float64 masked attention on the same inputs
    sc = np.where(keep, scale * qf @ kf.transpose(0, 2, 1), -np.inf)
    lse_t = np.log(np.exp(sc - sc.max(-1, keepdims=True)).sum(-1)) + sc.max(-1)
    pr = np.exp(sc - lse_t[..., None])
    o_t = pr @ vf
    dp = dyf @ vf.transpose(0, 2, 1)
    dst = pr * (dp - (dyf * o_t).sum(-1, keepdims=True))
    g_t = (scale * dst @ kf, scale * dst.transpose(0, 2, 1) @ qf, pr.transpose(0, 2, 1) @ dyf)

    def rel(a, b):
        return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))

    sims = (o_s, *(nat(x).astype(f64) for x in (dq, dk, dv)))
    out["rel_vs_bf16_emulation"] = dict(zip(("o", "dq", "dk", "dv"), (rel(a, b) for a, b in zip(sims, (o_e, *g_e)))))
    out["rel_vs_float64"] = dict(zip(("o", "dq", "dk", "dv"), (rel(a, b) for a, b in zip(sims, (o_t, *g_t)))))
    out["lse_max_abs"] = {"vs_bf16_emulation": float(np.abs(lse_s - lse_e).max()), "vs_float64": float(np.abs(lse_s - lse_t).max())}
    out["transposes_exact"] = bool(all(np.array_equal(x, y.transpose(0, 2, 1)) for x, y in ((qT, qn), (kT, kn), (vT, vn))))

    t1 = time.time()
    plain = nki.simulate(ns["fa_attn_fwd_pm"][2])(q, k, v, scale)
    plain_g = nki.simulate(ns["fa_attn_bwd_pm2"][2])(q, k, v, plain[0], dy, plain[1], scale, *plain[2:])
    one_f = fwd_doc(q, k, v, scale, one)
    one_g = bwd_doc(q, k, v, one_f[0], dy, one_f[1], scale, *one_f[2:], one)
    out["sim_seconds_plain_and_one_doc"] = round(time.time() - t1, 1)
    names = ("o", "lse", "qT", "kT", "vT", "dq", "dk", "dv")
    out["one_doc_bitwise_vs_plain"] = {n: bool(np.array_equal(a, b)) for n, a, b in zip(names, (*one_f, *one_g), (*plain, *plain_g))}
    o_plain = nat(plain[0]).astype(f64)
    out["multi_doc_differs_from_plain_o_rel"] = rel(o_s, o_plain)

    ok = (max(out["rel_vs_bf16_emulation"].values()) < 1e-2 and max(out["rel_vs_float64"].values()) < 2e-2
          and out["lse_max_abs"]["vs_float64"] < 2e-2 and out["transposes_exact"]
          and all(out["one_doc_bitwise_vs_plain"].values()) and out["multi_doc_differs_from_plain_o_rel"] > 1e-2)
    out["device_guard"] = device_touched()
    ok = ok and not out["device_guard"]["neuron_fds"] and not out["device_guard"]["libnrt_mapped"]
    out["pass"] = bool(ok)
    print(json.dumps(out, indent=1))
    Path(sys.argv[2]).write_text(json.dumps(out, indent=2) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
