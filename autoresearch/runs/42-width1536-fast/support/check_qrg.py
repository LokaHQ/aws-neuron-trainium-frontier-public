"""Single-core check that _QR_G = 2 gives the same QKV-RoPE forward/backward results as _QR_G = 4.

Usage (repository root, native venv, runtime-deps on PYTHONPATH, one visible LNC2 core):
    NEURON_RT_VISIBLE_CORES=0 python3 autoresearch/runs/42-width1536-fast/support/check_qrg.py OUT.json
Loads 42's train.py twice, with `_QR_G` set to 4 (width-1024 value) and to 2 (42's), runs lin8rope_fwd_pm and
ropenorm_bwd2_pm at the training shape (16 x 1024 tokens, width 1536, value-embedding mix) on identical inputs,
and requires q, k, v and the backward's dqkv to be bitwise equal, with timings. Unscored diagnostic.
"""
from __future__ import annotations

import importlib.util
import json
import re
import statistics
import sys
import tempfile
import time
from pathlib import Path

import torch

RUN = Path(__file__).resolve().parents[1]
B, T, C = 16, 1024, 1536


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def timed(fn, sync, n=10):
    out = fn()
    sync()
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        out = fn()
        sync()
        times.append(time.perf_counter() - t0)
    return out, statistics.median(times) * 1e3


def main() -> None:
    import torch_neuronx  # noqa: F401
    src = (RUN / "train.py").read_text()
    assert len(re.findall(r"^    _QR_G = \d", src, re.M)) == 2
    with tempfile.TemporaryDirectory() as tmp:
        paths = {}
        for key, value in (("g4", 4), ("g2", 2)):
            paths[key] = Path(tmp) / f"train_qr{key}.py"
            paths[key].write_text(re.sub(r"^    _QR_G = \d.*$", f"    _QR_G = {value}", src, flags=re.M))
        mods = {key: load(f"qr{key}", path) for key, path in paths.items()}
        dev = torch.device("neuron")
        t = mods["g4"]
        gen = torch.Generator().manual_seed(0)
        x = torch.randn(B * T, C, generator=gen)
        x = (x / x.pow(2).mean(-1, keepdim=True).sqrt()).bfloat16().to(dev)
        ve = torch.randn(B * T, C, generator=gen).bfloat16().to(dev)
        wb, sc = t._fp8_lin_prep((torch.randn(3 * C, C, generator=gen) * 0.02).to(dev))
        lam = torch.tensor([0.5, 0.7], dtype=torch.float32).to(dev)
        cos, sin = (u[0, :, 0, :].contiguous().to(dev) for u in t.GPT._precompute_rotary_embeddings(
            type("M", (), {"transformer": type("T", (), {"wte": type("W", (), {"weight": torch.zeros(1)})()})()})(), T, 128))
        dq, dk, dv = (torch.randn(B, C // 128, T, 128, generator=gen).bfloat16().to(dev) * 1e-3 for _ in range(3))
        sync = lambda: t.synchronize(dev)  # noqa: E731
        res, out = {}, {}
        for key, m in mods.items():
            fwd, tf = timed(lambda: m.lin8rope_fwd_pm[2](x, wb, sc, cos, sin, ve, lam), sync)
            q, k, v, rstd = fwd
            bwd, tb = timed(lambda: m.ropenorm_bwd2_pm[2](dq, dk, dv, q, k, cos, sin, rstd), sync)
            res[key] = [q.cpu(), k.cpu(), v.cpu(), bwd.cpu()]
            out[f"{key}_fwd_ms"], out[f"{key}_bwd_ms"] = tf, tb
        out["bitwise_equal_q_k_v_dqkv"] = [bool(torch.equal(a, b)) for a, b in zip(res["g4"], res["g2"])]
        out["passed"] = all(out["bitwise_equal_q_k_v_dqkv"])
    Path(sys.argv[1]).write_text(json.dumps(out, indent=2) + "\n")
    print("QRG " + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
