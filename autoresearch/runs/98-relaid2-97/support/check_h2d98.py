"""Single-core device check of run 98's speed switches MEM_INT8_H2D and ASYNC_PUSH at the training shape.

Usage (repository root, native venv, runtime-deps on PYTHONPATH, one visible LNC2 core, device otherwise idle):
    NEURON_RT_VISIBLE_CORES=0 python3 autoresearch/runs/98-relaid2-97/support/check_h2d98.py OUT.json
dequant: the compiled device _mem_dequant of int8 rows and fp32 scales (with 0 / +-1 OM masks folded in) equals the host
bf16(float(q) * s) bitwise, on random rows and on edge values (q = +-127, 0; the smallest row scale 1e-30/127, huge and negative-zero scales).
copy: H2D time of the bf16 rows (24 MiB) against the int8 rows + scales, and D2H of a bf16 gradient on the main thread
against the same copy from a second thread while the main thread keeps launching device work (it must match bitwise).
Unscored diagnostic.
"""
from __future__ import annotations

import importlib.util
import json
import statistics
import sys
import threading
import time
from pathlib import Path

import torch

RUN = Path(__file__).resolve().parents[1]
B, T, K, D = 16, 1024, 12, 64


def load():
    spec = importlib.util.spec_from_file_location("t98d", RUN / "train.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["t98d"] = m
    spec.loader.exec_module(m)
    return m


def med(fn, sync, reps=7):
    out = []
    for _ in range(reps):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        out.append(time.perf_counter() - t0)
    return statistics.median(out) * 1e3


def main() -> int:
    import torch_neuronx  # noqa: F401
    dev = torch.device("neuron")
    t = load()
    sync = lambda: t.synchronize(dev)  # noqa: E731
    g = torch.Generator().manual_seed(0)
    q = torch.randint(-127, 128, (B, T, K * D), dtype=torch.int8, generator=g)
    s = torch.rand((B, T, K), generator=g) * 0.05
    s[:, :, 8:] *= torch.randint(-1, 2, (B, T, K - 8), generator=g).float()       # OM mask: 0 / +-1 (incl. -0.0)
    s[0, 0, 8] = -0.0
    q[0, 0, :8] = torch.tensor([127, -127, 0, 1, -1, 64, -64, 3], dtype=torch.int8)
    s[0, 1, :4] = torch.tensor([1e-30 / 127, 3.0e38 / 127, 1e-20, -2.5e-3])          # smallest row scale, huge, tiny, negative
    ref = t._mem_dequant(q, s, D)                                                    # host bytes (== the C++ gather)
    qd, sd = q.to(dev), s.to(dev)
    out = t._compiled("mem_dequant", t._mem_dequant)(qd, sd, D).cpu()
    res = {"dequant_equal": bool(torch.equal(out.view(torch.int16), ref.view(torch.int16))),
           "dequant_mismatch": int((out.view(torch.int16) != ref.view(torch.int16)).sum())}
    ok = res["dequant_equal"]
    # (MEM_DEQUANT_NKI) the same through the NKI kernel mem_dequant8
    nk = t.mem_dequant8[2](qd.view(B * T, K * D), sd.view(B * T, K)).cpu().view(B, T, K * D)
    res["nki_dequant_equal"] = bool(torch.equal(nk.view(torch.int16), ref.view(torch.int16)))
    res["nki_dequant_mismatch"] = int((nk.view(torch.int16) != ref.view(torch.int16)).sum())
    ok &= res["nki_dequant_equal"]
    print(json.dumps(res), flush=True)

    rows = ref.clone()
    leaf = torch.zeros((B, T, K * D), dtype=torch.bfloat16, device=dev)
    q8d = torch.zeros_like(qd)
    s8d = torch.zeros_like(sd)
    fn = t._compiled("mem_dequant", t._mem_dequant)

    def h2d_bf16():
        leaf.copy_(rows)

    def h2d_int8():
        q8d.copy_(q)
        s8d.copy_(s)
        leaf.copy_(fn(q8d, s8d, D))

    res["h2d_ms"] = {"bf16 rows (24 MiB)": med(h2d_bf16, sync), "int8 rows + fp32 scales + device dequant": med(h2d_int8, sync)}

    grad = torch.randn((B, T, K * D), generator=g).to(torch.bfloat16)
    gd = grad.to(dev)
    host = torch.empty((B * T * K, D), dtype=torch.bfloat16)
    res["d2h_main_ms"] = med(lambda: host.copy_(gd.reshape(-1, D)), sync)
    # second thread copies while the main thread launches a train of device matmuls
    a = torch.randn(2048, 2048, dtype=torch.bfloat16).to(dev)
    got, times = {}, {}

    def worker():
        t0 = time.perf_counter()
        h = torch.empty_like(host)
        h.copy_(gd.reshape(-1, D))
        times["thread"] = (time.perf_counter() - t0) * 1e3
        got["h"] = h

    sync()
    th = threading.Thread(target=worker)
    t0 = time.perf_counter()
    th.start()
    x = a
    for _ in range(50):
        x = x @ a
        x = x / x.abs().amax()
    launch = (time.perf_counter() - t0) * 1e3
    th.join()
    sync()
    res["d2h_thread"] = {"ms": times.get("thread"), "main_launch_ms": launch,
                         "equal": bool(torch.equal(got["h"].view(torch.int16), grad.reshape(-1, D).view(torch.int16)))}
    ok &= res["d2h_thread"]["equal"]
    res["pass"] = bool(ok)
    print(json.dumps(res, indent=1), flush=True)
    Path(sys.argv[1]).write_text(json.dumps(res, indent=2) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
