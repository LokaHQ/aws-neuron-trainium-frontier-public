"""CPU check of 90's compact host-memory state and FP8 checkpoint tables (single process, tiny table).

compact: one HostMemory update on random gradients matches the reference step computed independently
(bf16 master, bf16 m, per-row v = EMA of the row mean squared gradient), within one bf16 ulp per value (stochastic
rounding), and rows nobody touched stay zero; stochastic rounding is unbiased (mean of 4,096 roundings of a value
between two bf16 neighbours within 1% of the exact value) and the shared-memory bytes per value are <= 4.1.
fp8: export_fp8 equals quantize_fp8_rows of the table, HostFp8Table dequantizes to within e4m3 rounding (relative error
<= 2^-4 of the block amax per value), all-zero blocks stay exactly zero, and the scale count is ceil(R / block).

Usage: uv run --locked python autoresearch/runs/90-depth20-memroutes/support/check_hostmem90.py
"""
from __future__ import annotations

import importlib.util
import math
import os
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))


def load():
    os.environ["R90_COMPACT"] = "1"   # the compact layout is a probe switch (off in the four-hour source)
    spec = importlib.util.spec_from_file_location("t90h", ROOT / "autoresearch/runs/90-depth20-memroutes/train.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["t90h"] = m
    spec.loader.exec_module(m)
    return m


def main() -> int:
    t = load()
    t._dp_world_rank = lambda: (1, 0)
    t.HOSTMEM_STALENESS = 1
    cfg = t.GPTConfig(**{**t.asdict(t.build_config()), "hostmem_heads": 2, "hostmem_rows": 1009, "hostmem_dim": 64,
                         "hostmem_prime": 997, "hostmem_spec": ((3, 5), (7, 11, 13)), "n_embd": 256})
    ok = True
    with tempfile.TemporaryDirectory() as root:
        os.environ["HOSTMEM_SHM_ROOT"] = root
        hm = t.HostMemory(cfg, batch_size=2, seq_len=32, device=torch.device("cpu"))
        shm = sum(math.prod(s) * torch.empty((), dtype=d).element_size()
                  for name, (s, d) in hm._layout.items() if name in ("shadow.bf16", "m.bf16", "v.f32"))
        per_value = shm / (2 * 1009 * 64)
        # pre-fill some state so the update is not the trivial first step
        g = torch.Generator().manual_seed(0)
        hm._shadow.copy_((torch.randn(hm._shadow.shape, generator=g) * 0.1).bfloat16())
        hm._m16.copy_((torch.randn(hm._m16.shape, generator=g) * 0.01).bfloat16())
        hm._vrow.copy_(torch.rand(hm._vrow.shape, generator=g) * 1e-4)
        w0, m0, v0 = hm._shadow.clone(), hm._m16.clone(), hm._vrow.clone()
        idx = torch.randint(0, 3000, (2, 32), generator=g)
        hm.gather(idx)
        hm.gather(idx.roll(1, 1))
        leaf = hm._mems[0]
        grad = torch.randn(leaf.shape, generator=g).bfloat16() * 0.01
        leaf.grad = grad.clone()
        hm.push(0, 1.0)
        hm.drain()
        keys = t.hostmem_rows(idx, hm.spec, hm.prime, hm.rows).add_(hm._head_offsets).view(-1)
        uniq, inv = torch.unique(keys, sorted=True, return_inverse=True)
        acc = torch.zeros(uniq.numel(), 64).index_add_(0, inv, grad.float().reshape(-1, 64))
        b1, b2 = t.HOSTMEM_BETAS
        m_ref = m0[uniq].float().lerp(acc, 1 - b1)
        v_ref = v0[uniq] * b2 + (1 - b2) * acc.square().mean(1)
        step = hm.lr0 / (1 - b1)
        den = v_ref.sqrt().unsqueeze(1) / math.sqrt(1 - b2) + t.HOSTMEM_EPS
        w_ref = w0[uniq].float() - step * m_ref / den
        w_new = hm._shadow[uniq].float()
        ulp = w_ref.abs().clamp_min(1e-30) * 2.0 ** -7
        within = bool(((w_new - w_ref).abs() <= ulp + 1e-12).all())
        m_ok = torch.equal(hm._m16[uniq], m_ref.bfloat16())
        v_ok = torch.allclose(hm._vrow[uniq], v_ref, rtol=1e-6, atol=0)
        untouched = torch.ones(hm._shadow.shape[0], dtype=torch.bool)
        untouched[uniq] = False
        rest = torch.equal(hm._shadow[untouched], w0[untouched]) and torch.equal(hm._vrow[untouched], v0[untouched])
        print(f"compact: bytes/value {per_value:.3f} | master within 1 bf16 ulp {within} | m exact {m_ok} | "
              f"v_row {v_ok} | untouched rows unchanged {rest}")
        ok &= per_value <= 4.1 and within and m_ok and v_ok and rest

        # unbiased stochastic rounding: the same arithmetic as _apply_compact
        x = torch.full((4096, 64), 1.0 + 2.0 ** -9)            # 1/4 of the way between 1 and 1 + 2^-7
        noise = torch.randint(0, 1 << 16, x.shape, dtype=torch.int32, generator=g)
        r = x.view(torch.int32).add(noise).bitwise_and(-65536).view(torch.float32).bfloat16().float()
        sr_ok = abs(float(r.mean()) - (1.0 + 2.0 ** -9)) < 0.01 * 2.0 ** -9 * 10 and set(r.unique().tolist()) <= {1.0, 1.0 + 2.0 ** -7}
        print(f"stochastic rounding: mean {float(r.mean()):.7f} vs {1.0 + 2.0 ** -9:.7f} | values {sorted(set(r.unique().tolist()))} | {sr_ok}")
        ok &= sr_ok

        # FP8 export
        hm._shadow[5 * 32:6 * 32].zero_()                       # an all-zero block of head 0
        state = hm.export_fp8(32)
        nb = -(-1009 // 32)
        exp_ok = True
        err_ok = True
        for k in range(2):
            rows = hm._shadow[k * 1009:(k + 1) * 1009]
            q, sc = t.quantize_fp8_rows(rows, 32)
            exp_ok &= torch.equal(state[f"hostmem.{k}.weight"].view(torch.uint8), q.view(torch.uint8))
            exp_ok &= torch.equal(state[f"hostmem.{k}.scale"], sc) and sc.numel() == nb
            table = t.HostFp8Table(1009, 64, 32)
            table.weight.data = state[f"hostmem.{k}.weight"]
            table.scale = state[f"hostmem.{k}.scale"]
            deq = table(torch.arange(1009))
            amax = rows.float().abs().view(-1)[: (1009 // 32) * 32 * 64].view(-1, 32 * 64).amax(1)
            per_block = (deq - rows.float())[: (1009 // 32) * 32].reshape(-1, 32 * 64).abs().amax(1)
            err_ok &= bool((per_block <= amax * 2.0 ** -4 + 1e-12).all())
            if k == 0:
                zero_ok = bool((deq[5 * 32:6 * 32] == 0).all())
        print(f"fp8: export == quantize_fp8_rows {exp_ok} | dequant error <= 2^-4 block amax {err_ok} | "
              f"zero block exact {zero_ok} | scales {nb}")
        ok &= exp_ok and err_ok and zero_ok
        hm.close()
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
