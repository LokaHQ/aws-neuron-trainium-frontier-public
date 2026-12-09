"""CPU checks for 109-onebyte-103 (no device; run with TORCH_DEVICE_BACKEND_AUTOLOAD=0).

source:   train.py is exactly run 103's source (f10fa954...) with support/port109.py's anchored edits applied: the host-table
          code of runs 98/100/101 (int8 rows with one-byte Adam moments, the C++ owner update and gather, fp8 checkpoint
          tables), 98's timing detail, pre-wait addressing and early snapshot, and the 120 s reserve; inference.py is 103's.
defaults: imported on the CPU, the config is run 103's plus hostmem_table_dtype "fp8"; the int8 tables and fp8 checkpoint
          tables are on; no count or output-memory heads; the global row optimizer.
native:   the C++ extension builds (in a temporary directory) and matches torch references: gather_dequant, group_keys and
          aggregate_bf16 exactly (a non-finite gradient entry is counted and read as 0); update_mom8_fast_ext against a torch
          version of the same update with the same noise (every one-byte code within 1, > 99% exact; row scales within 1e-4
          relative); update_mom8_fast bitwise equal to update_mom8_fast_ext fed the kernel's own counter-based noise.
hostmem:  HostMemory end to end in one process at small scale: (a) with the int8 tables and fp8 export off, gathers and
          exported tables are bitwise run 103's for the same gradients (the reference path is unchanged); (b) the int8
          tables, fed the same gradients, follow the reference within quantization; their fp8 export, read through the scoring
          GPT (fp8 tables), equals the final training gather within fp8 rounding.
prepare:  prepare.py's submission check passes for the plain launch command (00-baseline's torch-free lift of it).
Writes artifacts/local-checks.json only when every check passes.
Usage: TORCH_DEVICE_BACKEND_AUTOLOAD=0 python autoresearch/runs/109-onebyte-103/support/check_109.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "autoresearch/runs/109-onebyte-103"
PARENT = ROOT / "autoresearch/runs/103-layouts-noom-97"
PARENT_SHA = "f10fa954244ac6312db740433ff8cc28aa68c50a4f67e087b1263316ff64333a"
LAUNCH = "NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py"
BUILD = Path(tempfile.mkdtemp(prefix="check109-native-"))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def is_prime(n: int) -> bool:
    return n > 1 and all(n % d for d in range(2, int(n ** 0.5) + 1))


def check_source() -> str:
    assert sha(PARENT / "train.py") == PARENT_SHA, "run 103's source changed"
    port = load(RUN / "support/port109.py", "port109")
    out = (PARENT / "train.py").read_text()
    for i, (old, new) in enumerate(port.EDITS):
        assert out.count(old) == 1, f"edit {i}: anchor not unique"
        out = out.replace(old, new)
    assert out == (RUN / "train.py").read_text(), "train.py is not run 103's source plus port109.py's edits"
    assert (RUN / "inference.py").read_bytes() == (PARENT / "inference.py").read_bytes(), "inference.py differs from 103's"
    return (f"PASS: run 103's source plus exactly port109.py's {len(port.EDITS)} anchored edits (each matched once); "
            f"inference.py identical")


def check_defaults() -> str:
    assert not [k for k in os.environ if k.startswith(("R9", "R10"))], "probe switches are set"
    m, p = load(RUN / "train.py", "t109d"), load(PARENT / "train.py", "t103d")
    c, cp = m.build_config(), p.build_config()
    assert m.asdict(c) == {**p.asdict(cp), "hostmem_table_dtype": "fp8"}, "config differs from 103's beyond the table dtype"
    assert m.TABLE_INT8 and m.TABLE_SAVE_FP8 and m.HOSTMEM_ROWOPT == "global"
    assert (m.MOM8_V_RES, m.MOM8_STEP_CAP, m.TABLE_NOISE_SEED) == (254.0 / 64.0, 5.0, 97)
    assert m.HOSTMEM_RESERVE_SECONDS == 120.0 and p.HOSTMEM_RESERVE_SECONDS == 75.0
    assert c.count_orders == () and c.om_orders == () and c.hostmem_heads == 8 and c.hostmem_dim == 64
    assert m.HOSTMEM_HEADS == p.HOSTMEM_HEADS and m.HOSTMEM_ROWS == p.HOSTMEM_ROWS
    return ("PASS: config is run 103's plus hostmem_table_dtype 'fp8'; TABLE_INT8 and TABLE_SAVE_FP8 on, MOM8_V_RES 254/64, "
            "MOM8_STEP_CAP 5, noise seed 97; 8 hashed heads as 103's, no count or OM heads, global row optimizer; reserve "
            "120 s (103: 75 s)")


def ref_update(wq, ws, m8, ms, v8, vs, g, step, r1, r2, beta1, beta2, bias2_sqrt, eps, res, cap):
    """Torch version of the C++ row update (run 98's _int8_mom8_core): decode, global-clock Adam, re-encode."""
    import torch
    m = m8.float() * ms.unsqueeze(1)
    code = v8.float()
    v = torch.where(code > 0, torch.exp2((code - 255.0) / res), torch.zeros_like(code)) * vs.unsqueeze(1)
    m = m + (g - m) * (1.0 - beta1)
    v = v * beta2 + g * g * (1.0 - beta2)
    s_m = m.abs().amax(1).clamp_min(1e-38) / 127.0
    mq = torch.floor(m / s_m.unsqueeze(1) + r1).clamp(-127.0, 127.0).to(torch.int8)
    vmax = v.amax(1).clamp_min(1e-38)
    vc = torch.where(v > 0, torch.round(255.0 + res * torch.log2(v / vmax.unsqueeze(1))).clamp(0.0, 255.0),
                     torch.zeros_like(v)).to(torch.uint8)
    den = torch.sqrt(v) / bias2_sqrt + eps
    w = wq.float() * ws.unsqueeze(1) - step.unsqueeze(1) * (m / den).clamp(-cap, cap)
    scale = w.abs().amax(1).clamp_min(1e-30) / 127.0
    q = torch.floor(w / scale.unsqueeze(1) + r2).clamp(-127.0, 127.0).to(torch.int8)
    return q, scale, mq, s_m, vc, vmax


def check_native() -> str:
    import torch
    t = load(RUN / "train.py", "t109n")
    t.HOSTMEM_NATIVE_BUILD_ROOT = str(BUILD)
    t0 = time.perf_counter()
    ext = t._native_ext()
    build_s = time.perf_counter() - t0
    gen = torch.Generator().manual_seed(1090)
    rows_total, d = 16384, 64
    # gather_dequant: bf16(q * s) per gathered key, as the torch read
    wq = torch.randint(-127, 128, (rows_total, d), generator=gen, dtype=torch.int8)
    ws = torch.rand(rows_total, generator=gen) * 1e-2
    keys = torch.randint(0, rows_total, (5000,), generator=gen)
    out = torch.empty((5000, d), dtype=torch.bfloat16)
    ext.gather_dequant(keys, wq, ws, out)
    assert torch.equal(out, (wq[keys].float() * ws[keys].unsqueeze(1)).to(torch.bfloat16)), "gather_dequant"
    # group_keys and aggregate_bf16 against the torch passes of run 103's owner aggregate
    w_, n_grad = 64, 20000
    grads = (torch.randn((n_grad, d), generator=gen) * 1e-3).to(torch.bfloat16)
    for hi in (8 * 2 ** 26, 2 ** 40):
        k = torch.randint(0, hi, (3000,), generator=gen)[torch.randint(0, 3000, (12000,), generator=gen)]
        pos = torch.randint(0, n_grad, (12000,), generator=gen)
        uniq, pos_s, ends = ext.group_keys(k.contiguous(), pos.contiguous())
        u_ref, inv, counts = torch.unique(k, sorted=True, return_inverse=True, return_counts=True)
        perm = torch.sort(inv, stable=True).indices
        assert torch.equal(uniq, u_ref) and torch.equal(pos_s, pos[perm]) and torch.equal(ends, torch.cumsum(counts, 0))
        acc = torch.zeros((uniq.numel() + 7, d))
        bad = int(ext.aggregate_bf16(grads, pos_s, ends, acc, float(w_)))
        ref = torch.zeros((u_ref.numel(), d))
        ref.index_add_(0, inv[perm], grads[pos[perm]].float())
        ref.div_(w_)
        assert bad == 0 and torch.equal(acc[:uniq.numel()], ref), "aggregate_bf16"
    bad_grads = grads.clone()
    bad_grads[int(pos_s[0])] = float("nan")
    acc = torch.zeros((uniq.numel(), d))
    bad = int(ext.aggregate_bf16(bad_grads, pos_s, ends, acc, float(w_)))
    ref = torch.zeros((u_ref.numel(), d))
    ref.index_add_(0, inv[perm], torch.nan_to_num(bad_grads[pos[perm]].float(), nan=0.0))
    ref.div_(w_)
    hits = int((pos_s == pos_s[0]).sum())
    assert bad == d * hits and torch.equal(acc, ref), "aggregate_bf16 non-finite handling"
    # update_mom8_fast_ext against the torch update with the same noise
    n = 4096
    rows = torch.sort(torch.randperm(rows_total, generator=gen)[:n]).values
    state = {"wq": torch.randint(-127, 128, (rows_total, d), generator=gen, dtype=torch.int8),
             "ws": torch.rand(rows_total, generator=gen) * 1e-2 + 1e-4,
             "m8": torch.randint(-127, 128, (rows_total, d), generator=gen, dtype=torch.int8),
             "ms": torch.rand(rows_total, generator=gen) * 1e-5,
             "v8": torch.randint(0, 256, (rows_total, d), generator=gen, dtype=torch.uint8),
             "vs": torch.rand(rows_total, generator=gen) * 1e-8}
    state["v8"][rows[:64]] = 0   # rows whose second moments start at exactly zero
    state["ms"][rows[:64]] = 0.0
    g = torch.randn((n, d), generator=gen) * 1e-4
    step = torch.full((n,), 3e-3)
    r1, r2 = torch.rand((n, d), generator=gen), torch.rand((n, d), generator=gen)
    args = (0.8, 0.995, math.sqrt(1 - 0.995 ** 50), 1e-10, t.MOM8_V_RES, t.MOM8_STEP_CAP)
    nat = {k: v.clone() for k, v in state.items()}
    ext.update_mom8_fast_ext(rows, g, nat["wq"], nat["ws"], nat["m8"], nat["ms"], nat["v8"], nat["vs"], step, r1, r2, *args)
    q, scale, mq, s_m, vc, vmax = ref_update(*(state[k][rows] for k in ("wq", "ws", "m8", "ms", "v8", "vs")), g, step,
                                             r1, r2, *args)
    codes = []
    for name, got, want in (("wq", nat["wq"][rows], q), ("m8", nat["m8"][rows], mq), ("v8", nat["v8"][rows], vc)):
        diff = (got.to(torch.int32) - want.to(torch.int32)).abs()
        exact = float((diff == 0).float().mean())
        assert int(diff.max()) <= 1 and exact > 0.99, (name, int(diff.max()), exact)
        codes.append(f"{name} {100 * exact:.3f}% exact")
    for name, got, want in (("ws", nat["ws"][rows], scale), ("ms", nat["ms"][rows], s_m), ("vs", nat["vs"][rows], vmax)):
        rel = float(((got - want).abs() / want.abs().clamp_min(1e-38)).max())
        assert rel < 1e-4, (name, rel)
    untouched = torch.ones(rows_total, dtype=torch.bool)
    untouched[rows] = False
    assert all(torch.equal(nat[k][untouched], state[k][untouched]) for k in state), "rows outside the update changed"
    # update_mom8_fast (counter-based noise) == update_mom8_fast_ext fed that noise
    seed = (97 * 1_000_003 + 5 * 100_003 + 50) & 0xFFFFFFFF
    u1, u2 = torch.empty(n * d), torch.empty(n * d)
    ext.noise_u01(u1, seed, 0)
    ext.noise_u01(u2, seed, 1)
    a = {k: v.clone() for k, v in state.items()}
    b = {k: v.clone() for k, v in state.items()}
    ext.update_mom8_fast(rows, g, a["wq"], a["ws"], a["m8"], a["ms"], a["v8"], a["vs"], step, seed, *args)
    ext.update_mom8_fast_ext(rows, g, b["wq"], b["ws"], b["m8"], b["ms"], b["v8"], b["vs"], step, u1.view(n, d),
                             u2.view(n, d), *args)
    assert all(torch.equal(a[k], b[k]) for k in state), "counter-based noise path differs"
    assert 0.0 <= float(u1.min()) and float(u1.max()) < 1.0 and abs(float(u1.mean()) - 0.5) < 0.01
    # informational: one rank's update of ~94K rows (103's rows per owner per update)
    big = 1 << 20
    tab = {"wq": torch.zeros((big, d), dtype=torch.int8), "ws": torch.zeros(big), "m8": torch.zeros((big, d), dtype=torch.int8),
           "ms": torch.zeros(big), "v8": torch.zeros((big, d), dtype=torch.uint8), "vs": torch.zeros(big)}
    rows94 = torch.sort(torch.randperm(big, generator=gen)[:94000]).values
    g94 = torch.randn((94000, d), generator=gen) * 1e-4
    t1 = time.perf_counter()
    ext.update_mom8_fast(rows94, g94, tab["wq"], tab["ws"], tab["m8"], tab["ms"], tab["v8"], tab["vs"],
                         torch.full((94000,), 3e-3), seed, *args)
    upd_ms = 1e3 * (time.perf_counter() - t1)
    return (f"PASS: extension built in {build_s:.1f} s; gather_dequant, group_keys (keys < 2^29 and < 2^40) and "
            f"aggregate_bf16 equal the torch passes exactly (a NaN entry counted {bad} times and read as 0); "
            f"update_mom8_fast_ext vs the torch update with the same noise: codes within 1 ({', '.join(codes)}), row "
            f"scales within 1e-4 relative, rows outside the update untouched; update_mom8_fast == update_mom8_fast_ext "
            f"fed noise_u01 (bitwise); informational: {upd_ms:.1f} ms for 94,000 rows on one thread")


SMALL = dict(sequence_len=64, n_layer=6, n_head=6, n_embd=768, value_embeds=2, hostmem_rows=16384, hostmem_dim=64,
             hostmem_canon=False)
SMALL_SPEC = ((3, 5), (17, 19), (7, 11, 13, 23), (29, 31, 37, 41), (43, 47, 53), (59, 61, 67), (71, 73, 79), (83, 89, 97))
STEPS = 6


def hostmem_run(t, spec, prime, inputs, grads=None):
    """One small HostMemory run (gathers, pushes, drain, a read-only gather of the final tables, export) with heads `spec`.

    grads: per-step gradients to feed; None draws them from the gathered rows.
    Returns (gathers per step, gradients fed, final gather, exported tables, config)."""
    import torch
    t.COMPUTE_DTYPE = torch.float32
    t.HOSTMEM_NATIVE_BUILD_ROOT = str(BUILD)
    config = t.GPTConfig(**{**t.asdict(t.build_config()), **SMALL, "hostmem_heads": len(spec), "hostmem_prime": prime,
                            "hostmem_spec": spec, "vocab_size": t.TOKENIZER_VOCAB_SIZE})
    t.HOSTMEM_EXTERNAL = True
    mems, fed = [], []
    with tempfile.TemporaryDirectory() as root:
        os.environ["HOSTMEM_SHM_ROOT"] = root
        hm = t.HostMemory(config, 2, 64, torch.device("cpu"), None)
        hm.gather(inputs)
        for s in range(STEPS):
            mem = hm.mem.detach().clone()
            mems.append(mem)
            if grads is None:
                grad = (0.25 * mem.float() - 0.004
                        + 0.01 * torch.randn(mem.shape, generator=torch.Generator().manual_seed(900 + s))).to(mem.dtype)
            else:
                grad = grads[s].contiguous()
            fed.append(grad)
            hm.mem.grad = grad
            hm.gather(inputs)
            hm.push(s, 1.0)
        hm.drain()
        hm._applied = hm._published - 1 - t.HOSTMEM_STALENESS   # after drain: one read-only gather of the final tables
        final = hm.gather(inputs).detach().clone()
        tables = hm.export()
        report = hm.report()
        hm.close()
    os.environ.pop("HOSTMEM_SHM_ROOT", None)
    t.HOSTMEM_EXTERNAL = False
    return mems, fed, final, tables, config, report


def cosine(a, b) -> float:
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    return float((a @ b) / (a.norm() * b.norm()).clamp_min(1e-30))


def check_hostmem() -> str:
    import torch
    prime = next(n for n in range(SMALL["hostmem_rows"] - 1 - 2, 0, -1) if is_prime(n))
    g = torch.Generator().manual_seed(1091)
    seq = torch.randint(0, 40, (1, 65), generator=g)   # a small alphabet: contexts recur, rows get repeated gradients
    inputs = seq.repeat(2, 1)[:, :-1].contiguous()
    # (a) reference layout: bitwise run 103's
    p = load(PARENT / "train.py", "t103h")
    t_ref = load(RUN / "train.py", "t109r")
    t_ref.TABLE_INT8, t_ref.TABLE_SAVE_FP8 = False, False
    mems_p, fed, final_p, tables_p, _, _ = hostmem_run(p, SMALL_SPEC, prime, inputs)
    mems_r, _, final_r, tables_r, _, report_r = hostmem_run(t_ref, SMALL_SPEC, prime, inputs, grads=fed)
    same = (all(torch.equal(a, b) for a, b in zip(mems_p, mems_r)) and torch.equal(final_p, final_r)
            and sorted(tables_p) == sorted(tables_r) and all(torch.equal(tables_p[k], tables_r[k]) for k in tables_p))
    assert same, "the reference path differs from run 103's HostMemory"
    assert "detail gather:" in report_r
    # (b) int8 tables (and the fp8 export) fed the same gradients
    t8 = load(RUN / "train.py", "t109i")
    mems_8, _, final_8, tables_8, config8, report_8 = hostmem_run(t8, SMALL_SPEC, prime, inputs, grads=fed)
    assert t8._NATIVE and "detail gather:" in report_8, "the int8 run did not use the C++ kernels"
    # the gathers of batches 0-2 read the zero tables (two updates of staleness): compare those after an update landed
    pairs = [(a, b) for a, b in zip(mems_r, mems_8) if bool(a.any())]
    assert len(pairs) == STEPS - 1 - t8.HOSTMEM_STALENESS and all(not bool(a.any()) for a in mems_8[:STEPS - len(pairs)])
    cos_gathers = [cosine(a, b) for a, b in pairs]
    cos_final = cosine(final_r, final_8)
    rel_final = float((final_r.float() - final_8.float()).norm() / final_r.float().norm())
    assert all(v > 0.98 for v in cos_gathers) and cos_final > 0.98 and rel_final < 0.2, (cos_gathers, cos_final, rel_final)
    assert all(v.dtype == torch.float8_e4m3fn for v in tables_8.values()) and len(tables_8) == len(SMALL_SPEC)
    # the scoring model with fp8 tables reads the export back as the final training gather, within fp8 rounding
    assert config8.hostmem_table_dtype == "fp8"
    scoring = t8.GPT(config8)
    scoring.init_weights()
    assert all(table.weight.dtype == torch.float8_e4m3fn for table in scoring.hostmem)
    state = scoring.state_dict()
    state.update(tables_8)
    scoring.load_state_dict(state, strict=True)
    looked = scoring.hostmem_lookup(inputs).detach()
    assert looked.dtype == torch.bfloat16
    # e4m3 keeps 3 mantissa bits: a rounding error up to 1/16 of each value (RMS ~3.6%), coarser below 2^-6
    err = float((looked.float() - final_8.float()).norm() / final_8.float().norm())
    signs = float((torch.sign(looked.float()) == torch.sign(final_8.float())).float().mean())
    assert err < 0.07 and signs > 0.99, (err, signs)
    loss = scoring(inputs, torch.roll(inputs, -1, dims=1))
    assert math.isfinite(float(loss.detach()))
    return (f"PASS: small scale (rows 16384, prime {prime}, 8 heads), {STEPS} updates: (a) with TABLE_INT8 and "
            f"TABLE_SAVE_FP8 off the gathers, final gather and exported tables are bitwise run 103's for the same "
            f"gradients; (b) the int8 tables fed those gradients follow the reference (cosine of the gathered rows "
            f"{min(cos_gathers):.4f}-{max(cos_gathers):.4f}, final gather {cos_final:.4f}, relative L2 {rel_final:.4f}); "
            f"their fp8 export (dtype float8_e4m3fn) read through the scoring GPT's fp8 tables equals the final training "
            f"gather within fp8 rounding (relative L2 {err:.4f}); a scoring forward is finite")


def check_prepare() -> str:
    lifted = ROOT / "autoresearch/runs/00-baseline/support/submission_check_static_2026_10_25.py"
    out = subprocess.run([sys.executable, "-I", str(lifted), str(ROOT / "prepare.py"), str(RUN / "train.py"),
                          str(RUN / "inference.py"), LAUNCH], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.strip() == "check passed", out.stdout + out.stderr
    return "check passed (prepare.check_submission, lifted without torch)"


def check_ruff() -> str:
    ruff = Path(sys.executable).with_name("ruff")
    out = subprocess.run([str(ruff), "check", str(RUN / "train.py"), str(RUN / "support/check_109.py"),
                          str(RUN / "support/port109.py")], capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stdout + out.stderr
    return out.stdout.strip().splitlines()[-1]


def main() -> int:
    checks = {"source": check_source(), "check_109.py defaults (CPU)": check_defaults(),
              "check_109.py native (CPU)": check_native(), "check_109.py hostmem (CPU)": check_hostmem(),
              "prepare.py check": check_prepare(), "ruff": check_ruff()}
    for name, result in checks.items():
        print(f"{name}: {result}")
    result = {"status": "passed", "source_sha256": sha(RUN / "train.py"), "inference_sha256": sha(RUN / "inference.py"),
              "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "checks": checks,
              "not_checked": "No device check. The device graph is run 103's (the gathered rows still cross as bf16), but "
                             "the extension's build on all 64 ranks under one file lock, the host timing at 64 ranks, the "
                             "loss at matched updates and the fp8 finalization time are measured on the device: the probe "
                             "onebyte-01 against run 103's deterministic trajectory, then the four-hour run's finalization."}
    (RUN / "artifacts/local-checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
