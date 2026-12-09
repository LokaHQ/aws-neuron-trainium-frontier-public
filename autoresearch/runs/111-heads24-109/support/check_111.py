"""CPU checks for 111-heads24-109 (no device; run with TORCH_DEVICE_BACKEND_AUTOLOAD=0 and the venv's bin on PATH, whose
ninja builds run 109's C++ extension).

source:   train.py is exactly run 109's source (3c17a6da...) with support/port111.py's two edits: the 24-head HOSTMEM_HEADS
          statement (with the R97_HEADS_N prefix switch) and the 300 s reserve; inference.py is run 109's (= run 103's).
defaults: imported on the CPU, the config is run 109's with 24 hashed heads: heads 0-7 run 103's, heads 8-9 run 105's 5-gram
          heads (run 108's set), heads 10-23 random.Random(111) draws in [prime/8, prime) of orders 2, 2, 3, 3, 3, 3, 4, 4,
          4, 4, 5, 5, 6, 6; reserved rows above the hash range for order 6; the 1,536-column memory vector satisfies the
          fused QKV-gate kernel's shape assertion (whole 64-column heads per 512-column V block, at most n_embd columns);
          R97_HEADS_N=10 / 16 give the first 10 / 16 heads.
rows:     hostmem_rows gives heads 0-9 exactly run 108's rows; every row is in range.
hostmem:  at small scale with the memory vector as wide as the model (12 heads x 64 = n_embd 768): run 109's int8 tables end
          to end (C++ kernels), their fp8 export read back through the scoring GPT within fp8 rounding, and a forward and
          backward on those rows with the memory gains at 0.5: finite, every head's columns and every gated block's gate
          scalars get a gradient.
prepare:  prepare.py's submission check passes for the plain launch command (00-baseline's torch-free lift of it).
Writes artifacts/local-checks.json only when every check passes.
Usage: PATH=<venv>/bin:$PATH TORCH_DEVICE_BACKEND_AUTOLOAD=0 python autoresearch/runs/111-heads24-109/support/check_111.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import random
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "autoresearch/runs/111-heads24-109"
PARENT = ROOT / "autoresearch/runs/109-onebyte-103"
PARENT_SHA = "3c17a6dac283b119a59b3e8bf95e8fb7bc423a7b1dc978f301ebdc9097de212c"
RUN108 = ROOT / "autoresearch/runs/108-heads10-103"
RUN108_SHA = "7eedf3327c56096c6c9b7b589d6395f66438b0aa77f7968ff858da3ef3c65205"
LAUNCH = "NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py"
NEW_ORDERS = (2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 6, 6)
BUILD = Path(tempfile.mkdtemp(prefix="check111-native-"))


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
    assert sha(PARENT / "train.py") == PARENT_SHA, "run 109's source changed"
    port = load(RUN / "support/port111.py", "port111")
    out = (PARENT / "train.py").read_text()
    for i, (old, new) in enumerate(port.EDITS):
        assert out.count(old) == 1, f"edit {i}: anchor not unique"
        out = out.replace(old, new)
    assert out == (RUN / "train.py").read_text(), "train.py is not run 109's source plus port111.py's edits"
    assert (RUN / "inference.py").read_bytes() == (PARENT / "inference.py").read_bytes(), "inference.py differs from 109's"
    return f"PASS: run 109's source plus exactly port111.py's {len(port.EDITS)} anchored edits; inference.py identical"


def check_defaults_and_rows() -> tuple[str, str]:
    import torch
    assert not [k for k in os.environ if k.startswith(("R9", "R10"))], "probe switches are set"
    assert sha(RUN108 / "train.py") == RUN108_SHA, "run 108's source changed"
    m, p, q = load(RUN / "train.py", "t111d"), load(PARENT / "train.py", "t109d"), load(RUN108 / "train.py", "t108d")
    prime, rows = m.HOSTMEM_PRIME, m.HOSTMEM_ROWS
    rng = random.Random(111)
    new = tuple(tuple(rng.randrange(prime // 8, prime) for _ in range(o)) for o in NEW_ORDERS)
    assert m.HOSTMEM_HEADS == q.HOSTMEM_HEADS + new and len(m.HOSTMEM_HEADS) == 24, "the 24 heads are not 108's + the draws"
    orders = tuple(len(h) for h in m.HOSTMEM_HEADS)
    assert all(prime // 8 <= c < prime for h in m.HOSTMEM_HEADS for c in h)
    assert rows - 1 - (max(orders) - 2) >= prime, "reserved rows overlap the hash range"
    c, cp = m.build_config(), p.build_config()
    assert m.asdict(c) == {**p.asdict(cp), "hostmem_heads": 24, "hostmem_spec": m.HOSTMEM_HEADS}, "config differs beyond the heads"
    assert c.hostmem_table_dtype == "fp8" and m.TABLE_INT8 and c.count_orders == () and c.om_orders == ()
    assert m.HOSTMEM_RESERVE_SECONDS == 300.0 and p.HOSTMEM_RESERVE_SECONDS == 120.0
    kd, dh = c.hostmem_heads * c.hostmem_dim, c.hostmem_dim
    assert m.mem_width(c) == kd == 1536 == c.n_embd and 512 % dh == 0 and (2 * c.n_embd) % 512 == 0
    prefixes = {}
    for n in (10, 16):
        os.environ["R97_HEADS_N"] = str(n)
        try:
            mn = load(RUN / "train.py", f"t111n{n}")
        finally:
            os.environ.pop("R97_HEADS_N")
        assert mn.HOSTMEM_HEADS == m.HOSTMEM_HEADS[:n] and mn.build_config().hostmem_heads == n
        prefixes[n] = [len(h) for h in mn.HOSTMEM_HEADS]
    assert prefixes[10] == [len(h) for h in q.HOSTMEM_HEADS]
    defaults = (f"PASS: config is run 109's with 24 hashed heads (orders {list(orders)}): heads 0-9 run 108's set, heads "
                f"10-23 random.Random(111) draws of orders {list(NEW_ORDERS)}; multipliers in [prime/8, prime), reserved "
                f"rows above the hash range for order 6; memory vector {kd} columns = n_embd in whole {dh}-column heads per "
                f"512-column V block (the fused QKV-gate kernel's assertion); int8 tables, fp8 export, no count/OM heads; "
                f"reserve 300 s (109: 120 s); R97_HEADS_N=10 gives run 108's ten heads, 16 the first sixteen")
    g = torch.Generator().manual_seed(111)
    x = torch.randint(0, 32768, (3, 96), generator=g)
    got = m.hostmem_rows(x, m.HOSTMEM_HEADS, prime, rows)
    ref = q.hostmem_rows(x, q.HOSTMEM_HEADS, prime, rows)
    assert got.shape == (3, 96, 24) and torch.equal(got[..., :10], ref) and int(got.min()) >= 0 and int(got.max()) < rows
    assert all(int(got[:, :o - 1, k].min()) >= prime for k, o in enumerate(orders) if o > 1), "short windows outside the reserve"
    return defaults, "PASS: heads 0-9 index exactly run 108's rows; all 24 heads in range, short windows in the reserved rows"


SMALL = dict(sequence_len=64, n_layer=6, n_head=6, n_embd=768, value_embeds=2, hostmem_rows=16384, hostmem_dim=64,
             hostmem_canon=False)
SMALL_SPEC = ((3, 5), (17, 19), (7, 11, 13, 23), (29, 31, 37, 41), (43, 47, 53), (59, 61, 67), (71, 73, 79), (83, 89, 97),
              (101, 103, 107, 109, 113), (127, 131, 137, 139, 149), (151, 157, 163, 167, 173, 179), (181, 191))
STEPS = 6


def check_hostmem() -> str:
    import torch
    t = load(RUN / "train.py", "t111h")
    t.COMPUTE_DTYPE = torch.float32
    t.HOSTMEM_NATIVE_BUILD_ROOT = str(BUILD)
    prime = next(n for n in range(SMALL["hostmem_rows"] - 1 - 4, 0, -1) if is_prime(n))
    config = t.GPTConfig(**{**t.asdict(t.build_config()), **SMALL, "hostmem_heads": len(SMALL_SPEC), "hostmem_prime": prime,
                            "hostmem_spec": SMALL_SPEC, "vocab_size": t.TOKENIZER_VOCAB_SIZE})
    assert config.hostmem_heads * config.hostmem_dim == config.n_embd == 768
    g = torch.Generator().manual_seed(1110)
    seq = torch.randint(0, 40, (1, 65), generator=g)
    inputs = seq.repeat(2, 1)[:, :-1].contiguous()
    t.HOSTMEM_EXTERNAL = True
    with tempfile.TemporaryDirectory() as root:
        os.environ["HOSTMEM_SHM_ROOT"] = root
        hm = t.HostMemory(config, 2, 64, torch.device("cpu"), None)
        assert hm.int8 and hm.native is not None
        hm.gather(inputs)
        for s in range(STEPS):
            mem = hm.mem.detach().clone()
            grad = (0.25 * mem.float() - 0.004
                    + 0.01 * torch.randn(mem.shape, generator=torch.Generator().manual_seed(1100 + s))).to(mem.dtype)
            hm.mem.grad = grad
            hm.gather(inputs)
            hm.push(s, 1.0)
        hm.drain()
        hm._applied = hm._published - 1 - t.HOSTMEM_STALENESS
        final = hm.gather(inputs).detach().clone()
        tables = hm.export()
        hm.close()
    os.environ.pop("HOSTMEM_SHM_ROOT", None)
    t.HOSTMEM_EXTERNAL = False
    d = SMALL["hostmem_dim"]
    trained = [bool(final[..., k * d:(k + 1) * d].any()) for k in range(len(SMALL_SPEC))]
    assert all(trained) and all(v.dtype == torch.float8_e4m3fn for v in tables.values()), trained
    scoring = t.GPT(config)
    scoring.init_weights()
    state = scoring.state_dict()
    state.update(tables)
    scoring.load_state_dict(state, strict=True)
    looked = scoring.hostmem_lookup(inputs).detach()
    err = float((looked.float() - final.float()).norm() / final.float().norm())
    assert looked.shape[-1] == config.n_embd and err < 0.07, err
    gated = [b.attn for b in scoring.transformer.h if b.attn.mem_gain is not None and b.attn.mem_ctx is not None]
    with torch.no_grad():
        gen = torch.Generator().manual_seed(1111)
        for name, w in scoring.named_parameters():
            if w.dim() == 2 and not name.startswith("hostmem") and not bool(w.any()):
                w.copy_(0.02 * torch.randn(w.shape, generator=gen))
        for a in gated:
            a.mem_gain.fill_(0.5)
    leaf = final.float().to(torch.bfloat16).clone().requires_grad_(True)
    loss = scoring(inputs, torch.roll(inputs, -1, dims=1), mem=leaf)
    loss.backward()
    lv = float(loss.detach())
    head_grads = [float(leaf.grad[..., k * d:(k + 1) * d].abs().sum()) for k in range(len(SMALL_SPEC))]
    k_ = len(SMALL_SPEC)
    ctx_ok = bool(gated) and all(a.mem_ctx.shape == (2, k_) and bool((a.mem_ctx.grad[1] != 0).all()) for a in gated)
    assert math.isfinite(lv) and all(v > 0 for v in head_grads) and ctx_ok, (lv, head_grads, ctx_ok)
    return (f"PASS: small scale with the memory vector as wide as the model ({k_} heads x {d} = n_embd 768, orders "
            f"{[len(h) for h in SMALL_SPEC]}, prime {prime}): the int8 tables (C++ kernels) over {STEPS} updates train every "
            f"head; the fp8 export read through the scoring GPT equals the final training gather within fp8 rounding "
            f"(relative L2 {err:.4f}); a forward/backward on those rows with the memory gains at 0.5 is finite (loss "
            f"{lv:.4f}), every head's columns and each of the {len(gated)} gated blocks' [2, {k_}] gate scalars get a gradient")


def check_prepare() -> str:
    lifted = ROOT / "autoresearch/runs/00-baseline/support/submission_check_static_2026_10_25.py"
    out = subprocess.run([sys.executable, "-I", str(lifted), str(ROOT / "prepare.py"), str(RUN / "train.py"),
                          str(RUN / "inference.py"), LAUNCH], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.strip() == "check passed", out.stdout + out.stderr
    return "check passed (prepare.check_submission, lifted without torch)"


def check_ruff() -> str:
    ruff = Path(sys.executable).with_name("ruff")
    out = subprocess.run([str(ruff), "check", str(RUN / "train.py"), str(RUN / "support/check_111.py"),
                          str(RUN / "support/port111.py")], capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stdout + out.stderr
    return out.stdout.strip().splitlines()[-1]


def main() -> int:
    source = check_source()
    defaults, rows = check_defaults_and_rows()
    checks = {"source": source, "check_111.py defaults (CPU)": defaults, "check_111.py rows (CPU)": rows,
              "check_111.py hostmem (CPU)": check_hostmem(), "prepare.py check": check_prepare(), "ruff": check_ruff()}
    for name, result in checks.items():
        print(f"{name}: {result}")
    result = {"status": "passed", "source_sha256": sha(RUN / "train.py"), "inference_sha256": sha(RUN / "inference.py"),
              "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "checks": checks,
              "not_checked": "No device check. The 24 heads change the device graph: a 1,536-column memory vector (the "
                             "fused QKV-gate kernel's full V width, three 512-column blocks), 24 per-head gates per gated "
                             "block and 3x the host-to-device rows. The probe heads24-01 measures the update time and the "
                             "loss against run 109's onebyte-01 (and 103's ctl-01)."}
    (RUN / "artifacts/local-checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
