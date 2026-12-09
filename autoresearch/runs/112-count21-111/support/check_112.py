"""CPU checks for 112-count21-111 (no device; run with TORCH_DEVICE_BACKEND_AUTOLOAD=0 and the venv's bin on PATH, whose
ninja builds run 109's C++ extension).

source:   train.py is exactly run 111's source (492da191...) with support/port112.py's eight anchored edits; inference.py is
          run 111's (= run 103's).
defaults: imported on the CPU, the config is run 111's with the first 21 of its hashed heads and run 106's count memory
          (every count field equal to 106's config: orders 6, 8, 12 and 94's slots, chunk bits, seed, kept rows, minimum
          counts, pruning, count gate off) and canonical keys: 21 + 3 = 24 heads x 64 = 1,536 columns = n_embd; the gated
          blocks' 21 hashed heads (1,344 columns) satisfy the fused QKV-gate kernel's assertion; int8 tables with count
          heads accepted; reserve 420 s.
rows:     hostmem_rows gives the 21 hashed heads exactly run 111's first 21 heads' rows.
hostmem:  run 106's end-to-end count-memory round on the one-byte tables (C++ kernels) at small scale with the memory vector
          as wide as the model (2 hashed + 2 count heads x 64 = n_embd 256), for two alphabets: the counts grow, the
          compaction keeps rows (at both orders for alphabet 6), the scoring lookup of the export reads the count heads'
          rows exactly as the training gather did (bf16) and the hashed rows within fp8 rounding.
prepare:  prepare.py's submission check passes for the plain launch command (00-baseline's torch-free lift of it).
Writes artifacts/local-checks.json only when every check passes.
Usage: PATH=<venv>/bin:$PATH TORCH_DEVICE_BACKEND_AUTOLOAD=0 python autoresearch/runs/112-count21-111/support/check_112.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "autoresearch/runs/112-count21-111"
PARENT = ROOT / "autoresearch/runs/111-heads24-109"
PARENT_SHA = "492da1910705dc05facaadc4eec41052f873f939efd80a2dc983f1ae6fb7248c"
RUN106 = ROOT / "autoresearch/runs/106-countmem-103"
RUN106_SHA = "4134bfc18e8c25d4162bf712108b529e1784fcc04ae4411c83ef1f648e769310"
LAUNCH = "NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py"
COUNT_FIELDS = ("count_orders", "count_slots", "count_chunk_bits", "count_seed", "count_keep", "count_min", "count_prune",
                "count_gate", "hostmem_canon")
BUILD = Path(tempfile.mkdtemp(prefix="check112-native-"))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def check_source() -> str:
    assert sha(PARENT / "train.py") == PARENT_SHA, "run 111's source changed"
    port = load(RUN / "support/port112.py", "port112")
    out = (PARENT / "train.py").read_text()
    for i, (old, new) in enumerate(port.EDITS):
        assert out.count(old) == 1, f"edit {i}: anchor not unique"
        out = out.replace(old, new)
    assert out == (RUN / "train.py").read_text(), "train.py is not run 111's source plus port112.py's edits"
    assert (RUN / "inference.py").read_bytes() == (PARENT / "inference.py").read_bytes(), "inference.py differs from 111's"
    return f"PASS: run 111's source plus exactly port112.py's {len(port.EDITS)} anchored edits; inference.py identical"


def check_defaults_and_rows() -> tuple[str, str]:
    import torch
    assert not [k for k in os.environ if k.startswith(("R9", "R10"))], "probe switches are set"
    assert sha(RUN106 / "train.py") == RUN106_SHA, "run 106's source changed"
    m, p, q = load(RUN / "train.py", "t112d"), load(PARENT / "train.py", "t111d"), load(RUN106 / "train.py", "t106d")
    c, cp, cq = m.build_config(), p.build_config(), q.build_config()
    assert m.HOSTMEM_HEADS == p.HOSTMEM_HEADS[:21] and len(m.HOSTMEM_HEADS) == 21
    assert all(getattr(c, f) == getattr(cq, f) for f in COUNT_FIELDS), {f: (getattr(c, f), getattr(cq, f)) for f in COUNT_FIELDS}
    want = {**p.asdict(cp), "hostmem_heads": 24, "hostmem_spec": tuple(p.HOSTMEM_HEADS[:21]),
            **{f: getattr(cq, f) for f in COUNT_FIELDS}}
    assert m.asdict(c) == want, "config differs beyond the heads, the count memory and canonical keys"
    assert c.hostmem_canon and c.count_orders == (6, 8, 12) and not c.count_gate and c.om_orders == ()
    assert m.TABLE_INT8 and c.hostmem_table_dtype == "fp8" and m.HOSTMEM_RESERVE_SECONDS == 420.0
    assert m.COUNT_SWITCH == q.COUNT_SWITCH == 0.0
    kd = c.hostmem_heads * c.hostmem_dim
    hashed = len(c.hostmem_spec) * c.hostmem_dim
    assert m.mem_width(c) == kd == 1536 == c.n_embd and hashed == 1344 and 512 % c.hostmem_dim == 0
    assert (2 * c.n_embd) % 512 == 0 and hashed <= c.n_embd
    defaults = ("PASS: config is run 111's with its first 21 hashed heads, run 106's count memory (every count field equal "
                "to 106's config: orders 6, 8, 12, 94's slots, chunk bits, seed, kept rows, minimum counts, pruning, count "
                "gate off, compaction at the end) and canonical keys; 21 + 3 = 24 heads x 64 = 1,536 columns = n_embd, the "
                "gated blocks' 1,344 hashed columns within the fused QKV-gate kernel's assertion; int8 tables, fp8 export; "
                "reserve 420 s")
    g = torch.Generator().manual_seed(112)
    x = torch.randint(0, 32768, (3, 96), generator=g)
    got = m.hostmem_rows(x, m.HOSTMEM_HEADS, m.HOSTMEM_PRIME, m.HOSTMEM_ROWS)
    ref = p.hostmem_rows(x, p.HOSTMEM_HEADS, p.HOSTMEM_PRIME, p.HOSTMEM_ROWS)
    assert torch.equal(got, ref[..., :21])
    return defaults, "PASS: the 21 hashed heads index exactly run 111's first 21 heads' rows"


def count_round(alphabet: int, need_order3: bool) -> str:
    import torch
    t = load(RUN / "train.py", f"t112c{alphabet}")
    t.COMPUTE_DTYPE = torch.float32
    t.COUNT_KEYS = 1 << 12
    t.HOSTMEM_NATIVE_BUILD_ROOT = str(BUILD)
    base = t.asdict(t.build_config())
    small = dict(vocab_size=t.TOKENIZER_VOCAB_SIZE, sequence_len=64, n_layer=6, n_head=2, n_embd=256, value_embeds=2,
                 hostmem_heads=4, hostmem_rows=16384, hostmem_dim=64, hostmem_prime=16381, hostmem_spec=((3, 5), (7, 11, 13)),
                 count_orders=(2, 3), count_slots=(4093, 4093), count_chunk_bits=12, count_seed=5, count_keep=(4096, 4096),
                 count_min=(1, 1), count_prune=True, count_gate=False, hostmem_canon=False)
    config = t.GPTConfig(**{**base, **small})
    assert config.hostmem_heads * config.hostmem_dim == config.n_embd
    g = torch.Generator().manual_seed(106)
    seq = torch.randint(0, alphabet, (1, 65), generator=g)
    window = seq.repeat(2, 1)
    inputs, targets = window[:, :-1].contiguous(), window[:, 1:].contiguous()
    steps = 5
    t.HOSTMEM_EXTERNAL = True
    with tempfile.TemporaryDirectory() as root:
        os.environ["HOSTMEM_SHM_ROOT"] = root
        hm = t.HostMemory(config, 2, 64, torch.device("cpu"), None)
        assert hm.int8 and hm.native is not None and hm.count_heads == 2
        warm = [hm.observe(inputs, targets) for _ in range(8)]
        counts = [hm.observe(inputs, targets) for _ in range(steps + 1)]
        hits = [int(h.sum()) for h, _ in warm + counts]
        hm.gather(inputs, counts[0])
        for s in range(steps):
            grad = (0.25 * hm.mem.detach().float() - 0.004
                    + 0.01 * torch.randn(hm.mem.shape, generator=torch.Generator().manual_seed(700 + s)))
            hm.mem.grad = grad.to(hm.mem.dtype)
            hm.gather(inputs, counts[s + 1])
            hm.push(s, 1.0)
        hm.drain()
        stats = hm.compact_counts()
        final = hm.count.observe(inputs)
        hm._applied = hm._published - 1 - t.HOSTMEM_STALENESS
        ref = hm.gather(inputs, final).float().clone()
        tables = hm.export()
        hm.close()
    os.environ.pop("HOSTMEM_SHM_ROOT", None)
    t.HOSTMEM_EXTERNAL = False
    scoring = t.GPT(config)
    scoring.init_weights()
    state = scoring.state_dict()
    state.update(tables)
    scoring.load_state_dict(state, strict=True)
    looked = scoring.hostmem_lookup(inputs).detach().float()
    d = 64
    count_exact = torch.equal(looked[..., 2 * d:], ref[..., 2 * d:])
    hashed_err = float((looked[..., :2 * d] - ref[..., :2 * d]).norm() / ref[..., :2 * d].norm())
    dtypes = {k: str(v.dtype) for k, v in tables.items() if k.startswith("hostmem.")}
    ok = (count_exact and hashed_err < 0.07 and bool((ref[..., 2 * d:] != 0).any()) and hits[-1] > hits[0] == 0
          and stats["kept"][0] > 0 and (stats["kept"][1] > 0 or not need_order3)
          and dtypes["hostmem.0.weight"] == "torch.float8_e4m3fn" and dtypes["hostmem.2.weight"] == "torch.bfloat16")
    assert ok, (count_exact, hashed_err, hits, stats, dtypes)
    return (f"alphabet {alphabet}: count hits per observe {hits[0]} -> {hits[-1]}, compaction kept {stats['kept']}; count "
            f"rows read back exactly (bf16), hashed rows within fp8 (relative L2 {hashed_err:.4f})")


def check_hostmem() -> str:
    return "PASS: " + " || ".join(count_round(a, need_order3=a == 6) for a in (40, 6))


def check_prepare() -> str:
    lifted = ROOT / "autoresearch/runs/00-baseline/support/submission_check_static_2026_10_25.py"
    out = subprocess.run([sys.executable, "-I", str(lifted), str(ROOT / "prepare.py"), str(RUN / "train.py"),
                          str(RUN / "inference.py"), LAUNCH], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.strip() == "check passed", out.stdout + out.stderr
    return "check passed (prepare.check_submission, lifted without torch)"


def check_ruff() -> str:
    ruff = Path(sys.executable).with_name("ruff")
    out = subprocess.run([str(ruff), "check", str(RUN / "train.py"), str(RUN / "support/check_112.py"),
                          str(RUN / "support/port112.py")], capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stdout + out.stderr
    return out.stdout.strip().splitlines()[-1]


def main() -> int:
    source = check_source()
    defaults, rows = check_defaults_and_rows()
    checks = {"source": source, "check_112.py defaults (CPU)": defaults, "check_112.py rows (CPU)": rows,
              "check_112.py hostmem (CPU)": check_hostmem(), "prepare.py check": check_prepare(), "ruff": check_ruff()}
    for name, result in checks.items():
        print(f"{name}: {result}")
    result = {"status": "passed", "source_sha256": sha(RUN / "train.py"), "inference_sha256": sha(RUN / "inference.py"),
              "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "checks": checks,
              "not_checked": "No device check: the count heads on the one-byte tables at 64 ranks, the 21 + 3 head device "
                             "graph, the count memory's host time next to 21 hashed heads and the finalization time are "
                             "measured on the device (the screen count21-01, then a four-hour run)."}
    (RUN / "artifacts/local-checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
