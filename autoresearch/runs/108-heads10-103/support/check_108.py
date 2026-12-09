"""CPU checks for 108-heads10-103 (no device; run with TORCH_DEVICE_BACKEND_AUTOLOAD=0).

source:   train.py is run 103's source (f10fa954...) with exactly one edit, the HOSTMEM_HEADS statement (and its comment):
          run 85's two 5-gram heads (run 105's heads 6 and 7) are appended as heads 8 and 9; inference.py is run 103's.
defaults: imported on the CPU, the config is run 103's with 10 hashed heads (orders 2, 2, 4, 4, 3, 3, 3, 3, 5, 5), heads 0-7
          exactly run 103's and heads 8-9 exactly run 105's 5-gram heads, every multiplier in [prime/8, prime), the reserved
          rows above the hash range; the 640-column memory vector satisfies the fused QKV-gate kernel's shape assertion
          (whole 64-column heads per 512-column V block, at most n_embd columns); everything else run 103 checks holds.
rows:     hostmem_rows gives heads 0-7 exactly run 103's rows and heads 8-9 exactly run 105's heads 6-7 rows.
hostmem:  HostMemory end to end in one process at small scale with 10 heads of these orders, and with only the first 8
          heads fed the same gradient columns: the 10-head run's first 8 heads gather and export bitwise what the 8-head
          run does at every step (an added head does not change the others), the exported tables read through the scoring
          GPT's hostmem_lookup equal the training gather, and a scoring forward and backward is finite with a nonzero
          gradient on every head's table.
prepare:  prepare.py's submission check passes for the plain launch command (00-baseline's torch-free lift of it).
Writes artifacts/local-checks.json only when every check passes.
Usage: TORCH_DEVICE_BACKEND_AUTOLOAD=0 python autoresearch/runs/108-heads10-103/support/check_108.py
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
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "autoresearch/runs/108-heads10-103"
PARENT = ROOT / "autoresearch/runs/103-layouts-noom-97"
PARENT_SHA = "f10fa954244ac6312db740433ff8cc28aa68c50a4f67e087b1263316ff64333a"
RUN105 = ROOT / "autoresearch/runs/105-orders5-103"
RUN105_SHA = "d2d76e5b61969804b45e0a4635e6291ae1a1ad5ffaeee6846ce914276847e8a3"
LAUNCH = "NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py"
HEADS_103 = ("HOSTMEM_HEADS = ((45174856, 29558340), (17239693, 45761885), (13140513, 29325663, 37553297, 24914149), "
             "(61200178, 38298074, 28121377, 25574369),\n"
             "                 (42299560, 21321716, 56295449), (59524555, 37638516, 19504623),\n"
             "                 (18766443, 62532714, 67015473), (52503613, 15604122, 41478665))\n")
HEADS_108 = ("# 108 (103 plus 85's pair): run 85's two 5-gram heads (random.Random(85), uniform in [prime/8, prime); run 105's "
             "heads\n"
             "# 6 and 7) are added as heads 8 and 9 instead of replacing the trigram heads; orders 2, 2, 4, 4, 3, 3, 3, 3, 5, 5.\n"
             "# Same rows and dimensions per head; two more tables (about 86 GB more /dev/shm) and a quarter more row work per "
             "update.\n"
             "HOSTMEM_HEADS = ((45174856, 29558340), (17239693, 45761885), (13140513, 29325663, 37553297, 24914149), "
             "(61200178, 38298074, 28121377, 25574369),\n"
             "                 (42299560, 21321716, 56295449), (59524555, 37638516, 19504623),\n"
             "                 (18766443, 62532714, 67015473), (52503613, 15604122, 41478665),\n"
             "                 (21782778, 55452488, 49664088, 63425959, 15576659), (29922025, 21278658, 23321757, 39340633, "
             "60556189))\n")
ORDERS = (2, 2, 4, 4, 3, 3, 3, 3, 5, 5)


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
    parent = (PARENT / "train.py").read_text()
    assert sha(PARENT / "train.py") == PARENT_SHA, "run 103's source changed"
    assert parent.count(HEADS_103) == 1
    assert parent.replace(HEADS_103, HEADS_108) == (RUN / "train.py").read_text(), "train.py is not 103's plus the one edit"
    assert (RUN / "inference.py").read_bytes() == (PARENT / "inference.py").read_bytes(), "inference.py differs from 103's"
    return "PASS: run 103's source plus exactly the HOSTMEM_HEADS edit (heads 8 and 9 appended); inference.py identical"


def check_defaults_and_rows() -> tuple[str, str]:
    import torch
    assert not [k for k in os.environ if k.startswith(("R9", "R10"))], "probe switches are set"
    assert sha(RUN105 / "train.py") == RUN105_SHA, "run 105's source changed"
    m, p, q = load(RUN / "train.py", "t108"), load(PARENT / "train.py", "t103"), load(RUN105 / "train.py", "t105")
    orders = tuple(len(h) for h in m.HOSTMEM_HEADS)
    assert orders == ORDERS, orders
    assert m.HOSTMEM_HEADS[:8] == p.HOSTMEM_HEADS and m.HOSTMEM_HEADS[8:] == q.HOSTMEM_HEADS[6:]
    prime, rows = m.HOSTMEM_PRIME, m.HOSTMEM_ROWS
    assert all(prime // 8 <= c < prime for h in m.HOSTMEM_HEADS for c in h)
    assert rows - 1 - (max(orders) - 2) >= prime, "reserved rows overlap the hash range"
    c, cp = m.build_config(), p.build_config()
    want = {**p.asdict(cp), "hostmem_heads": 10, "hostmem_spec": tuple(tuple(h) for h in m.HOSTMEM_HEADS)}
    assert m.asdict(c) == want, "the config differs from 103's beyond the two added heads"
    assert c.count_orders == () and c.om_orders == () and not c.hostmem_canon and c.engram_gate and c.engram_on_h
    assert m.BRACKETS and m.RELAY and m.QA_REPEAT and not m.DOC_MASK and m.HOSTMEM_ROWOPT == "global"
    assert m.HOSTMEM_RESERVE_SECONDS == p.HOSTMEM_RESERVE_SECONDS == 75.0
    kd, dh, width = c.hostmem_heads * c.hostmem_dim, c.hostmem_dim, m.mem_width(c)
    assert width == kd == 640 and kd <= c.n_embd and 512 % dh == 0 and (2 * c.n_embd) % 512 == 0
    defaults = (f"PASS: config is run 103's with 10 hashed heads, orders {list(orders)}; heads 0-7 run 103's, heads 8-9 run "
                f"105's 5-gram heads; multipliers in [prime/8, prime), reserved rows above the hash range; memory vector "
                f"{kd} columns <= n_embd {c.n_embd} in whole {dh}-column heads per 512-column V block (the fused QKV-gate "
                f"kernel's assertion); no count/OM heads, layouts on, global row optimizer, reserve 75 s")
    g = torch.Generator().manual_seed(108)
    x = torch.randint(0, 32768, (3, 96), generator=g)
    got = m.hostmem_rows(x, m.HOSTMEM_HEADS, prime, rows)
    ref = p.hostmem_rows(x, p.HOSTMEM_HEADS, prime, rows)
    ref5 = q.hostmem_rows(x, q.HOSTMEM_HEADS, prime, rows)
    assert got.shape == (3, 96, 10) and torch.equal(got[..., :8], ref) and torch.equal(got[..., 8:], ref5[..., 6:])
    assert int(got.min()) >= 0 and int(got.max()) < rows
    return defaults, "PASS: heads 0-7 index exactly run 103's rows, heads 8-9 exactly run 105's 5-gram rows; all in range"


SMALL = dict(sequence_len=64, n_layer=6, n_head=6, n_embd=768, value_embeds=2, hostmem_rows=16384, hostmem_dim=64,
             hostmem_canon=False)
SMALL_SPEC = ((3, 5), (17, 19), (7, 11, 13, 23), (29, 31, 37, 41), (43, 47, 53), (59, 61, 67), (71, 73, 79), (83, 89, 97),
              (101, 103, 107, 109, 113), (127, 131, 137, 139, 149))
STEPS = 6


def hostmem_run(t, spec, prime, inputs, grads=None):
    """One small HostMemory run (gathers, pushes, drain, a read-only gather of the final tables, export) with heads `spec`.

    grads: per-step gradients to feed (their first len(spec) * 64 columns); None draws them from the gathered rows.
    Returns (gathers per step, gradients fed, final gather, exported tables, config)."""
    import torch
    t.COMPUTE_DTYPE = torch.float32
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
                        + 0.01 * torch.randn(mem.shape, generator=torch.Generator().manual_seed(800 + s))).to(mem.dtype)
            else:
                grad = grads[s][..., :mem.shape[-1]].contiguous()
            fed.append(grad)
            hm.mem.grad = grad
            hm.gather(inputs)
            hm.push(s, 1.0)
        hm.drain()
        hm._applied = hm._published - 1 - t.HOSTMEM_STALENESS   # after drain: one read-only gather of the final tables
        final = hm.gather(inputs).detach().clone()
        tables = hm.export()
        hm.close()
    os.environ.pop("HOSTMEM_SHM_ROOT", None)
    t.HOSTMEM_EXTERNAL = False
    return mems, fed, final, tables, config


def check_hostmem() -> str:
    import torch
    t = load(RUN / "train.py", "t108h")
    prime = next(n for n in range(SMALL["hostmem_rows"] - 1 - (max(ORDERS) - 2), 0, -1) if is_prime(n))
    assert tuple(len(h) for h in SMALL_SPEC) == ORDERS
    g = torch.Generator().manual_seed(1080)
    seq = torch.randint(0, 40, (1, 65), generator=g)   # a small alphabet: contexts recur, rows get repeated gradients
    inputs = seq.repeat(2, 1)[:, :-1].contiguous()
    mems10, fed10, final10, tables10, config = hostmem_run(t, SMALL_SPEC, prime, inputs)
    mems8, _, final8, tables8, _ = hostmem_run(t, SMALL_SPEC[:8], prime, inputs, grads=fed10)
    cols = 8 * SMALL["hostmem_dim"]
    same_gathers = all(torch.equal(a[..., :cols], b) for a, b in zip(mems10, mems8))
    same_final = torch.equal(final10[..., :cols], final8)
    same_tables = sorted(tables8) == [f"hostmem.{k}.weight" for k in range(8)] and \
        all(torch.equal(tables10[k], tables8[k]) for k in tables8)
    trained = [bool((tables10[f"hostmem.{k}.weight"] != 0).any()) for k in range(10)]
    scoring = t.GPT(config)
    scoring.init_weights()
    state = scoring.state_dict()
    state.update(tables10)
    scoring.load_state_dict(state, strict=True)
    looked = scoring.hostmem_lookup(inputs).float()
    same_lookup = torch.equal(looked, final10.float())
    # A training-style forward (the rows as a leaf, as HostMemory feeds them) with the gated blocks' memory gains set
    # nonzero, so the CPU Engram gate runs with K = 10: every head's columns and gate scalars receive a gradient. The
    # zero-initialized matrices (LM head, output projections) get small random weights, otherwise no gradient reaches the
    # values at initialization.
    gated = [b.attn for b in scoring.transformer.h if b.attn.mem_gain is not None and b.attn.mem_ctx is not None]
    with torch.no_grad():
        gen = torch.Generator().manual_seed(1081)
        for name, w in scoring.named_parameters():
            if w.dim() == 2 and not name.startswith("hostmem") and not bool(w.any()):
                w.copy_(0.02 * torch.randn(w.shape, generator=gen))
        for a in gated:
            a.mem_gain.fill_(0.5)
    leaf = final10.clone().requires_grad_(True)
    targets = torch.roll(inputs, -1, dims=1)
    loss = scoring(inputs, targets, mem=leaf)
    loss.backward()
    lv = float(loss.detach())
    d = SMALL["hostmem_dim"]
    head_grads = [float(leaf.grad[..., k * d:(k + 1) * d].abs().sum()) for k in range(10)]
    ctx_ok = bool(gated) and all(a.mem_ctx.shape == (2, 10) and bool((a.mem_ctx.grad[1] != 0).all()) for a in gated)
    ok = same_gathers and same_final and same_tables and all(trained) and same_lookup and math.isfinite(lv) \
        and all(v > 0 for v in head_grads) and ctx_ok
    assert ok, (same_gathers, same_final, same_tables, trained, same_lookup, lv, head_grads, ctx_ok)
    return (f"PASS: small scale (rows 16384, prime {prime}), 10 heads of orders {list(ORDERS)} against their first 8 heads fed "
            f"the same gradient columns: over {STEPS} updates the first 8 heads' gathers, final gather and exported tables "
            f"are bitwise equal (an added head leaves the others unchanged); all 10 tables trained; scoring hostmem_lookup == "
            f"training gather; a forward/backward on those rows with the memory gains at 0.5 is finite (loss "
            f"{lv:.4f}), every head's 64 columns get a gradient and each of the {len(gated)} gated blocks' [2, 10] "
            f"gate scalars do (CPU Engram gate with K = 10)")


def check_prepare() -> str:
    lifted = ROOT / "autoresearch/runs/00-baseline/support/submission_check_static_2026_10_25.py"
    out = subprocess.run([sys.executable, "-I", str(lifted), str(ROOT / "prepare.py"), str(RUN / "train.py"),
                          str(RUN / "inference.py"), LAUNCH], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.strip() == "check passed", out.stdout + out.stderr
    return "check passed (prepare.check_submission, lifted without torch)"


def check_ruff() -> str:
    ruff = Path(sys.executable).with_name("ruff")
    out = subprocess.run([str(ruff), "check", str(RUN / "train.py"), str(RUN / "support/check_108.py")],
                         capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stdout + out.stderr
    return out.stdout.strip().splitlines()[-1]


def main() -> int:
    source = check_source()
    defaults, rows = check_defaults_and_rows()
    checks = {"source": source, "check_108.py defaults (CPU)": defaults, "check_108.py rows (CPU)": rows,
              "check_108.py hostmem (CPU)": check_hostmem(), "prepare.py check": check_prepare(), "ruff": check_ruff()}
    for name, result in checks.items():
        print(f"{name}: {result}")
    result = {"status": "passed", "source_sha256": sha(RUN / "train.py"), "inference_sha256": sha(RUN / "inference.py"),
              "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "checks": checks,
              "not_checked": "No device check: the two added heads change the device graph (a 640-column memory vector in "
                             "the gated value columns of layers 0-2 and the final residual), add about 86 GB of /dev/shm "
                             "tables and a quarter more host row work on all 64 ranks. The probe heads10-01 measures the "
                             "update time and the loss against run 103's ctl-01."}
    (RUN / "artifacts/local-checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
