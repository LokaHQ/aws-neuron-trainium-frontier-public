"""CPU checks for 107-signhash-103 (no device; run with TORCH_DEVICE_BACKEND_AUTOLOAD=0).

source:   train.py is run 103's source (f10fa954...) plus exactly the nine hunks of support/train-103-to-107.diff (signed
          hashing: the SIGNED switch and its constants, GPTConfig.hostmem_signed, hostmem_sign_table/hostmem_signs, the signs
          in HostMemory.gather/push and in GPT.hostmem_lookup, the log line and build_config); inference.py is run 103's.
defaults: imported on the CPU, signed hashing is on and in the config; everything else is run 103's (8 hashed heads with its
          orders and multipliers, no count or OM heads, layouts on, no canonical ids, global row optimizer, 75 s reserve);
          HOSTMEM_SIGN_PRIME is the largest prime below 2**44 and every sign-hash sum stays below 2**49.
signs:    hostmem_signs is +/-1, +1 where a head has no full window, causal and per-row, deterministic (also after its
          table cache is cleared), balanced, independent of the row (contexts that share a row under a small prime agree
          on about half their signs, equal contexts on all), and timed on a [16, 1024] batch of the real heads.
hostmem:  HostMemory end to end in one process, unsigned and signed, with the signed run's gradients the unsigned run's
          times the signs of their batch: the signed gather is the unsigned gather times the signs at every step, the
          exported tables are bitwise equal (so push applies the gather's signs to the gradient), each export read through
          the scoring GPT's hostmem_lookup equals its training gather, and run 103's source gives the unsigned tables.
off:      with R97_SIGNED=0 the config is run 103's plus hostmem_signed False.
prepare:  prepare.py's submission check passes for the plain launch command (00-baseline's torch-free lift of it).
Writes artifacts/local-checks.json only when every check passes.
Usage: TORCH_DEVICE_BACKEND_AUTOLOAD=0 python autoresearch/runs/107-signhash-103/support/check_107.py
"""
from __future__ import annotations

import difflib
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "autoresearch/runs/107-signhash-103"
PARENT = ROOT / "autoresearch/runs/103-layouts-noom-97"
PARENT_SHA = "f10fa954244ac6312db740433ff8cc28aa68c50a4f67e087b1263316ff64333a"
DIFF = RUN / "support/train-103-to-107.diff"
LAUNCH = "NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d, s = d // 2, s + 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):   # deterministic below 3.3e24
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def check_source() -> str:
    assert sha(PARENT / "train.py") == PARENT_SHA, "run 103's source changed"
    a = (PARENT / "train.py").read_text().splitlines(keepends=True)
    b = (RUN / "train.py").read_text().splitlines(keepends=True)
    diff = "".join(difflib.unified_diff(a, b, "103-layouts-noom-97/train.py", "107-signhash-103/train.py", n=2))
    assert diff == DIFF.read_text(), "train.py is not run 103's source plus exactly support/train-103-to-107.diff"
    hunks = diff.count("\n@@ ")
    assert hunks == 9, hunks
    assert (RUN / "inference.py").read_bytes() == (PARENT / "inference.py").read_bytes(), "inference.py differs from 103's"
    return f"PASS: run 103's source plus exactly the {hunks} hunks of support/train-103-to-107.diff; inference.py identical"


def check_defaults() -> str:
    assert not [k for k in os.environ if k.startswith(("R9", "R10"))], "probe switches are set"
    m, p = load(RUN / "train.py", "t107"), load(PARENT / "train.py", "t103d")
    c, cp = m.build_config(), p.build_config()
    assert m.SIGNED and c.hostmem_signed and not cp.hostmem_canon
    assert m.asdict(c) == {**p.asdict(cp), "hostmem_signed": True}, "the config differs from 103's beyond hostmem_signed"
    assert m.HOSTMEM_HEADS == p.HOSTMEM_HEADS and [len(h) for h in m.HOSTMEM_HEADS] == [2, 2, 4, 4, 3, 3, 3, 3]
    assert c.hostmem_heads == 8 and c.count_orders == () and c.om_orders == () and not c.hostmem_canon
    assert m.BRACKETS and m.RELAY and m.QA_REPEAT and not m.DOC_MASK and m.HOSTMEM_ROWOPT == "global"
    assert m.HOSTMEM_RESERVE_SECONDS == p.HOSTMEM_RESERVE_SECONDS == 75.0
    prime = m.HOSTMEM_SIGN_PRIME
    assert is_prime(prime) and prime < 1 << 44 and not any(is_prime(n) for n in range(prime + 1, 1 << 44))
    assert c.hostmem_dim % 16 == 0 and (c.hostmem_dim // 16) * m.HOSTMEM_SIGN_BITS >= 44, "the chunks cover the hash"
    worst = (1 << 31) * (c.vocab_size - 1) * max(map(len, m.HOSTMEM_HEADS))
    assert worst < 1 << 49, worst
    return (f"PASS: signed hashing on (config hostmem_signed True), config otherwise run 103's; 8 hashed heads, orders "
            f"{[len(h) for h in m.HOSTMEM_HEADS]}, no count or OM heads, layouts on, no canonical ids, global row optimizer, "
            f"reserve 75 s; HOSTMEM_SIGN_PRIME {prime:,} is the largest prime below 2**44; largest sign-hash sum < 2**49")


def check_signs() -> str:
    import torch
    m = load(RUN / "train.py", "t107s")
    spec, dim = m.HOSTMEM_HEADS, m.HOSTMEM_DIM
    g = torch.Generator().manual_seed(107)
    x = torch.randint(0, m.TOKENIZER_VOCAB_SIZE, (4, 256), generator=g)
    s = m.hostmem_signs(x, spec, dim)
    assert s.shape == (4, 256, len(spec), dim) and s.dtype == torch.bfloat16 and bool((s.float().abs() == 1).all())
    assert all(bool((s[:, :len(h) - 1, k] == 1).all()) for k, h in enumerate(spec)), "reserved positions are not +1"
    assert torch.equal(m.hostmem_signs(x[:, :100], spec, dim), s[:, :100]), "not causal"
    assert torch.equal(m.hostmem_signs(x[2:3], spec, dim), s[2:3]), "not per row"
    m._SIGN_TABLES.clear()
    assert torch.equal(m.hostmem_signs(x, spec, dim), s), "not deterministic"
    # balance over 2**20 positions per head (beyond the reserved ones)
    big = torch.randint(0, m.TOKENIZER_VOCAB_SIZE, (64, 1024), generator=g)
    sb = m.hostmem_signs(big, spec, dim).float()[:, 8:]
    means = sb.mean(dim=(0, 1, 3))
    assert bool((means.abs() < 0.01).all()), means
    # independence from the row: under a small prime many distinct contexts share a row; their signs agree on about half
    small_prime = 1021
    rows = m.hostmem_rows(big, spec, small_prime, small_prime + 8)
    agree_same_row, agree_equal = [], []
    for k, h in enumerate(spec):
        o = len(h)
        r = rows[:, o - 1:, k].reshape(-1)
        ctx = torch.stack([big[:, o - 1 - j:big.shape[1] - j] for j in range(o)], dim=-1).reshape(-1, o)
        sg = m.hostmem_signs(big, spec, dim)[:, o - 1:, k].reshape(-1, dim)
        order = torch.argsort(r, stable=True)
        r, ctx, sg = r[order], ctx[order], sg[order]
        same = (r[1:] == r[:-1]).nonzero().squeeze(1)[:20000]
        differ = (ctx[same + 1] != ctx[same]).any(dim=1)
        agree = (sg[same + 1] == sg[same]).float().mean(dim=1)
        agree_same_row.append(float(agree[differ].mean()))
        eq = (ctx[same + 1] == ctx[same]).all(dim=1)
        if bool(eq.any()):
            agree_equal.append(float(agree[eq].mean()))
    assert all(0.45 < a < 0.55 for a in agree_same_row), agree_same_row
    assert all(a == 1.0 for a in agree_equal), agree_equal
    # equal contexts: a repeated segment gives every position of the second copy (past the longest window) the window,
    # and so the signs, of its twin in the first copy
    seg = torch.randint(0, m.TOKENIZER_VOCAB_SIZE, (2, 200), generator=g)
    rep = m.hostmem_signs(torch.cat((seg, seg), dim=1), spec, dim)
    longest = max(map(len, spec))
    assert torch.equal(rep[:, 200 + longest - 1:], rep[:, longest - 1:200]), "equal contexts read different signs"
    agree_equal.append(1.0)
    # host cost of one rank's batch (16 x 1024 positions, the 8 real heads), single thread
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        xb = torch.randint(0, m.TOKENIZER_VOCAB_SIZE, (16, 1024), generator=g)
        rows_b = torch.zeros((16 * 1024 * len(spec), dim), dtype=torch.bfloat16)
        times = []
        for _ in range(5):
            t0 = time.perf_counter()
            sgn = m.hostmem_signs(xb, spec, dim)
            rows_b.view(16, 1024, len(spec), dim).mul_(sgn)
            rows_b.view(16, 1024, len(spec), dim).mul_(sgn)   # the gather and the push
            times.append(time.perf_counter() - t0)
    finally:
        torch.set_num_threads(threads)
    ms = 1e3 * sorted(times)[2]
    return (f"PASS: +/-1, +1 at the reserved positions, causal, per row, deterministic; head means within 0.01 "
            f"({[round(float(v), 4) for v in means]}); under prime {small_prime} distinct contexts sharing a row agree on "
            f"{[round(a, 3) for a in agree_same_row]} of their signs, equal contexts on {agree_equal}; one rank's batch "
            f"[16, 1024] x 8 heads: signs plus both multiplies {ms:.1f} ms median (one thread)")


SMALL = dict(sequence_len=64, n_layer=6, n_head=2, n_embd=256, value_embeds=2, hostmem_heads=2, hostmem_rows=16384,
             hostmem_dim=64, hostmem_prime=16381, hostmem_spec=((3, 5), (7, 11, 13)), hostmem_canon=False)
STEPS = 6


def hostmem_run(t, signed: bool | None, inputs, grads=None):
    """One small HostMemory run (gathers, pushes, drain, a read-only gather of the final tables, export).

    signed None: a source without hostmem_signed (run 103's). grads: the unsigned run's gradients, which the signed run
    feeds multiplied by its batch's signs. Returns (gathers per step, gradients fed, final gather, exported tables)."""
    import torch
    t.COMPUTE_DTYPE = torch.float32
    extra = {} if signed is None else {"hostmem_signed": signed}
    config = t.GPTConfig(**{**t.asdict(t.build_config()), **SMALL, "vocab_size": t.TOKENIZER_VOCAB_SIZE, **extra})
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
                        + 0.01 * torch.randn(mem.shape, generator=torch.Generator().manual_seed(700 + s))).to(mem.dtype)
            else:
                signs = t.hostmem_signs(inputs, config.hostmem_spec, config.hostmem_dim).view(mem.shape)
                grad = (grads[s].float() * signs.float()).to(mem.dtype)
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
    scoring = t.GPT(config)
    scoring.init_weights()
    state = scoring.state_dict()
    state.update(tables)
    scoring.load_state_dict(state, strict=True)
    looked = scoring.hostmem_lookup(inputs).float()
    return mems, fed, final, tables, looked


def check_hostmem() -> str:
    import torch
    t, p = load(RUN / "train.py", "t107h"), load(PARENT / "train.py", "t103h")
    g = torch.Generator().manual_seed(1070)
    seq = torch.randint(0, 40, (1, 65), generator=g)   # a small alphabet: contexts recur, rows get repeated gradients
    inputs = seq.repeat(2, 1)[:, :-1].contiguous()
    mems_u, fed_u, final_u, tables_u, looked_u = hostmem_run(t, False, inputs)
    mems_s, _, final_s, tables_s, looked_s = hostmem_run(t, True, inputs, grads=fed_u)
    _, _, final_p, tables_p, _ = hostmem_run(p, None, inputs)
    signs = t.hostmem_signs(inputs, SMALL["hostmem_spec"], 64).view(final_u.shape)
    gathers_signed = all(torch.equal(ms, (mu.float() * signs.float()).to(mu.dtype)) for ms, mu in zip(mems_s, mems_u))
    final_signed = torch.equal(final_s, (final_u.float() * signs.float()).to(final_u.dtype))
    same_tables = sorted(tables_s) == sorted(tables_u) and all(torch.equal(tables_s[k], tables_u[k]) for k in tables_u)
    trained = bool((final_u != 0).any())
    flips = float((signs != 1).float().mean())
    scoring_signed = torch.equal(looked_s, final_s.float())
    scoring_unsigned = torch.equal(looked_u, final_u.float())
    same_as_103 = torch.equal(final_p, final_u) and all(torch.equal(tables_p[k], tables_u[k]) for k in tables_u)
    ok = gathers_signed and final_signed and same_tables and trained and 0.3 < flips < 0.6 and scoring_signed \
        and scoring_unsigned and same_as_103
    assert ok, (gathers_signed, final_signed, same_tables, trained, flips, scoring_signed, scoring_unsigned, same_as_103)
    return (f"PASS: over {STEPS} updates the signed gather is the unsigned gather times the signs ({flips:.2f} of the entries "
            f"flipped); with the unsigned run's gradients times the signs the exported tables are bitwise the unsigned run's, "
            f"so push signs the gradient as the gather signed the rows; scoring hostmem_lookup == training gather, signed and "
            f"unsigned; run 103's source gives the unsigned run's tables and gathers")


def check_off() -> str:
    os.environ["R97_SIGNED"] = "0"
    try:
        m = load(RUN / "train.py", "t107off")
    finally:
        del os.environ["R97_SIGNED"]
    p = load(PARENT / "train.py", "t103off")
    c = m.build_config()
    assert not m.SIGNED and m.asdict(c) == {**p.asdict(p.build_config()), "hostmem_signed": False}
    return "PASS: R97_SIGNED=0 gives run 103's config plus hostmem_signed False (the signed branches are skipped)"


def check_prepare() -> str:
    lifted = ROOT / "autoresearch/runs/00-baseline/support/submission_check_static_2026_10_25.py"
    out = subprocess.run([sys.executable, "-I", str(lifted), str(ROOT / "prepare.py"), str(RUN / "train.py"),
                          str(RUN / "inference.py"), LAUNCH], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.strip() == "check passed", out.stdout + out.stderr
    return "check passed (prepare.check_submission, lifted without torch)"


def check_ruff() -> str:
    ruff = Path(sys.executable).with_name("ruff")
    out = subprocess.run([str(ruff), "check", str(RUN / "train.py"), str(RUN / "support/check_107.py")],
                         capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stdout + out.stderr
    return out.stdout.strip().splitlines()[-1]


def main() -> int:
    checks = {"source": check_source(), "check_107.py defaults (CPU)": check_defaults(),
              "check_107.py signs (CPU)": check_signs(), "check_107.py hostmem (CPU)": check_hostmem(),
              "check_107.py off (CPU)": check_off(), "prepare.py check": check_prepare(), "ruff": check_ruff()}
    for name, result in checks.items():
        print(f"{name}: {result}")
    result = {"status": "passed", "source_sha256": sha(RUN / "train.py"), "inference_sha256": sha(RUN / "inference.py"),
              "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "checks": checks,
              "not_checked": "No device check: the signs add host work to every gather and push on all 64 ranks; the probe "
                             "sign-01 measures the update time and the loss against run 103's ctl-01."}
    (RUN / "artifacts/local-checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
