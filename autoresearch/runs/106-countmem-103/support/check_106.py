"""CPU checks for 106-countmem-103 (no device; run with TORCH_DEVICE_BACKEND_AUTOLOAD=0).

source:   train.py is run 103's source (f10fa954...) with exactly four edits: run 94's count orders and slots, the count gate
          off by default, compaction at the end by default (R97_COUNT_SWITCH 0) and run 94's 240 s reserve, then the screens
          in SCREENS_TAKEN (run 107's signed hashing, canonical ids, run 105's 5-gram heads or run 108's two added 5-gram
          heads; plan "screen_inputs"); inference.py is run 103's byte for byte.
defaults: imported on the CPU, every count-memory setting equals run 94's (orders 6/8/12, slots, chunk bits, seed, tags,
          gates, keep, bucket, pruning, scan block, keys), the model has 11 host-memory heads (8 hashed + 3 count; 13 with
          run 108's heads), no count gate and no early switch, and everything else run 103 checks still holds (no OM
          heads, layouts on, no canonical ids, global row optimizer).
count:    support/check_count106.py (run 95's count-memory unit test on this source) passes, ending with: the count gate off
          is run 94's model (loss and count-dim gradients bitwise equal to run 94's source).
hostmem:  HostMemory end to end in one process with count heads: count lookups of a recurring stream, gathers, pushes,
          drain, compaction and export; the exported hashed rows, count rows and compact count tables read through the
          scoring GPT's hostmem_lookup exactly what the training gather reads after compaction; the only persistent buffers
          are the compact count tables (stored data) and the small run's count rows are trained rows.
prepare:  prepare.py's submission check passes for the plain launch command (00-baseline's torch-free lift of it).
Writes artifacts/local-checks.json only when every check passes.
Usage: TORCH_DEVICE_BACKEND_AUTOLOAD=0 python autoresearch/runs/106-countmem-103/support/check_106.py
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
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "autoresearch/runs/106-countmem-103"
PARENT = ROOT / "autoresearch/runs/103-layouts-noom-97"
PARENT_SHA = "f10fa954244ac6312db740433ff8cc28aa68c50a4f67e087b1263316ff64333a"
RUN94 = ROOT / "autoresearch/runs/94-countmem-93/train.py"
LAUNCH = "NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py"
EDITS = (
    ("# 103: without the output memory the checkpoint is run 92's ~72 GB again, so run 93's 75 s (runs 92 and 93) applies.\n"
     "HOSTMEM_RESERVE_SECONDS = 75.0\n",
     "# 103: without the output memory the checkpoint is run 92's ~72 GB again, so run 93's 75 s (runs 92 and 93) applies.\n"
     "# 106: the count memory is back (compaction, 940 MB of tables in a ~73 GB checkpoint), so run 94's measured 240 s applies.\n"
     "HOSTMEM_RESERVE_SECONDS = 240.0\n"),
    ("# 96: no count features and no saved count tables (run 93's model); the count scratch serves only the output memory below.\n"
     "COUNT_ORDERS = ()\n"
     "COUNT_SLOTS = ()\n",
     "# 96: no count features and no saved count tables (run 93's model); the count scratch serves only the output memory below.\n"
     "# 106: run 94's count memory on run 103's model and text: orders 6, 8 and 12, slots as in runs 94 and 95.\n"
     "COUNT_ORDERS = (6, 8, 12)\n"
     "COUNT_SLOTS = (17_179_869_143, 17_179_869_143, 17_179_869_143)\n"),
    ('COUNT_GATE = _r97_flag("COUNT_GATE", True)\n',
     "# 106: off by default, run 94's model (count rows through ng in blocks 0-2 only).\n"
     'COUNT_GATE = _r97_flag("COUNT_GATE", False)\n'),
    ('COUNT_SWITCH = float(os.environ.get("R97_COUNT_SWITCH", "0.8"))\n',
     "# 106: 0 by default, run 94's compaction at the end of training.\n"
     'COUNT_SWITCH = float(os.environ.get("R97_COUNT_SWITCH", "0"))\n'),
)
# Run 94's count-memory settings, compared by value with run 94's source.
COUNT_NAMES = ("COUNT_ORDERS", "COUNT_SLOTS", "COUNT_CHUNK_BITS", "COUNT_SEED", "COUNT_TAGS", "COUNT_MINS", "COUNT_KEEP",
               "COUNT_BUCKET", "COUNT_PRUNE", "COUNT_SCAN_BLOCK", "COUNT_KEYS", "COUNT_KEY_MULT")
# Screens on run 103's source that pass their predeclared criterion are baked in as defaults before the four-hour launch
# (plan "screen_inputs"): 107's sign-01 -> run 107's nine hunks (signed hashing); canon-01 -> CANON on; 105's orders5-01 ->
# run 105's HOSTMEM_HEADS statement, byte for byte; 108's heads10-01 -> run 108's HOSTMEM_HEADS statement (10 hashed heads),
# byte for byte. orders5 and heads10 edit the same statement, so at most one is taken. They apply in SCREEN_ORDER (107's
# first hunk anchors on the CANON line).
SCREENS_TAKEN: tuple[str, ...] = ("canon",)
SCREEN_ORDER = ("sign", "canon", "orders5", "heads10")
RUN107 = ROOT / "autoresearch/runs/107-signhash-103/train.py"
RUN107_SHA = "583778ab36552187d6182957939f5b9df738742bd686eb394caf7c41a886183b"
HEADS_TAIL_103 = "                 (18766443, 62532714, 67015473), (52503613, 15604122, 41478665))\n"
HEADS_103 = ("HOSTMEM_HEADS = ((45174856, 29558340), (17239693, 45761885), (13140513, 29325663, 37553297, 24914149), "
             "(61200178, 38298074, 28121377, 25574369),\n                 (42299560, 21321716, 56295449), "
             "(59524555, 37638516, 19504623),\n" + HEADS_TAIL_103)
RUN108 = ROOT / "autoresearch/runs/108-heads10-103/train.py"
RUN108_SHA = "7eedf3327c56096c6c9b7b589d6395f66438b0aa77f7968ff858da3ef3c65205"
SCREEN_EDITS = {
    "canon": (('CANON = _r97_flag("CANON", False)\n',
               "# 106: on by default (canon-01 passed its screen against ctl-01).\n"
               'CANON = _r97_flag("CANON", True)\n'),),
    "orders5": ((HEADS_103,
                 "# 105 (85 on 103): heads 6 and 7 become 5-gram heads with run 85's multipliers (random.Random(85), uniform in\n"
                 "# [prime/8, prime)); orders 2, 2, 4, 4, 3, 3, 5, 5. Same head count, rows and host work per step.\n"
                 "HOSTMEM_HEADS = ((45174856, 29558340), (17239693, 45761885), (13140513, 29325663, 37553297, 24914149), "
                 "(61200178, 38298074, 28121377, 25574369),\n                 (42299560, 21321716, 56295449), "
                 "(59524555, 37638516, 19504623),\n                 (21782778, 55452488, 49664088, 63425959, 15576659), "
                 "(29922025, 21278658, 23321757, 39340633, 60556189))\n"),),
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def sign_edits() -> tuple:
    """(old, new) pairs of run 107's hunks over run 103's source, each old text unique (anchored on preceding lines)."""
    assert sha(RUN107) == RUN107_SHA, "run 107's source changed"
    a = (PARENT / "train.py").read_text().splitlines(keepends=True)
    b = RUN107.read_text().splitlines(keepends=True)
    text, edits = "".join(a), []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        lo = i1 - 1
        while not ("".join(a[lo:i2]).strip() and text.count("".join(a[lo:i2])) == 1):
            lo -= 1
        edits.append(("".join(a[lo:i2]), "".join(a[lo:i1]) + "".join(b[j1:j2])))
    assert len(edits) == 9, len(edits)
    return tuple(edits)


def heads10_edits() -> tuple:
    """Run 108's one edit over run 103's source: its comment and HOSTMEM_HEADS statement (10 hashed heads)."""
    assert sha(RUN108) == RUN108_SHA, "run 108's source changed"
    a, b = (PARENT / "train.py").read_text(), RUN108.read_text()
    start = b.index("# 108 (103 plus 85's pair)")
    new = b[start:b.index("\n", b.index("60556189))", start)) + 1]
    assert a.count(HEADS_103) == 1 and a.replace(HEADS_103, new) == b, "run 108 is not run 103 plus one statement"
    return ((HEADS_103, new),)


def screen_edits() -> tuple:
    unknown = set(SCREENS_TAKEN) - set(SCREEN_ORDER)
    assert not unknown, unknown
    assert not {"orders5", "heads10"} <= set(SCREENS_TAKEN), "orders5 and heads10 edit the same statement"
    named = {"sign": sign_edits, "heads10": heads10_edits}
    return tuple(pair for name in SCREEN_ORDER if name in SCREENS_TAKEN
                 for pair in (named[name]() if name in named else SCREEN_EDITS[name]))


def check_source() -> str:
    assert sha(PARENT / "train.py") == PARENT_SHA, "run 103's source changed"
    text = (PARENT / "train.py").read_text()
    for old, new in EDITS + screen_edits():
        assert text.count(old) == 1, old[:70]
        text = text.replace(old, new)
    assert text == (RUN / "train.py").read_text(), "train.py is not run 103's source plus the four edits and the screens taken"
    assert (RUN / "inference.py").read_bytes() == (PARENT / "inference.py").read_bytes(), "inference.py differs from 103's"
    taken = f" and the screens {list(SCREENS_TAKEN)}" if SCREENS_TAKEN else ""
    return f"PASS: run 103's source plus exactly the four count-memory edits{taken}; inference.py identical"


def check_defaults() -> str:
    assert not [k for k in os.environ if k.startswith(("R9", "R10"))], "probe switches are set"
    m, r94 = load(RUN / "train.py", "t106"), load(RUN94, "t94d")
    same = {name: getattr(m, name) == getattr(r94, name) for name in COUNT_NAMES}
    assert all(same.values()), {k: (getattr(m, k), getattr(r94, k)) for k, v in same.items() if not v}
    c = m.build_config()
    heads = 11 + (2 if "heads10" in SCREENS_TAKEN else 0)
    assert c.count_orders == (6, 8, 12) and c.hostmem_heads == heads and not c.count_gate and c.count_prune
    assert m.COUNT_SWITCH == 0.0 and m.COUNT_SWITCH_STEP == 0 and m.HOSTMEM_RESERVE_SECONDS == 240.0
    assert m.OM_ORDERS == () and c.om_orders == () and m.BRACKETS and m.RELAY and m.QA_REPEAT and not m.DOC_MASK
    assert m.CANON == ("canon" in SCREENS_TAKEN) == c.hostmem_canon and m.HOSTMEM_ROWOPT == "global"
    assert getattr(m, "SIGNED", False) == ("sign" in SCREENS_TAKEN) == getattr(c, "hostmem_signed", False)
    heads_from = (RUN108 if "heads10" in SCREENS_TAKEN else ROOT / "autoresearch/runs/105-orders5-103/train.py"
                  if "orders5" in SCREENS_TAKEN else PARENT / "train.py")
    assert m.HOSTMEM_HEADS == load(heads_from, "theads").HOSTMEM_HEADS
    stored = 4 * sum(m.COUNT_KEEP) + (4 * 32768 if m.CANON else 0)
    assert stored < (1 << 30) - (1 << 20), stored
    return (f"PASS: count settings equal run 94's ({', '.join(COUNT_NAMES)}); {heads} host-memory heads, no count gate, "
            f"compaction "
            f"at the end, reserve 240 s; no OM heads, layouts on, canonical ids {m.CANON}, signed hashing "
            f"{getattr(m, 'SIGNED', False)}, head orders "
            f"{[len(h) for h in m.HOSTMEM_HEADS]}, global row optimizer; count tables and canonical ids {stored:,} bytes")


def check_count() -> str:
    out = subprocess.run([sys.executable, str(RUN / "support/check_count106.py")], capture_output=True, text=True, cwd=ROOT,
                         env={**os.environ, "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "8")})
    assert out.returncode == 0 and out.stdout.strip().endswith("PASS"), out.stdout[-3000:] + out.stderr[-3000:]
    last = [line for line in out.stdout.splitlines() if line.startswith("count gate off == run 94")]
    return "PASS: check_count106.py; " + (last[0] if last else "")


def check_hostmem() -> str:
    # alphabet 40: every order-3 context continues like its order-2 suffix (pruned); alphabet 6: bigrams recur with
    # different continuations, so informative order-3 entries are kept and read
    return " || ".join(hostmem_round(alphabet, need_order3=alphabet == 6) for alphabet in (40, 6))


def hostmem_round(alphabet: int, need_order3: bool) -> str:
    import torch
    t = load(RUN / "train.py", "t106h")
    t.COMPUTE_DTYPE = torch.float32
    t.COUNT_KEYS = 1 << 12           # small count-row space for a small table (stride prime // COUNT_KEYS = 3)
    base = t.asdict(t.build_config())
    small = dict(vocab_size=t.TOKENIZER_VOCAB_SIZE, sequence_len=64, n_layer=6, n_head=2, n_embd=256, value_embeds=2,
                 hostmem_heads=4, hostmem_rows=16384, hostmem_dim=64, hostmem_prime=16381, hostmem_spec=((3, 5), (7, 11, 13)),
                 count_orders=(2, 3), count_slots=(4093, 4093), count_chunk_bits=12, count_seed=5, count_keep=(4096, 4096),
                 count_min=(1, 1), count_prune=True, count_gate=False, hostmem_canon=False)
    config = t.GPTConfig(**{**base, **small})
    g = torch.Generator().manual_seed(106)
    seq = torch.randint(0, alphabet, (1, 65), generator=g)   # a small alphabet: contexts recur within the stream
    window = seq.repeat(2, 1)
    inputs, targets = window[:, :-1].contiguous(), window[:, 1:].contiguous()
    steps = 5
    t.HOSTMEM_EXTERNAL = True
    with tempfile.TemporaryDirectory() as root:
        os.environ["HOSTMEM_SHM_ROOT"] = root
        hm = t.HostMemory(config, 2, 64, torch.device("cpu"), None)
        # The loader observes each batch before its gather. The 3-bit counts of a recurring stream saturate at 7 after
        # eight observations, so the trained (token, count) rows are the ones the final lookups read.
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
        final = hm.count.observe(inputs)   # frozen scratch after compaction (no insert; lookups for every window position)
        hm._applied = hm._published - 1 - t.HOSTMEM_STALENESS   # after drain: one more read-only gather of the final tables
        ref = hm.gather(inputs, final).float().clone()
        tables = hm.export()
        hm.close()
    t.HOSTMEM_EXTERNAL = False
    scoring = t.GPT(config)
    scoring.init_weights()
    state = scoring.state_dict()
    state.update(tables)
    scoring.load_state_dict(state, strict=True)
    looked = scoring.hostmem_lookup(inputs).float()
    parity = torch.equal(looked, ref)
    count_part = ref[..., 2 * 64:]
    count_read = bool((count_part != 0).any())
    hashed_trained = bool((ref[..., :2 * 64] != 0).any())
    buffers = sorted(name for name, _ in scoring.named_buffers() if name in tables)
    params = {name for name, _ in scoring.named_parameters()}
    count_rows = sorted(k for k in tables if k in ("hostmem.2.weight", "hostmem.3.weight"))
    rows_ok = count_rows == ["hostmem.2.weight", "hostmem.3.weight"] and all(k in params for k in count_rows) and all(
        tuple(tables[k].shape) == (t.COUNT_KEYS, 64) for k in count_rows)
    tables_ok = buffers == ["countmem.0.table", "countmem.1.table"] and all(
        tables[b].numel() == keep for b, keep in zip(buffers, config.count_keep))
    grew = hits[-1] > hits[0] == 0
    order3 = stats["kept"][1] > 0 or not need_order3
    ok = parity and count_read and hashed_trained and rows_ok and tables_ok and grew and stats["kept"][0] > 0 and order3
    assert ok, (parity, count_read, hashed_trained, rows_ok, tables_ok, hits, stats, buffers)
    return (f"PASS (alphabet {alphabet}): count hits per observe {hits}, compaction kept {stats['kept']} (pruned {stats['pruned']}); export -> scoring "
            f"hostmem_lookup == training gather after compaction (count rows read, hashed rows trained); count rows are "
            f"parameters [COUNT_KEYS, d]; the only exported buffers are {buffers}")


def check_prepare() -> str:
    lifted = ROOT / "autoresearch/runs/00-baseline/support/submission_check_static_2026_10_25.py"
    out = subprocess.run([sys.executable, "-I", str(lifted), str(ROOT / "prepare.py"), str(RUN / "train.py"),
                          str(RUN / "inference.py"), LAUNCH], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.strip() == "check passed", out.stdout + out.stderr
    return "check passed (prepare.check_submission, lifted without torch)"


def check_ruff() -> str:
    ruff = Path(sys.executable).with_name("ruff")
    out = subprocess.run([str(ruff), "check", str(RUN / "train.py"), str(RUN / "support/check_106.py"),
                          str(RUN / "support/check_count106.py")], capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stdout + out.stderr
    return out.stdout.strip().splitlines()[-1]


def main() -> int:
    checks = {"source": check_source(), "check_106.py defaults (CPU)": check_defaults(),
              "check_count106.py (CPU)": check_count(), "check_106.py hostmem (CPU)": check_hostmem(),
              "prepare.py check": check_prepare(), "ruff": check_ruff()}
    for name, result in checks.items():
        print(f"{name}: {result}")
    result = {"status": "passed", "source_sha256": sha(RUN / "train.py"), "inference_sha256": sha(RUN / "inference.py"),
              "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "checks": checks,
              "not_checked": "No device check: the count heads have not run on the device in run 97's code base (runs 94 and "
                             "95 ran them in theirs); the multi-rank exchange is not exercised here. The probe count-01 does."}
    (RUN / "artifacts/local-checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
