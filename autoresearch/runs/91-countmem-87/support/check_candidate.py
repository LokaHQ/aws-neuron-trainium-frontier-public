"""CPU checks for 91-countmem-87: run 87c (87-hostmem-out) with run 81's <= 1 GiB count memory merged in.

Written at preparation and NOT run then: it imports torch, so it runs later, in a safe window (no the user job running
or claimed in /tmp/frontier-collaborator-coordination.txt), from the repository root:

    TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=autoresearch/runs/00-baseline/out/probe/probe-600-01/runtime-deps:$PWD \
    /home/ubuntu/workspace/native_venv/bin/python3 autoresearch/runs/91-countmem-87/support/check_candidate.py \
        --data-cache /mnt/frontier-data/neuron_competition_r2 [--only a,b]

Device safety: before torch is imported the script sets TORCH_DEVICE_BACKEND_AUTOLOAD=0 (the native venv's torch_neuronx
registers a torch.backends autoload entry point, which opened /dev/neuron0 on `import torch` during run 86's checks) and
refuses to start while any process holds /dev/neuron* or accelerator training/scoring runs. It cannot see a job that is
only claimed: check the coordination file first. No Neuron device, NKI kernel or compiled island is used.

Sections:
  render        support/render_candidate.py (stdlib, git merge-file) reproduces train.py; plan and inference hashes
  config        build_config() is run 81's, i.e. 87's plus the count fields (11 heads); module constants are 87's apart
                from the count constants (81's) and the reserve; optimizer groups and parameter count are 87's
  count         scratch-table properties and the count gate (81)
  compact       compaction against a dictionary reference, bucket priority, false-hit bound (81)
  compact_ranks 4 gloo ranks compact bitwise like one process (81)
  union         small populated count config: with every gain 0 the model gives run 81's logits exactly (training and
                scoring paths); every gain and the count slice of mem receive gradients; the count slice reaches only
                layers 0..value_embeds-1; with the count slice zeroed and gains non-zero it gives 87c's logits exactly
  score         scoring path with non-zero gains, checkpoint round trip, full-size 940 MB tables through
                prepare.checkpoint_size_report (81)
  inference     frozen fp32 scoring: official worker contract, fp32 linears, causality, validate_inference_behavior,
                state invariance (81's prepare_submission.py checks)
  save          atomic save; the reserve equals the plan's (81)
  exchange      4 gloo ranks, host-memory update against a single-process reference (81; covers 87's reniced thread)
  main          2-rank CPU main() on real shards: training, compaction (kept/dropped per order logged), checkpoint,
                scoring load and size rule (81)
  contract      prepare.py check with the official launch command

Results go to artifacts/local-checks.json only, with "status" ("passed" only when every section passed for this
train.py) and "source_sha256", which support/run_control.sh's launch guard requires. Nothing is written into another
run's directory (no bytecode either); scratch lives in temporary directories that are removed.
"""
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

# Before torch: no device-backend autoload, no bytecode beside other runs' sources (inherited by every subprocess).
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

RUN = Path(__file__).resolve().parents[1]
REPO = RUN.parents[2]
RUNS = RUN.parent
P87 = RUNS / "87-hostmem-out"
P81 = RUNS / "81-count-memory-1gib"
INPUT_SHA256 = {"ours": "52454414b8099c4b034e9cc8dd407092bb16bf6d4d1177ae0d6bc1a44633a7ed",
                "base": "0a87bcc3393eac659da33c0036f63c081cc7848bfa0b4377d84cd5845185590a",
                "theirs": "a5973f01cd9a2a96fa43b85b7284046fedcf4a1f2b25282ff08f478d42f9de38"}
MERGED_SHA256 = "a8f3763303f6e23ecd8d11c5cf0a8e20b78a1542b5546a9f597ceadde174b847"
LAUNCH = "NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py"
ALLOWANCE = 1 << 30
COUNT_FIELDS = ("count_orders", "count_slots", "count_chunk_bits", "count_seed", "count_keep", "count_min")
COUNT_CONSTANTS = ("COUNT_ORDERS", "COUNT_SLOTS", "COUNT_CHUNK_BITS", "COUNT_SEED", "COUNT_TAGS", "COUNT_MINS",
                   "COUNT_KEEP", "COUNT_BUCKET", "COUNT_SCAN_BLOCK", "COUNT_KEYS", "COUNT_KEY_MULT")
SECTIONS = ("render", "config", "count", "compact", "compact_ranks", "union", "score", "inference", "save",
            "exchange", "main", "contract")
WORKER_FLAGS = ("--exchange-worker", "--main-worker", "--compact-worker")
EX = dict(world=4, batch=2, seq=64, steps=6, vocab=50, chunk=16, lrm=(0.5, 1.0, 1.0, 0.75, 0.5, 0.25), rows=1 << 20,
          prime=1048573, dim=16)
# 81's fixture ran 40 s. 87's asynchronous control channel stops with two updates of margin and reads the progress of
# the previous update, so the final progress is about 1 - 3 x step / budget; at ~4 s CPU updates 180 s keeps it above
# the late-EMA start (0.9) that the checkpoint needs.
MAIN = dict(world=2, depth=6, n_embd=512, dim=32, batch=2, seconds=180, keep=(8192, 8192, 4096))


def device_guard() -> None:
    """Refuse while any process holds a Neuron device or accelerator training/scoring runs (stdlib, before torch)."""
    holders, active = [], []
    for proc in Path("/proc").glob("[0-9]*"):
        if proc.name == str(os.getpid()):
            continue
        try:
            fds = list((proc / "fd").iterdir())
        except (FileNotFoundError, PermissionError, ProcessLookupError, NotADirectoryError):
            fds = []
        for fd in fds:
            try:
                if os.readlink(fd).startswith("/dev/neuron"):
                    holders.append(proc.name)
                    break
            except OSError:
                continue
        try:
            args = (proc / "cmdline").read_bytes().split(b"\0")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if args and (b"python" in Path(args[0].decode(errors="replace")).name.encode() or b"torchrun" in args[0]):
            if any(arg.endswith((b"/train.py", b"/profiled_train.py", b"/profile_wrapper.py", b"/flag_bisect.py"))
                   or arg == b"core_eval.score" for arg in args) or (b"prepare.py" in args and b"eval-public" in args):
                active.append(proc.name)
    if holders or active:
        raise SystemExit(f"refusing to run: Neuron device holders {holders}, accelerator jobs {active}")


if not any(flag in sys.argv for flag in WORKER_FLAGS):   # torchrun workers are children of a guarded run
    device_guard()

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(REPO))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def digest(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plan() -> dict:
    return json.loads((RUN / "artifacts/experiment-plan.json").read_text())


def gains_of(model) -> list:
    return [block.attn.mem_gain for block in model.transformer.h if block.attn.mem_gain is not None]


# -----------------------------------------------------------------------------
# Source and configuration

def check_render() -> dict:
    python = "/usr/bin/python3" if Path("/usr/bin/python3").is_file() else sys.executable
    proc = subprocess.run([python, "-I", "-S", str(RUN / "support/render_candidate.py")], cwd=REPO,
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    rendered = json.loads(proc.stdout)
    source = digest(RUN / "train.py")
    assert rendered["train_py"] == "equal" and rendered["source_sha256"] == source, rendered
    assert rendered["inputs"] == INPUT_SHA256 and rendered["merged_sha256"] == MERGED_SHA256, rendered
    inference = (RUN / "inference.py").read_bytes()
    assert inference == (P87 / "inference.py").read_bytes() == (P81 / "inference.py").read_bytes()
    declared = plan()
    assert declared["source_sha256"] == source and declared["inference_sha256"] == digest(RUN / "inference.py")
    assert declared["prepare_sha256"] == digest(REPO / "prepare.py")
    return {"passed": True, "train_sha256": source, "merged_sha256": rendered["merged_sha256"],
            "inputs": rendered["inputs"], "edits": rendered["edits"], "inference_sha256": digest(RUN / "inference.py"),
            "inference_identical_to_87_and_81": True, "plan_hashes_match": True}


def constants(module) -> dict:
    return {k: v for k, v in vars(module).items()
            if re.fullmatch(r"[A-Z][A-Z0-9_]*", k) and not callable(v) and not isinstance(v, type(sys))}


def same(a, b) -> bool:
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        return isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.shape == b.shape and torch.equal(a, b)
    try:
        return bool(a == b)
    except Exception:  # noqa: BLE001 - incomparable values are compared by representation
        return repr(a) == repr(b)


def groups(m):
    m.COMPUTE_DTYPE = torch.float32
    m.HOSTMEM_EXTERNAL = True
    torch.manual_seed(42)
    g = m.GPT(m.build_config())
    params = sum(p.numel() for p in g.parameters())
    return sorted((x["kind"], round(x["lr"], 12), len(x["params"])) for x in g.setup_optimizer().param_groups), params


def check_config() -> dict:
    t, t87, t81 = load("cfg91", RUN / "train.py"), load("cfg87", P87 / "train.py"), load("cfg81", P81 / "train.py")
    c91, c87, c81 = asdict(t.build_config()), asdict(t87.build_config()), asdict(t81.build_config())
    assert c91 == c81, "configuration must be run 81's (the 87 side changed no configuration field)"
    rest = {k: v for k, v in c91.items() if k not in COUNT_FIELDS}
    assert set(c87) == set(rest) and {k for k in rest if not same(rest[k], c87[k])} == {"hostmem_heads"}, \
        "configuration must be 87's plus the count fields"
    assert c87["hostmem_heads"] == len(t87.HOSTMEM_HEADS) == 8 and c91["hostmem_heads"] == 8 + len(t.COUNT_ORDERS) == 11
    k91, k87, k81 = constants(t), constants(t87), constants(t81)
    differing = sorted(k for k in set(k91) | set(k87) if k not in k91 or k not in k87 or not same(k91[k], k87[k]))
    assert differing == sorted((*COUNT_CONSTANTS, "HOSTMEM_RESERVE_SECONDS")), differing
    assert all(same(k91[k], k81[k]) for k in (*COUNT_CONSTANTS, "HOSTMEM_RESERVE_SECONDS")), "count constants are 81's"
    assert t.HOSTMEM_ALL_LAYERS is True and t.HOSTMEM_OUT is False and t.CONTROL_ASYNC is True
    assert t.DEVICE_BATCH_SIZE == 16 and t.TOTAL_BATCH_SIZE == 1_048_576 and t.EVAL_COMPUTE_DTYPE == torch.float32
    declared = plan()["schedule"]
    assert t.HOSTMEM_RESERVE_SECONDS == declared["hostmem_reserve_seconds"]
    assert t.CHECKPOINT_RESERVE_SECONDS == declared["checkpoint_reserve_seconds"]
    g91, n91 = groups(t)
    g87, n87 = groups(t87)
    assert g91 == g87 and n91 == n87, "device-side optimizer groups and parameters must be 87's"
    assert len(t.COUNT_ORDERS) == len(t.COUNT_SLOTS) == len(t.COUNT_KEEP) == len(t.COUNT_MINS) == 3
    table_bytes = 4 * sum(t.COUNT_KEEP)
    assert table_bytes <= 0.9 * ALLOWANCE, "tables must leave room for buffers, metadata and serialization overhead"
    return {"passed": True, "config_equals_81": True, "config_equals_87_plus_count_fields": True,
            "constants_differing_from_87": differing, "optimizer_groups_identical_to_87": True,
            "backbone_parameters": n91, "hostmem_heads": c91["hostmem_heads"], "count_orders": list(t.COUNT_ORDERS),
            "count_mins": list(t.COUNT_MINS), "compact_slots_per_order": list(t.COUNT_KEEP),
            "stored_table_bytes": table_bytes, "stored_table_fraction_of_allowance": round(table_bytes / ALLOWANCE, 4),
            "hashed_table_parameters": len(t.HOSTMEM_HEADS) * t.HOSTMEM_ROWS * t.HOSTMEM_DIM,
            "count_head_parameters": len(t.COUNT_ORDERS) * t.COUNT_KEYS * t.HOSTMEM_DIM,
            "reserve_seconds": {"hostmem": t.HOSTMEM_RESERVE_SECONDS, "checkpoint": t.CHECKPOINT_RESERVE_SECONDS}}


# -----------------------------------------------------------------------------
# Scratch-table properties (run 81's)

def check_count(t) -> dict:
    assert tuple(t.COUNT_ORDERS) == tuple(t.build_config().count_orders)
    torch.manual_seed(0)
    order, prime, bits = 6, 1009, 6
    mults = t.count_multipliers(order, 1)
    fresh = lambda: [torch.zeros(1 << bits, dtype=torch.int32) for _ in range(16)]
    window = torch.randint(0, 32768, (3, 41))
    slot, tag = t.count_slot_tag(window[:, :40], order, mults, prime)
    for b in range(3):
        for p in range(order - 1, 40):
            ctx = [int(window[b, p - j]) + 1 for j in range(order)]
            assert int(slot[b, p - order + 1]) == sum(a * c for a, c in zip(mults[0], ctx)) % prime
            assert int(tag[b, p - order + 1]) == 1 + sum(a * c for a, c in zip(mults[1], ctx)) % t.COUNT_TAGS
    chunks = fresh()
    hit, key = t.count_features(chunks, window, order, mults, prime, bits, True)
    assert not hit.any() and not key.any(), "a lookup never sees its own batch"
    # The gate: after one sighting every context hits at count 1 but not at min_count 2; after two it does.
    h1, _ = t.count_features(chunks, window[:, :40], order, mults, prime, bits, False, 1)
    h2, _ = t.count_features(chunks, window[:, :40], order, mults, prime, bits, False, 2)
    assert h1[:, order - 1:].float().mean() > 0.9 and not h2.any()
    t.count_features(chunks, window, order, mults, prime, bits, True)
    h2, key2 = t.count_features(chunks, window[:, :40], order, mults, prime, bits, False, 2)
    assert h2[:, order - 1:].float().mean() > 0.85 and (key2[h2] % 8 >= 2).all()
    # Without a gate the lookup is run 80's.
    h0, k0 = t.count_features(chunks, window[:, :40], order, mults, prime, bits, False)
    assert (k0[h0] % 8 >= 1).all() and h0.sum() >= h2.sum()
    # Counts saturate at 7; a different token decays the count and replaces it at 1.
    for _ in range(10):
        t.count_features(chunks, window, order, mults, prime, bits, True)
    _, key = t.count_features(chunks, window[:, :40], order, mults, prime, bits, False)
    assert int((key % 8).max()) == 7
    return {"passed": True, "hash_equals_definition": True, "lookup_never_sees_own_batch": True,
            "gate_hides_entries_below_min_count": True, "count_saturates_at_7": True}


# -----------------------------------------------------------------------------
# Compaction (run 81's)

def toy_config(t, keep, min_count=None, orders=(3, 5), slots=(509, 1021), bits=9, seed=7):
    min_count = tuple(min_count) if min_count is not None else (2,) * len(orders)
    return t.GPTConfig(sequence_len=64, vocab_size=32768, n_layer=1, n_head=2, n_embd=64, hostmem_heads=2 + len(orders),
                       hostmem_rows=37, hostmem_dim=4, hostmem_prime=31, hostmem_spec=((3, 5), (7, 11, 13)),
                       count_orders=orders, count_slots=slots, count_chunk_bits=bits, count_seed=seed, count_keep=keep,
                       count_min=min_count)


def fill_scratch(t, memory, rounds, seed=0, docs=300, length=48, vocab=30):
    """Observe `docs` random documents (vocab-limited so that contexts repeat) `rounds[i]` times each."""
    gen = torch.Generator().manual_seed(seed)
    stream = torch.randint(0, vocab, (docs, length + 1), generator=gen)
    for i in range(docs):
        for _ in range(rounds[i % len(rounds)]):
            memory.observe(stream[i:i + 1])
    return stream


def reference_compact(t, memory, keep, min_count):
    """Dictionary reference of the compaction: (identity -> packed), bucketed with the highest counts first."""
    result = []
    for k, order in enumerate(memory.orders):
        nb = keep[k] // t.COUNT_BUCKET
        params = t.count_compact_params(order, memory.seed)
        entries = []
        for c, chunk in enumerate(memory.chunks[k]):
            idx = ((chunk & 7) >= min_count[k]).nonzero().flatten()
            for i in idx.tolist():
                e = int(chunk[i])
                slot, tg = c * chunk.numel() + i, e >> 18
                b, ct = t.count_compact_hash(torch.tensor([slot]), torch.tensor([tg]), nb, params)
                entries.append((int(b), 7 - (e & 7), (int(ct) << 18) | (e & 0x3FFFF)))
        entries.sort()
        table, used = torch.zeros(keep[k], dtype=torch.int32), {}
        for b, _inv, v in entries:
            n = used.get(b, 0)
            if n < t.COUNT_BUCKET:
                table[b * t.COUNT_BUCKET + n] = v
                used[b] = n + 1
        result.append((table, len(entries), sum(used.values())))
    return result


def check_compact(t) -> dict:
    out = {}
    torch.manual_seed(0)
    for label, keep in (("roomy", (4096, 4096)), ("tight", (96, 56))):
        with tempfile.TemporaryDirectory(dir="/dev/shm") as folder:
            cfg = toy_config(t, keep, orders=(3, 5), slots=(509, 1021))
            memory = t.CountMemory(cfg, Path(folder), 0, lambda: None)
            stream = fill_scratch(t, memory, rounds=[1, 2, 3, 5, 8, 12])
            stats = memory.compact(1, lambda: None)
            ref = reference_compact(t, memory, keep, cfg.count_min)
            for k in range(2):
                assert torch.equal(memory.compacted[k], ref[k][0]), f"{label}: compact table {k} must equal the reference"
                assert stats["scanned"][k] == ref[k][1] and stats["kept"][k] == ref[k][2]
                assert stats["kept"][k] + stats["dropped"][k] == stats["scanned"][k]
            assert all(int(table.numel()) == n for table, n in zip(memory.compacted, keep))
            if label == "tight":
                assert stats["dropped"][0] > 0, "the tight table must overflow"
            # Scoring lookups equal the gated scratch lookups for the contexts that were kept.
            if label == "roomy":
                for k, order in enumerate(memory.orders):
                    params = t.count_compact_params(order, memory.seed)
                    window = stream[:, :48]
                    h_s, k_s = t.count_features(memory.chunks[k], window, order, memory.mults[k], memory.slots[k],
                                                memory.bits, False, cfg.count_min[k])
                    h_c, k_c = t.count_compact_lookup(memory.compacted[k], window, order, memory.mults[k],
                                                      memory.slots[k], params)
                    assert stats["dropped"][k] == 0
                    both = h_s & h_c
                    assert not (h_s & ~h_c).any(), "every gated scratch hit must be a compact hit"
                    assert float((k_s[both] == k_c[both]).float().mean()) > 0.995, "and read the same candidate and count"
                    extra = float((h_c & ~h_s).float().mean())
                    fill = int((memory.compacted[k] != 0).sum()) / memory.compacted[k].numel()
                    assert extra <= 3 * t.COUNT_BUCKET * fill / t.COUNT_TAGS + 1e-4, (extra, fill)
                    out[f"roomy_order{order}_extra_hit_fraction"] = round(extra, 6)
                out["roomy_compact_hits_contain_scratch_hits_with_equal_keys"] = True
            out[label] = {"scanned": stats["scanned"], "kept": stats["kept"], "dropped": stats["dropped"]}
            memory.compacted = memory.chunks = None
    # False hits: random absent contexts against a filled compact table.
    with tempfile.TemporaryDirectory(dir="/dev/shm") as folder:
        keep = (8192,)
        cfg = toy_config(t, keep, orders=(4,), slots=(1009,), bits=10)
        memory = t.CountMemory(cfg, Path(folder), 0, lambda: None)
        fill_scratch(t, memory, rounds=[2, 3], docs=400, length=60, vocab=32000)
        memory.compact(1, lambda: None)
        params = t.count_compact_params(4, memory.seed)
        absent = torch.randint(0, 32768, (4000, 60), generator=torch.Generator().manual_seed(99))
        hit, _ = t.count_compact_lookup(memory.compacted[0], absent, 4, memory.mults[0], memory.slots[0], params)
        rate = float(hit[:, 3:].float().mean())
        fill = int((memory.compacted[0] != 0).sum()) / keep[0]
        bound = t.COUNT_BUCKET * fill / t.COUNT_TAGS * 3 + 1e-4
        assert rate <= bound, (rate, bound)
        out["false_hit_rate_on_absent_contexts"] = round(rate, 6)
        out["false_hit_rate_bound_at_this_fill"] = round(bound, 6)
        memory.compacted = memory.chunks = None
    out["compaction_equals_dictionary_reference"] = True
    out["passed"] = True
    return out


def compact_worker(out_dir: Path) -> None:
    import torch.distributed as dist
    t = load("cand91_cw", RUN / "train.py")
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    keep = (240, 128)
    cfg = toy_config(t, keep, orders=(3, 5), slots=(1009, 2003), bits=9)
    folder = Path(os.environ["COMPACT_CHECK_DIR"])
    memory = t.CountMemory(cfg, folder, rank, dist.barrier)
    if rank == 0:
        fill_scratch(t, memory, rounds=[1, 2, 3, 5, 8, 12], docs=300)
    dist.barrier()
    stats = memory.compact(world, dist.barrier)
    if rank == 0:
        torch.save({"tables": [x.clone() for x in memory.compacted], "stats": stats}, out_dir / "multi.pt")
    dist.barrier()
    dist.destroy_process_group()


def check_compact_ranks(t, scratch: Path) -> dict:
    out = scratch / "compact91"
    out.mkdir(parents=True)
    with tempfile.TemporaryDirectory(dir="/dev/shm") as folder:
        env = dict(os.environ, COMPACT_CHECK_DIR=folder, OMP_NUM_THREADS="1")
        cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=4", str(Path(__file__).resolve()), "--compact-worker", str(out)]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if proc.returncode:
            raise RuntimeError(f"compact worker failed:\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}")
        leftovers = sorted(p.name for p in Path(folder).glob("scan*"))   # the small cstat files go with the run's directory
    multi = torch.load(out / "multi.pt", weights_only=True)
    with tempfile.TemporaryDirectory(dir="/dev/shm") as folder:
        keep = (240, 128)
        cfg = toy_config(t, keep, orders=(3, 5), slots=(1009, 2003), bits=9)
        memory = t.CountMemory(cfg, Path(folder), 0, lambda: None)
        fill_scratch(t, memory, rounds=[1, 2, 3, 5, 8, 12], docs=300)
        stats = memory.compact(1, lambda: None)
        single = [x.clone() for x in memory.compacted]
        memory.compacted = memory.chunks = None
    assert all(torch.equal(a, b) for a, b in zip(multi["tables"], single)), "4 ranks must equal one process bitwise"
    for key in ("scanned", "kept", "dropped"):
        assert multi["stats"][key] == stats[key]
    assert stats["dropped"][0] > 0 and sum(stats["kept"]) > 0
    assert not leftovers, f"scan scratch files must be removed: {leftovers}"
    return {"passed": True, "ranks": 4, "equal_to_single_process_bitwise": True,
            "stats": {k: stats[k] for k in ("scanned", "kept", "dropped")}, "scratch_files_removed": True}


# -----------------------------------------------------------------------------
# Union of the two mechanisms (87's check_87c.py, with a populated count config)

UNION = dict(sequence_len=64, n_layer=6, n_head=2, n_embd=256, value_embeds=2, hostmem_rows=1009, hostmem_dim=64,
             hostmem_prime=1009, hostmem_spec=((3, 5), (7, 11, 13)))
UNION_COUNTS = dict(count_orders=(3, 5), count_slots=(1009, 2003), count_chunk_bits=7, count_seed=5,
                    count_keep=(512, 256), count_min=(2, 2))


def union_config(m, with_counts: bool):
    """6 blocks of width 256: value embeddings on 0-1 and 4-5, gains on 2-5 (2-3 without a value embedding); two
    hashed heads of 64 and, with counts, two count heads of 64 (mem is 256 wide). The count fields are always given
    explicitly: inherited from build_config they would build the full-size 940 MB tables and three count heads."""
    cfg = {**asdict(m.build_config()), **UNION, "vocab_size": m.TOKENIZER_VOCAB_SIZE}
    if with_counts:
        cfg.update(UNION_COUNTS, hostmem_heads=4)
    else:
        cfg.update(hostmem_heads=2)      # 87c: no count fields at all
    return m.GPTConfig(**cfg)


def check_union(t) -> dict:
    t81, t87 = load("ref81", P81 / "train.py"), load("ref87", P87 / "train.py")
    for m in (t, t81, t87):
        m.COMPUTE_DTYPE = torch.float32
        m.HOSTMEM_EXTERNAL = False
    cfg = union_config(t, True)
    n_hashed = len(cfg.hostmem_spec) * cfg.hostmem_dim
    width = cfg.hostmem_heads * cfg.hostmem_dim
    assert (n_hashed, width) == (128, 256)
    # Run 81's model, every all-zero matrix made non-zero (zero c_proj would hide every value path), random scoring
    # host tables and compact count tables filled from a real compaction.
    torch.manual_seed(1)
    m81 = t81.GPT(union_config(t81, True))
    m81.init_weights()
    with torch.no_grad():
        for p in m81.parameters():
            if p.ndim == 2 and p.abs().sum() == 0:
                p.normal_(0, 0.02)
        for table in m81.hostmem:
            table.weight.normal_(std=0.5)
    gen = torch.Generator().manual_seed(3)
    stream = torch.randint(0, 40, (4, 65), generator=gen)
    with tempfile.TemporaryDirectory(dir="/dev/shm") as folder:
        memory = t81.CountMemory(union_config(t81, True), Path(folder), 0, lambda: None)
        for _ in range(3):
            memory.observe(stream)
        memory.compact(1, lambda: None)
        with torch.no_grad():
            for k in range(2):
                m81.countmem[k].table.copy_(memory.compacted[k])
        memory.compacted = memory.chunks = None
    m91 = t.GPT(cfg)
    m91.init_weights()
    missing, unexpected = m91.load_state_dict(m81.state_dict(), strict=False)
    gain_names = sorted(n for n, _ in m91.named_parameters() if n.endswith("mem_gain"))
    assert not unexpected and sorted(missing) == gain_names and len(gain_names) == 4, (missing, unexpected)
    gains = gains_of(m91)
    assert all(float(g.abs().sum()) == 0.0 for g in gains)
    idx = stream[:2, :64]
    mem = torch.randn(2, 64, width, generator=torch.Generator().manual_seed(4), requires_grad=True)
    with torch.no_grad():
        looked = m91.hostmem_lookup(idx)
        count_hits = float((looked[..., n_hashed:].abs().sum(-1) > 0).float().mean())
        train_equal = torch.equal(m81(idx, mem=mem), m91(idx, mem=mem))
        score_equal = torch.equal(m81(idx), m91(idx))
    assert count_hits > 0.3, count_hits
    assert train_equal and score_equal, "at gains 0 the merged model must compute run 81's logits exactly"
    # Gradients at initialization: every gain, and both slices of mem.
    loss = m91(idx, targets=torch.roll(idx, -1, 1), mem=mem)
    loss.backward()
    gain_grads = [float(g.grad.abs().sum()) if g.grad is not None else None for g in gains]
    count_grad, hashed_grad = float(mem.grad[..., n_hashed:].abs().sum()), float(mem.grad[..., :n_hashed].abs().sum())
    assert all(v is not None and v > 0 for v in gain_grads) and count_grad > 0 and hashed_grad > 0, \
        (gain_grads, count_grad, hashed_grad)
    # Non-zero gains: each block's value-mix input depends on the count slice of mem only in layers 0..value_embeds-1.
    m91.zero_grad(set_to_none=True)
    with torch.no_grad():
        for i, g in enumerate(gains):
            g.fill_(0.25 + 0.125 * i)
    captured = {}
    hooks = [block.register_forward_pre_hook(lambda _mod, args, i=i: captured.__setitem__(i, args[5]))
             for i, block in enumerate(m91.transformer.h)]
    try:
        mem2 = mem.detach().clone().requires_grad_(True)
        m91(idx, mem=mem2)
    finally:
        for hook in hooks:
            hook.remove()
    reach = {}
    for i, ve in sorted(captured.items()):
        if ve is None:
            continue
        weight = torch.randn(ve.shape, generator=torch.Generator().manual_seed(10 + i))
        (grad,) = torch.autograd.grad((ve * weight).sum(), mem2, retain_graph=True)
        reach[i] = {"count": float(grad[..., n_hashed:].abs().sum()), "hashed": float(grad[..., :n_hashed].abs().sum())}
    assert sorted(reach) == list(range(cfg.n_layer)), reach
    for i, r in reach.items():
        if i < cfg.value_embeds:
            assert r["count"] > 0 and r["hashed"] > 0, (i, r)
        else:
            assert r["count"] == 0.0 and r["hashed"] > 0, (i, r)
    # 87c side: with the count slice zeroed and the same non-zero gains, run 87c's model on the hashed slice alone.
    m87 = t87.GPT(union_config(t87, False))
    m87.init_weights()
    shared = {k: v for k, v in m91.state_dict().items() if not k.startswith(("hostmem.", "countmem."))}
    missing87, unexpected87 = m87.load_state_dict(shared, strict=False)
    assert not unexpected87 and all(k.startswith("hostmem.") for k in missing87), (missing87, unexpected87)
    hashed = mem.detach()[..., :n_hashed]
    with torch.no_grad():
        zeroed = torch.cat((hashed, torch.zeros_like(mem.detach()[..., n_hashed:])), dim=-1)
        equal_87c = torch.equal(m91(idx, mem=zeroed), m87(idx, mem=hashed))
    assert equal_87c, "with the count slice zeroed the gated blocks must compute 87c's values exactly"
    return {"passed": True, "config": {"n_layer": cfg.n_layer, "n_embd": cfg.n_embd, "value_embeds": cfg.value_embeds,
                                       "hashed_heads": len(cfg.hostmem_spec), "count_heads": len(cfg.count_orders),
                                       "hostmem_dim": cfg.hostmem_dim},
            "gains": len(gains), "count_hit_fraction_scoring_lookup": round(count_hits, 4),
            "logits_equal_81_at_zero_gains_training_path": True, "logits_equal_81_at_zero_gains_scoring_path": True,
            "gain_grad_magnitudes": gain_grads, "mem_count_slice_grad": count_grad, "mem_hashed_slice_grad": hashed_grad,
            "count_slice_reaches_layers": [i for i, r in reach.items() if r["count"] > 0],
            "logits_equal_87c_with_count_slice_zeroed_nonzero_gains": True}


# -----------------------------------------------------------------------------
# Scoring path, checkpoint, size rule (run 81's, with non-zero gains)

def tiny_config(t, keep=(512, 256)):
    return t.GPTConfig(sequence_len=64, vocab_size=32768, n_layer=3, n_head=2, n_embd=64, xsa_last_n=1, value_embeds=1,
                       ngram_tables=1, hostmem_heads=4, hostmem_rows=37, hostmem_dim=4, hostmem_prime=31,
                       hostmem_spec=((3, 5), (7, 11, 13)), count_orders=(3, 5), count_slots=(1009, 2003),
                       count_chunk_bits=7, count_seed=5, count_keep=keep, count_min=(2, 2))


def check_score(t, inference) -> dict:
    import prepare
    t.COMPUTE_DTYPE = torch.float32
    t.HOSTMEM_EXTERNAL = False
    cfg = tiny_config(t)
    torch.manual_seed(0)
    model = t.GPT(cfg)
    model.init_weights()
    with torch.no_grad():
        for table in model.hostmem:
            table.weight.normal_(std=0.5)
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(0.0, 0.02)
        for i, gain in enumerate(gains_of(model)):
            gain.fill_(0.3 + 0.2 * i)      # 91: the scoring path runs the gated blocks too
    assert len(gains_of(model)) == cfg.n_layer - cfg.value_embeds == 2
    assert not any("countmem" in n for n, _ in model.named_parameters()), "count tables must not be parameters"
    assert {n for n, _ in model.named_buffers() if "countmem" in n} == {"countmem.0.table", "countmem.1.table"}
    # Fill the compact tables from a scratch CountMemory so scoring sees real compacted entries.
    with tempfile.TemporaryDirectory(dir="/dev/shm") as folder:
        mem_cfg = toy_config(t, cfg.count_keep, orders=cfg.count_orders, slots=cfg.count_slots, bits=7, seed=cfg.count_seed)
        memory = t.CountMemory(mem_cfg, Path(folder), 0, lambda: None)
        gen = torch.Generator().manual_seed(3)
        stream = torch.randint(0, 40, (4, 65), generator=gen)
        for _ in range(3):
            memory.observe(stream)
        memory.compact(1, lambda: None)
        for k in range(2):
            model.countmem[k].table.copy_(memory.compacted[k])
        memory.compacted = memory.chunks = None
    idx = stream[:, :64]
    model.eval()
    with torch.no_grad():
        mem = model.hostmem_lookup(idx)
        seen = (mem[..., 8:].abs().sum(-1) > 0).float().mean().item()
        unseen = model.hostmem_lookup(torch.randint(300, 400, (2, 64), generator=gen))[..., 8:].abs().sum().item()
        logits = model(idx)
        assert torch.equal(model(idx), logits) and torch.equal(model(idx[:2]), logits[:2])
        assert torch.equal(model(idx, mem=mem), logits), "scoring lookup and training-path mem must agree"
    assert seen > 0.3 and unseen == 0.0 and torch.isfinite(logits).all(), (seen, unseen)
    # Checkpoint round trip through the official loader, and the official size rule with the tables counted as stored data.
    t.HOSTMEM_EXTERNAL = True
    train_model = t.GPT(cfg)
    t.HOSTMEM_EXTERNAL = False
    train_model.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith(("hostmem.", "countmem."))})
    extra = {k: v.detach().clone() for k, v in model.state_dict().items() if k.startswith(("hostmem.", "countmem."))}
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "final.pt"
        t.save_checkpoint(path, train_model, {"check": "count"}, extra_state=extra)
        payload = torch.load(path, map_location="cpu", weights_only=True)
        assert list(payload) == list(prepare.CHECKPOINT_PAYLOAD_KEYS)
        assert all(k in payload["model_state"] for k in ("transformer.h.1.attn.mem_gain", "transformer.h.2.attn.mem_gain"))
        wrapper = inference.ModelWrapper(t.load_for_eval(str(path), torch.device("cpu")))
        wrapper.max_seq_len = 64
        with torch.no_grad():
            diff = (wrapper(idx).float() - logits.float()).abs().max().item()
        assert diff == 0.0
    # The same with the full-size compact tables (940 MB, three orders): prepare's own check counts them as non-parameter bytes.
    size_cfg = t.GPTConfig(sequence_len=64, vocab_size=32768, n_layer=3, n_head=2, n_embd=64, xsa_last_n=1, value_embeds=1,
                           ngram_tables=1, hostmem_heads=5, hostmem_rows=37, hostmem_dim=4, hostmem_prime=31,
                           hostmem_spec=((3, 5), (7, 11, 13)), count_orders=(3, 5, 7), count_slots=(1009, 2003, 3001),
                           count_chunk_bits=7, count_seed=5, count_keep=tuple(t.COUNT_KEEP), count_min=(2, 2, 2))
    scoring = t.GPT(size_cfg)
    extra = {k: v for k, v in scoring.state_dict().items() if k.startswith(("hostmem.", "countmem."))}
    t.HOSTMEM_EXTERNAL = True
    train_model = t.GPT(size_cfg)
    t.HOSTMEM_EXTERNAL = False
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "final.pt"
        t.save_checkpoint(path, train_model, {"check": "size"}, extra_state=extra)
        wrapper = inference.ModelWrapper(t.load_for_eval(str(path), torch.device("cpu")))
        report = prepare.checkpoint_size_report(path, wrapper.model)
    tables = 4 * sum(t.COUNT_KEEP)
    assert report["within_cap"] and report["non_param_bytes"] >= tables and report["non_param_bytes"] < ALLOWANCE, report
    return {"passed": True, "count_tables_are_buffers_not_parameters": True, "nonzero_gains": 2,
            "round_trip_max_abs_logit_diff": diff, "misses_read_zeros": True, "stateless_and_batch_independent": True,
            "scoring_lookup_equals_training_mem_path": True,
            "full_size_checkpoint_bytes": report["checkpoint_bytes"], "full_size_param_bytes": report["param_bytes"],
            "full_size_non_param_bytes": report["non_param_bytes"], "count_table_bytes": tables,
            "non_table_overhead_bytes": report["non_param_bytes"] - tables, "allowance_bytes": ALLOWANCE,
            "headroom_bytes": ALLOWANCE - report["non_param_bytes"], "within_cap": report["within_cap"]}


# -----------------------------------------------------------------------------
# Frozen fp32 inference (run 81's prepare_submission.py CPU checks; 91's train.py is already the package form)

def check_inference(t, inference) -> dict:
    from core_eval.evaluator import validate_inference_behavior
    assert t.compute_dtype_for(SimpleNamespace(type="neuron")) == torch.bfloat16, "training stays bf16"
    assert t.EVAL_COMPUTE_DTYPE == torch.float32
    assert t.resolve_batch(64, 16, 1048576) == (1048576, 1)
    cfg = t.GPTConfig(sequence_len=16, vocab_size=32768, n_layer=3, n_head=2, n_embd=64, xsa_last_n=1, value_embeds=1,
                      ngram_tables=1, hostmem_heads=3, hostmem_rows=37, hostmem_dim=4, hostmem_prime=31,
                      hostmem_spec=((3, 5), (7, 11, 13, 17)), count_orders=(3,), count_slots=(1009,), count_chunk_bits=7,
                      count_seed=5, count_keep=(64,), count_min=(2,))
    t.HOSTMEM_EXTERNAL = False
    t.COMPUTE_DTYPE = torch.bfloat16
    torch.manual_seed(42)
    model = t.GPT(cfg)
    model.init_weights()
    tokens = torch.arange(16).reshape(2, 8).long()
    targets = tokens.add(1)
    with torch.no_grad():
        for table in model.hostmem:
            table.weight.normal_(std=0.03)
        for i, gain in enumerate(gains_of(model)):
            gain.fill_(0.2 + 0.1 * i)
    with tempfile.TemporaryDirectory(dir="/dev/shm") as folder:
        memory = t.CountMemory(cfg, Path(folder), 0, lambda: None)
        for _ in range(3):
            memory.observe(torch.cat((tokens, targets[:, -1:]), dim=1))
        memory.compact(1, lambda: None)
        with torch.no_grad():
            model.countmem[0].table.copy_(memory.compacted[0])
        memory.compacted = memory.chunks = None
    model.train()
    loss = model(tokens, targets)      # bf16 training arithmetic on the CPU (COMPUTE_DTYPE bf16)
    loss.backward()
    assert torch.isfinite(loss) and all(g.grad is not None for g in gains_of(model))
    with tempfile.TemporaryDirectory(prefix="run91-inference-") as folder:
        checkpoint = Path(folder) / "tiny.pt"
        t.save_checkpoint(checkpoint, model, {"scope": "disposable CPU fixture"})
        candidate = t.load_for_eval(str(checkpoint), torch.device("cpu"))
        assert t.COMPUTE_DTYPE == torch.float32, "load_for_eval freezes fp32 for scoring"
        reference = t.GPT(cfg)            # the same weights in the canonical fp32 eager path
        reference.load_state_dict(model.state_dict())
        reference.eval()
        wrapper = inference.ModelWrapper(candidate)
        assert wrapper.get_eval_worker() == {"worker_id": 0, "worker_count": 1, "is_leader": True}
        assert wrapper.max_seq_len == 1024
        # The unchanged official validator uses the exposed context length; bound only this tiny fixture to 16 tokens.
        wrapper.max_seq_len = 16
        before = {name: tensor.clone() for name, tensor in wrapper.state_dict().items()}
        seen = []

        def check_linear(_module, inputs, result):
            assert inputs[0].dtype == result.dtype == torch.float32
            seen.append(_module.__class__.__name__)

        hooks = [module.register_forward_hook(check_linear) for module in candidate.modules()
                 if isinstance(module, torch.nn.Linear)]
        try:
            with torch.no_grad():
                hits = float((candidate.hostmem_lookup(tokens)[..., 8:].abs().sum(-1) > 0).float().mean())
                expected = reference(tokens)
                actual = wrapper(tokens)
                assert actual.dtype == torch.float32 and actual.shape == (2, 8, 32768)
                assert torch.equal(expected, actual)
                changed = tokens.clone()
                changed[:, 4:] = changed[:, 4:].flip(1)
                assert torch.equal(actual[:, :4], wrapper(changed)[:, :4])
                validate_inference_behavior(wrapper, torch.device("cpu"), 32768)
        finally:
            for hook in hooks:
                hook.remove()
        assert hits > 0.3, hits
        assert seen and all(torch.equal(value, before[name]) for name, value in wrapper.state_dict().items())
        assert not candidate.use_nki_glue
    return {"passed": True, "training_compute_dtype_bf16": True, "eval_compute_dtype_fp32": True,
            "batch_resolution_16x1024x64": True, "count_head_hit_fraction": round(hits, 4),
            "fp32_logits_bitwise_equal_to_eager_fp32": True, "all_linear_inputs_outputs_fp32": True,
            "causality_batch_independence_determinism_state_invariance": True, "official_worker_contract": True,
            "core_time": "unmeasured for 91; 87 full-14400-01 CORE took 634 s of 3600 s (the count lookups add CPU work)"}


# -----------------------------------------------------------------------------
# Atomic save (run 81's); the reserve is the plan's

def check_save(t) -> dict:
    import signal
    cfg = tiny_config(t)
    t.HOSTMEM_EXTERNAL = True
    model = t.GPT(cfg)
    t.HOSTMEM_EXTERNAL = False
    extra = {f"hostmem.{i}.weight": torch.randn(3_000_000) for i in range(100)}
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(SystemExit(143)))
        signal.setitimer(signal.ITIMER_REAL, 0.25)
        interrupted = False
        try:
            t.save_checkpoint(folder / "x.pt", model, {"check": "x"}, extra_state=extra)
        except SystemExit:
            interrupted = True
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
        assert interrupted and not (folder / "x.pt").exists() and not list(folder.glob("*.partial")), list(folder.iterdir())
        t.save_checkpoint(folder / "done.pt", model, {"check": "done"}, extra_state={"hostmem.0.weight": torch.zeros(4, 4)})
        assert (folder / "done.pt").exists() and not list(folder.glob("*.partial"))
        torch.load(folder / "done.pt", map_location="cpu", weights_only=True, mmap=True)
    declared = plan()["schedule"]
    assert t.HOSTMEM_RESERVE_SECONDS == declared["hostmem_reserve_seconds"]
    assert t.CHECKPOINT_RESERVE_SECONDS + t.HOSTMEM_RESERVE_SECONDS < 0.1 * t.TRAIN_TIME_BUDGET_SECONDS
    return {"passed": True, "interrupted_save_leaves_no_final_pt": True, "finished_save_loads_and_leaves_no_partial": True,
            "reserve_seconds": t.CHECKPOINT_RESERVE_SECONDS + t.HOSTMEM_RESERVE_SECONDS}


# -----------------------------------------------------------------------------
# Multi-process exchange against a single-process reference (run 81's)

def ex_config(t):
    return t.GPTConfig(sequence_len=EX["seq"], vocab_size=32768, n_layer=1, n_head=4, n_embd=64, hostmem_heads=4,
                       hostmem_rows=EX["rows"], hostmem_dim=EX["dim"], hostmem_prime=EX["prime"],
                       hostmem_spec=((3, 5), (7, 11, 13)), count_orders=(3, 5), count_slots=(509, 1021),
                       count_chunk_bits=9, count_seed=1, count_keep=(512, 512), count_min=(2, 2))


def ex_inputs(rank, step):
    gen = torch.Generator().manual_seed(1000 * step + rank)
    return torch.randint(0, EX["vocab"], (EX["batch"], EX["seq"]), generator=gen, dtype=torch.int32)


def ex_counts(rank, step):
    """Synthetic count lookups (the real ones depend on the racing shared tables): hit mask and key = token * 8 + count."""
    gen = torch.Generator().manual_seed(5000 * step + rank + 11)
    shape = (EX["batch"], EX["seq"], 2)
    hit = torch.rand(shape, generator=gen) < 0.4
    key = torch.randint(0, EX["vocab"], shape, generator=gen) * 8 + torch.randint(1, 8, shape, generator=gen)
    return hit, torch.where(hit, key, torch.zeros_like(key))


def ex_grad(rank, step, gathered):
    gen = torch.Generator().manual_seed(7000 + 100 * step + rank)
    return (0.25 * gathered.float() - 0.004 + torch.randn(gathered.shape, generator=gen) * 0.01).to(torch.bfloat16)


def ex_keys(t, cfg, rank, step):
    stride = cfg.hostmem_prime // t.COUNT_KEYS
    null = rank * (cfg.hostmem_rows // EX["world"])
    null = null + (1 - null) % stride
    hit, key = ex_counts(rank, step)
    rows = t.hostmem_rows(ex_inputs(rank, step), cfg.hostmem_spec, cfg.hostmem_prime, cfg.hostmem_rows)
    crow = torch.where(hit, t.count_key_rows(key) * stride, torch.full_like(key, null))
    offsets = torch.arange(cfg.hostmem_heads) * cfg.hostmem_rows
    return torch.cat((rows, crow), dim=2).add(offsets).view(-1), hit


def exchange_worker(out_dir: Path) -> None:
    import torch.distributed as dist
    t = load("cand91_worker", RUN / "train.py")
    t.HOSTMEM_CHUNK = EX["chunk"]
    dist.init_process_group("gloo")
    rank = dist.get_rank()
    group = dist.new_group(backend="gloo")
    hm = t.HostMemory(ex_config(t), EX["batch"], EX["seq"], torch.device("cpu"), group)
    shm_dir = str(hm.dir)
    gathered = []
    hm.gather(ex_inputs(rank, 0), ex_counts(rank, 0))
    gathered.append(hm.mem.detach().clone())
    for s in range(EX["steps"]):
        hm.mem.grad = ex_grad(rank, s, gathered[s])
        hm.gather(ex_inputs(rank, s + 1), ex_counts(rank, s + 1))
        gathered.append(hm.mem.detach().clone())
        hm.push(s, EX["lrm"][s])
    hm.drain()
    hm.compact_counts()   # nothing was observed here: empty compact tables, but the collective path runs
    result = {"gathered": torch.stack(gathered), "updates": hm.updates, "dir": shm_dir}
    if rank == 0:
        result.update(state=hm._state.clone(), shadow=hm._shadow.clone(),
                      export={k: v.clone() for k, v in hm.export().items() if k.startswith("hostmem.")})
    dist.barrier()
    hm.close()
    torch.save(result, out_dir / f"rank{rank}.pt")
    dist.destroy_process_group()


def unpack_state(state, d):
    moments = state[:, d:].contiguous().view(torch.bfloat16)
    return state[:, :d].contiguous().view(torch.float32), moments[:, :d], moments[:, d:]


def ex_reference(t):
    """Dense single-process emulation: rank-ordered sums, mean over ranks, Adam on touched rows (fp32 masters, bf16
    moments); the gather of batch j sees the tables after update j - 1 - staleness, and a miss reads zeros."""
    torch.set_num_threads(1)
    cfg = ex_config(t)
    k_, r_, d_, w_ = cfg.hostmem_heads, cfg.hostmem_rows, cfg.hostmem_dim, EX["world"]
    kh = k_ - 2
    w = torch.zeros(k_ * r_, d_)
    m16, v16 = (torch.zeros(k_ * r_, d_, dtype=torch.bfloat16) for _ in range(2))
    lr0 = t.VALUE_EMBED_LR * (cfg.n_embd / 768) ** -0.5
    (b1, b2), eps = t.HOSTMEM_BETAS, t.HOSTMEM_EPS
    visible = {-1: w.to(torch.bfloat16)}

    def gather(r, j):
        keys, hit = ex_keys(t, cfg, r, j)
        rows = visible[max(j - 1 - t.HOSTMEM_STALENESS, -1)][keys].view(EX["batch"], EX["seq"], k_, d_).clone()
        rows[:, :, kh:] *= hit.unsqueeze(-1).to(rows.dtype)
        return rows.view(EX["batch"], EX["seq"], k_ * d_)

    gathered = {r: [gather(r, 0)] for r in range(w_)}
    for s in range(EX["steps"]):
        acc = torch.zeros(k_ * r_, d_)
        for r in range(w_):
            acc.index_add_(0, ex_keys(t, cfg, r, s)[0], ex_grad(r, s, gathered[r][s]).view(-1, d_).float())
        rows = torch.unique(torch.cat([ex_keys(t, cfg, r, s)[0] for r in range(w_)]))
        g, n = acc[rows] / w_, s + 1
        step_size, bias2_sqrt = lr0 * EX["lrm"][s] / (1.0 - b1 ** n), math.sqrt(1.0 - b2 ** n)
        wr, m, v = w[rows], m16[rows].float(), v16[rows].float()
        m.lerp_(g, 1.0 - b1)
        v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
        m16[rows], v16[rows] = m.to(torch.bfloat16), v.to(torch.bfloat16)
        den = torch.sqrt(v)
        den.div_(bias2_sqrt).add_(eps)
        wr.addcdiv_(m, den, value=-step_size)
        w[rows] = wr
        visible[s] = w.to(torch.bfloat16)
        for r in range(w_):
            gathered[r].append(gather(r, s + 1))
    return {"w": w, "m": m16, "v": v16, "gathered": {r: torch.stack(gathered[r]) for r in range(w_)}}


def run_exchange(scratch: Path, shm_root: Path, tag: str):
    out = scratch / f"exchange91-{tag}"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    env = dict(os.environ, HOSTMEM_SHM_ROOT=str(shm_root), OMP_NUM_THREADS="1")
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={EX['world']}", str(Path(__file__).resolve()),
           "--exchange-worker", str(out)]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError(f"exchange worker failed:\n{proc.stdout[-4000:]}\n{proc.stderr[-4000:]}")
    return [torch.load(out / f"rank{r}.pt", weights_only=True) for r in range(EX["world"])]


def check_exchange(t, scratch: Path) -> dict:
    shm_root = Path(tempfile.mkdtemp(prefix="claude-count91-check-", dir="/dev/shm"))
    try:
        a, b = run_exchange(scratch, shm_root, "a"), run_exchange(scratch, shm_root, "b")
        leftovers = sorted(p.name for p in shm_root.iterdir())
    finally:
        shutil.rmtree(shm_root, ignore_errors=True)
    assert not leftovers, f"rank 0 must remove its shared-memory directory: {leftovers}"
    ref = ex_reference(t)
    d_ = EX["dim"]
    deterministic = torch.equal(a[0]["state"], b[0]["state"]) and all(
        torch.equal(a[r]["gathered"], b[r]["gathered"]) for r in range(EX["world"]))
    assert deterministic, "two identical runs must give bitwise-identical tables"
    w, m, v = unpack_state(a[0]["state"], d_)
    assert torch.equal(w, ref["w"]) and torch.equal(m, ref["m"]) and torch.equal(v, ref["v"]), \
        "masters and bf16 moments must equal the single-process reference bitwise"
    assert all(torch.equal(a[r]["gathered"], ref["gathered"][r]) for r in range(EX["world"])), \
        "every gather must see exactly the tables after update j-1-staleness, with misses zeroed"
    cfg = ex_config(t)
    stride = cfg.hostmem_prime // t.COUNT_KEYS
    exported = a[0]["export"]
    for k in (2, 3):
        table = exported[f"hostmem.{k}.weight"]
        shadow = a[0]["shadow"][k * cfg.hostmem_rows:(k + 1) * cfg.hostmem_rows]
        assert table.shape == (t.COUNT_KEYS, d_)
        assert torch.equal(table, shadow[::stride][:t.COUNT_KEYS])
    assert all(exported[f"hostmem.{k}.weight"].shape[0] == EX["rows"] for k in (0, 1))
    touched = [int((v[k * cfg.hostmem_rows:(k + 1) * cfg.hostmem_rows] != 0).any(dim=1).sum()) for k in range(4)]
    assert all(n > 0 for n in touched) and all(r["updates"] == EX["steps"] for r in a + b)
    return {"passed": True, "world": EX["world"], "steps": EX["steps"], "heads": 4, "count_heads": 2,
            "masters_and_bf16_moments_equal_single_process_reference_bitwise": True,
            "gathers_equal_reference_with_misses_zeroed_bitwise": True, "deterministic_across_two_runs_bitwise": True,
            "compact_count_head_export_equals_strided_shadow": True, "touched_rows_per_head": touched,
            "shm_directory_removed": True}


# -----------------------------------------------------------------------------
# End-to-end main() on CPU (run 81's)

def main_worker(out_dir: Path) -> None:
    t = load("cand91_main", RUN / "train.py")
    build_config = t.build_config
    t.build_config = lambda: build_config(depth=MAIN["depth"], n_embd=MAIN["n_embd"])
    t.HOSTMEM_ROWS, t.HOSTMEM_PRIME, t.HOSTMEM_DIM = 1 << 20, 1048573, MAIN["dim"]
    t.COUNT_SLOTS, t.COUNT_CHUNK_BITS, t.COUNT_KEEP = (1_000_003,) * 3, 18, MAIN["keep"]
    t.COUNT_MINS = (2, 2, 2)    # the short fixture sees too few repeats for the production gates (3, 4, 2)
    t.PACKED_COMM = False
    t.CHECKPOINT_RESERVE_SECONDS = t.HOSTMEM_RESERVE_SECONDS = 0.0
    t.TRAIN_STARTUP_STEPS_EXCLUDED = 1
    sys.argv = ["train.py", "--device-type", "cpu", "--expected-world-size", str(MAIN["world"]),
                "--device-batch-size", str(MAIN["batch"]), "--global-batch-tokens", str(MAIN["batch"] * 1024 * MAIN["world"]),
                "--max-train-seconds", str(MAIN["seconds"]), "--num-steps", "100000", "--no-eval-public", "--out-dir", str(out_dir)]
    t.main()


def check_main(scratch: Path, cache: Path | None) -> dict:
    import prepare
    if cache is None:
        return {"passed": None, "skipped": "no --data-cache with corpus shards and tokenizer was given"}
    out = scratch / "main91"
    if out.exists():
        shutil.rmtree(out)
    shm_root = Path(tempfile.mkdtemp(prefix="claude-count91-main-", dir="/dev/shm"))
    env = dict(os.environ, HOSTMEM_SHM_ROOT=str(shm_root), OMP_NUM_THREADS="2", NEURON_COMPETITION_R2_CACHE_DIR=str(cache))
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={MAIN['world']}", str(Path(__file__).resolve()), "--main-worker", str(out)]
    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        leftovers = sorted(p.name for p in shm_root.iterdir())
    finally:
        shutil.rmtree(shm_root, ignore_errors=True)
    if proc.returncode:
        raise RuntimeError(f"main() failed:\n{(proc.stdout + proc.stderr)[-6000:]}")
    assert not leftovers, leftovers
    logged = [line for line in proc.stdout.splitlines() if "count compaction:" in line]
    assert len(logged) == 1, "the compaction statistics (kept and dropped per order) must be logged once"
    payload = torch.load(out / "final.pt", map_location="cpu", weights_only=True, mmap=True)
    meta, state = payload["meta"], payload["model_state"]
    assert list(payload) == list(prepare.CHECKPOINT_PAYLOAD_KEYS) and meta["hostmem_updates"] == meta["step"] >= 5
    compaction = meta["count_compaction"]
    assert all(len(compaction[key]) == 3 for key in ("scanned", "kept", "dropped")) and "seconds" in compaction
    assert sum(compaction["kept"]) > 0 and meta["late_ema_samples"] >= 1
    tables = {k: v for k, v in state.items() if k.startswith("countmem.")}
    assert sorted(tables) == [f"countmem.{k}.table" for k in range(3)] and all(v.dtype == torch.int32 for v in tables.values())
    assert [v.numel() for _, v in sorted(tables.items())] == list(MAIN["keep"])
    filled = [int(torch.count_nonzero(v)) for _, v in sorted(tables.items())]
    assert sum(filled) == sum(compaction["kept"])
    gains = sorted(k for k in state if k.endswith("mem_gain"))
    assert len(gains) == MAIN["depth"] - 3, gains          # VALUE_EMBEDS = 3: gains on layers 3-5
    inference = load("inference91", RUN / "inference.py")
    wrapper = inference.load_for_eval(str(out / "final.pt"), torch.device("cpu"))
    report = prepare.checkpoint_size_report(out / "final.pt", wrapper.model)
    with torch.no_grad():
        logits = wrapper(torch.from_numpy(np.random.default_rng(10).integers(0, 32768, size=(1, 64))))
    assert torch.isfinite(logits).all() and report["within_cap"]
    steps = meta["step"]
    shutil.rmtree(out)
    return {"passed": True, "ranks": MAIN["world"], "seconds": MAIN["seconds"], "steps": steps,
            "hostmem_updates": meta["hostmem_updates"], "late_ema_samples": meta["late_ema_samples"],
            "compaction": compaction, "compaction_logged": logged[0][:400], "filled_slots": filled,
            "gains_in_checkpoint": len(gains), "non_param_bytes": report["non_param_bytes"],
            "within_cap": report["within_cap"], "shm_directory_removed": True}


# -----------------------------------------------------------------------------
# Contract

def check_contract() -> dict:
    proc = subprocess.run([sys.executable, "prepare.py", "check", "--train-py", str(RUN / "train.py"),
                           "--inference-py", str(RUN / "inference.py"), "--launch-command", LAUNCH],
                          cwd=REPO, capture_output=True, text=True)
    assert proc.returncode == 0 and "check passed" in proc.stdout, proc.stdout + proc.stderr
    return {"passed": True, "prepare_check": "check passed", "launch_command": LAUNCH}


def main() -> int:
    if "--exchange-worker" in sys.argv:
        exchange_worker(Path(sys.argv[sys.argv.index("--exchange-worker") + 1]))
        return 0
    if "--main-worker" in sys.argv:
        main_worker(Path(sys.argv[sys.argv.index("--main-worker") + 1]))
        return 0
    if "--compact-worker" in sys.argv:
        compact_worker(Path(sys.argv[sys.argv.index("--compact-worker") + 1]))
        return 0
    torch.set_num_threads(4)
    cache = Path(sys.argv[sys.argv.index("--data-cache") + 1]) if "--data-cache" in sys.argv else None
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
    assert only is None or set(only) <= set(SECTIONS), f"unknown sections: {sorted(set(only) - set(SECTIONS))}"
    path = RUN / "artifacts/local-checks.json"
    source = digest(RUN / "train.py")
    previous = json.loads(path.read_text()) if only and path.exists() else {}
    checks = dict(previous.get("checks", {})) if previous.get("source_sha256") == source else {}
    scratch = Path(tempfile.mkdtemp(prefix="check91-"))
    try:
        t = load("cand91", RUN / "train.py")
        inference = load("inference91_static", RUN / "inference.py")
        sections = {"render": check_render, "config": check_config, "count": lambda: check_count(t),
                    "compact": lambda: check_compact(t), "compact_ranks": lambda: check_compact_ranks(t, scratch),
                    "union": lambda: check_union(t), "score": lambda: check_score(t, inference),
                    "inference": lambda: check_inference(t, inference), "save": lambda: check_save(t),
                    "exchange": lambda: check_exchange(t, scratch), "main": lambda: check_main(scratch, cache),
                    "contract": check_contract}
        for name in SECTIONS:
            if only and name not in only:
                continue
            t0 = time.time()
            try:
                result = sections[name]()
            except Exception as exc:  # noqa: BLE001 - every section is recorded, the failure with its reason
                result = {"passed": False, "error": f"{type(exc).__name__}: {exc}"[:4000],
                          "traceback": traceback.format_exc()[-4000:]}
            result["seconds"] = round(time.time() - t0, 1)
            checks[name] = result
            label = {True: "PASS", False: "FAIL", None: "SKIPPED"}[result.get("passed")]
            print(f"{name}: {label} ({result['seconds']}s)", flush=True)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    states = [checks.get(name, {}).get("passed") for name in SECTIONS]
    status = "passed" if all(s is True for s in states) else ("failed" if False in states else "incomplete")
    path.write_text(json.dumps({
        "run_id": RUN.name, "status": status, "source_sha256": source, "inference_sha256": digest(RUN / "inference.py"),
        "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "scope": "CPU only (torch CPU, gloo); no Neuron device, NKI kernel, compiled island or full-size scratch table",
        "sections": list(SECTIONS), "checks": checks}, indent=2) + "\n")
    print(f"91-countmem-87 CPU checks: {status}")
    return 0 if status == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
