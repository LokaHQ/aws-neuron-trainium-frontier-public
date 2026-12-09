"""CPU unit test of 94's count memory with prediction-redundancy pruning (tiny scratch tables, one process).

1. flag round trip: an entry with bit 31 set survives count_scatter / count_gather as a negative int32 and decodes to the
   same tag, token and count.
2. pruning: two orders (2 and 3), gates 1. A stream where the order-3 context always continues like its order-2 suffix
   flags the order-3 entry (redundant) and hides it from lookups with pruning on; with pruning off it is a hit. A stream where
   the two orders predict different tokens leaves the order-3 entry unflagged and visible.
3. compaction (world 1): flagged entries are not kept and are counted as pruned; the compact tables return exactly the
   hits and keys of the frozen scratch tables (what training ends with) at every position and order.

4. a small model with count heads trains (finite loss, gate scalars sized for the hashed heads, gradients into the count
   dims) and scores through its compact count tables.

Usage: uv run --locked python autoresearch/runs/94-countmem-93/support/check_count94.py
"""
from __future__ import annotations

import importlib.util
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))


def load():
    spec = importlib.util.spec_from_file_location("t94c", ROOT / "autoresearch/runs/94-countmem-93/train.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["t94c"] = m
    spec.loader.exec_module(m)
    return m


def main() -> int:
    t = load()
    ok = True
    bits, slots = 12, 4093
    # 1. flag round trip
    chunks = [torch.zeros(1 << bits, dtype=torch.int32)]
    entry = torch.tensor([(1234 << 18) | (567 << 3) | 5 | (1 << 31)], dtype=torch.int64)
    t.count_scatter(chunks, torch.tensor([7]), entry, bits)
    raw = t.count_gather(chunks, torch.tensor([7]), bits)
    dec = raw & 0x7FFFFFFF
    rt = bool(raw[0] < 0) and int(dec[0] >> 18) == 1234 and int((dec[0] >> 3) & 0x7FFF) == 567 and int(dec[0] & 7) == 5
    print(f"flag round trip {rt}")
    ok &= rt

    # 2. pruning
    def run(stream, prune):
        cfg = t.GPTConfig(**{**t.asdict(t.build_config()), "count_orders": (2, 3), "count_slots": (slots, slots),
                             "count_chunk_bits": bits, "count_seed": 5, "count_keep": (64, 64), "count_min": (1, 1),
                             "count_prune": prune})
        d = Path(tempfile.mkdtemp())
        cm = t.CountMemory(cfg, d, 0, lambda: None)
        for _ in range(3):   # observe the same window three times: counts grow, flags settle
            hit, key = cm.observe(stream)
        return cm, hit, key, d

    same = torch.tensor([[5, 6, 7, 5, 6, 7, 5, 6, 7, 5, 6, 7, 1]])        # "6 7" -> 5 and "5 6 7" -> 5: redundant
    cm, hit, key, _ = run(same, True)
    hidden = bool(hit[0, 3:11, 1].sum() == 0) and bool(hit[0, 3:11, 0].all())   # order 3 hidden, order 2 hits
    _, hit_off, _, _ = run(same, False)
    visible_off = bool(hit_off[0, 3:11, 1].all())
    diff = torch.tensor([[1, 2, 3, 9, 2, 3, 8, 1, 2, 3, 9, 2, 3, 8, 0]])   # "2 3" -> 9 or 8; "1 2 3" -> 9, "9 2 3" -> 8
    cm_d, hit_d, key_d, d_dir = run(diff, True)
    informative = bool(hit_d[0, 9, 1]) and int(key_d[0, 9, 1] // 8) == 9
    print(f"pruning: redundant order-3 entries hidden {hidden} | visible without pruning {visible_off} | "
          f"informative order-3 entry kept and hit {informative}")
    ok &= hidden and visible_off and informative

    # 3. compaction keeps the informative entries, drops the flagged ones
    stats = cm.compact(1, lambda: None)
    pruned_ok = stats["pruned"][1] > 0 and stats["kept"][1] == 0
    stats_d = cm_d.compact(1, lambda: None)
    final_hit, final_key = cm_d.observe(diff[:, :-1])   # frozen after compaction: what training ends with, no insert
    lookup_ok = bool(final_hit[0, :, 1].any())
    for k, order in enumerate(cm_d.orders):
        params = t.count_compact_params(order, cm_d.seed)
        chit, ckey = t.count_compact_lookup(cm_d.compacted[k], diff[:, :-1], order, cm_d.mults[k], cm_d.slots[k], params)
        lookup_ok &= torch.equal(chit, final_hit[..., k]) and torch.equal(ckey, final_key[..., k])
    print(f"compaction: redundant stream {stats} | pruned and not kept {pruned_ok} | informative stream kept "
          f"{stats_d['kept']} | compact lookups == final scratch lookups {lookup_ok}")
    ok &= pruned_ok and lookup_ok

    # 4. full model with count heads (eager CPU): training path (gathered mem passed in) and scoring path (tables)
    t.COMPUTE_DTYPE = torch.float32
    cfg = t.GPTConfig(**{**t.asdict(t.build_config()), "vocab_size": t.TOKENIZER_VOCAB_SIZE, "sequence_len": 64,
                         "n_layer": 6, "n_head": 2, "n_embd": 256, "value_embeds": 2, "hostmem_heads": 4,
                         "hostmem_rows": 1009, "hostmem_dim": 64, "hostmem_prime": 997,
                         "hostmem_spec": ((3, 5), (7, 11, 13)), "count_orders": (2, 3), "count_slots": (slots, slots),
                         "count_chunk_bits": bits, "count_seed": 5, "count_keep": (64, 64), "count_min": (1, 1)})
    torch.manual_seed(1)
    model = t.GPT(cfg)
    model.init_weights()
    with torch.no_grad():
        for b in model.transformer.h:
            if b.attn.mem_gain is not None:
                b.attn.mem_gain.fill_(0.4)
                b.attn.mem_ctx.normal_(0, 0.5)
        for table in model.hostmem:
            table.weight.normal_(0, 0.1)
        for p in model.parameters():   # zero-initialized output projections would block every value-path gradient
            if p.ndim == 2 and p.abs().sum() == 0:
                p.normal_(0, 0.02)
    idx = torch.randint(0, 1000, (2, 64), generator=torch.Generator().manual_seed(2))
    mem = torch.randn(2, 64, 4 * 64, generator=torch.Generator().manual_seed(3), requires_grad=True)
    loss = model(idx, targets=torch.roll(idx, -1, 1), mem=mem)
    loss.backward()
    ctx = [b.attn.mem_ctx for b in model.transformer.h if b.attn.mem_ctx is not None]
    shapes_ok = all(tuple(c.shape) == (2, 2) for c in ctx) and all(c.grad is not None for c in ctx)
    count_grad = bool(mem.grad[..., 128:].abs().sum() > 0)   # the count heads' dims reach the loss (layers 0-2)
    with torch.no_grad():
        logits = model(idx)                                  # scoring path: hashed tables + compact count tables
    model_ok = bool(torch.isfinite(loss)) and shapes_ok and count_grad and bool(torch.isfinite(logits).all())
    print(f"model with count heads: loss finite {bool(torch.isfinite(loss))} | gate scalars [2, hashed heads] with grads "
          f"{shapes_ok} | count dims get gradients {count_grad} | scoring forward finite {bool(torch.isfinite(logits).all())}")
    ok &= model_ok
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
