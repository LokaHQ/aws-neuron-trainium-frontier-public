"""CPU unit test of the count memory in 106-countmem-103's source (run 95's check_count95.py pointed at this source;
tiny scratch tables, one process). 106 is run 103's source, which carries run 95's count memory, with run 94's settings on.

1. flag round trip: an entry with bit 31 set survives count_scatter / count_gather as a negative int32 and decodes to the
   same tag, token and count.
2. pruning: two orders (2 and 3), gates 1. A stream where the order-3 context always continues like its order-2 suffix
   flags the order-3 entry (redundant) and hides it from lookups with pruning on; with pruning off it is a hit. A stream where
   the two orders predict different tokens leaves the order-3 entry unflagged and visible.
3. compaction (world 1): flagged entries are not kept and are counted as pruned; the compact tables return exactly the
   hits and keys of the frozen scratch tables (what training ends with) at every position and order.

3b. (95) early switch: after compaction, lookups equal scoring's compact lookups, nothing is inserted, and the end of
   training reuses the compaction.
4. a small model with count heads trains and scores through its compact count tables, with the count heads gated (95:
   gate scalars [2, all heads], the gated blocks change the count dims' gradient) and not gated (94: [2, hashed heads]).
5. with the count gate off (this run's default) the model is run 94's: loss and count-dim gradients bitwise equal to
   run 94's source.

Usage: TORCH_DEVICE_BACKEND_AUTOLOAD=0 python autoresearch/runs/106-countmem-103/support/check_count106.py
"""
from __future__ import annotations

import importlib.util
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))


def load(run="106-countmem-103", name="t106c"):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"autoresearch/runs/{run}/train.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def small_model_step(t, slots, bits, idx, **extra):
    """Loss, mem gradient and parameter gradients of a small model with count heads (eager CPU, fp32)."""
    t.COMPUTE_DTYPE = torch.float32
    base = t.asdict(t.build_config())
    cfg = t.GPTConfig(**{**base, "vocab_size": t.TOKENIZER_VOCAB_SIZE, "sequence_len": 64, "n_layer": 6, "n_head": 2,
                         "n_embd": 256, "value_embeds": 2, "hostmem_heads": 4, "hostmem_rows": 1009, "hostmem_dim": 64,
                         "hostmem_prime": 997, "hostmem_spec": ((3, 5), (7, 11, 13)), "count_orders": (2, 3),
                         "count_slots": (slots, slots), "count_chunk_bits": bits, "count_seed": 5, "count_keep": (64, 64),
                         "count_min": (1, 1), **extra})
    torch.manual_seed(1)
    model = t.GPT(cfg)
    model.init_weights()
    with torch.no_grad():
        for b in model.transformer.h:
            if b.attn.mem_gain is not None:
                b.attn.mem_gain.fill_(0.4)
                # the same hashed-head scalars in every model: only the count route differs
                n = b.attn.mem_ctx.shape[1]
                b.attn.mem_ctx.copy_(torch.randn(2, 4, generator=torch.Generator().manual_seed(4))[:, :n] * 0.5)
        for table in model.hostmem:
            table.weight.normal_(0, 0.1)
        for p in model.parameters():   # zero-initialized output projections would block every value-path gradient
            if p.ndim == 2 and p.abs().sum() == 0:
                p.normal_(0, 0.02)
    mem = torch.randn(2, 64, 4 * 64, generator=torch.Generator().manual_seed(3), requires_grad=True)
    loss = model(idx, targets=torch.roll(idx, -1, 1), mem=mem)
    loss.backward()
    return model, loss.detach(), mem.grad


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

    # 3b. (95) early switch: compaction of a table too small for the stream drops entries; after switch_counts-style
    # switching, observe returns exactly scoring's compact lookups, inserts nothing, and a second compact is a no-op
    cfg = t.GPTConfig(**{**t.asdict(t.build_config()), "count_orders": (2, 3), "count_slots": (slots, slots),
                         "count_chunk_bits": bits, "count_seed": 5, "count_keep": (16, 16), "count_min": (1, 1),
                         "count_prune": True})
    cm_s = t.CountMemory(cfg, Path(tempfile.mkdtemp()), 0, lambda: None)
    stream = torch.randint(0, 50, (4, 257), generator=torch.Generator().manual_seed(7))
    for _ in range(2):
        before_hit, _ = cm_s.observe(stream)
    stats_s = cm_s.compact(1, lambda: None)
    cm_s.switched = True
    snapshot = [c.clone() for chunks in cm_s.chunks for c in chunks]
    sw_hit, sw_key = cm_s.observe(stream)
    switch_ok = all(stats_s["dropped"][k] > 0 for k in range(2))
    for k, order in enumerate(cm_s.orders):
        chit, ckey = t.count_compact_lookup(cm_s.compacted[k], stream[:, :-1], order, cm_s.mults[k], cm_s.slots[k],
                                            t.count_compact_params(order, cm_s.seed))
        switch_ok &= torch.equal(chit, sw_hit[..., k]) and torch.equal(ckey, sw_key[..., k])
    unchanged = all(torch.equal(a, b) for a, b in zip(snapshot, (c for chunks in cm_s.chunks for c in chunks)))
    again = cm_s.compact(1, lambda: None) is cm_s.stats
    fewer = bool(sw_hit.sum() < before_hit.sum())
    print(f"switch: dropped {stats_s['dropped']} | lookups == scoring's compact lookups {switch_ok} | hits "
          f"{int(before_hit.sum())} -> {int(sw_hit.sum())} {fewer} | scratch unchanged {unchanged} | second compact "
          f"reuses the first {again}")
    ok &= switch_ok and unchanged and again and fewer

    # 4. full model with count heads (eager CPU): training path (gathered mem passed in) and scoring path (tables)
    idx = torch.randint(0, 1000, (2, 64), generator=torch.Generator().manual_seed(2))
    count_grads, losses = {}, {}
    for gated in (True, False):
        model, loss, mem_grad = small_model_step(t, slots, bits, idx, count_gate=gated)
        ctx = [b.attn.mem_ctx for b in model.transformer.h if b.attn.mem_ctx is not None]
        heads = 4 if gated else 2
        shapes_ok = bool(ctx) and all(tuple(c.shape) == (2, heads) for c in ctx) and all(c.grad is not None for c in ctx)
        # the count heads' gate scalars get gradients only when they are gated
        count_ctx_grad = gated and all(bool(c.grad[:, 2:].abs().sum() > 0) for c in ctx)
        count_grads[gated], losses[gated] = mem_grad[..., 128:].clone(), loss
        with torch.no_grad():
            logits = model(idx)                                  # scoring path: hashed tables + compact count tables
        model_ok = (bool(torch.isfinite(loss)) and shapes_ok and bool(count_grads[gated].abs().sum() > 0)
                    and (count_ctx_grad or not gated) and bool(torch.isfinite(logits).all()))
        print(f"model with count heads (count gate {gated}): loss {float(loss):.6f} | gate scalars [2, {heads}] with grads "
              f"{shapes_ok} | count gate scalars get gradients {count_ctx_grad} | count dims get gradients "
              f"{bool(count_grads[gated].abs().sum() > 0)} | scoring forward finite {bool(torch.isfinite(logits).all())}")
        ok &= model_ok
    # the gated blocks add a route into the count rows: their gradient differs from 94's (layers 0-1 only)
    route = bool((count_grads[True] - count_grads[False]).abs().max() > 0)
    print(f"count gate adds a gradient route into the count rows {route}")
    ok &= route

    # 5. R95_COUNT_GATE=0 is run 94's model: same loss and count-dim gradients as run 94's source, bitwise
    t94 = load("94-countmem-93", "t94c")
    _, loss94, grad94 = small_model_step(t94, slots, bits, idx)
    same = bool(torch.equal(loss94, losses[False])) and bool(torch.equal(grad94[..., 128:], count_grads[False]))
    print(f"count gate off == run 94 (loss {float(loss94):.6f}, count-dim gradients) {same}")
    ok &= same
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
