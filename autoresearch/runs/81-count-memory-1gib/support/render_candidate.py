"""Render run 81's canonical train.py from run 80's exact bytes plus the declared edits below.

    python3 autoresearch/runs/81-count-memory-1gib/support/render_candidate.py [--write]

Without --write it verifies that train.py equals the rendering. Run 81 keeps run 80's model, schedule, data stream, host
memory and count heads, and changes only where the count tables live. The exact count tables (orders chosen in the render constants) are
training-time scratch in shared memory. A lookup at training time only returns an entry seen at least COUNT_MINS[order] times. After
the last update the scratch tables are compacted into bucketed int32 tables of COUNT_KEEP slots (940 MB in total, under the
1 GiB stored-data allowance of the AWS rules clarification) that keep the highest counts, and only those are written
to final.pt, as persistent buffers, not parameters. Scoring reads the compact tables with the same hash and the same
(candidate token, count) features.
"""
import hashlib
import sys
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
PARENT = RUN.parents[0] / "80-count-memory"
PARENT_SHA256 = "14a4c578e826565b7ba8ce1279a843939bd443210f5f925d98336362616fb978"
EDITS = []

# ---- imports ----
EDITS.append(("import hashlib\nimport math\n", "import hashlib\nimport json\nimport math\n"))

# ---- constants ----
EDITS.append(("""# so the network learns from experience how far to trust each order. Scoring reads the finished tables, which are
# parameters of the checkpoint (`countmem.{order}.chunks.{chunk}`), so they count as model size. Slots per order are primes below
# 2**34 (17.18B x 4 bytes = 68.7 GB each); stored as chunks of 2**COUNT_CHUNK_BITS entries.
COUNT_ORDERS = (6, 12, 24)
COUNT_SLOTS = (17_179_869_143, 17_179_869_143, 17_179_869_143)
COUNT_CHUNK_BITS = 31
COUNT_SEED = 80
COUNT_TAGS = 8191
""", """# so the network learns from experience how far to trust each order. Slots per order are primes below
# 2**34 (17.18B x 4 bytes = 68.7 GB each); stored as chunks of 2**COUNT_CHUNK_BITS entries.
# 81: these scanned tables are scratch of the timed run and are NOT written to final.pt: counts built from the training
# stream are stored data (AWS rules clarification), limited to 1 GiB of non-parameter bytes. Instead the finished
# scratch tables are compacted (CountMemory.compact) into COUNT_KEEP slots per order, bucketed (COUNT_BUCKET entries per
# bucket, the highest counts win a full bucket), keeping only entries with count >= COUNT_MINS[order]. 235M int32 slots = 940 MB,
# saved as persistent buffers `countmem.{order}.table` (buffers count against the allowance in prepare's own check).
# A lookup during training returns an entry only from count COUNT_MINS[order], the same entries scoring can find. Low orders keep
# only frequent contexts (a high gate), long orders keep every repeated one: entries per slot are far more valuable at low orders.
COUNT_ORDERS = (6, 8, 12)
COUNT_SLOTS = (17_179_869_143, 17_179_869_143, 17_179_869_143)
COUNT_CHUNK_BITS = 31
COUNT_SEED = 81
COUNT_TAGS = 8191
COUNT_MINS = (3, 4, 2)
COUNT_KEEP = (85_000_000, 21_000_000, 129_000_000)
COUNT_BUCKET = 8
COUNT_SCAN_BLOCK = 1 << 24
"""))

EDITS.append(("""    count_orders: tuple = ()
    count_slots: tuple = ()
    count_chunk_bits: int = 0
    count_seed: int = 0
""", """    count_orders: tuple = ()
    count_slots: tuple = ()
    count_chunk_bits: int = 0
    count_seed: int = 0
    count_keep: tuple = ()
    count_min: tuple = ()
"""))

EDITS.append(("""        count_seed=COUNT_SEED if COUNT_ORDERS else 0,
""", """        count_seed=COUNT_SEED if COUNT_ORDERS else 0,
        count_keep=tuple(COUNT_KEEP) if COUNT_ORDERS else (),
        count_min=tuple(COUNT_MINS) if COUNT_ORDERS else (),
"""))

# ---- lookups ----
EDITS.append(("""def count_features(chunks, window: torch.Tensor, order: int, mults, prime: int, bits: int, insert: bool):
    \"\"\"(hit, key) [B, T] of the order-token context ending at each position of `window[:, :T]`.

    key = candidate token * 8 + count (0 where there is no hit). Positions before order-1 have no full context. With
    `insert` the pairs (context ending at p, window[:, p + 1]) are then observed (window is [B, T + 1]); every lookup
    of the batch happens before its insertion.\"\"\"
""", """def count_features(chunks, window: torch.Tensor, order: int, mults, prime: int, bits: int, insert: bool,
                   min_count: int = 0):
    \"\"\"(hit, key) [B, T] of the order-token context ending at each position of `window[:, :T]`.

    key = candidate token * 8 + count (0 where there is no hit; entries below `min_count` are not hits). Positions before
    order-1 have no full context. With `insert` the pairs (context ending at p, window[:, p + 1]) are then observed (window
    is [B, T + 1]); every lookup of the batch happens before its insertion.\"\"\"
"""))

EDITS.append(("""    found = (entry >> 18) == tag
    hit[:, order - 1:] = found
""", """    found = ((entry >> 18) == tag) & ((entry & 7) >= min_count)
    hit[:, order - 1:] = found
"""))

COMPACT_CODE = '''def count_compact_params(order: int, seed: int):
    """Four 31-bit multipliers (two for the bucket, two for the tag) of one order's compact table."""
    rng = random.Random(seed * 7919 + order)
    return tuple(rng.randrange(1 << 20, 1 << 31) for _ in range(4))


def count_compact_hash(slot: torch.Tensor, tag: torch.Tensor, n_buckets: int, params):
    """(bucket, tag) in a compact table of the scanned table's identity (slot, tag), which is 47 bits wide.

    key = slot * 8192 + tag is split at 24 bits so every product stays below 2**55 (exact int64); the bucket is
    below n_buckets and the compact tag is in 1 .. COUNT_TAGS."""
    key = slot * 8192 + tag
    hi, lo = key >> 24, key & 0xFFFFFF
    bucket = (hi * params[0] + lo * params[1]) % 2147483647 % n_buckets
    return bucket, 1 + (hi * params[2] + lo * params[3]) % 2147483629 % COUNT_TAGS


def count_compact_lookup(table: torch.Tensor, x: torch.Tensor, order: int, mults, prime: int, params):
    """(hit, key) [B, T] of the order-token context ending at each position of x, read from one compact table.

    The compact table holds COUNT_BUCKET entries per bucket (tag13 | token15 | count3, 0 is empty); a context hits when
    an entry of its bucket carries its compact tag. Same features as count_features (key = token * 8 + count)."""
    hit = torch.zeros(x.shape, dtype=torch.bool)
    key = torch.zeros(x.shape, dtype=torch.int64)
    if x.shape[1] < order:
        return hit, key
    slot, tag = count_slot_tag(x, order, mults, prime)
    bucket, ctag = count_compact_hash(slot, tag, table.numel() // COUNT_BUCKET, params)
    rows = bucket.reshape(-1, 1) * COUNT_BUCKET + torch.arange(COUNT_BUCKET)
    entries = table[rows.reshape(-1)].view(-1, COUNT_BUCKET).to(torch.int64)
    match = (entries >> 18) == ctag.reshape(-1, 1)
    entry = entries.gather(1, match.int().argmax(1, keepdim=True))[:, 0]
    found = match.any(1)
    hit[:, order - 1:] = found.view(slot.shape)
    key[:, order - 1:] = torch.where(found, ((entry >> 3) & 0x7FFF) * 8 + (entry & 7), torch.zeros_like(entry)).view(slot.shape)
    return hit, key


'''

EDITS.append(("""def count_key_rows(key: torch.Tensor) -> torch.Tensor:""", COMPACT_CODE + """def count_key_rows(key: torch.Tensor) -> torch.Tensor:"""))

# ---- scoring table: persistent buffer, not a parameter ----
EDITS.append(("""class CountTable(nn.Module):
    \"\"\"Scoring tables of one count order: int32 chunks, frozen parameters that stay in host memory (the checkpoint's
    memory-mapped tensors), so `.to(device)` leaves them in place like HostEmbedding.\"\"\"

    def __init__(self, n_chunks: int, bits: int):
        super().__init__()
        self.chunks = nn.ParameterList([nn.Parameter(torch.zeros(1 << bits, dtype=torch.int32,
                                                                 device=_HOSTMEM_BUILD_DEVICE), requires_grad=False)
                                        for _ in range(n_chunks)])
""", """class CountTable(nn.Module):
    \"\"\"Scoring table of one count order: the compact int32 table as a persistent BUFFER (stored data, not a trained
    parameter), kept in host memory (the checkpoint's memory-mapped tensor), so `.to(device)` leaves it in place.\"\"\"

    def __init__(self, slots: int):
        super().__init__()
        self.register_buffer("table", torch.zeros(slots, dtype=torch.int32, device=_HOSTMEM_BUILD_DEVICE))
"""))

# ---- training-time scratch tables and their compaction ----
EDITS.append(("""    def __init__(self, config: GPTConfig, directory: Path, rank: int, barrier):
        self.orders, self.slots, self.bits = tuple(config.count_orders), tuple(config.count_slots), config.count_chunk_bits
""", """    def __init__(self, config: GPTConfig, directory: Path, rank: int, barrier):
        self.orders, self.slots, self.bits = tuple(config.count_orders), tuple(config.count_slots), config.count_chunk_bits
        self.dir, self.rank, self.seed = directory, rank, config.count_seed
        self.min_counts, self.keep = tuple(config.count_min), tuple(config.count_keep)
        self.frozen, self.compacted, self.stats = False, None, {}
"""))

EDITS.append(("""            h, key = count_features(self.chunks[k], window, order, self.mults[k], self.slots[k], self.bits, True)
""", """            h, key = count_features(self.chunks[k], window, order, self.mults[k], self.slots[k], self.bits,
                                    not self.frozen, self.min_counts[k])
"""))

COMPACT_METHOD = '''    @torch.no_grad()
    def compact(self, world: int, barrier) -> dict:
        """Collective over all ranks: rebuild every scanned table as a compact table of `keep` slots.

        Every rank scans its slice of every chunk for entries with count >= COUNT_MINS[order], hashes each to a bucket of the
        compact table (count_compact_hash) and writes them, sorted by destination, to a scratch file; after a barrier the
        rank that owns a bucket range gathers its entries, keeps the COUNT_BUCKET highest counts of each bucket and writes
        them into the shared compact file. Training has ended, so the scanned tables no longer change (`frozen`)."""
        t0 = time.perf_counter()
        self.frozen = True
        rank, n_orders = self.rank, len(self.orders)
        n_buckets = [n // COUNT_BUCKET for n in self.keep]
        params = [count_compact_params(order, self.seed) for order in self.orders]
        names = [f"compact{k}.i32" for k in range(n_orders)]
        if rank == 0:
            for name, slots in zip(names, self.keep):
                with open(self.dir / name, "wb") as handle:
                    handle.truncate(slots * 4)
        barrier()
        out = [torch.from_file(str(self.dir / name), shared=True, size=slots, dtype=torch.int32)
               for name, slots in zip(names, self.keep)]
        scanned = [0] * n_orders
        for k in range(n_orders):
            buckets, values = [], []
            for c, chunk in enumerate(self.chunks[k]):
                size = chunk.numel()
                lo, hi = rank * size // world, (rank + 1) * size // world
                for start in range(lo, hi, COUNT_SCAN_BLOCK):
                    block = chunk[start:min(start + COUNT_SCAN_BLOCK, hi)]
                    sel = ((block & 7) >= self.min_counts[k]).nonzero().flatten()
                    if not sel.numel():
                        continue
                    entry = block[sel].to(torch.int64)
                    bucket, ctag = count_compact_hash(c * size + start + sel, entry >> 18, n_buckets[k], params[k])
                    buckets.append(bucket.to(torch.int32))
                    values.append(((ctag << 18) | (entry & 0x3FFFF)).to(torch.int32))
            b = torch.cat(buckets) if buckets else torch.zeros(0, dtype=torch.int32)
            v = torch.cat(values) if values else torch.zeros(0, dtype=torch.int32)
            scanned[k] = int(b.numel())
            dest = b.to(torch.int64) * world // n_buckets[k]
            order = torch.argsort(dest)
            offsets = torch.zeros(world + 1, dtype=torch.int64)
            offsets[1:] = torch.cumsum(torch.bincount(dest, minlength=world), 0)
            torch.save({"b": b[order], "v": v[order], "off": offsets}, self.dir / f"scan{k}_{rank}.pt")
            del b, v, dest, order, buckets, values
        barrier()
        kept, dropped, hist = [0] * n_orders, [0] * n_orders, [[0] * 8 for _ in range(n_orders)]
        for k in range(n_orders):
            lo_b, hi_b = -(-rank * n_buckets[k] // world), -(-(rank + 1) * n_buckets[k] // world)
            parts_b, parts_v = [], []
            for src in range(world):
                scan = torch.load(self.dir / f"scan{k}_{src}.pt", map_location="cpu", weights_only=True, mmap=True)
                o0, o1 = int(scan["off"][rank]), int(scan["off"][rank + 1])
                parts_b.append(scan["b"][o0:o1].clone())
                parts_v.append(scan["v"][o0:o1].clone())
                del scan
            b = torch.cat(parts_b).to(torch.int64) - lo_b
            v = torch.cat(parts_v)
            if b.numel():
                count = (v & 7).to(torch.int64)
                # total order (bucket, count descending, packed value), so the result does not depend on arrival order
                order = torch.argsort(((b * 8 + (7 - count)) << 31) | v.to(torch.int64))
                b, v, count = b[order], v[order], count[order]
                _, inverse, sizes = torch.unique_consecutive(b, return_inverse=True, return_counts=True)
                place = torch.arange(b.numel()) - (torch.cumsum(sizes, 0) - sizes)[inverse]
                keep = place < COUNT_BUCKET
                out[k][(b[keep] + lo_b) * COUNT_BUCKET + place[keep]] = v[keep]
                kept[k], dropped[k] = int(keep.sum()), int((~keep).sum())
                hist[k] = torch.bincount(count[keep], minlength=8).tolist()
        with open(self.dir / f"cstat_{rank}.json", "w") as handle:
            json.dump({"scanned": scanned, "kept": kept, "dropped": dropped}, handle)
        barrier()
        for k in range(n_orders):
            (self.dir / f"scan{k}_{rank}.pt").unlink(missing_ok=True)
        rows = []
        for src in range(world):
            with open(self.dir / f"cstat_{src}.json") as handle:
                rows.append(json.load(handle))
        total = {key: [sum(row[key][k] for row in rows) for k in range(n_orders)] for key in ("scanned", "kept", "dropped")}
        self.stats = {"orders": list(self.orders), "slots": list(self.keep), "min_counts": list(self.min_counts), **total,
                      "seconds": round(time.perf_counter() - t0, 1)}
        self.compacted = out
        return self.stats

    def export(self) -> dict:
        """The compact tables under the scoring model's buffer names (the shared tensors themselves: no copy)."""
        if self.compacted is None:
            raise RuntimeError("count tables must be compacted before export")
        return {f"countmem.{k}.table": table for k, table in enumerate(self.compacted)}
'''

EDITS.append(("""    def export(self) -> dict:
        \"\"\"The tables under the scoring model's parameter names (the shared tensors themselves: no copy).\"\"\"
        return {f"countmem.{k}.chunks.{c}": chunk for k, chunks in enumerate(self.chunks) for c, chunk in enumerate(chunks)}
""", COMPACT_METHOD))

EDITS.append(("""    def close(self) -> None:
        \"\"\"Drop the shared-memory views; rank 0 removes the run's directory.\"\"\"
""", """    def compact_counts(self) -> dict:
        \"\"\"Collective: compact the count scratch tables (see CountMemory.compact); the statistics of the compaction.\"\"\"
        return self.count.compact(self.world, self._barrier) if self.count is not None else {}

    def close(self) -> None:
        \"\"\"Drop the shared-memory views; rank 0 removes the run's directory.\"\"\"
"""))

# ---- model: scoring tables and lookups ----
EDITS.append(("""        # Count tables (80): frozen int32 parameters of the scoring model; training keeps them in CountMemory.
        self.countmem = nn.ModuleList(
            [CountTable(-(-slots >> config.count_chunk_bits), config.count_chunk_bits) for slots in config.count_slots]
            if not HOSTMEM_EXTERNAL else [])
        self._count_mults = tuple(count_multipliers(order, config.count_seed) for order in config.count_orders)
""", """        # Compact count tables (81): int32 buffers (stored data) of the scoring model; training keeps the scratch tables
        # in CountMemory and writes these at the end.
        self.countmem = nn.ModuleList([CountTable(slots) for slots in config.count_keep] if not HOSTMEM_EXTERNAL else [])
        self._count_mults = tuple(count_multipliers(order, config.count_seed) for order in config.count_orders)
        self._count_params = tuple(count_compact_params(order, config.count_seed) for order in config.count_orders)
"""))

EDITS.append(("""                hit, key = count_features(list(table.chunks), x, c.count_orders[k], self._count_mults[k], c.count_slots[k],
                                          c.count_chunk_bits, False)
""", """                hit, key = count_compact_lookup(table.table, x, c.count_orders[k], self._count_mults[k], c.count_slots[k],
                                                self._count_params[k])
"""))

# ---- main: compact before the checkpoint ----
EDITS.append(("""        # The update of the final step completes on every rank before anything is checkpointed.
        hostmem.drain()
""", """        # The update of the final step completes on every rank before anything is checkpointed.
        hostmem.drain()
        # 81: the count scratch tables are compacted into the 940 MB tables that final.pt stores (collective, charged).
        count_stats = hostmem.compact_counts()
        if count_stats:
            print0(f"count compaction: {count_stats}")
"""))

EDITS.append(("""            **({} if hostmem is None else {"hostmem_updates": hostmem.updates}),
        }, extra_state=None if hostmem is None else hostmem.export())""", """            **({} if hostmem is None else {"hostmem_updates": hostmem.updates}),
            **({} if hostmem is None or not count_stats else {"count_compaction": count_stats}),
        }, extra_state=None if hostmem is None else hostmem.export())"""))


def render() -> str:
    text = (PARENT / "train.py").read_text()
    assert hashlib.sha256(text.encode()).hexdigest() == PARENT_SHA256, "parent source changed"
    for old, new in EDITS:
        assert text.count(old) == 1, old[:90]
        text = text.replace(old, new)
    return text


if __name__ == "__main__":
    text = render()
    if "--write" in sys.argv:
        (RUN / "train.py").write_text(text)
    assert (RUN / "train.py").read_text() == text, "train.py differs from the rendering; rerun with --write"
    print("train.py", hashlib.sha256(text.encode()).hexdigest())
