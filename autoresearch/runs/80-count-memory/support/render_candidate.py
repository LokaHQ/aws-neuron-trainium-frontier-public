"""Render run 80's canonical train.py from run 75's exact bytes plus the declared edits below.

    python3 autoresearch/runs/80-count-memory/support/render_candidate.py [--write]

Without --write it verifies that train.py equals the rendering. The edits add the exact n-gram count memory (CountMemory):
three int32 context tables (orders 6, 12, 24) filled online from the training stream, three extra host-memory heads whose
learned rows are keyed by the looked-up (candidate token, count), the scoring path and checkpoint layout for the tables, the
loader hook that observes each batch, and, after the first official attempt failed at its 278 GB checkpoint write, a 600 s finalization
reserve and a save through a temporary file renamed only when torch.save has finished. Everything else is run 75's source.
"""
import hashlib
import sys
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
PARENT = RUN.parents[0] / "75-hostmem-4gram"
PARENT_SHA256 = "0a87bcc3393eac659da33c0036f63c081cc7848bfa0b4377d84cd5845185590a"
EDITS = []

# ---- e00_imports ----
EDITS += [("""import queue
import re
import signal
""", """import queue
import random
import re
import signal
""")]

# ---- e01_constants ----
# (old, new) pairs for run 80, part 1: constants and config

EDITS.append(("""# Device of the scoring tables at construction; load_for_eval builds them on "meta" and assigns the checkpoint's.
_HOSTMEM_BUILD_DEVICE = "cpu"
""", """# Device of the scoring tables at construction; load_for_eval builds them on "meta" and assigns the checkpoint's.
_HOSTMEM_BUILD_DEVICE = "cpu"
# 80: exact n-gram count memory (CountMemory). One int32 table per context order, filled online from the training
# stream by every rank (lock-free, in shared memory like the host tables). An entry packs tag(13) | next token(15) |
# count(3); a slot is addressed by a hash of the order-token context, so each context keeps one candidate next token
# with a small confidence count. Before a batch is inserted its contexts are looked up, so a lookup only ever sees
# earlier data; the lookup (candidate token, count) selects a learned row of a host-memory head (key = token * 8 + count),
# so the network learns from experience how far to trust each order. Scoring reads the finished tables, which are
# parameters of the checkpoint (`countmem.{order}.chunks.{chunk}`), so they count as model size. Slots per order are primes below
# 2**34 (17.18B x 4 bytes = 68.7 GB each); stored as chunks of 2**COUNT_CHUNK_BITS entries.
COUNT_ORDERS = (6, 12, 24)
COUNT_SLOTS = (17_179_869_143, 17_179_869_143, 17_179_869_143)
COUNT_CHUNK_BITS = 31
COUNT_SEED = 80
COUNT_TAGS = 8191
# Learned rows per count head: one per (candidate token, count) pair, 2**15 tokens x 8 counts. Training spreads them over
# the host-table rows (stride prime // COUNT_KEYS) so the owner ranks share the updates evenly; the checkpoint keeps them
# compact as hostmem.{head}.weight [COUNT_KEYS, HOSTMEM_DIM].
COUNT_KEYS = 1 << 18
COUNT_KEY_MULT = 40503
"""))

EDITS.append(("""    hostmem_prime: int = 0
    hostmem_spec: tuple = ()
""", """    hostmem_prime: int = 0
    hostmem_spec: tuple = ()
    count_orders: tuple = ()
    count_slots: tuple = ()
    count_chunk_bits: int = 0
    count_seed: int = 0
"""))

EDITS.append(("""        hostmem_heads=len(HOSTMEM_HEADS),
        hostmem_rows=HOSTMEM_ROWS if HOSTMEM_HEADS else 0,
        hostmem_dim=HOSTMEM_DIM if HOSTMEM_HEADS else 0,
        hostmem_prime=HOSTMEM_PRIME if HOSTMEM_HEADS else 0,
        hostmem_spec=tuple(tuple(int(c) for c in head) for head in HOSTMEM_HEADS),
""", """        hostmem_heads=len(HOSTMEM_HEADS) + len(COUNT_ORDERS),
        hostmem_rows=HOSTMEM_ROWS if HOSTMEM_HEADS else 0,
        hostmem_dim=HOSTMEM_DIM if HOSTMEM_HEADS else 0,
        hostmem_prime=HOSTMEM_PRIME if HOSTMEM_HEADS else 0,
        hostmem_spec=tuple(tuple(int(c) for c in head) for head in HOSTMEM_HEADS),
        count_orders=tuple(COUNT_ORDERS),
        count_slots=tuple(COUNT_SLOTS),
        count_chunk_bits=COUNT_CHUNK_BITS if COUNT_ORDERS else 0,
        count_seed=COUNT_SEED if COUNT_ORDERS else 0,
"""))

# ---- e02_countmem ----
COUNT_CODE = '''def count_multipliers(order: int, seed: int):
    """Two independent tuples of `order` random 31-bit multipliers (slot hash, tag hash) of one count order."""
    rng = random.Random(seed * 1000 + order)
    return (tuple(rng.randrange(1 << 20, 1 << 31) for _ in range(order)),
            tuple(rng.randrange(1 << 20, 1 << 31) for _ in range(order)))


def count_slot_tag(x: torch.Tensor, order: int, mults, prime: int):
    """(slot, tag), each [B, T - order + 1] int64, of the order-token context ending at positions order-1 .. T-1.

    slot = sum_j a_j * (x[p-j] + 1) mod prime and tag = 1 + sum_j b_j * (x[p-j] + 1) mod COUNT_TAGS, in exact int64
    (every sum stays below 24 * 2**31 * 2**15 < 2**51). Causal, per-row and stateless."""
    t = x.shape[1]
    xs = x + 1
    h1 = mults[0][0] * xs[:, order - 1:t]
    h2 = mults[1][0] * xs[:, order - 1:t]
    for j in range(1, order):
        part = xs[:, order - 1 - j:t - j]
        h1 = h1 + mults[0][j] * part
        h2 = h2 + mults[1][j] * part
    return h1 % prime, 1 + h2 % COUNT_TAGS


def _count_chunks_of(slot: torch.Tensor, n_chunks: int, bits: int):
    """[(chunk, positions or None, in-chunk offsets)] of a flat slot vector."""
    if n_chunks == 1:
        return [(0, None, slot)]
    chunk_id = slot >> bits
    out = []
    for c in range(n_chunks):
        sel = (chunk_id == c).nonzero().flatten()
        if sel.numel():
            out.append((c, sel, slot[sel] & ((1 << bits) - 1)))
    return out


def count_gather(chunks, slot: torch.Tensor, bits: int) -> torch.Tensor:
    """Entries (int64) of the slots of one order's table, which is stored as `chunks` of 2**bits entries."""
    flat = slot.reshape(-1)
    out = torch.empty(flat.shape, dtype=torch.int64)
    for c, sel, offset in _count_chunks_of(flat, len(chunks), bits):
        values = chunks[c][offset].to(torch.int64)
        if sel is None:
            out = values
        else:
            out[sel] = values
    return out.view(slot.shape)


def count_scatter(chunks, slot: torch.Tensor, entry: torch.Tensor, bits: int) -> None:
    """Write entries into their slots; with duplicate slots one write wins."""
    flat, values = slot.reshape(-1), entry.reshape(-1).to(torch.int32)
    for c, sel, offset in _count_chunks_of(flat, len(chunks), bits):
        chunks[c][offset] = values if sel is None else values[sel]


def count_update(old: torch.Tensor, tag: torch.Tensor, nxt: torch.Tensor) -> torch.Tensor:
    """Slot entries after observing next token `nxt` in the context with `tag` (0 is an empty slot).

    Same context and token: count + 1 (at most 7). Same context, other token: the count drops, and the token is replaced
    once it was 1. Other context: replaces the entry if its count is at most 1, otherwise only decays it."""
    old_tag, old_tok, old_cnt = old >> 18, (old >> 3) & 0x7FFF, old & 7
    same = old_tag == tag
    same_tok = same & (old_tok == nxt)
    new_tag, new_tok = tag, nxt
    new_cnt = torch.where(same_tok, torch.clamp(old_cnt + 1, max=7), torch.ones_like(old_cnt))
    keep = same & ~same_tok & (old_cnt > 1)
    new_tok = torch.where(keep, old_tok, new_tok)
    new_cnt = torch.where(keep, old_cnt - 1, new_cnt)
    guard = ~same & (old_tag != 0) & (old_cnt > 1)
    new_tag = torch.where(guard, old_tag, new_tag)
    new_tok = torch.where(guard, old_tok, new_tok)
    new_cnt = torch.where(guard, old_cnt - 1, new_cnt)
    return (new_tag << 18) | (new_tok << 3) | new_cnt


def count_features(chunks, window: torch.Tensor, order: int, mults, prime: int, bits: int, insert: bool):
    """(hit, key) [B, T] of the order-token context ending at each position of `window[:, :T]`.

    key = candidate token * 8 + count (0 where there is no hit). Positions before order-1 have no full context. With
    `insert` the pairs (context ending at p, window[:, p + 1]) are then observed (window is [B, T + 1]); every lookup
    of the batch happens before its insertion."""
    t = window.shape[1] - 1 if insert else window.shape[1]
    x = window[:, :t]
    hit = torch.zeros((x.shape[0], t), dtype=torch.bool)
    key = torch.zeros((x.shape[0], t), dtype=torch.int64)
    if t < order:
        return hit, key
    slot, tag = count_slot_tag(x, order, mults, prime)
    entry = count_gather(chunks, slot, bits)
    found = (entry >> 18) == tag
    hit[:, order - 1:] = found
    key[:, order - 1:] = torch.where(found, ((entry >> 3) & 0x7FFF) * 8 + (entry & 7), torch.zeros_like(entry))
    if insert:
        count_scatter(chunks, slot, count_update(entry, tag, window[:, order:t + 1]), bits)
    return hit, key


def count_key_rows(key: torch.Tensor) -> torch.Tensor:
    """Bijection of the 2**18 feature keys onto themselves (odd multiplier), so a head's rows are not ordered by token."""
    return (key * COUNT_KEY_MULT) & (COUNT_KEYS - 1)


class CountTable(nn.Module):
    """Scoring tables of one count order: int32 chunks, frozen parameters that stay in host memory (the checkpoint's
    memory-mapped tensors), so `.to(device)` leaves them in place like HostEmbedding."""

    def __init__(self, n_chunks: int, bits: int):
        super().__init__()
        self.chunks = nn.ParameterList([nn.Parameter(torch.zeros(1 << bits, dtype=torch.int32,
                                                                 device=_HOSTMEM_BUILD_DEVICE), requires_grad=False)
                                        for _ in range(n_chunks)])

    def _apply(self, fn, recurse=True):
        return self


class CountMemory:
    """Training-time count tables in shared files, one per (order, chunk), written without locks by every rank.

    Rank 0 creates the sparse files (zero pages are empty slots); every rank maps them. `observe` is called on one thread per
    rank (the loader's), once per batch: lookups of the whole batch, then its insertions. Racing ranks may lose an update of
    the same slot; the tables are not deterministic across runs and need not be."""

    def __init__(self, config: GPTConfig, directory: Path, rank: int, barrier):
        self.orders, self.slots, self.bits = tuple(config.count_orders), tuple(config.count_slots), config.count_chunk_bits
        self.mults = tuple(count_multipliers(order, config.count_seed) for order in self.orders)
        self.n_chunks = tuple(-(-slots >> self.bits) for slots in self.slots)
        names = [f"count{k}_{c}.i32" for k, n in enumerate(self.n_chunks) for c in range(n)]
        size = 1 << self.bits
        if rank == 0:
            for name in names:
                with open(directory / name, "wb") as handle:   # sparse: empty slots read as zero
                    handle.truncate(size * 4)
        barrier()
        self.chunks = [[torch.from_file(str(directory / f"count{k}_{c}.i32"), shared=True, size=size, dtype=torch.int32)
                        for c in range(n)] for k, n in enumerate(self.n_chunks)]

    @torch.no_grad()
    def observe(self, window: torch.Tensor):
        """(hit, key) [B, T, K] bool / int64 lookups for window[:, :T] before its pairs are inserted."""
        hits, keys = [], []
        for k, order in enumerate(self.orders):
            h, key = count_features(self.chunks[k], window, order, self.mults[k], self.slots[k], self.bits, True)
            hits.append(h)
            keys.append(key)
        return torch.stack(hits, dim=2), torch.stack(keys, dim=2)

    def export(self) -> dict:
        """The tables under the scoring model's parameter names (the shared tensors themselves: no copy)."""
        return {f"countmem.{k}.chunks.{c}": chunk for k, chunks in enumerate(self.chunks) for c, chunk in enumerate(chunks)}


'''

EDITS.append(("""class HostEmbedding(nn.Embedding):""", COUNT_CODE + """class HostEmbedding(nn.Embedding):"""))

# ---- e03_hostmem ----
EDITS.append(("""        self.dim, self.prime = config.hostmem_dim, config.hostmem_prime
        if len(self.spec) != self.heads or self.heads * self.dim > config.n_embd:
            raise ValueError("host-memory heads must fit in n_embd")
        if not (self.spec and min(map(len, self.spec)) >= 1
                and self.prime + max(map(len, self.spec)) - 1 <= self.rows):
            raise ValueError("host-memory rows must hold the hash range and the reserved rows")
""", """        self.dim, self.prime = config.hostmem_dim, config.hostmem_prime
        # Hashed-context heads first, then one count head per count order (rows chosen by CountMemory's lookups).
        self.n_hashed, self.count_heads = len(self.spec), len(config.count_orders)
        if self.n_hashed + self.count_heads != self.heads or self.heads * self.dim > config.n_embd:
            raise ValueError("host-memory heads must fit in n_embd")
        if not (self.spec and min(map(len, self.spec)) >= 1
                and self.prime + max(map(len, self.spec)) - 1 <= self.rows):
            raise ValueError("host-memory rows must hold the hash range and the reserved rows")
        # Count heads use rows count_stride * (0 .. COUNT_KEYS - 1), which are spread over the owners; a miss reads a row of
        # its own rank (never a multiple of the stride) whose value is replaced by zero.
        self.count_stride = self.prime // COUNT_KEYS
        if self.count_heads and self.count_stride < 2:
            raise ValueError("count heads need at least 2 * COUNT_KEYS hashed rows")
        null = rank * (self.rows // world)
        self.null_row = null + (1 - null) % max(self.count_stride, 1)
"""))

EDITS.append(("""        lo, hi = rank * r_ // world, (rank + 1) * r_ // world
        for k in range(k_):
            self._state[k * r_ + lo:k * r_ + hi].zero_()
            self._shadow[k * r_ + lo:k * r_ + hi].zero_()
        self._grads[:, rank].zero_()
        index[:, rank].zero_()
        self._barrier()
        for shared in (self._shadow, self._grads, index):
            flat = shared.view(-1)
            flat[::4096 // flat.element_size()].float().sum()
""", """        lo, hi = rank * r_ // world, (rank + 1) * r_ // world
        for k in range(self.n_hashed):   # the sparse count-head regions are touched only where they are used
            self._state[k * r_ + lo:k * r_ + hi].zero_()
            self._shadow[k * r_ + lo:k * r_ + hi].zero_()
        self._grads[:, rank].zero_()
        index[:, rank].zero_()
        self._barrier()
        for shared in (self._shadow[:self.n_hashed * r_], self._grads, index):
            flat = shared.view(-1)
            flat[::4096 // flat.element_size()].float().sum()
        self.count = CountMemory(config, self.dir, rank, self._barrier) if self.count_heads else None
"""))

EDITS.append(("""    @torch.no_grad()
    def gather(self, cpu_inputs: torch.Tensor) -> torch.Tensor:
        \"\"\"At the publish of batch j: its rows from the tables after update j-1-L, into device leaf mem[j % 2].\"\"\"
""", """    @torch.no_grad()
    def observe(self, cpu_inputs: torch.Tensor, cpu_targets: torch.Tensor):
        \"\"\"Count-memory lookups of a batch (loader thread), then its insertions: (hit, key) [B, T, count heads].\"\"\"
        window = torch.cat((cpu_inputs, cpu_targets[:, -1:]), dim=1).to(torch.int64)
        return self.count.observe(window)

    @torch.no_grad()
    def gather(self, cpu_inputs: torch.Tensor, counts=None) -> torch.Tensor:
        \"\"\"At the publish of batch j: its rows from the tables after update j-1-L, into device leaf mem[j % 2].

        `counts` is the batch's `observe` result when there are count heads: their rows are those of the looked-up
        (candidate token, count) keys, and a position without a hit reads zeros.\"\"\"
"""))

EDITS.append(("""        keys = hostmem_rows(cpu_inputs, self.spec, self.prime, self.rows).add_(self._head_offsets).view(-1)
        torch.index_select(self._shadow, 0, keys, out=self._host_rows)
        self.mem = self._mems[j % 2]
""", """        keys = hostmem_rows(cpu_inputs, self.spec, self.prime, self.rows)
        if self.count_heads:
            hit, key = counts
            keys = torch.cat((keys, torch.where(hit, count_key_rows(key) * self.count_stride,
                                                torch.full_like(key, self.null_row))), dim=2)
        keys = keys.add_(self._head_offsets).view(-1)
        torch.index_select(self._shadow, 0, keys, out=self._host_rows)
        if self.count_heads:
            self._host_rows.view(*hit.shape[:2], self.heads, self.dim)[:, :, self.n_hashed:].mul_(hit.unsqueeze(-1))
        self.mem = self._mems[j % 2]
"""))

EDITS.append(("""            return {f"hostmem.{k}.weight": self._shadow[k * self.rows:(k + 1) * self.rows].clone()
                    for k in range(self.heads)}
        finally:""", """            tables = {f"hostmem.{k}.weight": self._shadow[k * self.rows:(k + 1) * self.rows].clone()
                      for k in range(self.n_hashed)}
            for k in range(self.n_hashed, self.heads):   # the used rows only, in key order
                tables[f"hostmem.{k}.weight"] = self._shadow[k * self.rows:(k + 1) * self.rows:self.count_stride][:COUNT_KEYS].clone()
            if self.count is not None:
                tables.update(self.count.export())
            return tables
        finally:"""))

EDITS.append(("""        self._state = self._shadow = self._grads = self._offsets = self._keys = self._pos = None
        if self.rank == 0:""", """        self._state = self._shadow = self._grads = self._offsets = self._keys = self._pos = self.count = None
        if self.rank == 0:"""))

EDITS.append(("""        print0(f"hostmem: {k_} heads x [{r_}, {d_}] ({k_ * r_ * d_:,} parameters), orders "
               f"{[len(h) for h in self.spec]}, lr {self.lr0:.6f} x lrm, {HOSTMEM_STALENESS} steps stale, "
               f"in {self.dir}")""", """        print0(f"hostmem: {self.n_hashed} hashed heads x [{r_}, {d_}] ({self.n_hashed * r_ * d_:,} parameters), orders "
               f"{[len(h) for h in self.spec]}, {self.count_heads} count heads (orders {list(config.count_orders)}, "
               f"{sum(config.count_slots):,} slots), lr {self.lr0:.6f} x lrm, {HOSTMEM_STALENESS} steps stale, "
               f"in {self.dir}")"""))

# ---- e04_model_loader ----
EDITS.append(("""        self.hostmem = nn.ModuleList(
            [HostEmbedding(config.hostmem_rows, config.hostmem_dim, _weight=torch.zeros(
                config.hostmem_rows, config.hostmem_dim, dtype=torch.bfloat16, device=_HOSTMEM_BUILD_DEVICE))
             for _ in range(config.hostmem_heads)] if not HOSTMEM_EXTERNAL else [])
""", """        n_count = len(config.count_orders)
        self.hostmem = nn.ModuleList(
            [HostEmbedding(rows, config.hostmem_dim, _weight=torch.zeros(
                rows, config.hostmem_dim, dtype=torch.bfloat16, device=_HOSTMEM_BUILD_DEVICE))
             for rows in [config.hostmem_rows] * (config.hostmem_heads - n_count) + [COUNT_KEYS] * n_count]
            if not HOSTMEM_EXTERNAL else [])
        # Count tables (80): frozen int32 parameters of the scoring model; training keeps them in CountMemory.
        self.countmem = nn.ModuleList(
            [CountTable(-(-slots >> config.count_chunk_bits), config.count_chunk_bits) for slots in config.count_slots]
            if not HOSTMEM_EXTERNAL else [])
        self._count_mults = tuple(count_multipliers(order, config.count_seed) for order in config.count_orders)
"""))

EDITS.append(("""        c = self.config
        rows = hostmem_rows(idx, c.hostmem_spec, c.hostmem_prime, c.hostmem_rows)
        rows = rows.permute(2, 0, 1).contiguous()
        # The tables are host-resident (HostEmbedding): gather on the CPU, then move the small [B, T, K*d] result.
        return torch.cat([table(rows[k]) for k, table in enumerate(self.hostmem)], dim=-1).to(idx.device)
""", """        c = self.config
        rows = hostmem_rows(idx, c.hostmem_spec, c.hostmem_prime, c.hostmem_rows)
        rows = rows.permute(2, 0, 1).contiguous()
        # The tables are host-resident (HostEmbedding): gather on the CPU, then move the small [B, T, K*d] result.
        parts = [table(rows[k]) for k, table in enumerate(self.hostmem[:rows.shape[0]])]
        if c.count_orders:
            # Count heads: look up each order's finished table; the (candidate token, count) key picks the learned row.
            x = idx.detach().to("cpu").to(torch.int64)
            for k, table in enumerate(self.countmem):
                hit, key = count_features(list(table.chunks), x, c.count_orders[k], self._count_mults[k], c.count_slots[k],
                                          c.count_chunk_bits, False)
                parts.append(self.hostmem[rows.shape[0] + k](count_key_rows(key)) * hit.unsqueeze(-1))
        return torch.cat(parts, dim=-1).to(idx.device)
"""))

EDITS.append(("""        cpu_inputs, cpu_targets, epoch, (ids, ngram) = item
        inputs, targets, compact, ngram_bufs = sets[published[0] % 2]
        published[0] += 1
        # Host-memory rows of this batch (44), gathered on the CPU into its parity's leaf before the copies below
        # drain the device.
        mem = hostmem.gather(cpu_inputs) if hostmem is not None else None
""", """        cpu_inputs, cpu_targets, epoch, (ids, ngram), *counts = item
        inputs, targets, compact, ngram_bufs = sets[published[0] % 2]
        published[0] += 1
        # Host-memory rows of this batch (44), gathered on the CPU into its parity's leaf before the copies below
        # drain the device. `counts` is the loader thread's count-memory lookup of this batch (80).
        mem = hostmem.gather(cpu_inputs, *counts) if hostmem is not None else None
"""))

EDITS.append(("""    if prefetch <= 0:
        for item in rows:
            yield publish(item)
    ready: queue.Queue = queue.Queue(maxsize=prefetch)

    def produce():
        try:
            for item in rows:
                ready.put(item)
""", """    def with_counts(item):
        # Count-memory lookups, then insertions, of this batch's contexts, off the training thread (80).
        if hostmem is None or not hostmem.count_heads:
            return item
        return item + (hostmem.observe(item[0], item[1]),)

    if prefetch <= 0:
        for item in rows:
            yield publish(with_counts(item))
    ready: queue.Queue = queue.Queue(maxsize=prefetch)

    def produce():
        try:
            for item in rows:
                ready.put(with_counts(item))
"""))

EDITS.append(("""            print(f"hostmem:           {hostmem.heads} x {hostmem.rows}x{hostmem.dim} host tables "
                  f"({hostmem.heads * hostmem.rows * hostmem.dim / 1e6:.1f}M parameters), {hostmem.updates} updates")""",
"""            print(f"hostmem:           {hostmem.n_hashed} x {hostmem.rows}x{hostmem.dim} host tables "
                  f"({hostmem.n_hashed * hostmem.rows * hostmem.dim / 1e6:.1f}M parameters), {hostmem.count_heads} count "
                  f"heads, {hostmem.updates} updates")"""))

EDITS.append(("""# Extra finalization reserve when host memory is on: drain the last update, copy and write 68.7 GB of bf16 tables
# (full-size CPU round trip: clone 2.4 s + save 43.6 s; the stop rule keeps the declared schedule horizon and ends
# training this much early, so the reserve must stay below 10% of the budget for the EMA tail to be sampled).
HOSTMEM_RESERVE_SECONDS = 75.0
""", """# Extra finalization reserve when host memory is on: drain the last update, copy and write 68.7 GB of bf16 tables
# (full-size CPU round trip: clone 2.4 s + save 43.6 s; the stop rule keeps the declared schedule horizon and ends
# training this much early, so the reserve must stay below 10% of the budget for the EMA tail to be sampled).
# 80: the 206 GB of count tables are written too (about 130 s at the measured 1.6 GB/s), so the reserve is 360 s.
HOSTMEM_RESERVE_SECONDS = 360.0
"""))

# ---- fix after the failed first official attempt (formerly drafted as run 82) ----
EDITS += [
    ("""# 80: the 206 GB of count tables are written too (about 130 s at the measured 1.6 GB/s), so the reserve is 360 s.
HOSTMEM_RESERVE_SECONDS = 360.0
""", """# 80: the 206 GB of count tables are written too (about 130 s at the 1.6 GB/s measured on our server), so the reserve was 360 s.
# 82: that was too short. Run 80's official checkpoint stops after record 123 of 126 (about 261 of 278 GB written), so the
# organizers' disk writes nearer 0.85 GB/s: 278 GB take about 330 s, plus the drain, EMA finalization and table copies before
# the write. The reserve is 600 s; the stop rule then ends training at about 95.7% of the budget (LR multiplier about 0.04).
HOSTMEM_RESERVE_SECONDS = 600.0
"""),
    ("""    torch.save({
        "model_state": model_state,
        "model_config": asdict(model.config),
        "meta": meta,
    }, path)
""", """    # torch.save closes the zip with the records written so far if it is interrupted (SIGTERM at the deadline, a full disk),
    # which leaves a final.pt that lists fewer records than its pickle needs (run 80). Write beside it and rename when done.
    partial = path.with_name(path.name + ".partial")
    try:
        torch.save({
            "model_state": model_state,
            "model_config": asdict(model.config),
            "meta": meta,
        }, partial)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    os.replace(partial, path)
"""),
]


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
