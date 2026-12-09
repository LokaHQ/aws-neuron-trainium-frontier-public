"""CPU check of run 96's best-fit packer (_bestfit_rows) on synthetic documents.

Every token of the consumed documents appears exactly once in the rows, in document order within each document
(pieces are contiguous slices); every row is full (no padding); and almost every document shorter than a row is trained
whole inside one row (only the row-end splits of the longest pieces cut documents).

Usage: uv run --locked python autoresearch/runs/96-outmem-93/support/check_bestfit96.py
"""
from __future__ import annotations

import importlib.util
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))


class Tok:
    def encode(self, docs, prepend=None, num_threads=1):
        return [[prepend] + d for d in docs]


def main() -> int:
    spec = importlib.util.spec_from_file_location("t96b", ROOT / "autoresearch/runs/96-outmem-93/train.py")
    t = importlib.util.module_from_spec(spec)
    sys.modules["t96b"] = t
    spec.loader.exec_module(t)
    t._select_documents = lambda docs: (docs, [])
    t._compact_ids = t._ngram_compact_ids = lambda inputs: None   # synthetic ids exceed the vocabulary
    rng = random.Random(0)
    seq, bos, docs, nxt = 64, 0, [], 1
    for _ in range(4000):   # lognormal-ish lengths, many shorter than a row, some several rows long
        n = max(1, int(rng.lognormvariate(3.2, 1.0)))
        docs.append(list(range(nxt, nxt + n)))
        nxt += n
    batches = iter([(docs[i:i + 50], 0) for i in range(0, len(docs), 50)])
    t.BESTFIT_BUFFER = 256
    gen = t._bestfit_rows(batches, Tok(), bos, 4, seq, 1)
    rows = []
    try:
        for _ in range(10_000):
            x, y, _, _ = next(gen)
            for xi, yi in zip(x.tolist(), y.tolist()):
                rows.append(xi + yi[-1:])
    except (StopIteration, RuntimeError):
        pass
    seen = Counter(tok for r in rows for tok in r if tok != bos)
    full = all(len(r) == seq + 1 for r in rows)
    dup = max(seen.values()) == 1
    where = {tok: i for i, r in enumerate(rows) for tok in r if tok != bos}
    short = [d for d in docs if len(d) + 1 <= seq + 1 and all(tok in where for tok in d)]
    whole = sum(len({where[tok] for tok in d}) == 1 for d in short)
    frac = whole / max(1, len(short))
    # pieces are contiguous slices: inside a row, a token that is not a document's first is preceded by its predecessor
    firsts = {d[0] for d in docs}
    cuts = sum(1 for r in rows for a, b in zip(r, r[1:]) if b != bos and b not in firsts and a != b - 1)
    ordered = cuts <= len(rows)   # at most one split tail starts inside a row (after a row-end split elsewhere)
    ok = full and dup and frac > 0.9 and len(rows) > 100 and ordered
    print(f"rows {len(rows)} full {full} | tokens unique {dup} ({sum(seen.values())} of {nxt - 1}) | short docs whole "
          f"{whole}/{len(short)} = {frac:.3f} | split starts inside rows {cuts} | {'PASS' if ok and ordered else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
