"""Write run 125's train.py: run 103's source (the scored four-hour entry sub-2a469d4b) with related-document ordering in
each rank's stream (In-Context Pretraining, Shi et al. 2023, arXiv:2310.10638: related documents in one context, +8% ICL and
+15% reading comprehension at 7B; Zhao et al. 2024, arXiv:2402.13991: BM25-grouped packing raised 1.3B ICL 63.5 -> 70.9).
With R125_RELPACK=N each rank holds N documents of prepare's batches, orders them as a greedy nearest-neighbour chain (from
the oldest document, always the most similar unvisited one) by the cosine of their in-buffer TF-IDF vectors over hashed
lower-case words (CRC-32 into 4,096 buckets, common English function words dropped), never chaining a near duplicate
(cosine above 0.9) while another document is left, and re-releases the same documents in batches of the original sizes.
Run 103's contiguous stream packer then puts related documents next to each other, so a row's context often holds a
related document. Everything is computed in the run from the documents themselves (no fitted values). Unset (0): run 103
bit for bit. Every edit is anchored and must match once.
Usage (repository root): python3 autoresearch/runs/125-relpack-103/support/port125.py
"""
from __future__ import annotations

import hashlib
from pathlib import Path

RUN = Path("autoresearch/runs/125-relpack-103")
PARENT = Path("autoresearch/runs/103-layouts-noom-97/train.py")
PARENT_SHA = "f10fa954"

EDITS = [
    ("""def _select_documents(docs):
""", """# (125, probes only) R125_RELPACK=N: related-document ordering of each rank's stream (see _relpack_batches). Default 0: off.
RELPACK_DOCS = int(os.environ.get("R125_RELPACK", "0"))
RELPACK_DIM = 4096
RELPACK_DUP = 0.9
_RELPACK_WORD = re.compile(r"[a-z]{3,}")
_RELPACK_STOP = frozenset(
    "the and that for with was are this from have not but they his her she you your our their has had been were which "
    "will would can could all one there what when who more also its than then them into out about some any only other "
    "such these those very just over most may each like how even many much well because where after before while".split())


def _relpack_vectors(docs: list) -> torch.Tensor:
    \"\"\"(125) Row-normalized TF-IDF of the documents' hashed words, idf from this buffer only: [len(docs), RELPACK_DIM].\"\"\"
    import zlib
    rows, cols, vals = [], [], []
    for i, doc in enumerate(docs):
        counts: dict = {}
        for w in _RELPACK_WORD.findall(doc.lower()):
            if w not in _RELPACK_STOP:
                h = zlib.crc32(w.encode()) % RELPACK_DIM
                counts[h] = counts.get(h, 0) + 1
        for h, c in counts.items():
            rows.append(i)
            cols.append(h)
            vals.append(1.0 + math.log(c))
    x = torch.zeros(len(docs), RELPACK_DIM)
    if rows:
        x[rows, cols] = torch.tensor(vals)
    df = (x > 0).sum(0).float()
    x = x * torch.log((1.0 + len(docs)) / (1.0 + df))
    return F.normalize(x, dim=1)


def relpack_order(docs: list) -> list:
    \"\"\"(125) Greedy nearest-neighbour chain over the documents (indices into docs): from document 0, always the most
    similar unvisited document whose cosine is at most RELPACK_DUP; near duplicates only when nothing else is left.\"\"\"
    n = len(docs)
    if n < 3:
        return list(range(n))
    x = _relpack_vectors(docs)
    s = x @ x.T
    s = torch.where(s > RELPACK_DUP, s - 3.0, s)
    s.fill_diagonal_(-10.0)
    visited = torch.zeros(n, dtype=torch.bool)
    order, cur = [0], 0
    visited[0] = True
    for _ in range(n - 1):
        cur = int(s[cur].masked_fill(visited, -100.0).argmax())
        order.append(cur)
        visited[cur] = True
    return order


def _relpack_batches(batches):
    \"\"\"(125) prepare's (documents, epoch) batches, RELPACK_DOCS documents at a time reordered by relpack_order and
    re-released as batches of the original sizes: the same documents, the same count per batch.\"\"\"
    while True:
        held, n = [], 0
        while n < RELPACK_DOCS:
            docs, epoch = next(batches)
            held.append((len(docs), epoch, docs))
            n += len(docs)
        flat = [d for _, _, docs in held for d in docs]
        flat = [flat[i] for i in relpack_order(flat)]
        pos = 0
        for k, epoch, _ in held:
            yield flat[pos:pos + k], epoch
            pos += k


def _select_documents(docs):
"""),
    ("""    batches = _document_batches("train", rank, world_size, tokenizer_batch_size)
    bos = tokenizer.get_bos_token_id()
""", """    batches = _document_batches("train", rank, world_size, tokenizer_batch_size)
    if RELPACK_DOCS:   # (125) related-document ordering of this rank's documents
        batches = _relpack_batches(batches)
    bos = tokenizer.get_bos_token_id()
"""),
]


def render(src: str) -> str:
    out = src
    for i, (old, new) in enumerate(EDITS):
        n = out.count(old)
        assert n == 1, f"edit {i}: anchor found {n} times: {old[:80]!r}"
        out = out.replace(old, new)
    return out


def main() -> int:
    src = PARENT.read_text()
    assert hashlib.sha256(src.encode()).hexdigest().startswith(PARENT_SHA), "unexpected parent source"
    out = render(src)
    (RUN / "train.py").write_text(out)
    print(f"{len(EDITS)} edits; train.py {hashlib.sha256(out.encode()).hexdigest()} ({out.count(chr(10))} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
