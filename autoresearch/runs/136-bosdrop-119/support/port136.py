"""Write run 136's train.py: run 119's source f0bf1ecf (run 103's model with 119's layout switches; the maxcore02
configuration of 119 probe-1800-relaid-maxcore02-01) with one switch on the stream packer's document separators (plan item
A15). R136_BOS_DROP=p omits the BOS before a fixed, hash-chosen fraction p of the ordinary stream documents (prepare's kept
documents and their verbatim textbook and Q&A repeats), so they run on from the previous document with no separator token,
as in a plain concatenation. Why: the CORE evaluator truncates ~27% of prompts from the left (SQuAD, BoolQ and language
identification almost always), dropping the BOS and the first few-shot examples, and the public BPB scorer cuts a BOS-joined
stream into 1,024-token windows that mostly start mid-document; a model that has seen document starts without a BOS may
rely less on the separator. The re-laid layout documents (bracket, validity, recall, repetition and task items) keep their
BOS, and so does the stream's first document. Unset: run 119's source bit for bit. Every edit is anchored and must match once.
Usage (repository root): python3 autoresearch/runs/136-bosdrop-119/support/port136.py
"""
from __future__ import annotations

import hashlib
from pathlib import Path

RUN = Path("autoresearch/runs/136-bosdrop-119")
PARENT = Path("/mnt/frontier-data/autodata-analysis/taskmix/train_v14.py")
PARENT_SHA = "f0bf1ecf"

EDITS = [
    # 1. The switch, the ordinary-document marker and the hash rule, just before the packer.
    ("""

def _stream_rows(tokenizer, batch_size, seq_len, tokenizer_threads, tokenizer_batch_size):
""", """

# (136) R136_BOS_DROP=p: the contiguous stream packer omits the BOS before a hash-chosen fraction p of the ordinary
# documents (prepare's kept documents and their verbatim textbook and Q&A repeats), so those documents run on from the
# previous one with no separator token, as in a plain concatenation. The choice is a fixed BLAKE2b hash of the following
# document's own text (independent of seed, rank and order; a repeat gets its original's choice). The re-laid layout
# documents (bracket, validity, recall, repetition and task items) always keep their BOS, and so does the stream's first
# document. The training loss weighs every target alike (_head_loss is a plain mean; BOS targets count), so a dropped BOS
# removes one "predict BOS" target at the end of the previous document, and the next document's first token becomes an
# ordinary target predicted from the previous document's text instead of from a BOS. Rows stay batch x (seq_len + 1) with
# the one-token overlap; the stream only holds one token less per dropped BOS. Contiguous stream path only (not R119_INTACT
# or R97_BESTFIT). Default 0: off, run 119's source bit for bit.
BOS_DROP = float(os.environ.get("R136_BOS_DROP", "0"))
if not 0.0 <= BOS_DROP <= 1.0:
    raise ValueError(f"(136) R136_BOS_DROP must lie in [0, 1], got {BOS_DROP}")
if BOS_DROP and (INTACT or BESTFIT):
    raise ValueError("(136) R136_BOS_DROP is implemented for the contiguous stream packer only")


class _Ordinary(str):
    \"\"\"(136) Marker of a kept stream document: a str subclass, so its text, hashes and tokenization are unchanged; the
    strings the layouts build from it (slices, joins, labels) are plain str and keep their BOS.\"\"\"
    __slots__ = ()


def _bos_dropped(doc) -> bool:
    \"\"\"(136) Whether the BOS before this document is omitted: ordinary documents only, by a fixed hash of the text.\"\"\"
    if type(doc) is not _Ordinary:
        return False
    h = hashlib.blake2b(doc.encode("utf-8"), digest_size=8, person=b"bosdrop136").digest()
    return int.from_bytes(h, "little") < BOS_DROP * 2**64


def _stream_rows(tokenizer, batch_size, seq_len, tokenizer_threads, tokenizer_batch_size):
"""),
    # 2. Mark the kept documents of the contiguous path (the textbook and Q&A repeats are these same objects).
    ("""                docs, edu = _select_documents(docs)
                taskmix = taskmix_documents(docs, taskmix_pools) if TASKMIX else []   # (119) from kept documents only
""", """                docs, edu = _select_documents(docs)
                if BOS_DROP:   # (136) mark prepare's kept documents (and through them their textbook and Q&A repeats)
                    docs, edu = [_Ordinary(d) for d in docs], [_Ordinary(d) for d in edu]
                taskmix = taskmix_documents(docs, taskmix_pools) if TASKMIX else []   # (119) from kept documents only
"""),
    # 3. The encode step of the contiguous path: drop the chosen BOS, never before the stream's first document.
    ("""                if not docs:
                    continue
                for tokens in tokenizer.encode(docs, prepend=bos, num_threads=tokenizer_threads):
                    stream.extend(tokens)
            row_buffer[row_idx] = torch.tensor(stream[:row_capacity], dtype=torch.long)
""", """                if not docs:
                    continue
                if BOS_DROP:   # (136) the chosen ordinary documents without their BOS; never the stream's first document
                    for doc, tokens in zip(docs, tokenizer.encode(docs, prepend=bos, num_threads=tokenizer_threads)):
                        if stream and _bos_dropped(doc):
                            if tokens[0] != bos:
                                raise RuntimeError("(136) an encoded document does not start with the BOS")
                            tokens = tokens[1:]
                        stream.extend(tokens)
                    continue
                for tokens in tokenizer.encode(docs, prepend=bos, num_threads=tokenizer_threads):
                    stream.extend(tokens)
            row_buffer[row_idx] = torch.tensor(stream[:row_capacity], dtype=torch.long)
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
