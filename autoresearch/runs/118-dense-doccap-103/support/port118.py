"""Write run 118's train.py: run 103's source plus run 117's uniform 2048-token ordinary-document exposure cap.

Documents of at most 2048 tokens stay intact; a longer selected ordinary document contributes two disjoint 1023-token
source spans (one from each half of its body), each prefixed by the document's original BOS. Only the documents kept by
_select_documents are capped; run 97's bracket, recall, repetition and Q&A replays, and the delayed textbook repeat,
enter the stream unchanged. Training and evaluation context stay 1024. Every edit is anchored and must match once.
Usage (repository root): python3 autoresearch/runs/118-dense-doccap-103/support/port118.py   (check_118.py re-applies it)
"""
from __future__ import annotations

import ast
import hashlib
from pathlib import Path

RUN = Path("autoresearch/runs/118-dense-doccap-103")
PARENT = Path("autoresearch/runs/103-layouts-noom-97/train.py")
PARENT_SHA = "f10fa954"

HELPERS = '''def _r118_rng(rank=0):
    """(118) Source-span randomness that never advances the model RNG: one seeded stream per rank."""
    import numpy as np
    return np.random.default_rng(np.random.SeedSequence([42, int(rank)]))


def _r118_cap():
    """(118) Exposure cap in tokens; 2048 unless R118_CAP says otherwise (diagnostics only; 0 turns the cap off)."""
    return int(os.environ.get("R118_CAP", "2048"))


def _r118_units(tokens, rng, cap=2048):
    """(118) A BOS-prefixed document of at most `cap` tokens stays whole; a longer one yields two disjoint spans of
    cap // 2 - 1 tokens (1023 at the default 2048), one from each half of its body, each prefixed by the original BOS."""
    if not tokens:
        raise ValueError("Expected a nonempty BOS-prefixed source document")
    if cap <= 0 or len(tokens) <= cap:
        yield tokens
        return
    span = cap // 2 - 1
    body = len(tokens) - 1
    for part in range(2):
        lo, hi = part * body // 2, (part + 1) * body // 2
        start = int(rng.integers(lo, hi - span + 1)) + 1
        yield [tokens[0]] + list(tokens[start:start + span])


'''

def once(text: str, before: str, after: str) -> str:
    if text.count(before) != 1:
        raise ValueError(f"Expected one anchored edit: {before[:100]!r}")
    return text.replace(before, after)


def replace_function(source: str, name: str, transform) -> str:
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)
    lines = source.splitlines(keepends=True)
    original = "".join(lines[node.lineno - 1:node.end_lineno])
    return "".join(lines[:node.lineno - 1]) + transform(original) + "".join(lines[node.end_lineno:])


def patch_stream_rows(body: str) -> str:
    body = once(body, "    _ddp, rank, _local_rank, world_size = get_dist_info()\n",
                "    _ddp, rank, _local_rank, world_size = get_dist_info()\n"
                "    source_rng = _r118_rng(rank)   # (118) rank-local span choice, independent of the model RNG\n"
                "    source_cap = _r118_cap()\n")
    body = once(body, "                docs, edu = _select_documents(docs)\n                batch_index += 1\n",
                "                docs, edu = _select_documents(docs)\n"
                "                n_plain = len(docs)   # (118) the kept ordinary documents lead; every layout and replay is appended after\n"
                "                batch_index += 1\n")
    return once(body,
                "                for tokens in tokenizer.encode(docs, prepend=bos, num_threads=tokenizer_threads):\n"
                "                    stream.extend(tokens)\n",
                "                for k, tokens in enumerate(tokenizer.encode(docs, prepend=bos, num_threads=tokenizer_threads)):\n"
                "                    if k < n_plain:   # (118) uniform 2048-token exposure cap on ordinary documents only\n"
                "                        for unit in _r118_units(tokens, source_rng, source_cap):\n"
                "                            stream.extend(unit)\n"
                "                    else:\n"
                "                        stream.extend(tokens)\n")


def build(source: str) -> str:
    out = replace_function(source, "_stream_rows", patch_stream_rows)
    out = once(out, "def _stream_rows(tokenizer, batch_size, seq_len, tokenizer_threads, tokenizer_batch_size):\n",
               HELPERS + "def _stream_rows(tokenizer, batch_size, seq_len, tokenizer_threads, tokenizer_batch_size):\n")
    ast.parse(out)
    return out


def main() -> int:
    src = PARENT.read_text()
    assert hashlib.sha256(src.encode()).hexdigest().startswith(PARENT_SHA), "unexpected parent source"
    out = build(src)
    (RUN / "train.py").write_text(out)
    print(f"3 edits + helpers; train.py {hashlib.sha256(out.encode()).hexdigest()} ({out.count(chr(10))} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
