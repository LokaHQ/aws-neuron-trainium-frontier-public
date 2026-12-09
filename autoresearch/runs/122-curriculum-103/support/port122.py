"""Write run 122's train.py: run 103's source (the scored four-hour entry sub-2a469d4b) with an easy-first warmup by
in-run selection ("Beyond Random Sampling", arXiv:2506.11300: an easy-to-hard warmup by Flesch reading ease, then random
sampling, +3.2 average points at 1B/20B tokens). Before rank-agreed training progress R122_UNTIL, a document that passes
run 103's length rule is kept only when its Flesch reading ease, computed on the loader thread from its own text, is at
least R122_FLESCH_MIN; from then on the stream is run 103's rule again. The re-laid layouts still read every raw document.
Unset (R122_UNTIL=0): run 103 bit for bit. Every edit is anchored and must match once.
Usage (repository root): python3 autoresearch/runs/122-curriculum-103/support/port122.py
"""
from __future__ import annotations

import hashlib
from pathlib import Path

RUN = Path("autoresearch/runs/122-curriculum-103")
PARENT = Path("autoresearch/runs/103-layouts-noom-97/train.py")
PARENT_SHA = "f10fa954"

EDITS = [
    ("""_EDU_START = re.compile(r"^(chapter\\s+\\d|lesson\\s+\\d|unit\\s+\\d|course unit|module\\s+\\d|introduction\\s*:)", re.I)
""", """_EDU_START = re.compile(r"^(chapter\\s+\\d|lesson\\s+\\d|unit\\s+\\d|course unit|module\\s+\\d|introduction\\s*:)", re.I)
# (122, probes only) Easy-first warmup by selection: before rank-agreed progress CURRICULUM_UNTIL, the length rule's
# survivors are kept only when their Flesch reading ease is at least CURRICULUM_FLESCH_MIN (about the easier half of them
# with the approximation below). Flesch = 206.835 - 1.015 words/sentences - 84.6 syllables/word over the text's ASCII
# letter runs, sentences ended by . ! ? before whitespace, syllables = vowel groups (at least one per word): a fixed rule
# on the document's own text, no fitted values. The training loop publishes its progress into _CURRICULUM_STATE; the loader
# thread only reads it, so the switch lands a few prefetched batches late. Default 0: off (run 103's stream).
CURRICULUM_UNTIL = float(os.environ.get("R122_UNTIL", "0"))
CURRICULUM_FLESCH_MIN = float(os.environ.get("R122_FLESCH_MIN", "45"))
_CURRICULUM_STATE = {"progress": 0.0}
_FLESCH_SENT = re.compile(r"[.!?]+(?=\\s|$)")
_FLESCH_WORD = re.compile(r"[A-Za-z]+")
_FLESCH_VOWELS = re.compile(r"[aeiouy]+")


def flesch_reading_ease(doc: str) -> float:
    \"\"\"(122) Approximate Flesch reading ease of a document's own text (-100 when it has no ASCII words).\"\"\"
    words = _FLESCH_WORD.findall(doc)
    if not words:
        return -100.0
    sentences = max(1, len(_FLESCH_SENT.findall(doc)))
    syllables = max(len(words), len(_FLESCH_VOWELS.findall(" ".join(words).lower())))
    return 206.835 - 1.015 * len(words) / sentences - 84.6 * syllables / len(words)
"""),
    ("""        if words < SELECT_HALF_BELOW and hashlib.blake2b(doc.encode("utf-8"), digest_size=1).digest()[0] >= 128:
            continue
        kept.append(doc)
""", """        if words < SELECT_HALF_BELOW and hashlib.blake2b(doc.encode("utf-8"), digest_size=1).digest()[0] >= 128:
            continue
        if (_CURRICULUM_STATE["progress"] < CURRICULUM_UNTIL
                and flesch_reading_ease(doc) < CURRICULUM_FLESCH_MIN):   # (122) easy-first warmup
            continue
        kept.append(doc)
"""),
    ("""        synced_progress = progress / 1_000_000
        if bad:
""", """        synced_progress = progress / 1_000_000
        _CURRICULUM_STATE["progress"] = synced_progress   # (122) the reader's easy-first warmup reads it
        if bad:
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
