"""Write run 126's train.py: run 103's source (the scored four-hour entry sub-2a469d4b) with an in-run lexical selection,
the submittable form of 119's lex_only probe (an offline mask from the AutoData bank's lexical columns: 2/3 uniform backbone
plus 1/3 of the most distinct documents of 5x candidates within length bins, 5-95% bands; BPB 0.804372, -0.0017 against
114's control, CORE +0.0037). With R126_LEXSEL=1, a document that passes run 103's length rule is kept when a fixed BLAKE2b
hash of its text puts it in the random backbone (LEXSEL_BACKBONE = 2/7) or when its distinctness (the mean over n = 1..5 of
distinct word n-grams / n-grams, lower-cased whitespace words) lies in the LEXSEL_BAND quantile band of its word-count bin.
The band's quantiles come from a per-rank reservoir of the last LEXSEL_RESERVOIR scores of that bin among the documents the
run has read (every scanned document is added), refreshed every 256 additions; a bin with fewer than 256 scores keeps the
backbone only. With a 2/7 backbone and a 20% band the kept stream is 2/3 random and 1/3 distinct, as lex_only's. Everything
is computed in the run from the text (no fitted values). Unset: run 103 bit for bit. Every edit is anchored and must match
once.
Usage (repository root): python3 autoresearch/runs/126-lexsel-103/support/port126.py
"""
from __future__ import annotations

import hashlib
from pathlib import Path

RUN = Path("autoresearch/runs/126-lexsel-103")
PARENT = Path("autoresearch/runs/103-layouts-noom-97/train.py")
PARENT_SHA = "f10fa954"

EDITS = [
    ("""def _select_documents(docs):
""", """# (126, probes only) R126_LEXSEL=1: in-run lexical selection after the length rule (see lexsel_keep). Default off.
LEXSEL = os.environ.get("R126_LEXSEL", "0") == "1"
LEXSEL_BACKBONE = 2 / 7
LEXSEL_BAND = (0.75, 0.95)
LEXSEL_BINS = (150, 250, 400, 700, 1200, 2500)   # word-count edges: 7 bins
LEXSEL_RESERVOIR = 4096
LEXSEL_MIN = 256
_LEXSEL_STATE: dict = {}


def distinctness(words: list) -> float:
    \"\"\"(126) Mean over n = 1..5 of distinct n-grams / n-grams of the lower-cased words.\"\"\"
    low = [w.lower() for w in words]
    ratios = []
    for n in range(1, 6):
        total = len(low) - n + 1
        if total > 0:
            ratios.append(len(set(zip(*(low[i:] for i in range(n))))) / total)
    return sum(ratios) / len(ratios) if ratios else 0.0


def lexsel_keep(doc: str, words: list) -> bool:
    \"\"\"(126) The backbone hash, or the distinctness band of the document's word-count bin (per-rank reservoir).\"\"\"
    u = int.from_bytes(hashlib.blake2b(doc.encode("utf-8"), digest_size=4, person=b"lexsel126").digest(), "little")
    backbone = u < LEXSEL_BACKBONE * 2**32
    b = sum(len(words) >= e for e in LEXSEL_BINS)
    st = _LEXSEL_STATE.setdefault(b, {"scores": deque(maxlen=LEXSEL_RESERVOIR), "added": 0, "band": None})
    d = distinctness(words)
    st["scores"].append(d)
    st["added"] += 1
    if st["added"] % 256 == 0 and len(st["scores"]) >= LEXSEL_MIN:
        ranked = sorted(st["scores"])
        st["band"] = (ranked[int(LEXSEL_BAND[0] * (len(ranked) - 1))], ranked[int(LEXSEL_BAND[1] * (len(ranked) - 1))])
    if backbone:
        return True
    return st["band"] is not None and st["band"][0] <= d <= st["band"][1]


def _select_documents(docs):
"""),
    ("""        if words < SELECT_HALF_BELOW and hashlib.blake2b(doc.encode("utf-8"), digest_size=1).digest()[0] >= 128:
            continue
        kept.append(doc)
""", """        if words < SELECT_HALF_BELOW and hashlib.blake2b(doc.encode("utf-8"), digest_size=1).digest()[0] >= 128:
            continue
        if LEXSEL and not lexsel_keep(doc, doc.split()):   # (126) in-run lexical selection
            continue
        kept.append(doc)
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
