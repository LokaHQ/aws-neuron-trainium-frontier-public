"""Write run 114's train.py: run 103's source plus run 74's data annealing (run 63's junk gate and explanatory-minus-
commercial cue score, applied to the document selection from a late training progress on). Every edit is anchored and
must match once.
Usage (repository root): python3 autoresearch/runs/114-anneal-103/support/port114.py   (support/check_114.py re-applies it)
"""
from __future__ import annotations

import hashlib
from pathlib import Path

RUN = Path("autoresearch/runs/114-anneal-103")
PARENT = Path("autoresearch/runs/103-layouts-noom-97/train.py")
PARENT_SHA = "f10fa954"

EDU_START = '''_EDU_START = re.compile(r"^(chapter\\s+\\d|lesson\\s+\\d|unit\\s+\\d|course unit|module\\s+\\d|introduction\\s*:)", re.I)
'''

ANNEAL = '''# (114, run 74's data annealing on run 103's source) Until the rank-agreed training progress reaches
# SELECT_ANNEAL_PROGRESS the selection is exactly run 103's. From then on, the last quarter of the budget, inside the
# learning-rate cooldown that starts at progress 0.5, a kept document must also pass run 63's structural junk gate (with
# 62's 100-word minimum) and have run 63's explanatory-minus-commercial cue score of at least SELECT_ANNEAL_MIN_SCORE: a
# rule on the text itself (no model, no CORE content or wording). Run 74 measured on training shard 0 that the gate keeps
# 19.5 % of documents and 37.1 % of words; a four-hour run reads ~5 % of the corpus, so the anneal never repeats a
# document. Run 97's re-laid layouts draw on the kept documents as before (the bracket text scans every document of a
# batch). The training loop publishes its progress into _SELECT_STATE; the loader thread only reads it, so the switch lands
# a few prefetched batches after the boundary. R97_ANNEAL=0 (probes only) gives run 103's selection exactly.
# Run 97's bracket layout scans every raw document of a batch, so with the anneal's lower retention it would grow from
# its share of the kept words to about 2.5 times that share. During the anneal only a fixed hash-selected
# SELECT_ANNEAL_BRACKET_BYTE / 256 of the raw documents is scanned (shard 0: kept words fall from 0.9455 to 0.3713 of the
# raw words, a ratio of 0.393, about 100 / 256), so the layout mix stays run 103's (support/check_114.py measures it).
SELECT_ANNEAL = _r97_flag("ANNEAL", True)
SELECT_ANNEAL_PROGRESS = 0.75
SELECT_ANNEAL_MIN_SCORE = 3
SELECT_ANNEAL_BRACKET_BYTE = 100
_SELECT_STATE = {"progress": 0.0}
_SELECT_STOP = frozenset(("the", "be", "to", "of", "and", "that", "have", "with"))
# (literal key, pattern): a pattern is searched only when its lowercase key occurs in the lowercased document;
# every key is a literal piece of its pattern, so the key test only skips searches that cannot match.
_SELECT_EDU = (
    ('for example', re.compile('for example', re.I)),
    ('for instance', re.compile('for instance', re.I)),
    ('e.g.', re.compile(r'\\be\\.g\\.', re.I)),
    ('is defined as', re.compile('is defined as', re.I)),
    ('refers to', re.compile('refers to', re.I)),
    ('in other words', re.compile('in other words', re.I)),
    ('is known as', re.compile('is known as', re.I)),
    ('therefore', re.compile(r'\\btherefore\\b', re.I)),
    ('because', re.compile(r'\\bbecause\\b', re.I)),
    ('student', re.compile(r'\\bstudents?\\b', re.I)),
    ('learn', re.compile(r'\\blearn(ing)?\\b', re.I)),
    ('lesson', re.compile(r'\\blessons?\\b', re.I)),
    ('chapter', re.compile(r'\\bchapter\\b', re.I)),
    ('exercise', re.compile(r'\\bexercises?\\b', re.I)),
    ('explain', re.compile(r'\\bexplain', re.I)),
    ('scientist', re.compile(r'\\bscientists?\\b', re.I)),
    ('research', re.compile(r'\\bresearch(ers)?\\b', re.I)),
    ('history', re.compile(r'\\bhistory\\b', re.I)),
    ('process of', re.compile(r'\\bprocess of\\b', re.I)),
    ('consist', re.compile(r'\\bconsists? of\\b', re.I)),
    ('cause', re.compile(r'\\bcaused? by\\b', re.I)),
    ('which means', re.compile(r'\\bwhich means\\b', re.I)),
    ('understand', re.compile(r'\\bunderstand', re.I)),
    ('equation', re.compile(r'\\bequation\\b', re.I)),
    ('theory', re.compile(r'\\btheory\\b', re.I)),
    ('experiment', re.compile(r'\\bexperiment', re.I)),
)
_SELECT_COMMERCIAL = (
    ('click here', re.compile('click here', re.I)),
    ('buy', re.compile(r'\\bbuy\\b', re.I)),
    ('free shipping', re.compile('free shipping', re.I)),
    ('discount', re.compile(r'\\bdiscount', re.I)),
    ('subscribe', re.compile(r'\\bsubscribe', re.I)),
    ('cookie', re.compile(r'\\bcookies?\\b', re.I)),
    ('all rights reserved', re.compile('all rights reserved', re.I)),
    ('posted by', re.compile(r'\\bposted by\\b', re.I)),
    ('sign up', re.compile(r'\\bsign up\\b', re.I)),
    ('log', re.compile(r'\\blog ?in\\b', re.I)),
    ('coupon', re.compile(r'\\bcoupon', re.I)),
    ('price', re.compile(r'\\bprice[sd]?\\b', re.I)),
    ('order now', re.compile(r'\\border now\\b', re.I)),
    ('shop', re.compile(r'\\bshop\\b', re.I)),
    ('casino', re.compile(r'\\bcasino\\b', re.I)),
    ('deal', re.compile(r'\\bdeals?\\b', re.I)),
    ('sale', re.compile(r'\\bsale\\b', re.I)),
    ('customer', re.compile(r'\\bcustomers?\\b', re.I)),
    ('call us', re.compile(r'\\bcall us\\b', re.I)),
    ('book now', re.compile(r'\\bbook now\\b', re.I)),
)


def _select_junk(doc: str, words: list[str]) -> bool:
    """(114, run 63's helper verbatim) Gopher-style structural junk."""
    n = len(words)
    if n < SELECT_MIN_WORDS:
        return True
    if not 3.0 <= sum(map(len, words)) / n <= 10.0:
        return True
    if sum(1 for w in words if any(c.isalpha() for c in w)) < 0.8 * n:
        return True
    if sum(1 for w in words if w.lower() in _SELECT_STOP) < 2:
        return True
    lines = [line for line in doc.split("\\n") if line.strip()]
    if lines:
        if sum(1 for line in lines if line.rstrip().endswith(("...", "…"))) > 0.3 * len(lines):
            return True
        if len(set(lines)) < 0.7 * len(lines):
            return True
    return False


def _select_score(doc: str) -> int:
    """(114, run 63's helper verbatim) Distinct explanatory cues minus distinct commercial/boilerplate cues."""
    low = doc.lower()
    return (sum(1 for key, p in _SELECT_EDU if key in low and p.search(doc))
            - sum(1 for key, p in _SELECT_COMMERCIAL if key in low and p.search(doc)))


def _anneal_active() -> bool:
    """(114) True once the published training progress has reached the anneal's start."""
    return SELECT_ANNEAL and _SELECT_STATE["progress"] >= SELECT_ANNEAL_PROGRESS


def _bracket_sources(raw: list, anneal: bool) -> list:
    """(114) The raw documents scanned for bracket text: all of them before the anneal (run 103), then the fixed
    hash-selected SELECT_ANNEAL_BRACKET_BYTE / 256 of them."""
    if not anneal:
        return raw
    return [d for d in raw
            if hashlib.blake2b(d.encode("utf-8"), digest_size=1, person=b"114brackets").digest()[0] < SELECT_ANNEAL_BRACKET_BYTE]
'''

SELECT_OLD = '''def _select_documents(docs):
    """(kept documents, textbook-style documents among them) under the fixed text rule above."""
    kept, edu = [], []
    for doc in docs:
        words = len(doc.split())
        if words < SELECT_MIN_WORDS:
            continue
        if words < SELECT_HALF_BELOW and hashlib.blake2b(doc.encode("utf-8"), digest_size=1).digest()[0] >= 128:
            continue
        kept.append(doc)
'''
SELECT_NEW = '''def _select_documents(docs, anneal=None):
    """(kept documents, textbook-style documents among them) under the fixed text rule above, plus (114) the
    quality cut of the anneal when `anneal` (by default: once the published progress reaches SELECT_ANNEAL_PROGRESS)."""
    if anneal is None:
        anneal = _anneal_active()
    kept, edu = [], []
    for doc in docs:
        words = doc.split()
        if len(words) < SELECT_MIN_WORDS:
            continue
        if len(words) < SELECT_HALF_BELOW and hashlib.blake2b(doc.encode("utf-8"), digest_size=1).digest()[0] >= 128:
            continue
        # the cue score first: the per-word junk gate then runs only on the ~25 % of documents that score high enough
        if anneal and (_select_score(doc) < SELECT_ANNEAL_MIN_SCORE or _select_junk(doc, words)):
            continue
        kept.append(doc)
'''

PROGRESS_OLD = '''        synced_progress = progress / 1_000_000
'''
PROGRESS_NEW = '''        synced_progress = progress / 1_000_000
        _SELECT_STATE["progress"] = synced_progress   # (114) the loader's anneal switch reads it
'''

STREAM_OLD = '''                docs, epoch = next(batches)
                raw = docs
                docs, edu = _select_documents(docs)
'''
STREAM_NEW = '''                docs, epoch = next(batches)
                raw = docs
                anneal = _anneal_active()   # (114) read once per batch: the selection and the bracket scan agree
                docs, edu = _select_documents(docs, anneal)
'''
BRACKET_OLD = '''                    bracket_pool.extend(bracket_pairs([sp for doc in raw for sp in bracket_spans(doc)]))
'''
BRACKET_NEW = '''                    sources = _bracket_sources(raw, anneal)   # (114) all raw documents until the anneal
                    bracket_pool.extend(bracket_pairs([sp for doc in sources for sp in bracket_spans(doc)]))
'''

EDITS: list[tuple[str, str]] = [
    (EDU_START, EDU_START + ANNEAL),
    (SELECT_OLD, SELECT_NEW),
    (STREAM_OLD, STREAM_NEW),
    (BRACKET_OLD, BRACKET_NEW),
    (PROGRESS_OLD, PROGRESS_NEW),
]


def main() -> int:
    src = PARENT.read_text()
    assert hashlib.sha256(src.encode()).hexdigest().startswith(PARENT_SHA), "unexpected parent source"
    out = src
    for i, (old, new) in enumerate(EDITS):
        n = out.count(old)
        assert n == 1, f"edit {i}: anchor found {n} times: {old[:80]!r}"
        out = out.replace(old, new)
    (RUN / "train.py").write_text(out)
    print(f"{len(EDITS)} edits; train.py {hashlib.sha256(out.encode()).hexdigest()} ({out.count(chr(10))} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
