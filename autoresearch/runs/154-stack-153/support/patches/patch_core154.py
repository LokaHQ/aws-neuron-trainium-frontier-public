"""(154 core agent prototype) Two default-off CORE switches on run 153's source (train.py 099c1124 = 2de6ff1f + patch_qa153.py
sections 1-23). Unset, the output source behaves exactly as the input (every replacement only adds guarded branches; the one
rewritten expression, the mixed-session style draw, consumes the same single rng.random() call and compares it with 0.5).
Usage: patch_core154.py IN.py OUT.py

24. R154_CASE_LATE=p (default 0 = off; needs R119_ANS_CASE=2 and the phased late start R151_LATE_FROM). From the late start:
    - each mixed session draws the lower-case answer style with probability p instead of 0.5 (same single draw);
    - in a lower-case session, a passage-free item ("Question: q\nAnswer: a", the qa2short / mcqa form; never an item whose
      answer is a span copied from a passage shown above it) whose answer starts with a capitalised common word gets that
      word in lower case. "Common" = the word's own case statistics in the run's stream text: among the mid-sentence
      occurrences (after a lower-case letter, comma or semicolon and a space) in the first R154_CASE_LEX_DOCS kept documents
      of this rank, at least R154_CASE_LEX_MIN lower-case and at most one in R154_CASE_LEX_RATIO (default 4) capitalised (so names stay
      capitalised). The statistic is host scratch of the timed run (permitted shards only), used only to case-fold the
      document's own word, and is never saved (not stored data).
    Target: CoQA's capital-first answers against lower-case golds (case-only "up" errors 0.028 / 0.033 / 0.043 of CoQA items
    in f2 / f2b / f5; predicted capital-first 0.508 / 0.564 / 0.603 vs 0.445 in the golds). No tokens added: case folding
    keeps every character count, so lane caps and session counts are unchanged; only token ids (and thus row packing) change.
25. Promotion class "fact" for section 21 (R153_PROMO='fact[:w]'; nothing changes unless R153_PROMO names it): far-end
    documents in the encyclopedic register: >= 150 words, at most one question mark, < 0.5 first/second-person words per 100
    words, >= 1 year (1500-2029) per 100 words, >= 2 definitional patterns ("is a/an/the", "was a/an/the", born, located in,
    known as, founded, capital of, population). Far-end shards 06499/06498, 20 row groups (20,480 documents): 0.92% of
    documents, 1.10% of words, 68 us per document in the niced miner child. Whole shard documents, no labels.
Every character after the fixed labels stays the shard text's own (selection, case folding of the document's own word,
reordering, repetition). Nothing from CORE enters training; the case statistic comes from the training stream.
"""
import sys

src, dst = sys.argv[1], sys.argv[2]
text = open(src).read()


def rep(old: str, new: str) -> None:
    global text
    assert text.count(old) == 1, (text.count(old), old[:120])
    text = text.replace(old, new)


# 24a. switches, after R153_ZB_MASK
rep('''R153_ZB_MASK = os.environ.get("R153_ZB_MASK", "0") == "1"   # (153) scoring: zero-byte token logits masked
''', '''R153_ZB_MASK = os.environ.get("R153_ZB_MASK", "0") == "1"   # (153) scoring: zero-byte token logits masked
R154_CASE_LATE = float(os.environ.get("R154_CASE_LATE", "0") or "0")   # (154) section 24: late lower-case answer style
R154_CASE_LEX_DOCS = int(os.environ.get("R154_CASE_LEX_DOCS", "50000") or "50000")
R154_CASE_LEX_MIN = int(os.environ.get("R154_CASE_LEX_MIN", "8") or "8")
R154_CASE_LEX_RATIO = int(os.environ.get("R154_CASE_LEX_RATIO", "4") or "4")
_LEX154: dict = {"docs": 0, "low": {}, "cap": {}, "folded": 0}
if R154_CASE_LATE and not (0 < R154_CASE_LATE <= 1):
    raise ValueError("(154) R154_CASE_LATE is a probability in (0, 1]")
''')

# 24b. the case statistic and the fold, before the mixed sessions
rep('''def _mixed_sessions(pools: dict) -> list:
''', '''_MID154 = re.compile(r"(?<=[a-z,;] )([A-Za-z][a-z]{1,23})\\b")


def _lex154_update(docs: list) -> None:
    """(154) R154_CASE_LATE: mid-sentence case counts of the words of this rank's first R154_CASE_LEX_DOCS kept documents
    (host scratch, discarded at exit). Reads the documents only; the stream is unchanged."""
    low, cap = _LEX154["low"], _LEX154["cap"]
    for doc in docs:
        if _LEX154["docs"] >= R154_CASE_LEX_DOCS:
            return
        _LEX154["docs"] += 1
        for w in _MID154.findall(doc[:6000]):
            key = w.lower()
            if w[0].isupper():
                if key in low or len(cap) < 400000:
                    cap[key] = cap.get(key, 0) + 1
            elif key in low or len(low) < 400000:
                low[key] = low.get(key, 0) + 1


def _case154(item: str) -> str:
    """(154) A passage-free item with its answer's capitalised common first word in lower case (else unchanged)."""
    if not item.startswith("Question: "):
        return item
    pre, sep, ans = item.rpartition("\\nAnswer: ")
    if not sep or "\\n" in pre[len("Question: "):]:   # one question line only: no passage, no shown options
        return item
    first = ans.split(" ", 1)[0]
    core = first.rstrip(",.;:!?")
    if (len(core) < 2 or not core.isascii() or not core.isalpha() or not core[0].isupper() or not core[1:].islower()
            or core == "I"):
        return item
    key = core.lower()
    n_low, n_cap = _LEX154["low"].get(key, 0), _LEX154["cap"].get(key, 0)
    if n_low < R154_CASE_LEX_MIN or n_cap * R154_CASE_LEX_RATIO > n_low:
        return item
    _LEX154["folded"] += 1
    _stat("r154_case_folded")
    return pre + sep + key + ans[len(core):]


def _mixed_sessions(pools: dict) -> list:
''')

# 24c. the late style probability (same single draw) and the fold in lower-case sessions
rep('''        if ANS_CASE:   # (119 v15) one answer style per session
            lower = rng.random() < 0.5
            group = [_answer_case(text, lower) for text in group]
''', '''        if ANS_CASE:   # (119 v15) one answer style per session
            _late154 = bool(R154_CASE_LATE) and st.get("r151_late", False)   # (154) section 24
            lower = rng.random() < (R154_CASE_LATE if _late154 else 0.5)
            group = [_answer_case(text, lower) for text in group]
            if _late154 and lower:   # (154) capitalised common first words of passage-free answers in lower case
                group = [_case154(text) for text in group]
''')

# 24d. the statistic reads the first kept documents of the rank
rep('''                taskmix = taskmix_documents(docs, taskmix_pools) if TASKMIX else []   # (119) from kept documents only
''', '''                taskmix = taskmix_documents(docs, taskmix_pools) if TASKMIX else []   # (119) from kept documents only
                if R154_CASE_LATE and _LEX154["docs"] < R154_CASE_LEX_DOCS:   # (154) section 24: case statistic
                    _lex154_update(docs)
''')
open(dst, "w").write(text)
print("patched (24)", dst)

# 25. promotion class "fact" for section 21
rep('''def _p153_howto(doc: str) -> bool:
    return _R153_HOWTO.search(doc[:600]) is not None
''', '''def _p153_howto(doc: str) -> bool:
    return _R153_HOWTO.search(doc[:600]) is not None


_P154_P12 = re.compile(r"\\b(?:I|me|my|we|our|you|your)\\b")
_P154_YEAR = re.compile(r"\\b(?:1[5-9]\\d\\d|20[0-2]\\d)\\b")
_P154_DEF = re.compile(r"\\b(?:is|was) (?:a|an|the) |\\bborn\\b|\\blocated in\\b|\\bknown as\\b|\\bfounded\\b|\\bcapital of\\b|\\bpopulation\\b")


def _p154_fact(doc: str) -> bool:
    """(154) section 25: encyclopedic register (third person, dated, definitional, not a question page)."""
    if doc.count("?") > 1:
        return False
    w = len(doc.split())
    if w < 150:
        return False
    per = 100.0 / w
    return (len(_P154_P12.findall(doc)) * per < 0.5 and len(_P154_YEAR.findall(doc)) * per >= 1.0
            and len(_P154_DEF.findall(doc)) >= 2)
''')
rep('''_P153_RULES = {"qa": _p153_qa, "qtitle": _p153_qtitle, "fiction": _p153_fiction, "narr": _p153_narr,
''', '''_P153_RULES = {"fact": _p154_fact,   # (154) section 25
               "qa": _p153_qa, "qtitle": _p153_qtitle, "fiction": _p153_fiction, "narr": _p153_narr,
''')
open(dst, "w").write(text)
print("patched (25)", dst)
