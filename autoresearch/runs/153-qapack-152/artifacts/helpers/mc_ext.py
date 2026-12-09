"""Drop-in extension of the 153-qapack-152 multiple-choice extractor (mc_items, R119_CLEAN / MC_NO_NEGATED / MC_LETTERSESS).

mc_extra_matches(doc) -> [(question, [(letter, option_text), ...], key_letter), ...]

Returns naturally answer-keyed multiple-choice items that the current _MC pattern does NOT match (any item whose option
block overlaps a raw _MC match, accepted or rejected by the current filters, is skipped). Each accepted format is a
single, separately measured relaxation of the current pattern (see RESULT.md for yields and judged precision):

  q_any_ending    question line not ending in "?" or ":" (sentence-completion stems, "______" blanks)
  opt_colon       options labelled "A:" / "a:"
  opt_long        option lines of 121-400 characters
  ans_lower_correct  "Correct answer: B", "correct option: B", "Right answer - B"
  ans_option      "Answer: Option B", "Ans: Choice (C)"

Filters applied to every item (same as the current CLEAN path, plus two stricter ones the current path lacks):
  negated stems skipped (NOT/EXCEPT/not/except); "View/Show/Hide Answer" suffix stripped; stem (after a "Q:"/"Question:"
  label) >= 25 characters, starting upper-case, no figure/table/passage stems; no lettered text inside an option; options
  labelled A, B, C[, D[, E]] in order (one letter case), 3-5 options, distinct texts; key in the labels; no numbered line
  between the options and the key; NEW: multi-answer items skipped ("Select all that apply", "Choose three", keys like
  "A, B and C"); stems starting "Ans"/"Answer" and option sets of questions (>= 2 options ending "?") skipped; a key written
  with its text ("Answer: C) text") must not be another option's text; a trailing instruction tag such as "(Multiple Choice)",
  "(Choose one)" is removed from the stem. Output letters are upper-case A-E in order. Pure stdlib (re, hashlib), deterministic.
"""
import hashlib
import re

# ---- verbatim from train.py (153-qapack-152) ----
_MC = re.compile(r"(?m)^(?:\d{1,3}[.)]\s*)?(?P<q>[^\n]{15,300}[?:])[ \t]*\n(?P<opts>(?:[ \t]*\(?[A-Ea-e][.)][ \t]+[^\n]{1,120}\n)"
                 r"{3,5})(?:[^\n]*\n){0,3}?[ \t]*(?:Correct[ \t]+)?(?:Answer|Ans)[ \t]*(?:is)?[ \t]*[:.]?[ \t]*\(?(?P<a>[A-Ea-e])\b")
_MC_NEGATED = re.compile(r"\b(?:NOT|EXCEPT|not|except)\b")
_QLABEL = re.compile(r"^(?:Q|Question)\s*[:.]\s*")
_MCL_NUMBERED = re.compile(r"(?m)^[ \t]*\(?\d{1,3}[.)]")
_DUMP = re.compile(r"(?i)ground truth answers?|\bSTUDY\s+PLAY\b|flashcards|\bdataset\b|\bbenchmark\b|\bet al\.")
_DUMP_KEYS = ("ground truth answer", "study", "flashcards", "dataset", "benchmark", "et al.")
_MC_FIGURE = re.compile(r"(?i)\b(exhibit|figure|fig\.|diagram|graph|picture|image|shown|refer to the|following (code|output|excerpt"
                        r"|table|passage|data|graph)|match (list|the following|column)|statements? given above|assertion)\b")

# ---- extension patterns ----
_PRE = r"(?m)^(?:\d{1,3}[.)]\s*)?"
_Q = r"(?P<q>[^\n]{15,300}[?:])[ \t]*\n"
_QANY = r"(?P<q>[^\n]{15,300}[^\n?:])[ \t]*\n"
_OPTS = r"(?P<opts>(?:[ \t]*\(?[A-Ea-e][.)][ \t]+[^\n]{1,120}\n){3,5})"
_OPTS_COLON = r"(?P<opts>(?:[ \t]*\(?[A-Ea-e][.):][ \t]+[^\n]{1,120}\n){3,5})"
_OPTS_LONG = r"(?P<opts>(?:[ \t]*\(?[A-Ea-e][.)][ \t]+[^\n]{1,400}\n){3,5})"
_GAP = r"(?:[^\n]*\n){0,3}?"
_ANS = r"[ \t]*(?:Correct[ \t]+)?(?:Answer|Ans)[ \t]*(?:is)?[ \t]*[:.]?[ \t]*\(?(?P<a>[A-Ea-e])\b"
_ANS_OPTION = (r"[ \t]*(?:(?i:correct)[ \t]+)?(?i:answer|ans)[ \t]*(?:is)?[ \t]*[:.\-]?[ \t]*(?i:option|choice)[ \t]*[:.]?[ \t]*"
               r"\(?(?P<a>[A-E])\b")
_ANS_LOWER = (r"[ \t]*(?:(?i:correct|right)[ \t]+)(?:answer|ans|option|choice|Option|Choice)[ \t]*(?:is)?[ \t]*[:.\-]?[ \t]*"
              r"\(?(?P<a>[A-Ea-e])\b")

FORMATS = (   # priority order; every one is measured on its own in RESULT.md
    ("q_any_ending", re.compile(_PRE + _QANY + _OPTS + _GAP + _ANS)),
    ("opt_colon", re.compile(_PRE + _Q + _OPTS_COLON + _GAP + _ANS)),
    ("opt_long", re.compile(_PRE + _Q + _OPTS_LONG + _GAP + _ANS)),
    ("ans_lower_correct", re.compile(_PRE + _Q + _OPTS + _GAP + _ANS_LOWER)),
    ("ans_option", re.compile(_PRE + _Q + _OPTS + _GAP + _ANS_OPTION)),
)
_OPT_LINE = re.compile(r"^[ \t]*\(?([A-Ea-e])[.):][ \t]+(.+?)\s*$")
_OPTLIKE = re.compile(r"^[ \t]*\(?[A-Ea-e][.):)][ \t]")
_MULTI_STEM = re.compile(r"(?i)select all|choose (?:two|three|four|all|the (?:two|three))|all that apply|more than one (?:answer|option)")
_TAG = re.compile(r"(?i)\s*\((?:multiple[- ]choice|multi-choice|this is a multi(?:ple)?-choice question|choose (?:one|the (?:best|correct)"
                  r" (?:answer|option))|select (?:one|the (?:best|correct) (?:answer|option)))\)\s*$")
_ANSLABEL = re.compile(r"^(?:Ans|Answer)\b")
_KEYTEXT = re.compile(r"\)?[ \t]*[.)][ \t]*([^\n]{2,200})")
_MULTI_KEY = re.compile(r"\)?[ \t]*(?:,|&|/|\band\b|\bor\b)[ \t]*\(?[A-Ea-e]\b")


def _dump(doc: str) -> bool:
    head = doc[:20000]
    low = head.casefold()
    return any(k in low for k in _DUMP_KEYS) and bool(_DUMP.search(head))


def _norm(t: str) -> str:
    return re.sub(r"[\s.;,]+$", "", " ".join(t.split())).casefold()


def _item(name: str, m, doc: str):
    q = m.group("q")
    if _MC_NEGATED.search(q) or (name == "q_any_ending" and _OPTLIKE.match(q)):
        return None
    opts = [o.groups() for o in map(_OPT_LINE.match, m.group("opts").splitlines()) if o]
    opts = [(k, re.sub(r"\s*(?:View|Show|Hide) Answer\s*$", "", v).strip()) for k, v in opts]
    stem = _TAG.sub("", _QLABEL.sub("", q.strip()))
    if _ANSLABEL.match(stem) or sum(v.rstrip().endswith("?") for _, v in opts) >= 2:
        return None
    if (len(stem) < 25 or not stem[:1].isupper() or _MC_FIGURE.search(stem)
            or any(re.search(r"\s[a-e][.)]\s", v) or not v for _, v in opts)):
        return None
    labels = [k.upper() for k, _ in opts]
    texts = [v for _, v in opts]
    if (not 3 <= len(labels) <= 5 or labels != list("ABCDE"[:len(labels)]) or len({k.isupper() for k, _ in opts}) != 1
            or len(set(map(_norm, texts))) != len(texts)):
        return None
    if name != "q_any_ending" and name != "opt_colon" and name != "opt_long" and m.group("a").islower() and opts[0][0].isupper():
        return None   # a lower-case key letter only after lower-case option labels ("Correct answer: a lot")
    key = m.group("a").upper()
    if key not in labels or _MULTI_STEM.search(stem) or _MULTI_KEY.match(doc, m.end("a")):
        return None
    if _MCL_NUMBERED.search(doc, m.end("opts"), m.start("a")):
        return None
    kt = _KEYTEXT.match(doc, m.end("a"))   # "Answer: C) text": the text must be option C's own text
    if kt:   # contradiction only: the written text is another option's text
        t = _norm(kt.group(1))
        if not t.startswith(_norm(texts[labels.index(key)])) and any(t.startswith(_norm(v)) for v in texts):
            return None
    return stem, list(zip(labels, texts)), key


def mc_extra_matches(doc: str) -> list:
    """Items (question, [(letter, text), ...], key) the current mc_items pattern misses; [] for gated documents."""
    return [it for _, it in mc_extra_named(doc)]


def mc_extra_named(doc: str) -> list:
    """[(format name, item), ...] in document order per format (formats in priority order)."""
    if not doc or ("nswer" not in doc and "Ans" not in doc) or _dump(doc) or "\x00" in doc or "\x01" in doc:
        return []
    taken = [m.span("opts") for m in _MC.finditer(doc)]
    out = []
    for name, rx in FORMATS:
        for m in rx.finditer(doc):
            s, e = m.span("opts")
            if any(s < te and ts < e for ts, te in taken):
                continue
            it = _item(name, m, doc)
            if it is None:
                continue
            taken.append((s, e))
            out.append((name, it))
    return out


def item_digest(item) -> str:
    """Stable identity of an item (for dedupe / hash selection by the caller)."""
    q, opts, key = item
    return hashlib.blake2b("\x1f".join([q, *(t for _, t in opts), key]).encode("utf-8"), digest_size=8).hexdigest()
