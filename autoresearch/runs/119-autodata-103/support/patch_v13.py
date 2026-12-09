"""119 v13: the three reviews' fixes plus new CORE-targeted layouts (the collaborator’s order 2026-10-29: the best probe for >=0.23 CORE at
1,800 s; AWS has green-lit the layouts). Every new switch is default-off. Usage: python3 patch_v13.py PATH"""
import re
import sys

p = sys.argv[1]
s = open(p).read()


def sub(old, new):
    global s
    assert s.count(old) == 1, f"anchor ({s.count(old)}): {old[:90]!r}"
    s = s.replace(old, new)


def replace_def(name, new_src):
    """Replace a whole top-level function (from 'def name(' to the next top-level statement)."""
    global s
    m = re.search(rf"^def {re.escape(name)}\(.*?(?=^\S)", s, re.S | re.M)
    assert m, name
    s = s[:m.start()] + new_src.rstrip("\n") + "\n\n\n" + s[m.end():]


# ---------------------------------------------------------------- switches and helpers
sub("LASTWORD_EVERY, LASTWORD_WORDS, LASTWORD_GAP = 3, 120, 20\n", '''LASTWORD_EVERY, LASTWORD_WORDS, LASTWORD_GAP = 3, 120, 20
# (119 v13, the collaborator’s order 2026-10-29 after three independent reviews; AWS has green-lit the layouts.)
# R119_CLEAN=1: the reviews' generic filters. Question lanes skip documents that look like dataset copies (DUMP), web
#   boilerplate (WEB), answers that are placeholders, option lines, other questions or restatements, "of the following"
#   questions without their options, and repeated questions; yes/no needs "Yes,"/"No." punctuation, a passage of at least
#   YESNO_MIN_PASSAGE characters and no Q/A labels in it; qa2 uses labelled pairs only and drops short answers that start with
#   a sentence word unless copied from its passage; exact answers are matched on word boundaries; multiple choice strips
#   "View Answer", drops figure/exhibit stems, fragments and lettered text inside options, and never rotates
#   "all/none/both ... of the above"-type options; lastword never targets a function word.
# R119_BRACKET_FULL=1: every joined bracket sequence also yields its full final run of closers as one cut, and sequences with
#   three or more bracket types one more cut (longer closing runs, deeper mixtures).
# R119_BVALID=1: bracket validity items: a joined balanced sequence under "Input:" then "Output: Valid", and the same sequence
#   with its final closers truncated or two adjacent closers of different types reordered, then "Output: Invalid"
#   (truncation and reordering of the text's own brackets), BRACKET_PER_DOC to a document in a hash-shuffled order.
# kind "entrec": entity recurrence: up to ENTREC_SENTS sentences of a kept document, then a later sentence in which a 1-4
#   word capitalised name that the shown context already contains is masked with ____ (under "Question:"), then that name
#   exactly as written (under "Answer:"): starting a copy of a span after "Answer:".
CLEAN = os.environ.get("R119_CLEAN", "0") == "1"
BRACKET_FULL = os.environ.get("R119_BRACKET_FULL", "0") == "1"
BVALID = os.environ.get("R119_BVALID", "0") == "1"
YESNO_MIN_PASSAGE = 150
ENTREC_EVERY, ENTREC_SENTS = 2, 6
_BVALID_POOL: list = []
_RECENT_Q: deque = deque(maxlen=200000)
_RECENT_Q_SET: set = set()
_WEB = re.compile(r"(?i)view answer|show answer|hide answer|answer & explanation|discuss in forum|report error|write your answer"
                  r"|quick answer|click here|read more|&nbsp|&amp;|https?://|www\\.")
_DUMP = re.compile(r"(?i)ground truth answers?|\\bSTUDY\\s+PLAY\\b|flashcards|\\bdataset\\b|\\bbenchmark\\b|\\bet al\\.")
_ANS_JUNK = re.compile(r"(?i)^(write your answer|quick answer|see (the )?answer|answer\\b|click|read more|\\(?[A-E]\\)?\\.?$)")
_LABEL_IN = re.compile(r"(^|\\s)(Question|Answer|Q|A)\\s*:\\s")
_OF_FOLLOWING = re.compile(r"(?i)\\b(of|from) the following\\b")
_OPTLINE = re.compile(r"\\s\\(?[B-E][.)]\\s")
_STARTWORD = re.compile(r"^(The|It|They|A|An|This|These|Those|He|She|We|You|I|Its|Their|There)\\b")
_MC_FIGURE = re.compile(r"(?i)\\b(exhibit|figure|fig\\.|diagram|graph|picture|image|shown|refer to the|following (code|output|excerpt"
                        r"|table|passage|data|graph)|match (list|the following|column)|statements? given above|assertion)\\b")
_MC_ALLOPT = re.compile(r"(?i)\\b(all|none|both|neither|any) of (the )?(above|these|those|them)\\b|\\b(both|either|neither|only) "
                        r"\\(?[A-E]\\)? (and|or|nor|&) \\(?[A-E]\\)?")
_ENT = re.compile(r"(?<=[a-z,;:] )((?:[A-Z][\\w'\\u2019-]*\\s){0,3}[A-Z][\\w'\\u2019-]+)")
_ENT_STOP = frozenset(("The", "This", "That", "These", "Those", "However", "But", "And", "When", "While", "There", "Then"))
_FUNC = frozenset("""a an the and or but if then than that this these those with from into onto upon about above below of off on in at
by for to as is are was were be been being have has had do does did not no yes so such its it their they them he she his her him
we our you your i me my which who whom whose what when where why how all any each some more most other because very just also
only can could will would shall should may might must""".split())


def _dump(doc: str) -> bool:
    return CLEAN and bool(_DUMP.search(doc[:20000]))


def _clean_qa(q: str, a: str, source: str = "") -> bool:
    """(119 v13) The reviews' answer filter for question lanes (True: keep)."""
    if not CLEAN:
        return True
    if _ANS_JUNK.search(a) or "?" in a or _LABEL_IN.search(a) or _WEB.search(q) or _WEB.search(a):
        return False
    if _OF_FOLLOWING.search(q) or (source and _OPTLINE.search(source)):
        return False
    qw, aw = q.lower().split()[:6], " ".join(a.lower().split()[:12])
    return not (len(qw) >= 4 and " ".join(qw) in aw)


def _exact_span(text: str, a: str):
    """(119 v13) The last whole-word, case-insensitive occurrence of a in text, with the text's own characters; or None."""
    found = None
    for m in re.finditer(r"(?<!\\w)" + re.escape(" ".join(a.split())) + r"(?!\\w)", text, re.I):
        found = m
    return text[found.start():found.end()] if found else None
''')

# ---------------------------------------------------------------- yes/no
replace_def("yesno_items", '''def yesno_items(doc: str) -> list:
    """(119) Natural yes/no pairs: the answer's own text as the passage, then the question, then the document's Yes/No.
    With R119_CLEAN: the reviews' stricter pattern and passage rules."""
    if "?" not in doc or ("Yes" not in doc and "No" not in doc) or _dump(doc):
        return []
    items = []
    for q, a, rest in (_YESNO_CLEAN if CLEAN else _YESNO).findall(doc):
        passage = _passage(rest)
        if CLEAN and (len(passage) < YESNO_MIN_PASSAGE or _LABEL_IN.search(passage) or _WEB.search(passage) or _WEB.search(q)):
            continue
        items.append(("yesno", f"{passage}\\nQuestion: {q}\\nAnswer: {a.lower() if YESNO_LOWER else a}"))
    return items''')
sub("_MC = re.compile(", '''_YESNO_CLEAN = re.compile(r"(?:^|\\n|[.!?]\\s)(?:Q[:.]\\s*|Question[:.]\\s*)?((?:Is|Are|Was|Were|Do|Does|Did|Can|Could|Will|Would"
                          r"|Should|Has|Have|Had|May|Must)\\b[^?\\n]{8,200}\\?)\\s*(?:\\n\\s*)?(?:A[:.]\\s*|Answer[:.]\\s*)?(Yes|No)[,.!]"
                          r"[ \\t]+([^\\n]{40,})")
_MC = re.compile(''')

# ---------------------------------------------------------------- multiple choice
sub('''    if "nswer" not in doc and "Ans" not in doc:
        return []
    items = []
    for m in _MC.finditer(doc):
        if MC_NO_NEGATED and _MC_NEGATED.search(m.group("q")):
            continue
        opts = [o.groups() for o in map(_MC_OPT.match, m.group("opts").splitlines()) if o]''',
    '''    if ("nswer" not in doc and "Ans" not in doc) or _dump(doc) or (MC_FORMS and "\\x00" in doc):
        return []
    items = []
    for m in _MC.finditer(doc):
        if MC_NO_NEGATED and _MC_NEGATED.search(m.group("q")):
            continue
        opts = [o.groups() for o in map(_MC_OPT.match, m.group("opts").splitlines()) if o]
        if CLEAN:   # (119 v13) strip "View Answer"; drop fragments, figure stems and lettered text inside options
            opts = [(k, re.sub(r"\\s*(?:View|Show|Hide) Answer\\s*$", "", v)) for k, v in opts]
            stem = _QLABEL.sub("", m.group("q").strip())
            if (len(stem) < 25 or not stem[:1].isupper() or _MC_FIGURE.search(stem)
                    or any(re.search(r"\\s[a-e][.)]\\s", v) or not v for _, v in opts)):
                continue''')
sub("            if MC_ROTATE and len(opts) >= 3:   # (119) one rotated, relabelled variant; the key follows its option",
    "            if MC_ROTATE and len(opts) >= 3 and not (CLEAN and any(_MC_ALLOPT.search(v) for _, v in opts)):   # (119) rotated variant")

# ---------------------------------------------------------------- short/extractive QA
replace_def("qa_items", '''def qa_items(doc: str) -> list:
    """(119) Natural wh-questions with a 1-5 word answer right after: extractive (passage, question, answer) when the answer
    occurs earlier in the text, else short (question, answer). R119_CLEAN: filters and whole-word exact spans."""
    if "?" not in doc or _dump(doc):
        return []
    items = []
    for m in _QA_SHORT.finditer(doc):
        q, a = m.group(1), m.group(2).strip()
        if QA_LABELLED and not re.search(r"(?:^|\\n)\\s*(?:Q|Question)\\s*[:.]|\\n\\s*(?:A|Answer)\\s*[:.]", m.group(0)):
            continue
        if not 1 <= len(a.split()) <= 5 or len(a) < 3 or ":" in a or "?" in a or not _clean_qa(q, a, m.group(0)):
            continue
        before = doc[:m.start()]
        if CLEAN:
            exact = _exact_span(before[-4 * TASKMIX_PASSAGE_CHARS:], a)
            at = before.rfind(exact) if exact else -1
            if exact and EXTQA_EXACT:
                a = exact
        else:
            at = before.lower().rfind(a.lower())
            if at >= 0 and EXTQA_EXACT:   # (119) the passage's own occurrence, with its case
                a = before[at:at + len(a)]
        if at >= 0:
            start = max(0, at - TASKMIX_PASSAGE_CHARS // 2)
            passage = before[start:start + TASKMIX_PASSAGE_CHARS].strip()
            if CLEAN:
                passage = " ".join(passage.split())
            items.append(("extqa", f"{passage}\\nQuestion: {_QLABEL.sub('', q)}\\nAnswer: {a}"))
        else:
            items.append(("shortqa", f"Question: {_QLABEL.sub('', q)}\\nAnswer: {a}"))
    return items''')

replace_def("qa2_items", '''def qa2_items(doc: str) -> list:
    """(119) Labelled and wh- question/answer pairs with the source's whole answer, with a passage only when the text before
    the question contains that answer. R119_CLEAN: labelled pairs only, the reviews' filters, whole-word exact spans, and
    short answers starting with a sentence word only when copied from the passage."""
    if "?" not in doc or _dump(doc):
        return []
    items, seen = [], set()
    for pattern in ((_QA2_LABELLED,) if CLEAN else (_QA2_LABELLED, _QA2_WH)):
        for m in pattern.finditer(doc):
            q, raw = m.group("q").strip(), m.group("a").strip()
            first = raw.split()[:1]   # (fix 2026-10-29: an answer of spaces only crashed the forked miner)
            if m.start() in seen or not first or first[0].strip(".,!;:").lower() in ("yes", "no"):   # left to the yes/no kind
                continue
            seen.add(m.start())
            a = _whole_answer(raw)
            if not a or len(a) < 2 or not _clean_qa(q, a, m.group(0)):
                continue
            before = doc[max(0, m.start() - QA2_EVIDENCE_CHARS):m.start()]
            flat = " ".join(before.split())
            if CLEAN:
                exact = _exact_span(flat, a)
                if exact is None and len(a.split()) <= 4 and _STARTWORD.search(a):
                    continue
                if exact is not None:
                    items.append(("qa2", f"{flat}\\nQuestion: {q}\\nAnswer: {exact if EXTQA_EXACT else a}"))
                else:
                    items.append(("qa2", f"Question: {q}\\nAnswer: {a}"))
                continue
            if " ".join(a.lower().split()) in " ".join(before.lower().split()):
                if EXTQA_EXACT:   # (119) the passage's own occurrence of the answer, with its case: practise starting a copy
                    at = flat.lower().rfind(" ".join(a.lower().split()))
                    a = flat[at:at + len(" ".join(a.split()))] if at >= 0 else a
                items.append(("qa2", f"{flat}\\nQuestion: {q}\\nAnswer: {a}"))
            else:
                items.append(("qa2", f"Question: {q}\\nAnswer: {a}"))
    return items''')

# ---------------------------------------------------------------- lastword: no function-word targets with CLEAN
sub('''        if not target.isalpha() or (len(target) < 4 and not target[:1].isupper()):
            continue''',
    '''        if not target.isalpha() or (len(target) < 4 and not target[:1].isupper()) or (CLEAN and target.lower() in _FUNC):
            continue''')

# ---------------------------------------------------------------- entity recurrence
sub('''def _new_kept_kinds(doc: str) -> list:''', '''def entrec_items(doc: str) -> list:
    """(119 v13) One entity-recurrence item of a kept document (one in ENTREC_EVERY, hash-selected)."""
    h = hashlib.blake2b(doc.encode("utf-8"), digest_size=2, person=b"119entrec").digest()
    if h[0] % ENTREC_EVERY or _dump(doc):
        return []
    sents = re.split(r"(?<=[.!?])\\s+", doc)
    if len(sents) < 3:
        return []
    first: dict = {}
    for j, sent in enumerate(sents):
        for m in _ENT.finditer(sent):
            e = m.group(1).strip()
            if len(e) < 4 or e in _ENT_STOP or e.split()[0] in _ENT_STOP:
                continue
            if e in first and first[e] < j and 40 <= len(sent) <= 300:
                ctx = " ".join(" ".join(sents[max(0, j - ENTREC_SENTS):j]).split())[-TASKMIX_PASSAGE_CHARS:]
                if _exact_span(ctx, e) is not None and e in ctx:
                    masked = sent[:m.start(1)] + "____" + sent[m.end(1):]
                    return [("entrec", f"{ctx}\\nQuestion: {' '.join(masked.split())}\\nAnswer: {e}")]
            first.setdefault(e, j)
    return []


def _new_kept_kinds(doc: str) -> list:''')
sub('''    items += lastword_items(doc) if "lastword" in TASKMIX_KINDS else []''',
    '''    items += lastword_items(doc) if "lastword" in TASKMIX_KINDS else []
    items += entrec_items(doc) if "entrec" in TASKMIX_KINDS else []''')

# ---------------------------------------------------------------- de-duplicate questions across kinds (CLEAN)
sub('''    for kind, text in items:
        base, _, letter = kind.partition(":")
        if base == "mc" and letter:''',
    '''    for kind, text in items:
        base, _, letter = kind.partition(":")
        if CLEAN and "\\nQuestion: " in text or (CLEAN and text.startswith("Question: ")):   # (119 v13) repeated questions
            qkey = text.split("Question: ", 1)[1].split("\\n", 1)[0].strip().lower()
            if qkey in _RECENT_Q_SET:
                _stat("dup_questions")
                continue
            if len(_RECENT_Q) == _RECENT_Q.maxlen:
                _RECENT_Q_SET.discard(_RECENT_Q[0])
            _RECENT_Q.append(qkey)
            _RECENT_Q_SET.add(qkey)
        if base == "mc" and letter:''')

# ---------------------------------------------------------------- mixed sessions: strict quotas, cap checked before forming
replace_def("_mixed_sessions", '''def _mixed_sessions(pools: dict) -> list:
    """(119) Mixed question sessions. Each session's slots are drawn by weight over all mixed kinds (yes/no slots 50/50 yes or
    no) and the session forms only when every drawn kind has an item waiting and the mixedqa cap leaves room, so the weights
    hold and scarce items are not spent on sessions the cap would discard."""
    st, out = _SESSION_STATE, []
    kinds = sorted(MIXED)
    while True:
        if st["mixed"] is None:
            rng = _session_rng("mixed")
            k = rng.randint(max(SESSION_MIN, 4), TASKMIX_PER_DOC)
            plan = []
            for _ in range(k):
                kind = rng.choices(kinds, [MIXED[x] for x in kinds])[0]
                plan.append("yesno:" + rng.choice(("yes", "no")) if kind == "yesno" else kind)
            st["mixed"] = (rng, plan)
        rng, plan = st["mixed"]
        need: dict = {}
        for kind in plan:
            need[kind] = need.get(kind, 0) + 1
        if any(len(pools.get("mixed:" + kind, ())) < n for kind, n in need.items()):
            break
        nxt = {kind: 0 for kind in need}
        group = []
        for kind in plan:
            group.append(pools["mixed:" + kind][nxt[kind]])
            nxt[kind] += 1
        doc = "\\n\\n".join(group)
        cap = LANE_CAPS.get("mixedqa")
        if cap is not None and st["chars"].get("mixedqa", 0) + len(doc) > cap * st["kept_chars"]:
            _stat("cap_wait:mixedqa")
            break
        for kind, n in need.items():
            for _ in range(n):
                pools["mixed:" + kind].popleft()
        st["mixed"] = None
        if _lane_ok("mixedqa", doc):
            out.append(doc)
    return out''')

# ---------------------------------------------------------------- brackets: full closing run, deeper cuts, validity items
replace_def("bracket_pairs", '''def bracket_pairs(spans: list) -> list:
    """(97) Labelled (prefix, closers) texts from consecutive spans, joined BRACKET_JOIN at a time, each cut at up to two
    points inside its final run of closers (the cut positions from a hash of the sequence: deterministic).
    (119 v13) R119_BRACKET_FULL adds the full final run as a cut, and one more cut for sequences with 3+ bracket types;
    R119_BVALID also pools Valid/Invalid items of each sequence."""
    out = []
    for i in range(0, len(spans), BRACKET_JOIN):
        seq = "".join(spans[i:i + BRACKET_JOIN])
        run = len(seq) - len(seq.rstrip("".join(BRACKET_CLOSE)))
        h = hashlib.blake2b(seq.encode(), digest_size=2).digest()
        cuts = {1 + h[0] % run, 1 + h[1] % run} if not BRACKET_FULL else {1 + h[0] % run, run}
        if BRACKET_FULL or BVALID:   # (119 v13) the new choices use their own hash, so the original cuts are unchanged
            h = h + hashlib.blake2b(seq.encode(), digest_size=2, person=b"119bracket13").digest()
        if BRACKET_FULL and len(set(seq) & set(BRACKET_OPEN)) >= 3:
            cuts.add(1 + h[2] % run)
        for j in sorted(cuts):
            if j < len(seq):
                out.append(f"{BRACKET_LABELS[0]} {' '.join(seq[:-j])}\\n{BRACKET_LABELS[1]} {' '.join(seq[-j:])}")
        if BVALID:
            _BVALID_POOL.append(f"Input: {' '.join(seq)}\\nOutput: Valid")
            bad = None
            if h[3] % 2 and run >= 2:   # reorder two adjacent closers of different types inside the final run
                k = len(seq) - 1 - h[2] % (run - 1)
                if seq[k - 1] != seq[k]:
                    bad = seq[:k - 1] + seq[k] + seq[k - 1] + seq[k + 1:]
            if bad is None:   # truncate the final run of closers
                bad = seq[:len(seq) - (1 + h[2] % run)]
            _BVALID_POOL.append(f"Input: {' '.join(bad)}\\nOutput: Invalid")
    return out''')
BV_DRAIN = '''                    while BVALID and len(_BVALID_POOL) >= BRACKET_PER_DOC:   # (119 v13) validity items, hash-shuffled
                        part = _BVALID_POOL[:BRACKET_PER_DOC]
                        del _BVALID_POOL[:BRACKET_PER_DOC]
                        random.Random(hashlib.blake2b("".join(part).encode(), digest_size=8).digest()).shuffle(part)
                        {target}
'''
sub('''                    while len(bracket_pool) >= BRACKET_PER_DOC:
                        doc = "\\n\\n".join(bracket_pool[:BRACKET_PER_DOC])
                        del bracket_pool[:BRACKET_PER_DOC]
                        docs = docs + [doc]''',
    BV_DRAIN.format(target='docs = docs + ["\\n\\n".join(part)]') + '''                    while len(bracket_pool) >= BRACKET_PER_DOC:
                        doc = "\\n\\n".join(bracket_pool[:BRACKET_PER_DOC])
                        del bracket_pool[:BRACKET_PER_DOC]
                        docs = docs + [doc]''')
sub('''                    while len(bracket_pool) >= BRACKET_PER_DOC:
                        doc = "\\n\\n".join(bracket_pool[:BRACKET_PER_DOC])
                        del bracket_pool[:BRACKET_PER_DOC]
                        layout.append(("bracket", doc, True))''',
    BV_DRAIN.format(target='layout.append(("bvalid", "\\n\\n".join(part), True))') + '''                    while len(bracket_pool) >= BRACKET_PER_DOC:
                        doc = "\\n\\n".join(bracket_pool[:BRACKET_PER_DOC])
                        del bracket_pool[:BRACKET_PER_DOC]
                        layout.append(("bracket", doc, True))''')

# ---------------------------------------------------------------- forked miner: exit fix (code review B1)
replace_def("_extra_miner", '''def _extra_miner(rank: int, world_size: int, out, parent: int) -> None:
    """(119) Forked child: mines the far-end documents in order and hands them over in blocks; exits with its parent.
    (v13) SIGTERM back to default and the queue's feeder never joined at exit, so a parent's exit cannot hang on it."""
    for fd in os.listdir("/proc/self/fd"):   # never hold the parent's Neuron device handles
        try:
            if os.readlink(f"/proc/self/fd/{fd}").startswith("/dev/neuron"):
                os.close(int(fd))
        except OSError:
            pass
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    out.cancel_join_thread()
    mined = map(_mine_extra, _extra_documents(rank, world_size))
    while True:
        block = [next(mined) for _ in range(_EXTRA_BLOCK)]
        while True:
            if os.getppid() != parent:
                os._exit(0)
            try:
                out.put(block, timeout=20)
                break
            except queue.Full:
                continue''')
replace_def("_mined_in_process", '''def _mined_in_process(rank: int, world_size: int):
    """(119) The far-end miner's per-document results, in order, from a forked child process. (v13) Polls in short waits and
    fails at once if the child has died, instead of waiting 900 s."""
    import multiprocessing as mp

    ctx = mp.get_context("fork")
    out = ctx.Queue(maxsize=_EXTRA_QUEUE)
    proc = ctx.Process(target=_extra_miner, args=(rank, world_size, out, os.getpid()), daemon=True)
    proc.start()
    while True:
        t0 = time.time()
        while True:
            try:
                block = out.get(timeout=5)
                break
            except queue.Empty:
                if not proc.is_alive():
                    raise RuntimeError(f"far-end miner died (exit code {proc.exitcode})") from None
                if time.time() - t0 > 900:
                    raise RuntimeError("far-end miner produced nothing for 900 s") from None
        _stat("miner_wait_s", time.time() - t0)
        yield from block''')

open(p, "w").write(s)
print("patched")
