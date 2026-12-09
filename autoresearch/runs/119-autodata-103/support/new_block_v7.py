# (119, the collaborator’s order 2026-10-28 ~18:30Z) Overnight layout extensions; every switch below is probes-only and off by default.
# Every character after the fixed labels is text of the permitted shards, masked, reordered, truncated or repeated; every
# answer is the document's own (an option's text or its key letter, a span, a yes/no word); no CORE content or wording.
# - R119_RELAID_EXTRA_PROC=1: the far-end reader's mining (bracket spans, task items) runs in a forked process per rank and
#   is consumed in strict document order, so the stream is the same as in-thread mining; it only moves the CPU work off the
#   training process's interpreter (the in-thread miner cost ~3% of step time).
# - R119_COPY_EXTRA=1: the copy kind also reads the far-end / dropped documents (the yes/no fraction).
# - kind "qa2": labelled question/answer pairs, same line or next line ("Q:"/"Question:" then "A:"/"Answer:"), and
#   wh-questions answered by the next line, with the source's own answer kept whole up to QA2_MAX_WORDS words (cut at its
#   last sentence end); a passage is put first only when the QA2_EVIDENCE_CHARS before the question contain the whole
#   answer. Yes/no answers are left to the yes/no kind. Reads kept and far-end documents.
# - kind "spanrec": span reconstruction from one kept document in SPANREC_EVERY: a 1-4, 5-12 or 13-32 word span is masked
#   with ____ inside up to SPANREC_BEFORE words before and SPANREC_AFTER after it (Input:), and the exact span follows
#   (Output:). Case and punctuation are kept; whitespace becomes single spaces, as in run 97's recall layout.
# - R119_SESSIONS=1: items of one kind are packed into sessions of SESSION_MIN..TASKMIX_PER_DOC items (hash-chosen) in a
#   hash-shuffled order; yes/no sessions take a balanced run of preceding answers and a final answer drawn 50/50, so the
#   last answer is independent of the preceding majority (surplus items of the commoner answer are dropped: a filter).
# - R119_MC_FORMS=1: each keyed multiple-choice item answers with its key letter or its option's text (hash-chosen), in
#   its original option order; items whose letter is already MC_LETTER_SLACK ahead of the rarest of A-D are skipped.
# - R119_LANE_CAPS="kind:fraction,...": a kind's emitted characters stay at most that fraction of the kept documents'.
# - R119_INTACT=1: re-laid documents (brackets, recall, repetition, task kinds) are tokenised apart and placed whole at the
#   start of a row, at most INTACT_BUDGET tokens of them per row; the row is filled with the ordinary stream, which keeps
#   its one-token overlap between rows. A multi-item document longer than the budget is split at item boundaries; an item
#   or a recall document longer than the budget is dropped (logged). Exposure (tokens per lane, rows, splits, drops, miner
#   waits) is printed on rank 0 every RELAID_LOG_EVERY rows.
RELAID_EXTRA_PROC = os.environ.get("R119_RELAID_EXTRA_PROC", "0") == "1"
COPY_EXTRA = os.environ.get("R119_COPY_EXTRA", "0") == "1"
SESSIONS = os.environ.get("R119_SESSIONS", "0") == "1"
SESSION_MIN = 2
MC_FORMS = os.environ.get("R119_MC_FORMS", "0") == "1"
MC_LETTER_SLACK = 2
LANE_CAPS = {kv.split(":")[0]: float(kv.split(":")[1]) for kv in os.environ.get("R119_LANE_CAPS", "").split(",") if kv}
INTACT = os.environ.get("R119_INTACT", "0") == "1"
INTACT_BUDGET = 768
RELAID_LOG_EVERY = 2000
SPANREC_EVERY = 4
SPANREC_BUCKETS = ((1, 4), (5, 12), (13, 32))
SPANREC_BEFORE, SPANREC_AFTER = 80, 40
QA2_MAX_WORDS = 60
QA2_EVIDENCE_CHARS = 800
_EXTRA_BLOCK, _EXTRA_QUEUE = 256, 64
_RELAID_STATS: dict = {}
_SESSION_STATE: dict = {"n": {}, "k": {}, "plan": None, "chars": {}, "kept_chars": 0, "letters": {}, "kinds": []}
_QA2_LABELLED = re.compile(r"(?m)^[ \t]*(?:Q|Question)[ \t]*[:.][ \t]*(?P<q>[^\n]{10,250}?\?)[ \t]*(?:\n[ \t]*)?"
                           r"(?:A|Answer)[ \t]*[:.][ \t]*(?P<a>[^\n]{1,800})")
_QA2_WH = re.compile(r"(?m)^[ \t]*(?P<q>(?:Who|What|When|Where|Which|Why|How)\b[^?\n]{10,250}\?)[ \t]*\n+[ \t]*"
                     r"(?P<a>[A-Z][^\n]{15,800})")


def _stat(key: str, n: float = 1) -> None:
    _RELAID_STATS[key] = _RELAID_STATS.get(key, 0) + n


def _whole_answer(text: str):
    """(119) The source's answer up to QA2_MAX_WORDS words, cut at its last sentence end; None if no clean end."""
    words = text.split()
    if len(words) <= QA2_MAX_WORDS and text.rstrip()[-1:] in ".!?":
        return " ".join(words)
    cut = " ".join(words[:QA2_MAX_WORDS])
    end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
    if end < 10:
        return " ".join(words) if len(words) <= QA2_MAX_WORDS else None
    return cut[:end + 1]


def qa2_items(doc: str) -> list:
    """(119) Labelled and wh- question/answer pairs with the source's whole answer, with a passage only when the text before
    the question contains that answer."""
    if "?" not in doc:
        return []
    items, seen = [], set()
    for pattern in (_QA2_LABELLED, _QA2_WH):
        for m in pattern.finditer(doc):
            q, raw = m.group("q").strip(), m.group("a").strip()
            if m.start() in seen or raw.split()[0].strip(".,!;:").lower() in ("yes", "no"):   # left to the yes/no kind
                continue
            seen.add(m.start())
            a = _whole_answer(raw)
            if not a or len(a) < 2:
                continue
            before = doc[max(0, m.start() - QA2_EVIDENCE_CHARS):m.start()]
            if " ".join(a.lower().split()) in " ".join(before.lower().split()):
                items.append(("qa2", f"{' '.join(before.split())}\nQuestion: {q}\nAnswer: {a}"))
            else:
                items.append(("qa2", f"Question: {q}\nAnswer: {a}"))
    return items


def spanrec_items(doc: str) -> list:
    """(119) One masked-span reconstruction item of a kept document (one in SPANREC_EVERY, hash-selected)."""
    h = hashlib.blake2b(doc.encode("utf-8"), digest_size=8, person=b"119spanrec").digest()
    if h[0] % SPANREC_EVERY:
        return []
    words = doc.split()
    lo, hi = SPANREC_BUCKETS[h[1] % len(SPANREC_BUCKETS)]
    n = lo + h[2] % (hi - lo + 1)
    if len(words) < n + 40:
        return []
    i = 20 + h[3] * (len(words) - n - 40) // 256
    before, after = words[max(0, i - SPANREC_BEFORE):i], words[i + n:i + n + SPANREC_AFTER]
    return [("spanrec", f"Input: {' '.join(before)} ____ {' '.join(after)}\nOutput: {' '.join(words[i:i + n])}")]


def _new_kept_kinds(doc: str) -> list:
    """(119) The overnight kinds of a kept document (none unless listed in R119_TASKMIX_KINDS)."""
    items = qa2_items(doc) if "qa2" in TASKMIX_KINDS else []
    return items + (spanrec_items(doc) if "spanrec" in TASKMIX_KINDS else [])


def _new_extra_kinds(doc: str) -> list:
    """(119) The overnight kinds of a far-end / dropped document in the yes/no fraction."""
    items = copy_items(doc) if COPY_EXTRA and "copy" in TASKMIX_KINDS else []
    return items + (qa2_items(doc) if "qa2" in TASKMIX_KINDS else [])


def _session_rng(base: str) -> random.Random:
    n = _SESSION_STATE["n"].get(base, 0)
    _SESSION_STATE["n"][base] = n + 1
    seed = hashlib.blake2b(f"{base}:{n}".encode(), digest_size=8, person=b"119session").digest()
    return random.Random(int.from_bytes(seed, "little"))


def _lane_ok(base: str, doc: str) -> bool:
    st = _SESSION_STATE
    cap = LANE_CAPS.get(base)
    if cap is not None and st["chars"].get(base, 0) + len(doc) > cap * st["kept_chars"]:
        _stat(f"capped_docs:{base}")
        return False
    st["chars"][base] = st["chars"].get(base, 0) + len(doc)
    st["kinds"].append(base)
    return True


def _mc_item(text: str, letter: str):
    """(119) A keyed item in one of its two response forms, or None when its letter is over-represented."""
    counts = _SESSION_STATE["letters"]
    if letter in "ABCD" and counts.get(letter, 0) - min(counts.get(x, 0) for x in "ABCD") >= MC_LETTER_SLACK:
        return None
    counts[letter] = counts.get(letter, 0) + 1
    body, option = text.split("\x00")
    letter_form = hashlib.blake2b(body.encode("utf-8"), digest_size=1, person=b"119mcform").digest()[0] % 2
    return f"{body}\nAnswer: {letter if letter_form else option}"


def _session_documents(items: list, pools: dict, kept_chars: int) -> list:
    """(119) Sessions of each kind (fixed size, or variable and shuffled with R119_SESSIONS), balanced yes/no sessions, the
    multiple-choice response forms and the lane caps."""
    st = _SESSION_STATE
    st["kept_chars"] += kept_chars
    for kind, text in items:
        base, _, letter = kind.partition(":")
        if base == "mc" and letter:
            text = _mc_item(text, letter)
            if text is None:
                continue
        if base == "yesno" and SESSIONS:
            label = "yes" if text.rsplit("\nAnswer: ", 1)[-1].strip().lower().startswith("yes") else "no"
            pools.setdefault("yesno:" + label, deque(maxlen=4096)).append(text)
            continue
        pools.setdefault(base, []).append(text)
    out = []
    for base in sorted(b for b in pools if not b.startswith("yesno:")):
        pool = pools[base]
        while True:
            if base not in st["k"]:   # the next session's generator and size, drawn once per session
                rng = _session_rng(base)
                st["k"][base] = (rng, rng.randint(SESSION_MIN, TASKMIX_PER_DOC) if SESSIONS else TASKMIX_PER_DOC)
            rng, k = st["k"][base]
            if len(pool) < k:
                break
            group = pool[:k]
            del pool[:k]
            del st["k"][base]
            if SESSIONS:
                rng.shuffle(group)
            doc = "\n\n".join(group)
            if _lane_ok(base, doc):
                out.append(doc)
    if SESSIONS:
        yes, no = pools.setdefault("yesno:yes", deque(maxlen=4096)), pools.setdefault("yesno:no", deque(maxlen=4096))
        while True:
            if st["plan"] is None:
                rng = _session_rng("yesno")
                k = rng.randint(SESSION_MIN, TASKMIX_PER_DOC)
                first = rng.choice(("yes", "no"))
                prev = [first if i % 2 == 0 else ("no" if first == "yes" else "yes") for i in range(k - 1)]
                rng.shuffle(prev)
                st["plan"] = prev + [rng.choice(("yes", "no"))]
            plan = st["plan"]
            if len(yes) < plan.count("yes") or len(no) < plan.count("no"):
                break
            st["plan"] = None
            doc = "\n\n".join((yes if label == "yes" else no).popleft() for label in plan)
            if _lane_ok("yesno", doc):
                out.append(doc)
    return out


def _mine_extra(doc: str):
    """(119) One far-end document's bracket spans and task items, as the in-thread miner computed them."""
    spans = bracket_spans(_BRACKET_CHARS.sub("", doc)) if SELECT_BRACKET_ALL else []
    return spans, (_dropped_taskmix(doc) if TASKMIX else [])


def _extra_miner(rank: int, world_size: int, out, parent: int) -> None:
    """(119) Forked child: mines the far-end documents in order and hands them over in blocks; exits with its parent."""
    for fd in os.listdir("/proc/self/fd"):   # never hold the parent's Neuron device handles
        try:
            if os.readlink(f"/proc/self/fd/{fd}").startswith("/dev/neuron"):
                os.close(int(fd))
        except OSError:
            pass
    signal.signal(signal.SIGINT, signal.SIG_IGN)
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
                continue


def _mined_in_process(rank: int, world_size: int):
    """(119) The far-end miner's per-document results, in order, from a forked child process."""
    import multiprocessing as mp

    ctx = mp.get_context("fork")
    out = ctx.Queue(maxsize=_EXTRA_QUEUE)
    ctx.Process(target=_extra_miner, args=(rank, world_size, out, os.getpid()), daemon=True).start()
    while True:
        t0 = time.time()
        try:
            block = out.get(timeout=900)
        except queue.Empty:
            raise RuntimeError("far-end miner produced nothing for 900 s") from None
        _stat("miner_wait_s", time.time() - t0)
        yield from block


def _fit_pieces(tokenizer, bos, lane: str, doc: str, ids: list, splittable: bool) -> list:
    """(119) A layout document as pieces of at most INTACT_BUDGET tokens, split only at item boundaries."""
    if len(ids) <= INTACT_BUDGET:
        return [ids]
    if not splittable:
        _stat(f"dropped_docs:{lane}")
        return []
    _stat(f"split_docs:{lane}")
    items = doc.split("\n\n")
    groups, cur, size = [], [], 1
    for item, n in zip(items, map(len, tokenizer.encode(items))):
        if n + 9 > INTACT_BUDGET:
            _stat(f"dropped_items:{lane}")
            continue
        if cur and size + n + 4 > INTACT_BUDGET - 8:
            groups.append(cur)
            cur, size = [], 1
        cur.append(item)
        size += n + 4
    if cur:
        groups.append(cur)
    pieces = []
    for piece in tokenizer.encode(["\n\n".join(g) for g in groups], prepend=bos):
        if len(piece) <= INTACT_BUDGET:
            pieces.append(piece)
        else:
            _stat(f"dropped_items:{lane}", 1)
    return pieces


def _intact_rows(batches, tokenizer, bos, batch_size, seq_len, tokenizer_threads, rank):
    """(119) The contiguous-stream packer with the re-laid documents kept whole at the start of rows (R119_INTACT=1).

    Ordinary documents (the kept documents and their delayed textbook and Q&A repeats) form the token stream exactly as in
    _stream_rows; re-laid documents wait in a queue and open the next rows, at most INTACT_BUDGET tokens per row; the row
    is filled from the stream, which keeps its one-token overlap between consecutive rows."""
    row_capacity = seq_len + 1
    epoch = 0
    stream: list = []
    heads: deque = deque()     # (lane, token ids) whole re-laid pieces waiting for a row start
    repeats: deque = deque()   # (release batch index, lane, documents)
    batch_index = rows = 0
    bracket_pool: list = []
    repeat_pool: list = []
    taskmix_pools: dict = {}
    while True:
        row_buffer = torch.empty((batch_size, row_capacity), dtype=torch.long)
        for row_idx in range(batch_size):
            head: list = []
            while heads and len(head) + len(heads[0][1]) <= INTACT_BUDGET:
                lane, ids = heads.popleft()
                head += ids
                _stat(f"tokens:{lane}", len(ids))
            need = row_capacity - len(head)
            while len(stream) < need:
                docs, epoch = next(batches)
                raw = docs
                docs, edu = _select_documents(docs)
                _SESSION_STATE["kinds"].clear()
                taskmix = taskmix_documents(docs, taskmix_pools) if TASKMIX else []
                kinds = list(_SESSION_STATE["kinds"]) if len(_SESSION_STATE["kinds"]) == len(taskmix) else ["task"] * len(taskmix)
                batch_index += 1
                layout = []   # (lane, document, splittable)
                if edu:
                    repeats.append((batch_index + SELECT_EDU_DELAY, "ordinary", edu))
                if BRACKETS:
                    spans = [sp for doc in raw for sp in bracket_spans(doc)]
                    if _DROPPED_SPANS:
                        spans += _DROPPED_SPANS
                        _DROPPED_SPANS.clear()
                    bracket_pool.extend(bracket_pairs(spans))
                    while len(bracket_pool) >= BRACKET_PER_DOC:
                        doc = "\n\n".join(bracket_pool[:BRACKET_PER_DOC])
                        del bracket_pool[:BRACKET_PER_DOC]
                        layout.append(("bracket", doc, True))
                        for r in range(1, BRACKET_REPEATS):
                            repeats.append((batch_index + r * BRACKET_DELAY, "bracket", [doc]))
                if QA_REPEAT:
                    qa = [d for d in docs if _QA_Q.search(d) and _QA_A.search(d)]
                    if qa:
                        repeats.append((batch_index + QA_DELAY, "ordinary", qa))
                repeats = deque(sorted(repeats, key=lambda item: item[0]))
                if RELAY:
                    layout += [("recall", d, False) for d in map(recall_document, docs) if d is not None]
                    repeat_pool.extend(it for it in map(repeat_item, docs) if it is not None)
                    while len(repeat_pool) >= REPEAT_PER_DOC:
                        layout.append(("repetition", "\n\n".join(repeat_pool[:REPEAT_PER_DOC]), True))
                        del repeat_pool[:REPEAT_PER_DOC]
                layout += [(k, d, True) for k, d in zip(kinds, taskmix)]
                ordinary = list(docs)
                while repeats and repeats[0][0] <= batch_index:
                    _, lane, ds = repeats.popleft()
                    if lane == "ordinary":
                        ordinary += ds
                    else:
                        layout += [(lane, d, True) for d in ds]
                if ordinary:
                    for tokens in tokenizer.encode(ordinary, prepend=bos, num_threads=tokenizer_threads):
                        stream.extend(tokens)
                if layout:
                    for (lane, doc, splittable), ids in zip(layout, tokenizer.encode([d for _, d, _ in layout], prepend=bos,
                                                                                     num_threads=tokenizer_threads)):
                        heads.extend((lane, piece) for piece in _fit_pieces(tokenizer, bos, lane, doc, ids, splittable))
            row_buffer[row_idx] = torch.tensor(head + stream[:need], dtype=torch.long)
            _stat("tokens:ordinary", need - 1)
            del stream[:need - 1]
            rows += 1
            if rank == 0 and rows % RELAID_LOG_EVERY == 0:
                total = sum(v for k, v in _RELAID_STATS.items() if k.startswith("tokens:"))
                shares = ", ".join(f"{k[7:]} {v / total * 100:.2f}%" for k, v in sorted(_RELAID_STATS.items())
                                   if k.startswith("tokens:"))
                other = ", ".join(f"{k} {v:.0f}" for k, v in sorted(_RELAID_STATS.items()) if not k.startswith("tokens:"))
                print(f"relaid exposure rows {rows}: {shares} | queue {len(heads)} | {other}", flush=True)
        inputs = row_buffer[:, :-1].to(dtype=torch.int32).contiguous()
        yield (inputs, row_buffer[:, 1:].to(dtype=torch.int32).contiguous(), epoch,
               (_compact_ids(inputs), _ngram_compact_ids(inputs)))
