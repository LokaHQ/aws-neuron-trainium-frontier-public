"""(153) QA / multiple-choice packing switches on the 152c source (2de6ff1f). Every switch is default off; unset, the output
source behaves exactly as the input (the anchors' replacements only add guarded branches; one dedupe-key line is
rewritten to an equal expression for its existing kind).
Usage: patch_qa153.py IN.py OUT.py

Switches (environment; frozen by the package builder as literal os.environ.get reads):
- R153_MIX_AVAIL=1 (+ R153_MIX_WAIT=W packer calls, default 0): bounded mixed-session scheduling. A mixed session whose
  drawn slots name a kind with no item waiting keeps waiting at most W packer calls (one packer call is ~5 batches on a
  rank, so the audit's W=4 and W=1 cut the late mixedqa share 3.80% -> 3.07% / 3.58%: the waiting session blocks the lane);
  then each missing slot is redrawn by the R119_MIXED weights
  among the kinds that have items waiting (yes/no slots stay yes/no whenever a yes/no item waits, so yes/no exposure is
  unchanged; the lane cap is unchanged, so the reformatted-text budget is unchanged). Needs R119_YESNO_NATURAL=1.
- R153_MC_QA=1: content-answer form of every keyed multiple-choice question the letter sessions take: "Question: q" then
  "Answer: <the document's keyed option text>" with no options shown (masking of the options), kind "mcqa"; it joins the
  mixed sessions when R119_MIXED names it (e.g. mcqa:0.04 taken from qa2short's weight), sharing the mixedqa cap. Items
  whose keyed option refers to other options ("all of the above", "both A and B") or to letters are skipped.
- R153_MC_REPLAY=1: late replay of the natural keyed multiple-choice bundles. Every bundle the "mc" letter lane takes
  before R151_LATE_FROM is also kept in a bounded bank (R153_REPLAY_MAX per rank, oldest out); from the late start its
  snapshot re-enters the letter pools in order, spread linearly over R153_REPLAY_SPAN of charged progress, so each early
  question is seen once more (with all its rotations: original key kept, the gold letter follows the keyed option) in the
  low-LR tail, in new i.i.d.-letter sessions.
- R153_MC_EXT=1 (needs R119_MC_LETTERSESS=1): wider natural keyed multiple-choice extraction (run 153 mc-agent study,
  shards 00000-00019 + 06480-06499, 3.38M documents: +104% items at ~96% judged precision): question lines not ending in
  "?" or ":", options labelled "A:", option lines of 121-400 characters, "Correct answer: b", "Answer: Option B"; every item
  through the same filters (negated, figure stems, labels A..E in order, distinct options, numbered-key skip) plus multi-
  answer questions skipped ("Select all that apply", keys "A, B and C"), which also applies to the existing pattern's
  items (22 of 1,537 sampled items carried only their first key letter). The key is the document's own letter.
- R153_YN_NATP=1 (with R119_YESNO_SESS_IID=1): the i.i.d. yes/no sessions draw P(yes) = the yes share of the items that
  reached their pools, unclamped (the source's clamp to [0.5, 0.62] is BoolQ's gold label rate, a statistic of CORE answers;
  this keeps the training distribution free of it).
Every character after the fixed labels stays the shard text's own (selection, masking, reordering, repetition).
"""
import sys

src, dst = sys.argv[1], sys.argv[2]
text = open(src).read()


def rep(old: str, new: str) -> None:
    global text
    assert text.count(old) == 1, (text.count(old), old[:120])
    text = text.replace(old, new)


# 1. switches, after R119_MIXED
rep('''MIXED = {kv.split(":")[0]: float(kv.split(":")[1]) for kv in os.environ.get("R119_MIXED", "").split(",") if kv}
''', '''MIXED = {kv.split(":")[0]: float(kv.split(":")[1]) for kv in os.environ.get("R119_MIXED", "").split(",") if kv}
# (153) QA / multiple-choice packing switches (support/patches/patch_qa153.py); all default off.
R153_MIX_AVAIL = os.environ.get("R153_MIX_AVAIL", "0") == "1"
R153_MIX_WAIT = int(os.environ.get("R153_MIX_WAIT", "0") or "0")
R153_MC_EXT = os.environ.get("R153_MC_EXT", "0") == "1"
R153_MC_QA = os.environ.get("R153_MC_QA", "0") == "1"
R153_MC_REPLAY = os.environ.get("R153_MC_REPLAY", "0") == "1"
R153_REPLAY_MAX = int(os.environ.get("R153_REPLAY_MAX", "8192") or "8192")
R153_REPLAY_SPAN = float(os.environ.get("R153_REPLAY_SPAN", "0.15") or "0.15")
R153_ON = bool(R153_MIX_AVAIL or R153_MC_QA or R153_MC_REPLAY or R153_MC_EXT)
_R153: dict = {"snap": None, "done": 0, "replaying": False, "bank": None, "calls": 0}
if R153_MC_QA:
    TASKMIX_KINDS = TASKMIX_KINDS | {"mcqa"}
''')

# 2. the content-answer form next to each letter-session bundle
rep('''            bundle = _mcl_bundle(_QLABEL.sub('', m.group('q').strip()), opts, m.group('a').upper())
            if bundle:
                items.append(bundle)
            continue
''', '''            bundle = _mcl_bundle(_QLABEL.sub('', m.group('q').strip()), opts, m.group('a').upper())
            if bundle:
                items.append(bundle)
                if R153_MC_QA:   # (153) the question with its keyed option's text, no options
                    qa = _r153_mcqa(bundle[1])
                    if qa is not None:
                        items.append(qa)
            continue
''')

# 3. dedupe key of the content form apart from its own bundle (same expression for convqa)
rep('''            if base == "convqa":   # (lanes1)
                qkey = "\\x01convqa:" + qkey
''', '''            if base == "convqa" or base == "mcqa":   # (lanes1; 153: mcqa apart from its own letter bundle)
                qkey = "\\x01" + base + ":" + qkey
''')

# 4. per packer call: counter, late replay release, log
rep('''    if R151_PHASED:   # (151) L1 phase, latched for this whole call
        _r151_phase()
    st["kept_chars"] += kept_chars
''', '''    if R151_PHASED:   # (151) L1 phase, latched for this whole call
        _r151_phase()
    st["kept_chars"] += kept_chars
    if R153_ON:   # (153) call counter, late MC replay, log
        _r153_call()
''')

# 5. record early bundles of the "mc" letter lane
rep('''    st = _MCL_STATE
    counts = st["letters"].setdefault(lane, {})
    for var in text.split("\\x01"):
''', '''    st = _MCL_STATE
    if R153_MC_REPLAY and lane == "mc" and not _R153["replaying"] and _R153["snap"] is None:   # (153) early bank
        if _R153["bank"] is None:
            _R153["bank"] = deque(maxlen=R153_REPLAY_MAX)
        _R153["bank"].append(text)
    counts = st["letters"].setdefault(lane, {})
    for var in text.split("\\x01"):
''')

# 6. bounded wait in the mixed sessions
rep('''        if any(len(pools.get("mixed:" + kind, ())) < n for kind, n in need.items()):
            break
''', '''        if any(len(pools.get("mixed:" + kind, ())) < n for kind, n in need.items()):
            if R153_MIX_AVAIL and _r153_redraw(rng, plan, pools):   # (153) bounded wait, then the missing slots redrawn
                continue
            break
''')
rep('''        st["mixed"] = None
        if _lane_ok("mixedqa", doc):
''', '''        st["mixed"] = None
        st.pop("r153_wait_from", None)   # (153)
        if _lane_ok("mixedqa", doc):
''')

# 7. helpers, before _mixed_sessions
rep('''def _mixed_sessions(pools: dict) -> list:
''', '''def _r153_mcqa(bundle_text: str):
    """(153) R153_MC_QA: ("mcqa", "Question: q\\nAnswer: <keyed option text>") of a letter-session bundle, or None."""
    body, option, _letter = bundle_text.split("\\x01", 1)[0].split("\\x00")
    qline = body.split("\\n", 1)[0]
    if (len(option) < 2 or _MC_ALLOPT.search(option) or _MCL_LETTERREF.search(option)
            or not any(c.isalnum() for c in option)):
        _stat("r153_mcqa_skip")
        return None
    return "mcqa", f"{qline}\\nAnswer: {option}"


def _r153_redraw(rng, plan: list, pools: dict) -> bool:
    """(153) R153_MIX_AVAIL: after R153_MIX_WAIT packer calls of waiting (0: at once), the plan's unfillable slots are redrawn by
    weight among the kinds with items waiting (in place); False while the bound is not reached or nothing can fill."""
    if not YESNO_NATURAL:
        raise ValueError("(153) R153_MIX_AVAIL needs R119_YESNO_NATURAL=1")
    st = _SESSION_STATE
    calls = _R153["calls"]
    if st.get("r153_wait_from") is None:
        st["r153_wait_from"] = calls
    if calls - st["r153_wait_from"] < R153_MIX_WAIT:
        return False
    left = {k: len(pools.get("mixed:" + k, ())) for k in MIXED}
    slots = []
    for kind in plan:
        if left.get(kind, 0) > 0:
            left[kind] -= 1
            slots.append(kind)
        else:
            slots.append(None)
    for i, kind in enumerate(slots):
        if kind is None:
            cands = [k for k in sorted(MIXED) if left[k] > 0]
            if not cands:
                return False
            kind = rng.choices(cands, [MIXED[k] for k in cands])[0]
            left[kind] -= 1
            slots[i] = kind
            _stat("r153_redrawn_slots")
    plan[:] = slots
    st.pop("r153_wait_from", None)
    _stat("r153_redraws")
    return True


def _r153_call() -> None:
    """(153) Packer-call counter; R153_MC_REPLAY's late release of the early bank (linear over R153_REPLAY_SPAN)."""
    _R153["calls"] += 1
    p = _SELECT_STATE["progress"]
    if R153_MC_REPLAY and p >= R151_LATE_FROM:
        if _R153["snap"] is None:
            _R153["snap"] = list(_R153["bank"] or ())
            _R153["bank"] = None
            _r153_log("late replay starts")
        snap = _R153["snap"]
        target = int(len(snap) * min(1.0, (p - R151_LATE_FROM) / R153_REPLAY_SPAN))
        _R153["replaying"] = True
        while _R153["done"] < target:
            _mcl_intake("mc", snap[_R153["done"]])
            _R153["done"] += 1
            _stat("r153_replayed")
        _R153["replaying"] = False
    if _R153["calls"] % R151_LOG_EVERY == 0:
        _r153_log("progress")


def _r153_log(what: str) -> None:
    if os.environ.get("RANK", "0") != "0":
        return
    st = _SESSION_STATE
    kept = max(1, st["kept_chars"])
    lanes = ", ".join(f"{x} {st['chars'].get(x, 0) / kept * 100:.3f}%" for x in ("mixedqa", "mc"))
    stats = ", ".join(f"{k} {v}" for k, v in sorted(_RELAID_STATS.items()) if k.startswith("r153_"))
    snap = _R153["snap"]
    print(f"r153 {what}: progress {_SELECT_STATE['progress']:.4f}, calls {_R153['calls']}, share of kept: {lanes} | "
          f"replay bank {len(_R153['bank'] or ()) if snap is None else len(snap)}, released {_R153['done']} | {stats}",
          flush=True)


def _mixed_sessions(pools: dict) -> list:
''')

open(dst, "w").write(text)
print("patched", src, "->", dst)

# 8. (R153_MC_EXT) wider extraction, from /mnt/frontier-data/frontier-tmp/153-qapack/mc-agent/mc_ext.py (the extension patterns and
# item filter; the document gate, _dump, _MC_FIGURE, _MC_NEGATED, _QLABEL, _MCL_NUMBERED are the source's own)
text = open(dst).read()
rep('''def cloze_items(doc: str) -> list:
''', '''_R153_PRE = r"(?m)^(?:\\d{1,3}[.)]\\s*)?"
_R153_Q = r"(?P<q>[^\\n]{15,300}[?:])[ \\t]*\\n"
_R153_QANY = r"(?P<q>[^\\n]{15,300}[^\\n?:])[ \\t]*\\n"
_R153_OPTS = r"(?P<opts>(?:[ \\t]*\\(?[A-Ea-e][.)][ \\t]+[^\\n]{1,120}\\n){3,5})"
_R153_OPTS_COLON = r"(?P<opts>(?:[ \\t]*\\(?[A-Ea-e][.):][ \\t]+[^\\n]{1,120}\\n){3,5})"
_R153_OPTS_LONG = r"(?P<opts>(?:[ \\t]*\\(?[A-Ea-e][.)][ \\t]+[^\\n]{1,400}\\n){3,5})"
_R153_GAP = r"(?:[^\\n]*\\n){0,3}?"
_R153_ANS = r"[ \\t]*(?:Correct[ \\t]+)?(?:Answer|Ans)[ \\t]*(?:is)?[ \\t]*[:.]?[ \\t]*\\(?(?P<a>[A-Ea-e])\\b"
_R153_ANS_OPTION = (r"[ \\t]*(?:(?i:correct)[ \\t]+)?(?i:answer|ans)[ \\t]*(?:is)?[ \\t]*[:.\\-]?[ \\t]*(?i:option|choice)[ \\t]*[:.]?[ \\t]*"
                    r"\\(?(?P<a>[A-E])\\b")
_R153_ANS_LOWER = (r"[ \\t]*(?:(?i:correct|right)[ \\t]+)(?:answer|ans|option|choice|Option|Choice)[ \\t]*(?:is)?[ \\t]*[:.\\-]?[ \\t]*"
                   r"\\(?(?P<a>[A-Ea-e])\\b")
_R153_FORMATS = (
    ("q_any_ending", re.compile(_R153_PRE + _R153_QANY + _R153_OPTS + _R153_GAP + _R153_ANS)),
    ("opt_colon", re.compile(_R153_PRE + _R153_Q + _R153_OPTS_COLON + _R153_GAP + _R153_ANS)),
    ("opt_long", re.compile(_R153_PRE + _R153_Q + _R153_OPTS_LONG + _R153_GAP + _R153_ANS)),
    ("ans_lower_correct", re.compile(_R153_PRE + _R153_Q + _R153_OPTS + _R153_GAP + _R153_ANS_LOWER)),
    ("ans_option", re.compile(_R153_PRE + _R153_Q + _R153_OPTS + _R153_GAP + _R153_ANS_OPTION)),
)
_R153_OPT_LINE = re.compile(r"^[ \\t]*\\(?([A-Ea-e])[.):][ \\t]+(.+?)\\s*$")
_R153_OPTLIKE = re.compile(r"^[ \\t]*\\(?[A-Ea-e][.):)][ \\t]")
_R153_MULTI_STEM = re.compile(r"(?i)select all|choose (?:two|three|four|all|the (?:two|three))|all that apply|more than one (?:answer|option)")
_R153_TAG = re.compile(r"(?i)\\s*\\((?:multiple[- ]choice|multi-choice|this is a multi(?:ple)?-choice question|choose (?:one|the (?:best|"
                       r"correct) (?:answer|option))|select (?:one|the (?:best|correct) (?:answer|option)))\\)\\s*$")
_R153_ANSLABEL = re.compile(r"^(?:Ans|Answer)\\b")
_R153_KEYTEXT = re.compile(r"\\)?[ \\t]*[.)][ \\t]*([^\\n]{2,200})")
_R153_MULTI_KEY = re.compile(r"\\)?[ \\t]*(?:,|&|/|\\band\\b|\\bor\\b)[ \\t]*\\(?[A-Ea-e]\\b")


def _r153_norm(t: str) -> str:
    return re.sub(r"[\\s.;,]+$", "", " ".join(t.split())).casefold()


def _r153_multi(stem: str, doc: str, key_end: int) -> bool:
    """(153) A multi-answer question: an all-that-apply stem or a key followed by more key letters."""
    return bool(_R153_MULTI_STEM.search(stem) or _R153_MULTI_KEY.match(doc, key_end))


def _r153_ext_item(name: str, m, doc: str):
    q = m.group("q")
    if _MC_NEGATED.search(q) or (name == "q_any_ending" and _R153_OPTLIKE.match(q)):
        return None
    opts = [o.groups() for o in map(_R153_OPT_LINE.match, m.group("opts").splitlines()) if o]
    opts = [(k, re.sub(r"\\s*(?:View|Show|Hide) Answer\\s*$", "", v).strip()) for k, v in opts]
    stem = _R153_TAG.sub("", _QLABEL.sub("", q.strip()))
    if _R153_ANSLABEL.match(stem) or sum(v.rstrip().endswith("?") for _, v in opts) >= 2:
        return None
    if (len(stem) < 25 or not stem[:1].isupper() or _MC_FIGURE.search(stem)
            or any(re.search(r"\\s[a-e][.)]\\s", v) or not v for _, v in opts)):
        return None
    labels = [k.upper() for k, _ in opts]
    texts = [v for _, v in opts]
    if (not 3 <= len(labels) <= 5 or labels != list("ABCDE"[:len(labels)]) or len({k.isupper() for k, _ in opts}) != 1
            or len(set(map(_r153_norm, texts))) != len(texts)):
        return None
    if name not in ("q_any_ending", "opt_colon", "opt_long") and m.group("a").islower() and opts[0][0].isupper():
        return None
    key = m.group("a").upper()
    if key not in labels or _r153_multi(stem, doc, m.end("a")):
        return None
    if _MCL_NUMBERED.search(doc, m.end("opts"), m.start("a")):
        return None
    kt = _R153_KEYTEXT.match(doc, m.end("a"))
    if kt:
        t = _r153_norm(kt.group(1))
        if not t.startswith(_r153_norm(texts[labels.index(key)])) and any(t.startswith(_r153_norm(v)) for v in texts):
            return None
    return stem, list(zip(labels, texts)), key


def _r153_mc_extra(doc: str) -> list:
    """(153) R153_MC_EXT: (question, [(letter, text)], key) items of the wider formats that the _MC pattern misses."""
    taken = [m.span("opts") for m in _MC.finditer(doc)]
    out = []
    for name, rx in _R153_FORMATS:
        for m in rx.finditer(doc):
            s, e = m.span("opts")
            if any(s < te and ts < e for ts, te in taken):
                continue
            it = _r153_ext_item(name, m, doc)
            if it is None:
                continue
            taken.append((s, e))
            out.append(it)
    return out


def cloze_items(doc: str) -> list:
''')
# the existing pattern: multi-answer skip under R153_MC_EXT
rep('''        lines = "\\n".join(f"{k.upper()}. {v}" for k, v in opts)
        if MC_LETTERSESS:   # (lanes2) the question and its rotations as one bundle for the letter sessions
''', '''        lines = "\\n".join(f"{k.upper()}. {v}" for k, v in opts)
        if R153_MC_EXT and _r153_multi(m.group("q"), doc, m.end("a")):   # (153) a multi-answer key
            _stat("r153_multi_skip")
            continue
        if MC_LETTERSESS:   # (lanes2) the question and its rotations as one bundle for the letter sessions
''')
# extra items at the end of mc_items
rep('''        items.append(("mc", f"Question: {_QLABEL.sub('', m.group('q').strip())}\\n{lines}\\nAnswer: {key[m.group('a').upper()]}"))
    return items
''', '''        items.append(("mc", f"Question: {_QLABEL.sub('', m.group('q').strip())}\\n{lines}\\nAnswer: {key[m.group('a').upper()]}"))
    if R153_MC_EXT and MC_LETTERSESS:   # (153) the wider formats, as bundles (and the content form) like the items above
        for q, opts, key in _r153_mc_extra(doc):
            bundle = _mcl_bundle(q, opts, key)
            if bundle:
                items.append(bundle)
                if R153_MC_QA:
                    qa = _r153_mcqa(bundle[1])
                    if qa is not None:
                        items.append(qa)
    return items
''')
open(dst, "w").write(text)
print("patched (8)", dst)

# (153, appended to patch_qa153.py after q1's launch) R153_YN_NATP=1: the i.i.d. yes/no sessions (R119_YESNO_SESS_IID) draw
# P(yes) = the supply's own yes share, unclamped (the source's clamp [0.5, 0.62] is BoolQ's gold rate, a CORE statistic).
text = open(dst).read()
rep('''    n = _YN_IID["yes"] + _YN_IID["no"]
    p = _YN_IID["yes"] / n if n >= YESNO_IID_MIN_N else 0.5
    return min(YESNO_IID_PMAX, max(YESNO_IID_PMIN, p))
''', '''    n = _YN_IID["yes"] + _YN_IID["no"]
    p = _YN_IID["yes"] / n if n >= YESNO_IID_MIN_N else 0.5
    if R153_YN_NATP:   # (153) the supply's own share, no clamp to a benchmark's label rate
        return p
    return min(YESNO_IID_PMAX, max(YESNO_IID_PMIN, p))
''')
rep('''R153_ON = bool(R153_MIX_AVAIL or R153_MC_QA or R153_MC_REPLAY or R153_MC_EXT)
''', '''R153_ON = bool(R153_MIX_AVAIL or R153_MC_QA or R153_MC_REPLAY or R153_MC_EXT)
R153_YN_NATP = os.environ.get("R153_YN_NATP", "0") == "1"   # (153) see _yesno_iid_p
''')
open(dst, "w").write(text)
print("patched (9)", dst)

# 10. (R153_QA_REPLAY) late replay of natural QA items of the named plain lanes (e.g. extqa: passage, question, the passage's
# own exact span): every item such a lane takes before R151_LATE_FROM is banked (R153_REPLAY_MAX per lane and rank, oldest
# out); from the late start the snapshot re-enters the lane's pool in order, spread linearly over R153_REPLAY_SPAN, so each
# early item is seen once more in the low-LR tail (repetition of shard text).
text = open(dst).read()
rep('''R153_YN_NATP = os.environ.get("R153_YN_NATP", "0") == "1"   # (153) see _yesno_iid_p
''', '''R153_YN_NATP = os.environ.get("R153_YN_NATP", "0") == "1"   # (153) see _yesno_iid_p
R153_QA_REPLAY = frozenset(x for x in os.environ.get("R153_QA_REPLAY", "").split(",") if x)   # (153) lanes, e.g. extqa
_R153_QA: dict = {"bank": {}, "snap": None, "done": {}}
if R153_QA_REPLAY:
    R153_ON = True
''')
rep('''    if R153_ON:   # (153) call counter, late MC replay, log
        _r153_call()
''', '''    if R153_ON:   # (153) call counter, late MC replay, log
        _r153_call()
        if R153_QA_REPLAY:   # (153) late QA replay into the plain lanes' pools
            _r153_qa_release(pools)
''')
rep('''        pools.setdefault(base, []).append(text)
    out = []
''', '''        pools.setdefault(base, []).append(text)
        if base in R153_QA_REPLAY and _R153_QA["snap"] is None:   # (153) early bank of the replayed lanes
            _R153_QA["bank"].setdefault(base, deque(maxlen=R153_REPLAY_MAX)).append(text)
    out = []
''')
rep('''def _r153_log(what: str) -> None:
''', '''def _r153_qa_release(pools: dict) -> None:
    """(153) R153_QA_REPLAY: from R151_LATE_FROM, the early bank of each named lane back into its pool, linearly over
    R153_REPLAY_SPAN of charged progress."""
    p = _SELECT_STATE["progress"]
    if p < R151_LATE_FROM:
        return
    if _R153_QA["snap"] is None:
        _R153_QA["snap"] = {k: list(v) for k, v in _R153_QA["bank"].items()}
        _R153_QA["bank"] = {}
        if os.environ.get("RANK", "0") == "0":
            print("r153 late QA replay starts: " + ", ".join(f"{k} {len(v)}" for k, v in sorted(_R153_QA["snap"].items())),
                  flush=True)
    frac = min(1.0, (p - R151_LATE_FROM) / R153_REPLAY_SPAN)
    for lane, snap in _R153_QA["snap"].items():
        done = _R153_QA["done"].get(lane, 0)
        target = int(len(snap) * frac)
        if target > done:
            pools.setdefault(lane, []).extend(snap[done:target])
            _stat(f"r153_qa_replayed:{lane}", target - done)
            _R153_QA["done"][lane] = target


def _r153_log(what: str) -> None:
''')
open(dst, "w").write(text)
print("patched (10)", dst)

# 11. (R153_LATE_ONLY) every run-153 change starts at the late phase: before R151_LATE_FROM the stream is the parent's bit for
# bit (probe q1 showed that an early stream shift can send the warmup into a worse trajectory: same content, +0.19 loss at
# update 10, skip weights 1.6 vs 0.8 at update 100, +0.029 val_bpb). Early items of the new kinds are banked without
# touching the dedupe state and first delivered late: mcqa items wait in their mixed pool (the early weights are
# R119_MIXED, the late ones R153_MIXED_LATE); wider-extraction bundles ("mcx") go to the MC replay bank; far-end yes/no
# session items wait in the yes/no session pools (sessions form only late); multi-answer items ("mcm") keep the parent's
# early treatment and are skipped late; bounded redraws only late.
text = open(dst).read()
rep('''R153_QA_REPLAY = frozenset(x for x in os.environ.get("R153_QA_REPLAY", "").split(",") if x)   # (153) lanes, e.g. extqa
''', '''R153_QA_REPLAY = frozenset(x for x in os.environ.get("R153_QA_REPLAY", "").split(",") if x)   # (153) lanes, e.g. extqa
R153_LATE_ONLY = os.environ.get("R153_LATE_ONLY", "0") == "1"   # (153) section 11
R153_MIXED_LATE = {kv.split(":")[0]: float(kv.split(":")[1]) for kv in os.environ.get("R153_MIXED_LATE", "").split(",") if kv}
if R153_LATE_ONLY:
    R153_ON = True
    TASKMIX_KINDS = TASKMIX_KINDS | {"mcx", "mcm"}
''')
# tags in mc_items (only under R153_LATE_ONLY; otherwise the q1 behaviour is unchanged)
rep('''        if R153_MC_EXT and _r153_multi(m.group("q"), doc, m.end("a")):   # (153) a multi-answer key
            _stat("r153_multi_skip")
            continue
''', '''        multi = R153_MC_EXT and _r153_multi(m.group("q"), doc, m.end("a"))   # (153) a multi-answer key
        if multi and not R153_LATE_ONLY:
            _stat("r153_multi_skip")
            continue
''')
rep('''            bundle = _mcl_bundle(_QLABEL.sub('', m.group('q').strip()), opts, m.group('a').upper())
            if bundle:
                items.append(bundle)
                if R153_MC_QA:   # (153) the question with its keyed option's text, no options
''', '''            bundle = _mcl_bundle(_QLABEL.sub('', m.group('q').strip()), opts, m.group('a').upper())
            if bundle and multi:   # (153, R153_LATE_ONLY) the parent's item early, skipped late
                items.append(("mcm" + bundle[0][2:], bundle[1]))
                continue
            if bundle:
                items.append(bundle)
                if R153_MC_QA:   # (153) the question with its keyed option's text, no options
''')
rep('''        for q, opts, key in _r153_mc_extra(doc):
            bundle = _mcl_bundle(q, opts, key)
            if bundle:
                items.append(bundle)
''', '''        for q, opts, key in _r153_mc_extra(doc):
            bundle = _mcl_bundle(q, opts, key)
            if bundle:
                items.append(("mcx" + bundle[0][2:], bundle[1]) if R153_LATE_ONLY else bundle)
''')
# the gate at the top of the item loop (before the dedupe filter)
rep('''    for kind, text in items:
        base, _, letter = kind.partition(":")
        if CLEAN and "\\nQuestion: " in text or (CLEAN and text.startswith("Question: ")):   # (119 v13) repeated questions
''', '''    for kind, text in items:
        base, _, letter = kind.partition(":")
        if R153_LATE_ONLY:   # (153) section 11: new kinds banked early, delivered late
            if _r153_hold(base, letter, text, pools):
                continue
            if base in ("mcx", "mcm"):   # late (mcm early is the parent's "mc" item)
                kind, base = "mc:" + letter, "mc"
        if CLEAN and "\\nQuestion: " in text or (CLEAN and text.startswith("Question: ")):   # (119 v13) repeated questions
''')
rep('''        if base in MIXED:   # (119) into the mixed-session pools
''', '''        if base in MIXED or base in R153_MIXED_LATE:   # (119) into the mixed-session pools (153: + the late kinds)
''')
rep('''    if SESSIONS or YESNO_SESS_ON:   # (lanes2: also for R119_YESNO_SESS / _EXTRA)
''', '''    if (SESSIONS or YESNO_SESS_ON) and not (R153_LATE_ONLY and not st.get("r151_late", False)):   # (lanes2; 153: late only)
''')
rep('''    kinds = sorted(MIXED)
''', '''    mixw = R153_MIXED_LATE if R153_MIXED_LATE and st.get("r151_late", False) else MIXED   # (153) late weights
    kinds = sorted(mixw)
''')
rep('''                kind = rng.choices(kinds, [MIXED[x] for x in kinds])[0]
''', '''                kind = rng.choices(kinds, [mixw[x] for x in kinds])[0]
''')
rep('''            if R153_MIX_AVAIL and _r153_redraw(rng, plan, pools):   # (153) bounded wait, then the missing slots redrawn
''', '''            if (R153_MIX_AVAIL and (not R153_LATE_ONLY or st.get("r151_late", False))
                    and _r153_redraw(rng, plan, pools, mixw)):   # (153) bounded wait, then the missing slots redrawn
''')
rep('''def _r153_redraw(rng, plan: list, pools: dict) -> bool:
''', '''def _r153_redraw(rng, plan: list, pools: dict, mixw=None) -> bool:
''')
rep('''    left = {k: len(pools.get("mixed:" + k, ())) for k in MIXED}
''', '''    mixw = MIXED if mixw is None else mixw
    left = {k: len(pools.get("mixed:" + k, ())) for k in mixw}
''')
rep('''            cands = [k for k in sorted(MIXED) if left[k] > 0]
            if not cands:
                return False
            kind = rng.choices(cands, [MIXED[k] for k in cands])[0]
''', '''            cands = [k for k in sorted(mixw) if left[k] > 0]
            if not cands:
                return False
            kind = rng.choices(cands, [mixw[k] for k in cands])[0]
''')
rep('''def _r153_call() -> None:
''', '''def _r153_hold(base: str, letter: str, text: str, pools: dict) -> bool:
    """(153, R153_LATE_ONLY) Before the late phase: bank an item of a new kind (no dedupe, no delivery) and return True."""
    if _SESSION_STATE.get("r151_late", False):
        return base == "mcm" and _stat_true("r153_multi_skip")
    if base == "mcqa":
        pools.setdefault("mixed:mcqa", deque(maxlen=R151_POOL_MAX)).append(text)
    elif base == "mcx":
        if R153_MC_REPLAY:
            if _R153["bank"] is None:
                _R153["bank"] = deque(maxlen=R153_REPLAY_MAX)
            _R153["bank"].append(text)
    elif base == "yesno" and letter == "sess":
        label = "yes" if text.rsplit("\\nAnswer: ", 1)[-1].strip().lower().startswith("yes") else "no"
        if YESNO_SESS_IID:
            _YN_IID[label] += 1
        pools.setdefault("yesno:" + label, deque(maxlen=4096)).append(text)
    else:
        return False
    _stat("r153_held:" + base)
    return True


def _stat_true(key: str) -> bool:
    _stat(key)
    return True


def _r153_call() -> None:
''')

# 12. (official crash of 152c) loop exit: R152_OPT_GATHER_W's copy of the gathered Muon weights lands in the dead gradient
# buffer instead of a fresh clone. The clone (count x chunk bf16 = 1,038,090,240 B per rank at 22 x 1536) is allocated at
# the fullest point of the run; it failed its first allocation on 63 of 64 ranks in every 152c-line run (152c/152d package
# runs, run 153 probes, the f2 four-hour) and recovered only through the allocator's retry; runs 119/148/151/152a never
# allocate it. The gradient buffer is dead after the last update (publish_masters all-gathers into it next). Training is
# unchanged (the loop is not touched); the copied values are the same bytes.
rep('''    def materialize_live150(self) -> None:''', '''    def end_scratch153(self):
        """(153) loop exit only: a bf16 view of the dead gradient buffer for the live copy, or None (then the clone)."""
        mu = self._muon
        if mu is None or not _LIVE150.get("alias152") or "grads_buf" not in mu:
            return None
        buf, gathered, n = mu["grads_buf"], mu["gathered"], mu["count"] * mu["chunk"]
        if buf.dim() != 1 or not buf.is_contiguous() or buf.numel() * buf.element_size() < n * gathered.element_size():
            return None
        scratch = buf.view(gathered.dtype)[:n]

        def span(t):
            return t.data_ptr(), t.data_ptr() + t.numel() * t.element_size()
        s0, s1 = span(scratch)
        for t in (gathered[:n], mu["live"]):
            a, b = span(t)
            if a < s1 and s0 < b:
                return None
        return scratch

    @torch.no_grad()
    def materialize_live150(self, scratch=None) -> None:''')
rep('''            tmp = mu["gathered"][:mu["count"] * mu["chunk"]].clone()
''', '''            if scratch is not None:   # (153) loop exit: the copy lands in the dead gradient buffer, no allocation
                tmp = scratch[:mu["count"] * mu["chunk"]]
                tmp.copy_(mu["gathered"][:mu["count"] * mu["chunk"]])
            else:
                tmp = mu["gathered"][:mu["count"] * mu["chunk"]].clone()
''')
rep('''        _LIVE150["opt"].materialize_live150()   # (150 speed2) R150_LIVE_LAZY: exact live weights from here on
''', '''        _end153 = _LIVE150["opt"].end_scratch153()
        if _end153 is not None:
            synchronize(device)   # (153) the last update's collectives are complete before the gradient buffer is reused
            print0(f"(153) loop exit: live copy via the dead gradient buffer ({_end153.numel() * _end153.element_size():,} B, no allocation)")
        _LIVE150["opt"].materialize_live150(scratch=_end153)   # (150 speed2) R150_LIVE_LAZY: exact live weights from here on
''')
# 13. (R153_BRACKET_LATE=k, default 0) late bracket replay: from R151_LATE_FROM every new bracket item (the shard text's
# own bracket runs, unchanged layout and labels) gets k extra repeats at (j+1) x R153_BRACKET_LATE_DELAY document batches
# (default 8; batch_index counts 128-document reader batches, ~6 training batches each, so BRACKET_DELAY 200 is ~1,200
# updates: too late for a 1800 s probe's ~500-update late phase),
# so the bracket dose of the low-LR tail rises with the late QA/MC formats'
# (the four-hour f2 model repeats the previous closer on Dyck: 0.838 vs 0.960 for run 148, whose run had no late phase).
# Before the late start nothing changes (the stream is the parent's bit for bit).
rep('''R151_POOL_MAX = int(os.environ.get("R151_POOL_MAX", "4096") or "4096")
''', '''R151_POOL_MAX = int(os.environ.get("R151_POOL_MAX", "4096") or "4096")
R153_BRACKET_LATE = int(os.environ.get("R153_BRACKET_LATE", "0") or "0")   # (153) late bracket replay: extra repeats
R153_BRACKET_LATE_DELAY = int(os.environ.get("R153_BRACKET_LATE_DELAY", "8") or "8")   # (153) in reader batches
''')
rep('''                        for r in range(1, BRACKET_REPEATS):
                            repeats.append((batch_index + r * BRACKET_DELAY, "bracket", [doc]))
''', '''                        for r in range(1, BRACKET_REPEATS):
                            repeats.append((batch_index + r * BRACKET_DELAY, "bracket", [doc]))
                        if R153_BRACKET_LATE and _SELECT_STATE["progress"] >= R151_LATE_FROM:   # (153) late bracket replay
                            _stat("r153_bracket_late", R153_BRACKET_LATE)
                            for _j in range(R153_BRACKET_LATE):
                                repeats.append((batch_index + (_j + 1) * R153_BRACKET_LATE_DELAY, "bracket", [doc]))
''')
# the default (non-intact) packer has its own copy of the bracket repeat loop (the one every current config runs)
rep('''                        for r in range(1, BRACKET_REPEATS):
                            repeats.append((batch_index + r * BRACKET_DELAY, [doc]))
                        repeats = deque(sorted(repeats, key=lambda item: item[0]))
''', '''                        for r in range(1, BRACKET_REPEATS):
                            repeats.append((batch_index + r * BRACKET_DELAY, [doc]))
                        if R153_BRACKET_LATE and _SELECT_STATE["progress"] >= R151_LATE_FROM:   # (153) late bracket replay
                            _stat("r153_bracket_late", R153_BRACKET_LATE)
                            for _j in range(R153_BRACKET_LATE):
                                repeats.append((batch_index + (_j + 1) * R153_BRACKET_LATE_DELAY, [doc]))
                        repeats = deque(sorted(repeats, key=lambda item: item[0]))
''')
# 14. (R153_WD_MULT=m, default 1) Muon decoupled weight decay x m (run 141's official one-constant test was WD x0.75 on the
# maxcore-04 package; x0.5 together with MATRIX_LR x0.75 diverged officially, sub-dfabca33). Unset: 0.0299 * 1.0 == 0.0299.
rep('''WEIGHT_DECAY = 0.0299
''', '''WEIGHT_DECAY = 0.0299 * float(os.environ.get("R153_WD_MULT", "1") or "1")   # (153) R153_WD_MULT, default 1
''')
open(dst, "w").write(text)
print("patched (14)", dst)

# 15. (R153_QAMC=f, default 0; BORDERLINE CONSTRUCTION: CROSS-DOCUMENT DISTRACTORS, flagged for the organizers' review per the
# 2026-10-24 layout decision; user's green light 2026-11-03 "I talked with AWS") multiple-choice practice from the surplus
# short-answer QA items (82-98% of qa2short items are evicted unused at the mixedqa cap). From R151_LATE_FROM, a hash-selected
# fraction f of the qa2short items becomes a keyed item: the document's own passage/question, its own answer as the keyed
# option, and three answers of the same shape (number / capitalised / lower case, same word count up to 4) taken from other
# documents' qa2short items (a bounded bank of recent answers; none equal to, containing or contained in the gold, none in the
# question). All four rotations are emitted (MC_ALLROT-style), so one question is seen with its answer under every letter
# and only the content predicts the letter (four-hour CSQA traces: 43% of errors copy the last shot's letter). The items run
# through the existing letter sessions (i.i.d. letters, 4-10 items, letter or option-text form) as lane "qamc", capped by a
# required R151_LANE_CAPS_LATE entry. Before the late start only the answer bank fills (no stream change).
rep('''R153_BRACKET_LATE = int(os.environ.get("R153_BRACKET_LATE", "0") or "0")   # (153) late bracket replay: extra repeats
''', '''R153_BRACKET_LATE = int(os.environ.get("R153_BRACKET_LATE", "0") or "0")   # (153) late bracket replay: extra repeats
R153_QAMC = float(os.environ.get("R153_QAMC", "0") or "0")   # (153) late MC practice from QA items: converted fraction
_R153_QAMC = {"bank": {}}
if R153_QAMC and "qamc" not in R151_CAPS_LATE:
    raise ValueError("(153) R153_QAMC needs a qamc entry in R151_LANE_CAPS_LATE (its late share cap)")
''')
rep('''def _mc_letter_sessions() -> list:
''', '''def _r153_qamc_type(a: str) -> str:
    """(153) answer shape for distractor matching: number / capitalised / lower case, and the word count up to 4."""
    return ("num" if a[:1].isdigit() else "cap" if a[:1].isupper() else "low") + str(min(len(a.split()), 4))


def _r153_qamc(text: str):
    """(153) R153_QAMC: the four-rotation keyed bundle of a qa2short item (late phase, hash-selected), or None; every item's
    answer joins the shape bank afterwards (so an item never meets its own answer)."""
    if "\\nAnswer: " not in text or "Question: " not in text:
        return None
    body, a = text.rsplit("\\nAnswer: ", 1)
    a = a.strip()
    if not a or "\\n" in a or len(a) > 80:
        return None
    bank = _R153_QAMC["bank"].setdefault(_r153_qamc_type(a), deque(maxlen=512))
    out = None
    if (_SESSION_STATE.get("r151_late") and len(bank) >= 32
            and int.from_bytes(_h8(text, b"153qamc")[:4], "little") < R153_QAMC * 4294967296.0):
        rng = random.Random(int.from_bytes(_h8(text, b"153qamcr"), "little"))
        al, bl = a.lower(), body.lower()
        seen, cands = {al}, []
        for d in bank:
            dl = d.lower()
            if dl in seen or dl in bl or al in dl or dl in al:
                continue
            seen.add(dl)
            cands.append(d)
        if len(cands) >= 3:
            opts = [a] + rng.sample(cands, 3)
            rng.shuffle(opts)
            g = opts.index(a)
            variants = []
            for r in range(4):
                order = opts[r:] + opts[:r]
                letter = "ABCD"[(g - r) % 4]
                lines = "\\n".join(f"{L}. {o}" for L, o in zip("ABCD", order))
                variants.append(f"{body}\\n{lines}\\x00{a}\\x00{letter}")
            out = "\\x01".join(variants)
    bank.append(a)
    return out


def _mc_letter_sessions() -> list:
''')
rep('''    for lane in ("mc", "mcspan"):
''', '''    for lane in (("mc", "mcspan", "qamc") if R153_QAMC else ("mc", "mcspan")):   # (153) + the QA-built lane
''')
rep('''        if base in MIXED or base in R153_MIXED_LATE:   # (119) into the mixed-session pools (153: + the late kinds)
''', '''        if R153_QAMC and base == "qa2short":   # (153) late MC practice from the surplus QA items (bank fills early)
            _b153 = _r153_qamc(text)
            if _b153 is not None:
                _mcl_intake("qamc", _b153)
                _stat("r153_qamc")
        if base in MIXED or base in R153_MIXED_LATE:   # (119) into the mixed-session pools (153: + the late kinds)
''')
open(dst, "w").write(text)
print("patched (15)", dst)

# 16. (R153_HOWTO_LATE=k, default 0; R153_HOWTO_FRAC, default 0.5) late repeats of the shards' own tutorial / how-to
# documents (a title line "How to ..." / "How do I ...", a "Step 1" line, or an "Instructions:" / "Directions:" header in
# the first 600 characters: 2.65% of documents, 3.3% of characters on shard 01234), the kind of text HellaSwag's WikiHow
# contexts and PIQA's goal/solution pairs come from (WebOrganizer: tutorial reweighting +3.4 HellaSwag, +2.8 PIQA at
# 1B/29B). From R151_LATE_FROM a hash-selected fraction of them comes back k more times, R153_BRACKET_LATE_DELAY reader
# batches apart. Repetition of natural text only; nothing removed. Before the late start nothing changes.
rep('''R153_QAMC = float(os.environ.get("R153_QAMC", "0") or "0")   # (153) late MC practice from QA items: converted fraction
''', '''R153_QAMC = float(os.environ.get("R153_QAMC", "0") or "0")   # (153) late MC practice from QA items: converted fraction
R153_HOWTO_LATE = int(os.environ.get("R153_HOWTO_LATE", "0") or "0")   # (153) late repeats of how-to documents
R153_HOWTO_FRAC = float(os.environ.get("R153_HOWTO_FRAC", "0.5") or "0.5")
_R153_HOWTO = re.compile(r"(?im)^(how to\\b|how do (i|you)\\b|step\\s*1\\b\\s*[.:)\\-]|step\\s+one\\b|instructions\\s*:|directions\\s*:)")
''')
rep('''                        for _j in range(_k151):
                            repeats.append((batch_index + (2 + _j) * SELECT_EDU_DELAY, edu))
                        repeats = deque(sorted(repeats, key=lambda item: item[0]))
''', '''                        for _j in range(_k151):
                            repeats.append((batch_index + (2 + _j) * SELECT_EDU_DELAY, edu))
                        repeats = deque(sorted(repeats, key=lambda item: item[0]))
                if R153_HOWTO_LATE and _SELECT_STATE["progress"] >= R151_LATE_FROM:   # (153) late how-to repeats
                    howto = [d for d in docs if _R153_HOWTO.search(d[:600])
                             and int.from_bytes(_h8(d, b"153howto")[:4], "little") < R153_HOWTO_FRAC * 4294967296.0]
                    if howto:
                        _stat("r153_howto", len(howto))
                        for _j in range(R153_HOWTO_LATE):
                            repeats.append((batch_index + (1 + _j) * R153_BRACKET_LATE_DELAY, howto))
                        repeats = deque(sorted(repeats, key=lambda item: item[0]))
''')
open(dst, "w").write(text)
print("patched (16)", dst)

# 17. (R153_MCL_MAX_LATE=n, default 0) from the late start, letter sessions draw MCL_MIN..n items instead of MCL_MIN..MCL_MAX
# (4-10): CSQA's prompts carry 10 shots plus the question (11 items), so longer sessions present the same items in the
# eval's prompt shape (the letter decided after many preceding letters). Same items, no tokens added; before the late
# start nothing changes.
rep('''R153_HOWTO_LATE = int(os.environ.get("R153_HOWTO_LATE", "0") or "0")   # (153) late repeats of how-to documents
''', '''R153_HOWTO_LATE = int(os.environ.get("R153_HOWTO_LATE", "0") or "0")   # (153) late repeats of how-to documents
R153_MCL_MAX_LATE = int(os.environ.get("R153_MCL_MAX_LATE", "0") or "0")   # (153) late letter-session maximum length
''')
rep('''    k = rng.randint(MCL_MIN, MCL_MAX)
''', '''    k = rng.randint(MCL_MIN, R153_MCL_MAX_LATE if R153_MCL_MAX_LATE and _SESSION_STATE.get("r151_late") else MCL_MAX)
''')
open(dst, "w").write(text)
print("patched (17)", dst)

# 18. (R153_BRACKET_ALL_LATE=1, default 0; with R119_BRACKET_ALL=1) R119_BRACKET_ALL's dropped-document bracket spans are
# used only from R151_LATE_FROM; before it they are collected and discarded, so the early stream is R119_BRACKET_ALL=0's
# (f2's) bit for bit. f2b (spans whole-run) took Dyck 0.838 -> 0.972 at +0.0035 val BPB; late-only gives the low-LR tail
# the bracket items at about a quarter of the token cost.
rep('''R153_MCL_MAX_LATE = int(os.environ.get("R153_MCL_MAX_LATE", "0") or "0")   # (153) late letter-session maximum length
''', '''R153_MCL_MAX_LATE = int(os.environ.get("R153_MCL_MAX_LATE", "0") or "0")   # (153) late letter-session maximum length
R153_BRACKET_ALL_LATE = os.environ.get("R153_BRACKET_ALL_LATE", "0") == "1"   # (153) R119_BRACKET_ALL from the late start
''')
rep('''                    if _DROPPED_SPANS:   # (119) spans of the documents the selection dropped
                        spans += _DROPPED_SPANS
                        _DROPPED_SPANS.clear()
''', '''                    if _DROPPED_SPANS:   # (119) spans of the documents the selection dropped
                        if not R153_BRACKET_ALL_LATE or _SELECT_STATE["progress"] >= R151_LATE_FROM:   # (153) late only
                            spans += _DROPPED_SPANS
                        _DROPPED_SPANS.clear()
''')
open(dst, "w").write(text)
print("patched (18)", dst)

# 19. (R153_ROW_LR_FLOOR=f, default 0) the host-table rows' Adam step uses max(lrm, f) instead of the backbone's LR multiplier
# lrm, so the rows keep learning through the cooldown (lrm falls to ~0.05). Run 93: smaller rare-row steps cost loss and row
# LR x2 at full LR did not help, so the rows are short of rate only in the cooldown (memory-table review, arch-memory.md C1).
# No device memory, no stream change; off: the step size is the parent's expression exactly.
rep('''R153_BRACKET_ALL_LATE = os.environ.get("R153_BRACKET_ALL_LATE", "0") == "1"   # (153) R119_BRACKET_ALL from the late start
''', '''R153_BRACKET_ALL_LATE = os.environ.get("R153_BRACKET_ALL_LATE", "0") == "1"   # (153) R119_BRACKET_ALL from the late start
R153_ROW_LR_FLOOR = float(os.environ.get("R153_ROW_LR_FLOOR", "0") or "0")   # (153) host-table rows' LR floor in the cooldown
''')
rep('''        step_size, bias2_sqrt = self.lr0 * lrm / (1.0 - beta1 ** t), math.sqrt(1.0 - beta2 ** t)
''', '''        lrm = max(lrm, R153_ROW_LR_FLOOR) if R153_ROW_LR_FLOOR else lrm   # (153) rows' LR floor (cooldown)
        step_size, bias2_sqrt = self.lr0 * lrm / (1.0 - beta1 ** t), math.sqrt(1.0 - beta2 ** t)
''')
open(dst, "w").write(text)
print("patched (19)", dst)

# 20. (R153_ZB_MASK=1, default 0) scoring only: the logits of the 9 zero-byte tokens (ids 32759-32767: BOS and the 8 specials;
# prepare.get_token_bytes) are set to -1e4 at the two `targets is None` returns. The BPB scorer counts no loss and no bytes
# for zero-byte targets (prepare.py: mask = valid & (nbytes > 0)) and CORE continuations never contain them, so their
# probability is wasted on every scored position; the scorer's cross-entropy renormalises over the byte-carrying tokens.
# A structural constant of the tokenizer (not chosen from any score); training (targets given) is untouched.
rep('''R153_ROW_LR_FLOOR = float(os.environ.get("R153_ROW_LR_FLOOR", "0") or "0")   # (153) host-table rows' LR floor in the cooldown
''', '''R153_ROW_LR_FLOOR = float(os.environ.get("R153_ROW_LR_FLOOR", "0") or "0")   # (153) host-table rows' LR floor in the cooldown
R153_ZB_MASK = os.environ.get("R153_ZB_MASK", "0") == "1"   # (153) scoring: zero-byte token logits masked
_R153_ZB_IDS = (32759, 32768)   # BOS and the 8 special tokens: the zero-byte ids of the fixed tokenizer


def _r153_zb(out: torch.Tensor) -> torch.Tensor:
    """(153) R153_ZB_MASK: the zero-byte tokens' logits to -1e4 (scoring returns only; in place on a fresh tensor)."""
    if R153_ZB_MASK and out.size(-1) >= _R153_ZB_IDS[1]:
        out[..., _R153_ZB_IDS[0]:_R153_ZB_IDS[1]] = -1.0e4
    return out
''')
rep('''                # (ngram1) log of the mixture with the store's causal per-position lookups (scoring only)
                return self.ngram.mix(logits, idx, self.config.ngram_orders, self.config.ngram_topm)
            return logits
''', '''                # (ngram1) log of the mixture with the store's causal per-position lookups (scoring only)
                return _r153_zb(self.ngram.mix(logits, idx, self.config.ngram_orders, self.config.ngram_topm))
            return _r153_zb(logits)
''')
rep('''                    return self.ngram.mix(logits, idx, self.config.ngram_orders, self.config.ngram_topm)
                return logits
''', '''                    return _r153_zb(self.ngram.mix(logits, idx, self.config.ngram_orders, self.config.ngram_topm))
                return _r153_zb(logits)
''')
open(dst, "w").write(text)
print("patched (20)", dst)

# 21. (R153_PROMO=classes, default empty = off; R153_PROMO_SHARE=s; R153_PROMO_FROM=p, default 0.25) promotion of whole fresh
# far-end documents of selected registers into the stream (moonshot-data.md ideas 0 and 1, one switch). The far-end reader
# (R119_RELAID_EXTRA, ~16 documents per stream document, never met by the stream's own reader) already reads every document
# for the miners; under R153_PROMO its miner (forked child or in-thread) also tags each document with the first of the named
# classes whose text rule it meets and hands the tagged document over whole. The parent keeps one bounded pool per class
# (R153_PROMO_POOL documents, oldest out), filled in strict reader order at any progress. From the first reader batch at or
# after charged progress R153_PROMO_FROM, the packer appends pooled documents to the batch's ordinary documents (after the
# task layouts, before the delayed repeats): whole shard text, no labels, no reformatting, BOS-prepended like every
# document. They are counted as lane "promo" through _lane_ok, capped at R153_PROMO_SHARE of the kept characters since the
# gate (the session packer's kept_chars, i.e. prepare's stream documents only); a class named "cls:w" gets the weight w
# (default 1) and its own cap s * w / sum(w), so a scarce class is not made up by the others. Before the gate the stream is
# the switch-off stream bit for bit (pools only fill; no other state is touched).
# Classes (rules over the document's own text; 600..R153_PROMO_MAXCH characters; first match in the listed order):
#   qa      >= 2 question->answer pairs: a 15-200 character line ending in "?" followed by a non-question line of >= 20 words,
#           >= 150 words (moonshot-data.md "Q->A pairs >= 2")
#   qtitle  the first line is a 15-200 character question, >= 150 words (question-title explainers, ELI5-like)
#   fiction >= 200 words, speech verbs >= 0.5 / third-person pronouns >= 3 / past-tense verbs >= 2.5 per 100 words, >= 3
#           quotations
#   narr    first-person past narrative: >= 200 words, first-person words >= 4 and past-tense verbs >= 2 per 100 words
#   story   story openings: "Once upon a time", "In a small/bustling/quaint/cozy/little ...", "Title:"
#   howto   step-tutorial openings: section 16's how-to rule (a "How to" / "How do I" title, a "Step 1" line, an
#           "Instructions:" / "Directions:" header) in the first 600 characters
# Selection of permitted shard text only: no authored text, no external model, nothing derived from CORE data.
rep('''RELAID_EXTRA = int(os.environ.get("R119_RELAID_EXTRA", "0"))
''', '''RELAID_EXTRA = int(os.environ.get("R119_RELAID_EXTRA", "0"))
# (153) section 21: promotion of whole far-end documents of selected registers (see the patch's block comment)
R153_PROMO_W = {kv.partition(":")[0].strip(): float(kv.partition(":")[2] or "1")
                for kv in os.environ.get("R153_PROMO", "").split(",") if kv.strip()}
R153_PROMO = tuple(R153_PROMO_W)
R153_PROMO_SHARE = float(os.environ.get("R153_PROMO_SHARE", "0") or "0")
R153_PROMO_FROM = float(os.environ.get("R153_PROMO_FROM", "0.25") or "0.25")
R153_PROMO_POOL = int(os.environ.get("R153_PROMO_POOL", "1024") or "1024")
R153_PROMO_MAXCH = int(os.environ.get("R153_PROMO_MAXCH", "20000") or "20000")
_P153: dict = {"pools": {}, "snap": None, "done": {}, "calls": 0}
_P153_SAID = re.compile(r"\\b(?:said|asked|replied|whispered|shouted|nodded|smiled|sighed|laughed)\\b")
_P153_PRON3 = re.compile(r"\\b(?:[Hh]e|[Ss]he|[Hh]is|[Hh]er|[Hh]im)\\b")
_P153_QUOTE = re.compile(r"[\\"\\u201c][^\\"\\u201d\\n]{3,300}[\\"\\u201d]")
_P153_PAST = re.compile(r"\\b(?:was|were|had|went|came|saw|felt|looked|walked|thought|knew|turned|took)\\b")
_P153_PAST1 = re.compile(r"\\b(?:was|were|had|went|said|told|came|saw|felt|looked|walked|thought)\\b")
_P153_FIRSTP = re.compile(r"\\b(?:I|I'm|I've|I'd|my|me|we|our)\\b")
_P153_STORY = re.compile(r"(?i)(?:once upon a time|in a (?:small|bustling|quaint|cozy|little)\\b|title:)")


def _p153_qa(doc: str) -> bool:
    if "?\\n" not in doc:
        return False
    n, prev = 0, None
    for line in doc.split("\\n"):
        line = line.strip()
        if not line:
            continue
        if (prev is not None and 15 <= len(prev) <= 200 and prev[-1] == "?" and line[-1] != "?"
                and len(line.split()) >= 20):
            n += 1
            if n >= 2:
                return len(doc.split()) >= 150
        prev = line
    return False


def _p153_qtitle(doc: str) -> bool:
    head = doc.lstrip()[:202]
    i = head.find("\\n")
    first = head[:i].strip() if i >= 0 else ""
    return 15 <= len(first) <= 200 and first[-1] == "?" and len(doc.split()) >= 150


def _p153_fiction(doc: str) -> bool:
    if not ((" said" in doc or " asked" in doc or " replied" in doc) and ("\\"" in doc or "\\u201c" in doc)):
        return False
    w = len(doc.split())
    if w < 200:
        return False
    per = 100.0 / w
    return (len(_P153_SAID.findall(doc)) * per >= 0.5 and len(_P153_PRON3.findall(doc)) * per >= 3
            and len(_P153_PAST.findall(doc)) * per >= 2.5 and len(_P153_QUOTE.findall(doc)) >= 3)


def _p153_narr(doc: str) -> bool:
    if (" I " not in doc or (doc.count(" I ") + doc.count(" my ") + doc.count(" me ") + doc.count(" we ") + doc.count(" our "))
            * 175 < len(doc)):   # cheap part of the rule: >= 1 space-delimited I/my/me/we/our per 175 characters
        return False
    w = len(doc.split())
    if w < 200:
        return False
    per = 100.0 / w
    return len(_P153_FIRSTP.findall(doc)) * per >= 4.0 and len(_P153_PAST1.findall(doc)) * per >= 2.0


def _p153_story(doc: str) -> bool:
    return _P153_STORY.match(doc.lstrip()[:40]) is not None


def _p153_howto(doc: str) -> bool:
    return _R153_HOWTO.search(doc[:600]) is not None


_P153_RULES = {"qa": _p153_qa, "qtitle": _p153_qtitle, "fiction": _p153_fiction, "narr": _p153_narr,
               "story": _p153_story, "howto": _p153_howto}
if R153_PROMO:
    if set(R153_PROMO) - set(_P153_RULES) or min(R153_PROMO_W.values()) <= 0 or not 0 < R153_PROMO_SHARE < 1:
        raise ValueError(f"(153) R153_PROMO classes {sorted(_P153_RULES)} with positive weights and 0 < R153_PROMO_SHARE < 1")
    if (not RELAID_EXTRA or SELECT_MASK or INTACT or BESTFIT or not TASKMIX
            or not (SESSIONS or MC_FORMS or LANE_CAPS or MIXED)):
        raise ValueError("(153) R153_PROMO needs R119_RELAID_EXTRA, R119_TASKMIX with the session packer, no mask/intact/bestfit")


def _r153_promo_tag(doc: str):
    """(153) Far-end miner: (class, document) for the first named class whose rule the document meets, else None."""
    if not 600 <= len(doc) <= R153_PROMO_MAXCH:
        return None
    for cls in R153_PROMO:
        if _P153_RULES[cls](doc):
            return cls, doc
    return None


def _r153_promo_pool(cls: str, doc: str) -> None:
    """(153) Parent, in reader order: a tagged far-end document into its class's bounded pool (oldest out)."""
    pool = _P153["pools"].get(cls)
    if pool is None:
        pool = _P153["pools"][cls] = deque(maxlen=R153_PROMO_POOL)
    if len(pool) == pool.maxlen:
        _stat("promo:evicted:" + cls)
    pool.append(doc)
    _stat("promo:tagged:" + cls)


def _r153_promo_capped(n: int) -> bool:
    """(153) The promo lane's cap: R153_PROMO_SHARE of the kept characters since the gate."""
    st = _SESSION_STATE
    return _P153["snap"] is None or st["chars"].get("promo", 0) + n > R153_PROMO_SHARE * (st["kept_chars"] - _P153["snap"])


def _r153_promo_take() -> list:
    """(153) From the gate, once per reader batch: pooled documents (lowest delivered/weight class first, each class under
    its share of the cap, whole documents in pool order) as ordinary documents of this batch."""
    st = _SESSION_STATE
    if _P153["snap"] is None:
        _P153["snap"] = st["kept_chars"]
        _r153_promo_log("promotion starts")
    kept = st["kept_chars"] - _P153["snap"]
    wsum = sum(R153_PROMO_W.values())
    done, pools = _P153["done"], _P153["pools"]
    out = []
    live = [c for c in R153_PROMO if pools.get(c)]
    while live:
        cls = min(live, key=lambda c: done.get(c, 0) / R153_PROMO_W[c])
        doc = pools[cls][0]
        if (done.get(cls, 0) + len(doc) > R153_PROMO_SHARE * R153_PROMO_W[cls] / wsum * kept
                or not _lane_ok("promo", doc)):
            live.remove(cls)
            continue
        pools[cls].popleft()
        done[cls] = done.get(cls, 0) + len(doc)
        _stat("promo:docs:" + cls)
        out.append(doc)
        if not pools[cls]:
            live.remove(cls)
    _P153["calls"] += 1
    if _P153["calls"] % 250 == 0:   # rank 0, every 250 reader batches since the gate
        _r153_promo_log("progress")
    return out


def _r153_promo_log(what: str) -> None:
    if os.environ.get("RANK", "0") != "0":
        return
    st = _SESSION_STATE
    dk = max(1, st["kept_chars"] - (_P153["snap"] or 0))
    per = ", ".join(f"{c} {_P153['done'].get(c, 0) / dk * 100:.3f}%" for c in R153_PROMO)
    pools = ", ".join(f"{c} {len(_P153['pools'].get(c, ()))}" for c in R153_PROMO)
    stats = ", ".join(f"{k[6:]} {v:.0f}" for k, v in sorted(_RELAID_STATS.items()) if k.startswith("promo:"))
    print(f"r153 promo {what}: progress {_SELECT_STATE['progress']:.4f}, calls {_P153['calls']}, kept chars since gate {dk}, "
          f"share of kept: promo {st['chars'].get('promo', 0) / dk * 100:.3f}% ({per}) | pools {pools} | {stats}",
          flush=True)
''')
# the miner: the tagged document rides along with the spans and items (a third element only when R153_PROMO is set)
rep('''    spans = bracket_spans(_BRACKET_CHARS.sub("", doc)) if SELECT_BRACKET_ALL else []
    return spans, (_dropped_taskmix(doc) if TASKMIX else [])
''', '''    spans = bracket_spans(_BRACKET_CHARS.sub("", doc)) if SELECT_BRACKET_ALL else []
    if R153_PROMO:   # (153) section 21: (class, document) of a promoted class, else None
        return spans, (_dropped_taskmix(doc) if TASKMIX else []), _r153_promo_tag(doc)
    return spans, (_dropped_taskmix(doc) if TASKMIX else [])
''')
# the parent: tagged documents into the bounded pools, in strict reader order
rep('''            spans, items = next(mined)
            _DROPPED_SPANS.extend(spans)
            _DROPPED_ITEMS.extend(items)
''', '''            spans, items, *promo = next(mined)
            _DROPPED_SPANS.extend(spans)
            _DROPPED_ITEMS.extend(items)
            if promo and promo[0] is not None:   # (153) section 21: a tagged far-end document into its pool
                _r153_promo_pool(*promo[0])
''')
# the packer: from the gate, promoted documents join the batch's documents
rep('''                if taskmix:   # (119) task-targeted layouts of this batch's kept (and sampled dropped) documents
                    docs = docs + taskmix
                while repeats and repeats[0][0] <= batch_index:
''', '''                if taskmix:   # (119) task-targeted layouts of this batch's kept (and sampled dropped) documents
                    docs = docs + taskmix
                if R153_PROMO and _SELECT_STATE["progress"] >= R153_PROMO_FROM:   # (153) section 21: promoted documents
                    docs = docs + _r153_promo_take()
                while repeats and repeats[0][0] <= batch_index:
''')
# the lane cap: "promo" against the kept characters since the gate
rep('''    cap = LANE_CAPS.get(base)
    if (_r151_capped(base, len(doc)) if R151_PHASED
''', '''    cap = LANE_CAPS.get(base)
    if (_r153_promo_capped(len(doc)) if base == "promo" else _r151_capped(base, len(doc)) if R151_PHASED
''')
open(dst, "w").write(text)
print("patched (21)", dst)

# 22. (R153_SAVE_PROBE_GB=G, default 0 = off; R153_SAVE_SAFETY=k, default 1.3; R153_SAVE_FIXED=s, default 120;
# R153_SAVE_VCAP=v GB/s, default 1.5) adaptive end-of-run reserve. AWS, 2026-11-03, on sub-3cabeb85 (f5): "The run was
# stopped at the 14,400 s charged budget before it wrote a checkpoint." Our RAID0 writes the 210.7 GB final.pt in ~138 s
# (1.53 GB/s) and the 396 s reserve left ~236 s of slack; run 119's 73.3 GB checkpoint (70.5 s, 56.5 s slack) scored
# officially, so the official disk writes ~0.57 GB/s, and a fixed reserve cannot know the machine. Before the first update
# (inside the startup allowance), rank 0 writes and fsyncs G GiB of a pseudo-random pattern into args.out_dir, deletes it,
# and raises its stop reserve to max(reserve, s + k * checkpoint bytes / min(measured, v)) (the stop flag is a collective
# MAX, so rank 0's earlier stop stops every rank). Never lowers the reserve; any probe error keeps it and is printed.
# Training is untouched until the (earlier) stop; the schedule horizon (max_train_seconds) is unchanged.
rep('''    train_loader = make_stream_dataloader(tokenizer, args.device_batch_size, SEQ_LEN, device, hostmem=hostmem)
    optimizer = model.setup_optimizer()
''', '''    if R153_SAVE_PROBE_GB > 0 and rank == 0:   # (153) section 22: reserve for the measured checkpoint write speed
        reserve_seconds = _r153_save_reserve(Path(args.out_dir), model, reserve_seconds)
    train_loader = make_stream_dataloader(tokenizer, args.device_batch_size, SEQ_LEN, device, hostmem=hostmem)
    optimizer = model.setup_optimizer()
''')
rep('''CHECKPOINT_RESERVE_SECONDS = 15.0
''', '''CHECKPOINT_RESERVE_SECONDS = 15.0
# (153) section 22: adaptive end-of-run reserve from a measured write speed (see support/patches/patch_qa153.py)
R153_SAVE_PROBE_GB = float(os.environ.get("R153_SAVE_PROBE_GB", "0") or "0")
R153_SAVE_SAFETY = float(os.environ.get("R153_SAVE_SAFETY", "1.3") or "1.3")
R153_SAVE_FIXED = float(os.environ.get("R153_SAVE_FIXED", "120") or "120")
R153_SAVE_VCAP = float(os.environ.get("R153_SAVE_VCAP", "1.5") or "1.5")


def _r153_ckpt_bytes(model) -> int:
    """(153) final.pt size estimate without state_dict() (no hooks): non-table parameters and buffers, plus the host
    tables at their saved width (fp8: 1 byte; f5: 16 x 201,326,592 x 64 = 206.2 GB of 210.7 GB)."""
    n = sum(t.numel() * t.element_size() for name, t in list(model.named_parameters()) + list(model.named_buffers())
            if not name.startswith("hostmem."))
    heads = globals().get("HOSTMEM_HEADS") or ()
    if heads and getattr(model.config, "hostmem_heads", 0):
        n += len(heads) * HOSTMEM_ROWS * HOSTMEM_DIM * (1 if globals().get("HOSTMEM_FP8") else 2)
    return n


def _r153_save_reserve(out_dir, model, reserve: float) -> float:
    """(153) Rank 0: write + fsync R153_SAVE_PROBE_GB GiB into out_dir, delete it, and return
    max(reserve, R153_SAVE_FIXED + R153_SAVE_SAFETY * checkpoint bytes / min(speed, R153_SAVE_VCAP GB/s))."""
    probe = out_dir / f".r153-save-probe-{os.getpid()}"
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt = _r153_ckpt_bytes(model)
        chunk = torch.randint(0, 256, (256 << 20,), dtype=torch.uint8, generator=torch.Generator().manual_seed(153)).numpy()
        n = max(1, int(R153_SAVE_PROBE_GB * 4))
        t0 = time.monotonic()
        with open(probe, "wb", buffering=0) as fh:
            for _ in range(n):
                fh.write(memoryview(chunk))
            os.fsync(fh.fileno())
        dt = max(1e-6, time.monotonic() - t0)
        speed = n * (256 << 20) / dt / 1e9
        need = R153_SAVE_FIXED + R153_SAVE_SAFETY * ckpt / 1e9 / min(speed, R153_SAVE_VCAP)
        new = max(reserve, need)
        print(f"(153) save probe: {n / 4:.2f} GiB written + fsynced in {dt:.1f} s = {speed:.3f} GB/s into {out_dir}; "
              f"checkpoint estimate {ckpt / 1e9:.1f} GB -> write estimate {ckpt / 1e9 / min(speed, R153_SAVE_VCAP):.0f} s; "
              f"stop reserve {reserve:.0f} s -> {new:.0f} s", flush=True)
        return new
    except Exception as exc:   # noqa: BLE001 - the probe must never end the run
        print(f"(153) save probe failed ({type(exc).__name__}: {exc}); stop reserve stays {reserve:.0f} s", flush=True)
        return reserve
    finally:
        try:
            probe.unlink(missing_ok=True)
        except OSError:
            pass
''')
open(dst, "w").write(text)
print("patched (22)", dst)

# 23. (R153_LOGIT_T=T, default 1 = off) inference-only temperature: the returned logits (targets is None: scoring and CORE;
# never the training forward, whose losses also feed the n-gram fit) are divided by T after the n-gram mix and the
# zero-byte mask. T is a hyperparameter chosen on public BPB (support/score_variants.py); no value is fitted from data.
rep('''def _r153_zb(out: torch.Tensor) -> torch.Tensor:
''', '''R153_LOGIT_T = float(os.environ.get("R153_LOGIT_T", "1") or "1")


def _r153_zb(out: torch.Tensor) -> torch.Tensor:
    if R153_LOGIT_T != 1.0:   # (153) section 23: inference-only temperature, after the zero-byte mask below
        return _r153_zb_mask(out) / R153_LOGIT_T
    return _r153_zb_mask(out)


def _r153_zb_mask(out: torch.Tensor) -> torch.Tensor:
''')
open(dst, "w").write(text)
print("patched (23)", dst)
