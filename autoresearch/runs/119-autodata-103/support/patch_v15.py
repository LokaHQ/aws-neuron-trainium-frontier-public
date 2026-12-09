"""119 v15 (the collaborator’s order 2026-10-29, from the four-hour maxcore02 run's CORE traces). Applied to train_v14.py; every switch
is default-off. Usage: python3 patch_v15.py PATH"""
import sys

p = sys.argv[1]
s = open(p).read()


def sub(old, new):
    global s
    assert s.count(old) == 1, f"anchor ({s.count(old)}): {old[:90]!r}"
    s = s.replace(old, new)


sub('YESNO_MIN_PASSAGE = 150\n',
    '# (119 v15, from the four-hour maxcore02 traces)\n'
    '# R119_BRACKET_TRAIL=1: a bracket item\'s closers end with a space, so the last closer stays its own token (" }"); before a\n'
    '#   newline the tokenizer merges it ("}\\n\\n" after a bare " "), which taught a bare space at the last closer (562 of the\n'
    '#   701 four-hour bracket-closing errors).\n'
    '# R119_BVALID_MID=1: one Invalid item in three swaps two brackets of different types anywhere in the sequence (both\n'
    '#   closers or both openers; reordering of the text\'s own brackets), not only at the end, so a mismatch inside the\n'
    '#   sequence is also Invalid.\n'
    '# R119_ANS_CASE=1: each mixed session draws one answer style: lower case (yes/no and answers starting with a function\n'
    '#   word written in lower case) or sentence case (Yes/No, function words capitalised); the session\'s earlier answers\n'
    '#   show the style, so the model learns to follow the answers already in its context.\n'
    'BRACKET_TRAIL = os.environ.get("R119_BRACKET_TRAIL", "0") == "1"\n'
    'BVALID_MID = os.environ.get("R119_BVALID_MID", "0") == "1"\n'
    'ANS_CASE = os.environ.get("R119_ANS_CASE", "0") == "1"\n'
    '_FUNC_START = frozenset("the a an in on at by for from to of with his her their its he she they it because about after "\n'
    '                        "before during over under into one two three some all my our your so that this these those "\n'
    '                        "when since until as".split())\n'
    'YESNO_MIN_PASSAGE = 150\n')

sub('''                out.append(f"{BRACKET_LABELS[0]} {' '.join(seq[:-j])}\\n{BRACKET_LABELS[1]} {' '.join(seq[-j:])}")''',
    '''                out.append(f"{BRACKET_LABELS[0]} {' '.join(seq[:-j])}\\n{BRACKET_LABELS[1]} {' '.join(seq[-j:])}"
                           + (" " if BRACKET_TRAIL else ""))''')

sub('''            bad = None
            if h[3] % 2 and run >= 2:''',
    '''            bad = None
            if BVALID_MID:   # (119 v15) one in three: swap two brackets of different types anywhere in the sequence
                m = hashlib.blake2b(seq.encode(), digest_size=4, person=b"119bvmid").digest()
                if m[0] % 3 == 0:
                    side = BRACKET_CLOSE if m[1] % 2 else BRACKET_OPEN
                    idx = [i for i, c in enumerate(seq) if c in side]
                    a = idx[m[2] % len(idx)] if idx else None
                    others = [i for i in idx if seq[i] != seq[a]] if a is not None else []
                    if others:
                        b = others[m[3] % len(others)]
                        lo, hi = min(a, b), max(a, b)
                        bad = seq[:lo] + seq[hi] + seq[lo + 1:hi] + seq[lo] + seq[hi + 1:]
            if bad is None and h[3] % 2 and run >= 2:''')

sub('''        nxt = {kind: 0 for kind in need}
        group = []
        for kind in plan:
            group.append(pools["mixed:" + kind][nxt[kind]])
            nxt[kind] += 1''',
    '''        nxt = {kind: 0 for kind in need}
        group = []
        for kind in plan:
            group.append(pools["mixed:" + kind][nxt[kind]])
            nxt[kind] += 1
        if ANS_CASE:   # (119 v15) one answer style per session
            lower = rng.random() < 0.5
            group = [_answer_case(text, lower) for text in group]''')

sub('''def _mixed_sessions(pools: dict) -> list:''',
    '''def _answer_case(text: str, lower: bool) -> str:
    """(119 v15) The item with its answer's first word in the session's style (yes/no, or a function word)."""
    pre, sep, ans = text.rpartition("\\nAnswer: ")
    first = ans.split(" ", 1)[0]
    if not sep or not first:
        return text
    if first.lower() in ("yes", "no"):
        new = first.lower() if lower else first.capitalize()
    elif first.strip(",.;:").lower() in _FUNC_START and first[:1].isalpha():
        new = first[:1].lower() + first[1:] if lower else first[:1].upper() + first[1:]
    else:
        return text
    return pre + sep + new + ans[len(first):]


def _mixed_sessions(pools: dict) -> list:''')
open(p, "w").write(s)
print("patched")
