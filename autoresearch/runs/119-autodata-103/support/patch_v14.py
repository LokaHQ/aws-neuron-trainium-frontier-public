"""119 v14 BoolQ fix (the collaborator’s order 2026-10-29, after probe-1800-relaid-maxcore-01: BoolQ 58.2% -> 48.3%, below the
always-yes rate). Applied to train_v13.py; every switch is default-off. Usage: python3 patch_v14.py PATH"""
import sys

p = sys.argv[1]
s = open(p).read()


def sub(old, new):
    global s
    assert s.count(old) == 1, f"anchor ({s.count(old)}): {old[:90]!r}"
    s = s.replace(old, new)


sub('YESNO_MIN_PASSAGE = 150\n',
    '# (119 v14) R119_YESNO_NATURAL=1: yes/no slots of mixed sessions take the next yes/no item in document order (the text\'s\n'
    '#   own yes/no ratio, about 73% yes) instead of drawing yes and no 50/50.\n'
    '# R119_YESNO_NOECHO=1: a yes/no passage starts after the first sentence of the answer\'s text (which restates the answer,\n'
    '#   "they can eat walnuts!"), so the answer must be read from the rest of the passage.\n'
    'YESNO_NATURAL = os.environ.get("R119_YESNO_NATURAL", "0") == "1"\n'
    'YESNO_NOECHO = os.environ.get("R119_YESNO_NOECHO", "0") == "1"\n'
    'YESNO_MIN_PASSAGE = 150\n')
sub('''    for q, a, rest in (_YESNO_CLEAN if CLEAN else _YESNO).findall(doc):
        passage = _passage(rest)''',
    '''    for q, a, rest in (_YESNO_CLEAN if CLEAN else _YESNO).findall(doc):
        if YESNO_NOECHO:   # (119 v14) drop the sentence that restates the answer
            cut = re.search(r"[.!?][\\"')]?\\s+(?=[A-Z])", rest)
            if cut is None:
                continue
            rest = rest[cut.end():]
        passage = _passage(rest)''')
sub('''            if base == "yesno":
                base += ":yes" if text.rsplit("\\nAnswer: ", 1)[-1].strip().lower().startswith("yes") else ":no"
            pools.setdefault("mixed:" + base''',
    '''            if base == "yesno" and not YESNO_NATURAL:
                base += ":yes" if text.rsplit("\\nAnswer: ", 1)[-1].strip().lower().startswith("yes") else ":no"
            pools.setdefault("mixed:" + base''')
sub('''                plan.append("yesno:" + rng.choice(("yes", "no")) if kind == "yesno" else kind)''',
    '''                plan.append("yesno:" + rng.choice(("yes", "no")) if kind == "yesno" and not YESNO_NATURAL else kind)''')
open(p, "w").write(s)
print("patched")
