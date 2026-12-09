"""119 v16 (the collaborator’s order 2026-10-29, from the four-hour maxcore02 run: 750 fewer updates than run 103, and long SQuAD answers
stopped early). Applied to train_v15.py. Usage: python3 patch_v16.py PATH"""
import sys

p = sys.argv[1]
s = open(p).read()


def sub(old, new):
    global s
    assert s.count(old) == 1, f"anchor ({s.count(old)}): {old[:90]!r}"
    s = s.replace(old, new)


sub('''def _dump(doc: str) -> bool:
    return CLEAN and bool(_DUMP.search(doc[:20000]))''',
    '''_DUMP_KEYS = ("ground truth answer", "study", "flashcards", "dataset", "benchmark", "et al.")
_DUMP_LAST: list = [None, False]


def _dump(doc: str) -> bool:
    """(v16) The same answer as _DUMP.search(doc[:20000]), cheaper: once per document (the item kinds ask in turn) and only
    when a case-folded key word of the pattern occurs (every alternative needs one; no false negatives)."""
    if not CLEAN:
        return False
    if doc is _DUMP_LAST[0]:
        return _DUMP_LAST[1]
    head = doc[:20000]
    low = head.casefold()
    hit = any(k in low for k in _DUMP_KEYS) and bool(_DUMP.search(head))
    _DUMP_LAST[0], _DUMP_LAST[1] = doc, hit
    return hit''')

sub('''    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    out.cancel_join_thread()''',
    '''    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    out.cancel_join_thread()
    if MINER_NICE:   # (v16) the miner yields CPU to the training processes; the stream is unchanged
        os.nice(MINER_NICE)''')

sub('YESNO_MIN_PASSAGE = 150\n',
    '# (119 v16) R119_MINER_NICE=N: the forked far-end miner runs at nice N (scheduling only; the stream is unchanged).\n'
    '# R119_QA2LONG_EXACT=1: qa2 answers of QA2LONG_MIN-QA2LONG_MAX words that are the passage\'s own span go to the mixed\n'
    '#   kind "qa2longx" (longer copied answers; four-hour SQuAD answers of 6+ words were 15% right, often cut short).\n'
    'MINER_NICE = int(os.environ.get("R119_MINER_NICE", "0"))\n'
    'QA2LONG_EXACT = os.environ.get("R119_QA2LONG_EXACT", "0") == "1"\n'
    'QA2LONG_MIN, QA2LONG_MAX = 5, 15\n'
    'YESNO_MIN_PASSAGE = 150\n')

sub('''            base = "qa2short" if len(text.rsplit("\\nAnswer: ", 1)[-1].split()) <= 4 else "qa2long"''',
    '''            base = "qa2short" if len(text.rsplit("\\nAnswer: ", 1)[-1].split()) <= 4 else "qa2long"
            if (QA2LONG_EXACT and base == "qa2long" and not text.startswith("Question: ")
                    and len(text.rsplit("\\nAnswer: ", 1)[-1].split()) <= QA2LONG_MAX):   # (v16) a copied long span
                base = "qa2longx"''')
open(p, "w").write(s)
print("patched")
