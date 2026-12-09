"""119 v18 (the collaborator’s order 2026-10-29 ~20:50Z: maxcore-05 with every fix from the maxcore-04 four-hour traces). Applied to
train_v17.py; default-off.
Usage: python3 patch_v18.py PATH"""
import sys

p = sys.argv[1]
s = open(p).read()


def sub(old, new):
    global s
    assert s.count(old) == 1, f"anchor ({s.count(old)}): {old[:90]!r}"
    s = s.replace(old, new)


sub('BVALID_MULTI = int(os.environ.get("R119_BVALID_MULTI", "1"))\n',
    'BVALID_MULTI = int(os.environ.get("R119_BVALID_MULTI", "1"))\n'
    '# (v18) R119_BVALID_GARBLE=1: each bracket sequence also yields one garbled Invalid item made by reordering its own\n'
    '#   brackets: one in three the whole sequence reversed (it then starts with a closer), otherwise a hash-shuffled order;\n'
    '#   a shuffle that comes out balanced is dropped (filtering), so every garbled item is Invalid. The four-hour maxcore-04\n'
    '#   traces: Valid/Invalid guessed by bias alone (sequences starting with a closer called Valid as often as balanced\n'
    '#   ones), because the near-miss Invalid items (cut or swapped closers) never showed a garbled sequence.\n'
    'BVALID_GARBLE = os.environ.get("R119_BVALID_GARBLE", "0") == "1"\n')

sub('''            _BVALID_POOL.append(f"Input: {' '.join(bad)}\\nOutput: Invalid")
    return out
''',
    '''            _BVALID_POOL.append(f"Input: {' '.join(bad)}\\nOutput: Invalid")
        if BVALID and BVALID_GARBLE and len(seq) >= 2:   # (v18) one garbled Invalid item per sequence
            g = hashlib.blake2b(seq.encode(), digest_size=8, person=b"119bgarble").digest()
            if g[0] % 3 == 0:
                bad = seq[::-1]
            else:
                chars = list(seq)
                random.Random(g).shuffle(chars)
                bad = "".join(chars)
                if _balanced(bad):
                    bad = None
            if bad is not None:
                _BVALID_POOL.append(f"Input: {' '.join(bad)}\\nOutput: Invalid")
    return out


def _balanced(seq: str) -> bool:
    """(v18) Whether a bracket string is balanced (filters shuffles that came out balanced)."""
    stack = []
    for ch in seq:
        if ch in BRACKET_OPEN:
            stack.append(ch)
        elif not stack or BRACKET_OPEN[stack.pop()] != ch:
            return False
    return not stack
''')
open(p, "w").write(s)
print("patched")
