"""119 v17 (the collaborator’s order 2026-10-29: maxcore-05 from the maxcore-04 probe's traces). Applied to train_v16.py; default-off.
Usage: python3 patch_v17.py PATH"""
import sys

p = sys.argv[1]
s = open(p).read()


def sub(old, new):
    global s
    assert s.count(old) == 1, f"anchor ({s.count(old)}): {old[:90]!r}"
    s = s.replace(old, new)


sub('ANS_CASE = os.environ.get("R119_ANS_CASE", "0") == "1"\n',
    'ANS_CASE = os.environ.get("R119_ANS_CASE", "0") in ("1", "2")\n'
    '# (v17) R119_ANS_CASE=2: the style only lowers: answers copied from their passage keep the passage\'s case, a function\n'
    '#   word is never capitalised, and only yes/no is written Yes/No in the sentence-case sessions (maxcore-04: capitalised\n'
    '#   "The"/"A" broke 154 SQuAD answers whose passage has them in lower case).\n'
    'ANS_CASE_LOWER_ONLY = os.environ.get("R119_ANS_CASE", "0") == "2"\n'
    '# (v17) R119_BVALID_MULTI=K: each bracket sequence yields K Valid copies and K Invalid variants (different swaps or cuts\n'
    '#   of its own brackets, by hash), K times the validity items (cs_algorithms Valid/Invalid still guessed at 30 min).\n'
    'BVALID_MULTI = int(os.environ.get("R119_BVALID_MULTI", "1"))\n')

sub('''    if first.lower() in ("yes", "no"):
        new = first.lower() if lower else first.capitalize()
    elif first.strip(",.;:").lower() in _FUNC_START and first[:1].isalpha():''',
    '''    if first.lower() in ("yes", "no"):
        new = first.lower() if lower else first.capitalize()
    elif ANS_CASE_LOWER_ONLY and (not lower or not text.startswith("Question: ")):   # (v17) copied spans keep their case
        return text
    elif first.strip(",.;:").lower() in _FUNC_START and first[:1].isalpha():''')

# K validity variants: wrap the existing single-variant code in a loop over variant seeds
sub('''        if BVALID:
            _BVALID_POOL.append(f"Input: {' '.join(seq)}\\nOutput: Valid")
            bad = None''',
    '''        for variant in range(BVALID_MULTI if BVALID else 0):
            if variant:   # (v17) further variants: their own hash of the sequence
                h = h[:2] + hashlib.blake2b(seq.encode() + bytes([variant]), digest_size=2, person=b"119bracket13").digest()
            _BVALID_POOL.append(f"Input: {' '.join(seq)}\\nOutput: Valid")
            bad = None''')
sub('''            if BVALID_MID:   # (119 v15) one in three: swap two brackets of different types anywhere in the sequence
                m = hashlib.blake2b(seq.encode(), digest_size=4, person=b"119bvmid").digest()''',
    '''            if BVALID_MID:   # (119 v15) one in three: swap two brackets of different types anywhere in the sequence
                m = hashlib.blake2b(seq.encode() + (bytes([variant]) if variant else b""), digest_size=4,
                                    person=b"119bvmid").digest()''')
open(p, "w").write(s)
print("patched")
