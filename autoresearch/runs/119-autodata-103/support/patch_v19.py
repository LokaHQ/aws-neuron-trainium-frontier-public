"""119 v19 (the collaborator 2026-10-29 ~22:20Z: "Generic labels, probe first"). Applied to train_v18.py; default-off.
Usage: python3 patch_v19.py PATH"""
import sys

p = sys.argv[1]
s = open(p).read()


def sub(old, new, count=1):
    global s
    assert s.count(old) == count, f"anchor ({s.count(old)}): {old[:90]!r}"
    s = s.replace(old, new)


sub('BVALID_GARBLE = os.environ.get("R119_BVALID_GARBLE", "0") == "1"\n',
    'BVALID_GARBLE = os.environ.get("R119_BVALID_GARBLE", "0") == "1"\n'
    '# (v19) R119_BVALID_FORMS=1: a validity item takes its input label and its verdict marker by hash from generic\n'
    '#   markers: "Sequence:" or "Input:" before the brackets, then "Output:", "Answer:", "Result:" on a new line or the\n'
    '#   question "Balanced?" with the verdict after it. maxcore-05 probe: trained with the one Input:/Output: form, the\n'
    '#   verdict under other markers ignored the sequence (sequences starting with a closer called Invalid no more often\n'
    '#   than balanced ones), so the items tie the verdict to the brackets, not to one marker.\n'
    'BVALID_FORMS = os.environ.get("R119_BVALID_FORMS", "0") == "1"\n'
    '_BV_IN = ("Sequence:", "Input:")\n'
    '_BV_OUT = ("Output:", "Answer:", "Result:", "Balanced?")\n')

sub('''def _balanced(seq: str) -> bool:''',
    '''def _bv_item(seq: str, verdict: str) -> str:
    """A validity item: Input:/Output: (default) or, with BVALID_FORMS, generic markers chosen by hash (v19)."""
    if not BVALID_FORMS:
        return f"Input: {' '.join(seq)}\\nOutput: {verdict}"
    f = hashlib.blake2b(seq.encode() + verdict.encode(), digest_size=2, person=b"119bvforms").digest()
    return f"{_BV_IN[f[0] % len(_BV_IN)]} {' '.join(seq)}\\n{_BV_OUT[f[1] % len(_BV_OUT)]} {verdict}"


def _balanced(seq: str) -> bool:''')

sub('''            _BVALID_POOL.append(f"Input: {' '.join(seq)}\\nOutput: Valid")''',
    '''            _BVALID_POOL.append(_bv_item(seq, "Valid"))''')
sub('''                _BVALID_POOL.append(f"Input: {' '.join(bad)}\\nOutput: Invalid")''',
    '''                _BVALID_POOL.append(_bv_item(bad, "Invalid"))''')
sub('''            _BVALID_POOL.append(f"Input: {' '.join(bad)}\\nOutput: Invalid")''',
    '''            _BVALID_POOL.append(_bv_item(bad, "Invalid"))''')
open(p, "w").write(s)
print("patched")
