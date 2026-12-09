import os
import sys
import importlib.util
import itertools
import collections
import re
import time
import signal
sys.path.insert(0, "autoresearch/runs/119-autodata-103/support"); import package_119 as pkg; import decide_119 as dec
def load(name, path, env):
    for k in [k for k in os.environ if k.startswith(("R119_", "R97_"))]: del os.environ[k]
    os.environ.update(env)
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
from prepare import ensure_tokenizer
tok = ensure_tokenizer()
rows = lambda m, n=20: list(itertools.islice(m._stream_rows(tok, 16, 1024, 8, 128), n))
same = lambda a, b: all((x[0] == y[0]).all() and (x[1] == y[1]).all() for x, y in zip(a, b))
CUR, V13 = "autoresearch/runs/119-autodata-103/train.py", "/mnt/frontier-data/autodata-analysis/taskmix/train_v13.py"
FIXALL = {**pkg.PROBE_ENV, "R119_TASKMIX_KINDS": "yesno,mc,shortqa,extqa,qa2,lastword", "R119_MIXED": "yesno:0.30,qa2short:0.30,qa2long:0.10,extqa:0.10,shortqa:0.05,mc:0.15",
          "R119_MC_FORMS": "1", "R119_MC_ROTATE": "1", "R119_QA_LABELLED": "1", "R119_EXTQA_EXACT": "1", "R119_LANE_CAPS": "mixedqa:0.035,lastword:0.01"}
for label, env in (("all off", {}), ("package", pkg.PROBE_ENV), ("fixall", FIXALL)):
    print(f"1) {label}: v13 identical to 7cda4ff5:", same(rows(load("a" + label, CUR, env)), rows(load("b" + label, V13, env))), flush=True)
MAX = {**pkg.PROBE_ENV, "R119_BRACKET_FULL": "1", "R119_BVALID": "1", "R119_CLEAN": "1",
       "R119_TASKMIX_KINDS": "yesno,mc,shortqa,extqa,qa2,entrec,lastword,arith",
       "R119_MIXED": "yesno:0.25,qa2short:0.15,entrec:0.25,extqa:0.10,shortqa:0.05,mc:0.20",
       "R119_MC_FORMS": "1", "R119_MC_ROTATE": "1", "R119_QA_LABELLED": "1", "R119_EXTQA_EXACT": "1",
       "R119_LANE_CAPS": "mixedqa:0.03,lastword:0.008,arith:0.002,qa2long:0"}
m = load("max", V13, MAX)
t0 = time.time(); rs = rows(m, 150); dt = (time.time() - t0) / 150
text = "\n".join(tok.decode(r.tolist()) for b in rs for r in b[0])
docs = text.split("<|bos|>")
kind = collections.Counter()
for d in docs:
    if d.startswith("Input: ") and ("\nOutput: Valid" in d or "\nOutput: Invalid" in d): kind["bvalid"] += len(tok.encode([d])[0])
    elif d.startswith("Input: ") and all(c in "0123456789+-×x*/ " for c in d.split("\n")[0][7:]): kind["arith"] += len(tok.encode([d])[0])
    elif d.startswith("Input:"): kind["bracket"] += len(tok.encode([d])[0])
    elif d.count("\nAnswer: ") >= 2 or d.startswith("Question:"): kind["mixedqa"] += len(tok.encode([d])[0])
    elif "\nCue: " in d: kind["recall"] += len(tok.encode([d])[0])
    elif d.startswith("Phrase:"): kind["repetition"] += len(tok.encode([d])[0])
    else: kind["ordinary/lastword"] += len(tok.encode([d])[0])
tot = sum(kind.values())
print(f"2) maxcore loader (in-thread) {dt:.3f}s/batch | token shares %:", {k: round(v / tot * 100, 2) for k, v in kind.most_common()})
print("   session state letters", dict(sorted(m._SESSION_STATE["letters"].items())), "| stats", {k: v for k, v in m._RELAID_STATS.items()})
ans = re.findall(r"\nAnswer: ([^\n]{1,60})", text)
cls = lambda a: "yes/no" if a.split()[0].lower() in ("yes", "no") else ("letter" if re.fullmatch(r"[A-E]", a.strip()) else ("1-4 words" if len(a.split()) <= 4 else "5+"))
print("   after 'Answer:':", dict(collections.Counter(cls(a) for a in ans if a.split())), "| Output Valid/Invalid:", text.count("\nOutput: Valid"), text.count("\nOutput: Invalid"))
for pat, name in ((r"Input: [()\[\]{}<> ]+\nOutput: (?:Valid|Invalid)(?:\n\nInput: [()\[\]{}<> ]+\nOutput: (?:Valid|Invalid)){2}", "bracket validity"),
                  (r"[^\n]{150}\nQuestion: [^\n]*____[^\n]*\nAnswer: [^\n]+", "entity recurrence"),
                  (r"Input: [()\[\]{}<> ]+\nOutput: [)\]}> ]{7,}", "full closing run")):
    mm = re.search(pat, text); print(f"--- {name} ---\n{mm.group(0)[-420:] if mm else 'none found'}")
