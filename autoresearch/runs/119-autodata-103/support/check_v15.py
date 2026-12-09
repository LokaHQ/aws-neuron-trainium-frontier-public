import os
import sys
import importlib.util
import itertools
import re
import collections
sys.path.insert(0, "autoresearch/runs/119-autodata-103/support"); import package_119 as pkg
def load(name, path, env):
    for k in [k for k in os.environ if k.startswith(("R119_", "R97_"))]: del os.environ[k]
    os.environ.update(env)
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
from prepare import ensure_tokenizer
tok = ensure_tokenizer()
rows = lambda m, n=20: list(itertools.islice(m._stream_rows(tok, 16, 1024, 8, 128), n))
same = lambda a, b: all((x[0] == y[0]).all() and (x[1] == y[1]).all() for x, y in zip(a, b))
CUR, V15 = "autoresearch/runs/119-autodata-103/train.py", "/mnt/frontier-data/autodata-analysis/taskmix/train_v15.py"
M02 = {**pkg.PROBE_ENV, "R119_BRACKET_FULL": "1", "R119_BVALID": "1", "R119_CLEAN": "1",
       "R119_TASKMIX_KINDS": "yesno,mc,shortqa,extqa,qa2,arith", "R119_YESNO_NATURAL": "1", "R119_YESNO_NOECHO": "1",
       "R119_MIXED": "qa2short:0.75,yesno:0.25", "R119_MC_FORMS": "1", "R119_MC_ROTATE": "1", "R119_QA_LABELLED": "1",
       "R119_EXTQA_EXACT": "1", "R119_LANE_CAPS": "mixedqa:0.035,arith:0.002,qa2long:0"}
for label, env in (("all off", {}), ("package", pkg.PROBE_ENV), ("maxcore02", M02)):
    print(f"{label}: v15 identical to f0bf1ecf:", same(rows(load("a" + label, CUR, env)), rows(load("b" + label, V15, env))), flush=True)
m = load("c", V15, {**M02, "R119_BRACKET_TRAIL": "1", "R119_BVALID_MID": "1", "R119_ANS_CASE": "1"})
import pyarrow.parquet as pq
docs = pq.ParquetFile("/mnt/frontier-data/neuron_competition_r2/data/shard_00000.parquet").read_row_group(0, columns=["text"]).column("text").to_pylist()
spans = [sp for d in docs for sp in m.bracket_spans(d)]
items = m.bracket_pairs(spans)
print("bracket items", len(items)) 
for it in items[:2]: print("  ", repr(it), [tok.decode([i]) for i in tok.encode(it + "\n\n")][-4:])
last_ok = sum(1 for it in items if tok.decode([tok.encode(it + "\n\n")[-2]]).strip() in ")]}>" and tok.decode([tok.encode(it + "\n\n")[-2]]).startswith(" "))
print("items whose last closer is its own ' X' token:", last_ok, "/", len(items))
inv = [x for x in m._BVALID_POOL if x.endswith("Invalid")]; val = [x for x in m._BVALID_POOL if x.endswith("Valid") and not x.endswith("Invalid")]
print("bvalid valid", len(val), "invalid", len(inv))
def balanced(s):
    st = []
    for c in s.split():
        if c in m.BRACKET_OPEN: st.append(c)
        elif c in m.BRACKET_CLOSE:
            if not st or st[-1] != m.BRACKET_CLOSE[c]: return False
            st.pop()
    return not st
print("invalid items that are actually balanced:", sum(balanced(x.split("\n")[0][7:]) for x in inv), "| valid items unbalanced:", sum(not balanced(x.split("\n")[0][7:]) for x in val))
for x in inv[:6]: print("  ", repr(x))
# answer case
for t, low in (("p\nQuestion: q?\nAnswer: yes", False), ("p\nQuestion: q?\nAnswer: The dog", True), ("Question: q?\nAnswer: in the barn", False), ("Question: q?\nAnswer: Paris", True)):
    print("  case", low, repr(m._answer_case(t, low)[-20:]))
rs = rows(m, 60)
print("stream ok, rows", len(rs))
