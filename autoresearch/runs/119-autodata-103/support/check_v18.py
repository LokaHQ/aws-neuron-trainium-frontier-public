import os
import sys
import importlib.util
import itertools
import collections
sys.path.insert(0, "autoresearch/runs/119-autodata-103/support"); import package_119 as pkg
def load(name, path, env):
    for k in [k for k in os.environ if k.startswith(("R119_", "R97_"))]: del os.environ[k]
    os.environ.update(env)
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
from prepare import ensure_tokenizer
tok = ensure_tokenizer()
rows = lambda m, n=20: list(itertools.islice(m._stream_rows(tok, 16, 1024, 8, 128), n))
same = lambda a, b: len(a) == len(b) and all((x[0] == y[0]).all() and (x[1] == y[1]).all() for x, y in zip(a, b))
V17, V18 = "/mnt/frontier-data/autodata-analysis/taskmix/train_v17.py", "/mnt/frontier-data/autodata-analysis/taskmix/train_v18.py"
M04 = {**pkg.PROBE_ENV, "R119_BRACKET_FULL": "1", "R119_BVALID": "1", "R119_CLEAN": "1",
       "R119_TASKMIX_KINDS": "yesno,mc,shortqa,extqa,qa2,arith", "R119_YESNO_NATURAL": "1", "R119_YESNO_NOECHO": "1",
       "R119_MIXED": "qa2short:0.65,qa2longx:0.10,yesno:0.25", "R119_MC_FORMS": "1", "R119_MC_ROTATE": "1", "R119_QA_LABELLED": "1",
       "R119_EXTQA_EXACT": "1", "R119_LANE_CAPS": "mixedqa:0.035,arith:0.002,qa2long:0",
       "R119_BRACKET_TRAIL": "1", "R119_BVALID_MID": "1", "R119_ANS_CASE": "1", "R119_QA2LONG_EXACT": "1"}
M05 = {**M04, "R119_ANS_CASE": "2", "R119_BVALID_MULTI": "2"}
N = int(sys.argv[1]) if len(sys.argv) > 1 else 60
for label, env, n in (("all off", {}, 20), ("package", pkg.PROBE_ENV, 20), ("maxcore04", M04, 40), ("maxcore05 w/o garble", M05, N)):
    print(f"{label}: v18 identical to v17 28ccbfc6 over {n} batches:", same(rows(load("a" + label, V17, env), n), rows(load("b" + label, V18, env), n)), flush=True)
m = load("g", V18, {**M05, "R119_BVALID_GARBLE": "1"})
import pyarrow.parquet as pq
docs = [t for rg in range(4) for t in pq.ParquetFile("/mnt/frontier-data/neuron_competition_r2/data/shard_00000.parquet").read_row_group(rg, columns=["text"]).column("text").to_pylist()]
spans = [sp for d in docs for sp in m.bracket_spans(d)]
m._BVALID_POOL.clear(); m.bracket_pairs(spans)
pool = list(m._BVALID_POOL)
seq = lambda x: x.split("\n")[0][len("Input: "):].replace(" ", "")
val = [seq(x) for x in pool if x.endswith("Output: Valid")]; inv = [seq(x) for x in pool if x.endswith("Output: Invalid")]
print("pool: valid", len(val), "invalid", len(inv), "valid share %.3f" % (len(val) / len(pool)))
print("every Valid balanced:", all(m._balanced(s) for s in val), "| every Invalid unbalanced:", all(not m._balanced(s) for s in inv))
P = m.BRACKET_OPEN
def kind(s):
    st = []
    for i, c in enumerate(s):
        if c in P: st.append(c)
        else:
            if not st: return "extra-close@0" if i == 0 else "extra-close"
            if P[st.pop()] != c: return "mismatch"
    return "unclosed" if st else "ok"
print("invalid kinds", collections.Counter(kind(s) for s in inv).most_common())
print("lengths valid", collections.Counter(min(len(s) // 4 * 4, 24) for s in val).most_common(), "invalid", collections.Counter(min(len(s) // 4 * 4, 24) for s in inv).most_common())
gb = [x for x in pool if x.endswith("Invalid") and kind(seq(x)) in ("extra-close@0",)][:3] + pool[:6]
for x in gb: print("   ", repr(x))
for label, env in (("maxcore05 w/o garble", M05), ("maxcore05 + garble", {**M05, "R119_BVALID_GARBLE": "1"})):
    mm = load("l" + label, V18, env)
    for _ in itertools.islice(mm._stream_rows(tok, 16, 1024, 8, 128), N): pass
    st = mm._SESSION_STATE; kc = st["kept_chars"]
    print(label, "lanes", {k: round(v / kc, 4) for k, v in sorted(st["chars"].items())}, flush=True)
