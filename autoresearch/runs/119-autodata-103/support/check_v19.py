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
V18, V19 = "/mnt/frontier-data/autodata-analysis/taskmix/train_v18.py", "/mnt/frontier-data/autodata-analysis/taskmix/train_v19.py"
M04 = {**pkg.PROBE_ENV, "R119_BRACKET_FULL": "1", "R119_BVALID": "1", "R119_CLEAN": "1",
       "R119_TASKMIX_KINDS": "yesno,mc,shortqa,extqa,qa2,arith", "R119_YESNO_NATURAL": "1", "R119_YESNO_NOECHO": "1",
       "R119_MIXED": "qa2short:0.65,qa2longx:0.10,yesno:0.25", "R119_MC_FORMS": "1", "R119_MC_ROTATE": "1", "R119_QA_LABELLED": "1",
       "R119_EXTQA_EXACT": "1", "R119_LANE_CAPS": "mixedqa:0.035,arith:0.002,qa2long:0",
       "R119_BRACKET_TRAIL": "1", "R119_BVALID_MID": "1", "R119_ANS_CASE": "1", "R119_QA2LONG_EXACT": "1"}
M05 = {**M04, "R119_ANS_CASE": "2", "R119_BVALID_MULTI": "1", "R119_BVALID_GARBLE": "1"}
N = int(sys.argv[1]) if len(sys.argv) > 1 else 60
for label, env, n in (("all off", {}, 20), ("package", pkg.PROBE_ENV, 20), ("maxcore04", M04, 30), ("maxcore05-02", M05, N)):
    print(f"{label}: v19 identical to v18 c63c16e7 over {n} batches:", same(rows(load("a" + label, V18, env), n), rows(load("b" + label, V19, env), n)), flush=True)
m = load("g", V19, {**M05, "R119_BVALID_FORMS": "1"})
import pyarrow.parquet as pq
docs = [t for rg in range(8) for t in pq.ParquetFile("/mnt/frontier-data/neuron_competition_r2/data/shard_00000.parquet").read_row_group(rg, columns=["text"]).column("text").to_pylist()]
m._BVALID_POOL.clear(); m.bracket_pairs([sp for d in docs for sp in m.bracket_spans(d)])
pool = list(m._BVALID_POOL)
print("items", len(pool), "valid", sum(x.endswith(" Valid") for x in pool), "invalid", sum(x.endswith(" Invalid") for x in pool))
print("input labels", collections.Counter(x.split(" ")[0] for x in pool), "verdict markers", collections.Counter(x.split("\n")[1].split(" ")[0] for x in pool))
print("every item has one bracket line and one verdict line:", all(len(x.split("\n")) == 2 and x.split(" ")[-1] in ("Valid", "Invalid") for x in pool))
print("no eval wording:", not any("Valid/Invalid" in x or "properly matched" in x for x in pool))
for x in pool[:6]: print("   ", repr(x))
c = collections.Counter()
for b in itertools.islice(m._stream_rows(tok, 16, 1024, 8, 128), N):
    for row in b[0].tolist():
        t = tok.decode(row); c["valid"] += t.count(" Valid\n") + t.endswith(" Valid"); c["invalid"] += t.count(" Invalid\n") + t.endswith(" Invalid"); c["Sequence:"] += t.count("Sequence: ")
print("stream", N, "batches:", dict(c), flush=True)
