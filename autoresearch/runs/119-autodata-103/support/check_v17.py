import os
import sys
import importlib.util
import itertools
sys.path.insert(0, "autoresearch/runs/119-autodata-103/support"); import package_119 as pkg
def load(name, path, env):
    for k in [k for k in os.environ if k.startswith(("R119_", "R97_"))]: del os.environ[k]
    os.environ.update(env)
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
from prepare import ensure_tokenizer
tok = ensure_tokenizer()
rows = lambda m, n=20: list(itertools.islice(m._stream_rows(tok, 16, 1024, 8, 128), n))
same = lambda a, b: len(a) == len(b) and all((x[0] == y[0]).all() and (x[1] == y[1]).all() for x, y in zip(a, b))
CUR, V17 = "autoresearch/runs/119-autodata-103/train.py", "/mnt/frontier-data/autodata-analysis/taskmix/train_v17.py"
M04 = {**pkg.PROBE_ENV, "R119_BRACKET_FULL": "1", "R119_BVALID": "1", "R119_CLEAN": "1",
       "R119_TASKMIX_KINDS": "yesno,mc,shortqa,extqa,qa2,arith", "R119_YESNO_NATURAL": "1", "R119_YESNO_NOECHO": "1",
       "R119_MIXED": "qa2short:0.65,qa2longx:0.10,yesno:0.25", "R119_MC_FORMS": "1", "R119_MC_ROTATE": "1", "R119_QA_LABELLED": "1",
       "R119_EXTQA_EXACT": "1", "R119_LANE_CAPS": "mixedqa:0.035,arith:0.002,qa2long:0",
       "R119_BRACKET_TRAIL": "1", "R119_BVALID_MID": "1", "R119_ANS_CASE": "1", "R119_QA2LONG_EXACT": "1"}
for label, env, n in (("all off", {}, 20), ("package", pkg.PROBE_ENV, 20), ("maxcore04", M04, 80)):
    print(f"{label}: v17 identical to 7cd4167d over {n} batches:", same(rows(load("a" + label, CUR, env), n), rows(load("b" + label, V17, env), n)), flush=True)
m = load("c", V17, {**M04, "R119_ANS_CASE": "2", "R119_BVALID_MULTI": "2"})
import pyarrow.parquet as pq
docs = pq.ParquetFile("/mnt/frontier-data/neuron_competition_r2/data/shard_00000.parquet").read_row_group(0, columns=["text"]).column("text").to_pylist()
spans = [sp for d in docs for sp in m.bracket_spans(d)]
m._BVALID_POOL.clear(); m.bracket_pairs(spans)
inv = [x for x in m._BVALID_POOL if x.endswith("Invalid")]; val = [x for x in m._BVALID_POOL if x.endswith("\nOutput: Valid")]
print("MULTI=2 valid", len(val), "invalid", len(inv), "distinct invalid", len(set(inv)))
for t, low in (("p\nQuestion: q?\nAnswer: The dog", True), ("Question: q?\nAnswer: The dog", True), ("Question: q?\nAnswer: the dog", False), ("p\nQuestion: q?\nAnswer: yes", False)):
    print("  ANS_CASE=2 lower=%s" % low, repr(m._answer_case(t, low)[-12:]))
print("stream ok", len(rows(m, 30)))
