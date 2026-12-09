import os
import sys
import importlib.util
import time
import cProfile
import pstats
import io
sys.path.insert(0, "autoresearch/runs/119-autodata-103/support"); import package_119 as pkg
M02 = {**pkg.PROBE_ENV, "R119_BRACKET_FULL": "1", "R119_BVALID": "1", "R119_CLEAN": "1",
       "R119_TASKMIX_KINDS": "yesno,mc,shortqa,extqa,qa2,arith", "R119_YESNO_NATURAL": "1", "R119_YESNO_NOECHO": "1",
       "R119_MIXED": "qa2short:0.75,yesno:0.25", "R119_MC_FORMS": "1", "R119_MC_ROTATE": "1", "R119_QA_LABELLED": "1",
       "R119_EXTQA_EXACT": "1", "R119_LANE_CAPS": "mixedqa:0.035,arith:0.002,qa2long:0",
       "R119_BRACKET_TRAIL": "1", "R119_BVALID_MID": "1", "R119_ANS_CASE": "1"}
cfg = {"package": pkg.PROBE_ENV, "maxcore03": M02}[sys.argv[1]]
os.environ.update(cfg)
s = importlib.util.spec_from_file_location("t", "autoresearch/runs/119-autodata-103/train.py"); m = importlib.util.module_from_spec(s); sys.modules["t"] = m; s.loader.exec_module(m)
import pyarrow.parquet as pq
docs = pq.ParquetFile("/mnt/frontier-data/neuron_competition_r2/data/shard_06000.parquet").read_row_group(0, columns=["text"]).column("text").to_pylist()[:3000]
t = time.process_time()
pr = cProfile.Profile(); pr.enable()
for d in docs: m._mine_extra(d)
pr.disable()
el = time.process_time() - t
print(sys.argv[1], "far-end mining CPU per doc %.3f ms" % (1000 * el / len(docs)))
st = io.StringIO(); pstats.Stats(pr, stream=st).sort_stats("cumulative").print_stats(14); print("\n".join(st.getvalue().splitlines()[6:30]))
