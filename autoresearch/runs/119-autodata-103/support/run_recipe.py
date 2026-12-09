"""Run one AutoData recipe on the train-only bank (shards 0-6499) and save its sorted doc ids.
Usage: AUTODATA_FEATURES_DIR=... python -I run_recipe.py RECIPE.py BUDGET OUT.npy"""
import importlib.util
import sys
import time
import json
import numpy as np
spec = importlib.util.spec_from_file_location("recipe", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
t = time.time(); ids = m.select_docs(int(sys.argv[2]), 42); dt = time.time() - t
np.save(sys.argv[3], ids.astype(np.int64))
print(json.dumps({"recipe": sys.argv[1].split("/")[-1], "budget": int(sys.argv[2]), "n": int(ids.size), "unique": int(np.unique(ids).size), "max_id": int(ids.max()), "seconds": round(dt, 1)}))
