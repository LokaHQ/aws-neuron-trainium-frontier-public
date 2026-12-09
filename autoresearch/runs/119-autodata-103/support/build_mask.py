"""Builds a 119 selection mask (uint8 per document of shards 00000-06499) from an AutoData recipe at budget 31,000,000
with a given recipe seed, on the train-only bank. First checks that seed 42 reproduces the existing mask exactly.
Usage: AUTODATA_FEATURES_DIR=... python -I build_mask.py RECIPE.py REF_MASK.npy SEED OUT.npy"""
import hashlib
import importlib.util
import json
import sys
import numpy as np
spec = importlib.util.spec_from_file_location("recipe", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
ref = np.load(sys.argv[2], mmap_mode="r")
def mask(seed):
    ids = m.select_docs(31_000_000, seed)
    out = np.zeros(ref.shape[0], np.uint8); out[ids] = 1
    assert ids.size == 31_000_000 and np.unique(ids).size == ids.size
    return out
m42 = mask(42)
assert np.array_equal(m42, np.asarray(ref)), "seed 42 does not reproduce the reference mask"
new = mask(int(sys.argv[3]))
np.save(sys.argv[4], new)
print(json.dumps({"seed42_reproduces": True, "seed": int(sys.argv[3]), "selected": int(new.sum()),
                  "overlap_with_seed42": int((new & m42).sum()), "sha256": hashlib.sha256(open(sys.argv[4], "rb").read()).hexdigest()}))
