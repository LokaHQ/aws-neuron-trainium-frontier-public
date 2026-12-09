"""119 ablation checkpoints (diagnostic only; the collaborator 2026-10-31 ~19:40Z: measure what the 1 GiB n-gram store and the host
tables are worth on the 4 h runs). Writes a copy of SRC with
  ngram_off:  ngram.weights -> -1e4 (sigmoid 0: A = 1, no store mass, so q = p_model exactly)
  tables_off: every hostmem.<i>.weight -> 0 (the tables' zero-init state: the memory path adds nothing)
  both:       the two together
The source checkpoint is opened read-only (mmap, private) and never written. Usage: make_variant.py SRC DST MODE"""
import sys
import time

import torch

src, dst, mode = sys.argv[1:4]
assert mode in ("ngram_off", "tables_off", "both"), mode
t0 = time.time()
ck = torch.load(src, map_location="cpu", mmap=True, weights_only=False)
sd = ck["model_state"]
changed = []
if mode in ("ngram_off", "both"):
    w = sd["ngram.weights"]
    sd["ngram.weights"] = torch.full(w.shape, -1e4, dtype=w.dtype)
    changed.append("ngram.weights")
if mode in ("tables_off", "both"):
    ks = [k for k in sd if k.startswith("hostmem.") and k.endswith(".weight")]
    assert ks, "no host tables"
    for k in ks:
        v = sd[k]   # zero bits = +0.0 for fp32 / bf16 / float8_e4m3fn
        sd[k] = torch.zeros(v.numel() * v.element_size(), dtype=torch.uint8).view(v.dtype).reshape(v.shape)
        changed.append(k)
ck["meta"] = dict(ck.get("meta") or {}, ablation={"source": src, "mode": mode, "changed": changed})
torch.save(ck, dst)
print(f"{mode}: {len(changed)} tensors changed ({changed[0]} ...), wrote {dst} in {time.time() - t0:.0f} s")
