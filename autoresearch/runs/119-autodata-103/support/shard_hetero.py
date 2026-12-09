import json
import numpy as np
F="/mnt/frontier-data/autodata-analysis/features/"
off=json.load(open(F+"shard_offsets.json"))
off=[o for o in off if o["shard_idx"]<6500]
end=off[-1]["offset"]+off[-1]["count"]
starts=np.array([o["offset"] for o in off]); counts=np.array([o["count"] for o in off])
seg=np.repeat(np.arange(len(off)),counts)
rng=np.random.default_rng(0)
def report(name, x):
    x=np.asarray(x[:end],dtype=np.float64)
    m=np.isfinite(x); x=np.where(m,x,np.nanmedian(x[m]))
    means=np.bincount(seg,weights=x)/counts
    perm=x[rng.permutation(end)]
    pmeans=np.bincount(seg,weights=perm)/counts
    r=means.std()/pmeans.std()
    top=np.sort(means)[-365:].mean(); first=means[:365].mean()
    print(f"{name:28s} pool={x.mean():9.4f} shard_sd={means.std():.5f} random_sd={pmeans.std():.5f} ratio={r:5.2f} best365_mean={top:9.4f} first365_mean={first:9.4f} best_gain_in_doc_sd={(top-x.mean())/x.std():+.4f}")
print("docs in shards 0-6499:", end)
for n in ["logppl_qwen","doc_tokens","avg_distinct_ngram_bpe","distinct_5gram_bpe"]:
    report(n, np.load(F+n+".npy",mmap_mode="r"))
tn=json.load(open(F+"topic_names.json")); fn=json.load(open(F+"format_names.json"))
t=np.load(F+"topic_id.npy",mmap_mode="r"); f=np.load(F+"format_id.npy",mmap_mode="r")
for k in [4,19,16,0]: report("topic="+tn[k], (t[:end]==k))
for k in [0,7,18,22]: report("format="+fn[k], (f[:end]==k))
