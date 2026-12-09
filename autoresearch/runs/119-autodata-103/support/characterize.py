import glob
import json
import numpy as np
M="/mnt/frontier-data/autodata-analysis/meta_train/"
tok=np.load(M+"doc_tokens.npy"); ppl=np.load(M+"logppl_qwen.npy"); ppl=np.where(np.isfinite(ppl),ppl,np.nanmedian(ppl))
div=np.load(M+"avg_distinct_ngram_bpe.npy"); top=np.load(M+"topic_id.npy"); fmt=np.load(M+"format_id.npy")
tn=json.load(open(M+"topic_names.json")); fn=json.load(open(M+"format_names.json"))
N=tok.size; ptop=np.bincount(top,minlength=24)/N; pfmt=np.bincount(fmt,minlength=24)/N
print(f"{'selection':42s} {'tok/doc':>8s} {'tokens':>7s} {'ppl':>6s} {'div':>6s} {'TV_topic':>8s} {'TV_fmt':>7s}  biggest format shifts")
print(f"{'POOL':42s} {tok.mean():8.0f} {tok.sum()/1e9:6.1f}B {ppl.mean():6.3f} {div.mean():6.3f}")
for f in sorted(glob.glob("selections/*.npy")):
    ids=np.load(f); t=np.bincount(top[ids],minlength=24)/ids.size; g=np.bincount(fmt[ids],minlength=24)/ids.size
    d=(g-pfmt); o=np.argsort(-np.abs(d))[:4]
    print(f"{f.split('/')[-1][9:-4]:42s} {tok[ids].mean():8.0f} {tok[ids].sum()/1e9:6.1f}B {ppl[ids].mean():6.3f} {div[ids].mean():6.3f} {0.5*np.abs(t-ptop).sum():8.3f} {0.5*np.abs(d).sum():7.3f}  "+", ".join(f"{fn[k]} {pfmt[k]*100:.1f}->{g[k]*100:.1f}%" for k in o))
