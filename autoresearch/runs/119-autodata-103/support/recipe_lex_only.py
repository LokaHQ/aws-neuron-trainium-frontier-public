"""(119) Lexical-only ablation of AutoData's core_gemini3pro_step93 recipe: the same 2/3 uniform backbone and 1/3 repair
from 5x candidates, but no model annotations. Qwen perplexity and the WebOrganizer topic are dropped; the 96 topic x
length cells become 24 length bins; candidates outside the 5-95% band of characters per token or of summed distinct
1-5-gram ratio (both over nanochat-BPE ids, i.e. computable from the text and the run's tokenizer) are dropped, and the
rest rank by distinctness within their bin. Diagnostic stand-in built from the bank's lexical columns; a submittable
version computes the same columns inside the timed run.
Usage: AUTODATA_FEATURES_DIR=... python -I run_recipe.py recipe_lex_only.py BUDGET OUT.npy (or build_mask.py)"""
import os
import numpy as np

META = os.environ.get("AUTODATA_FEATURES_DIR", "")
BINS = 24


def select_docs(budget: int, seed: int = 42) -> np.ndarray:
    tokens = np.load(os.path.join(META, "doc_tokens.npy"), mmap_mode="r")
    n = len(tokens)
    rng = np.random.default_rng(seed)
    n_backbone = int(budget * 2 / 3)
    n_repair = budget - n_backbone
    chosen = rng.choice(n, size=n_backbone + 5 * n_repair, replace=False)
    backbone, cand = chosen[:n_backbone], np.sort(chosen[n_backbone:])
    c_tok = np.asarray(tokens[cand])
    c2t = np.load(os.path.join(META, "doc_chars.npy"), mmap_mode="r")[cand] / np.maximum(c_tok, 1)
    dist = np.load(os.path.join(META, "avg_distinct_ngram_bpe.npy"), mmap_mode="r")[cand]
    edges = np.percentile(c_tok, np.linspace(0, 100, BINS + 1))
    edges[0] -= 1
    edges[-1] += 1
    scores = np.full(cand.size, -1.0, dtype=np.float32)
    for b in range(BINS):
        idx = np.flatnonzero((c_tok > edges[b]) & (c_tok <= edges[b + 1]))
        if idx.size < 10:
            scores[idx] = 0.5
            continue
        r, d = c2t[idx], dist[idx]
        ok = ((r >= np.percentile(r, 5)) & (r <= np.percentile(r, 95)) & ~np.isnan(d)
              & (d >= np.nanpercentile(d, 5)) & (d <= np.nanpercentile(d, 95)))
        v = idx[ok]
        if v.size:
            scores[v] = (np.argsort(np.argsort(d[ok])) + 1) / v.size
    repair = cand[np.argsort(scores)[-n_repair:]]
    return np.sort(np.concatenate([backbone, repair])).astype(np.int64)
