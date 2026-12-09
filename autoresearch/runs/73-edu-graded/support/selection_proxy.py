"""Distribution-shift proxy for document-selection rules, on training shards only (CPU).

For each rule, a smoothed token-bigram model is estimated from an equal token budget of the documents the rule keeps
from training shard 0, and its bits per byte are measured on unfiltered documents of training shard 1. The increase
over an unselected sample of the same size estimates how far the rule moves the training mix away from the unfiltered
distribution that official BPB is measured on. It says nothing about capability or CORE, and a bigram model does not
see the longer-context benefit that run 62's length rule targets. Evaluation shards are never read.
    uv run python autoresearch/runs/73-edu-graded/support/selection_proxy.py
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq

RUN = Path(__file__).resolve().parents[1]
REPO = RUN.parents[2]
sys.path.insert(0, str(REPO))
import prepare  # noqa: E402

HELD_DOCUMENTS = 12_000
MAX_TOKENS = 14_000_000
BETA = 50.0   # bigram-to-unigram interpolation weight, fixed for every rule
SEEDS = (0, 1, 2)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def kept_mask(docs, select, batch=128):
    kept = []
    for i in range(0, len(docs), batch):
        kept.extend(select(docs[i:i + batch])[0])
    keep = set(kept)
    return np.array([d in keep for d in docs])


def main():
    runs = RUN.parent
    r62 = load('_proxy62', runs / '62-data-select/train.py')
    r63 = load('_proxy63', runs / '63-edu-filter/train.py')
    r71 = load('_proxy71', runs / '71-length-strict/train.py')
    r72 = load('_proxy72', runs / '72-clean-length/train.py')
    r73 = load('_proxy73', RUN / 'train.py')
    r74 = load('_proxy74', runs / '74-edu-anneal/train.py')
    pool = pq.read_table(prepare.DATA_DIR / prepare.shard_filename(0)).column('text').to_pylist()
    held = pq.read_table(prepare.DATA_DIR / prepare.shard_filename(1)).column('text').to_pylist()[:HELD_DOCUMENTS]
    tokenizer = prepare.Tokenizer.from_directory()
    bos = tokenizer.get_bos_token_id()
    pool_tokens = [np.asarray(t, dtype=np.int64) for t in tokenizer.encode(pool, prepend=bos, num_threads=8)]
    held_tokens = np.concatenate([np.asarray(t, dtype=np.int64) for t in tokenizer.encode(held, prepend=bos,
                                                                                          num_threads=8)])
    held_bytes = sum(len(d.encode('utf-8')) for d in held)
    lengths = np.array([len(t) for t in pool_tokens])
    vocab = prepare.TOKENIZER_VOCAB_SIZE

    words = np.array([len(d.split()) for d in pool])
    scores = np.array([r63._select_score(d) for d in pool])
    junk = np.array([r63._select_junk(d, d.split()) for d in pool])
    base62 = kept_mask(pool, r62._select_documents)
    r74._SELECT_STATE['progress'] = 1.0
    rules = {
        'unselected': np.ones(len(pool), dtype=bool),
        '62-data-select': base62,
        '63-edu-filter': kept_mask(pool, r63._select_documents),
        '71-length-strict': kept_mask(pool, r71._select_documents),
        '72-clean-length': kept_mask(pool, r72._select_documents),
        '73-edu-graded': kept_mask(pool, r73._select_documents),
        '74-edu-anneal cooldown': kept_mask(pool, r74._select_documents),
        '62 + junk-free score >= 1': base62 & ~junk & (scores >= 1),
        '62 + junk-free score >= 2': base62 & ~junk & (scores >= 2),
        '62 + junk-free score >= 4': base62 & ~junk & (scores >= 4),
    }
    r74._SELECT_STATE['progress'] = 0.0
    budget = int(min(MAX_TOKENS, 0.95 * min(lengths[m].sum() for m in rules.values())))
    held_pairs = held_tokens[:-1] * vocab + held_tokens[1:]

    def bits_per_byte(mask, seed):
        order = np.flatnonzero(mask)
        np.random.default_rng(seed).shuffle(order)
        order = order[:np.searchsorted(np.cumsum(lengths[order]), budget) + 1]
        tokens = np.concatenate([pool_tokens[i] for i in order])
        unigram = np.bincount(tokens, minlength=vocab) + 1.0
        unigram /= unigram.sum()
        pairs, counts = np.unique(tokens[:-1] * vocab + tokens[1:], return_counts=True)
        context = np.bincount(tokens[:-1], minlength=vocab).astype(np.float64)
        position = np.minimum(np.searchsorted(pairs, held_pairs), len(pairs) - 1)
        pair_counts = np.where(pairs[position] == held_pairs, counts[position], 0)
        nxt = held_tokens[1:]
        prob = (pair_counts + BETA * unigram[nxt]) / (context[held_tokens[:-1]] + BETA)
        return float(-np.log2(prob).sum() / held_bytes)

    reference = [bits_per_byte(rules['unselected'], s) for s in SEEDS]
    results = {}
    for name, mask in rules.items():
        values = [bits_per_byte(mask, s) for s in SEEDS]
        high = (mask & ~junk & (scores >= 3))
        results[name] = {
            'documents_kept_fraction': float(mask.mean()),
            'word_share_kept': float(words[mask].sum() / words.sum()),
            'score3_share_of_kept_words': float(words[high].sum() / words[mask].sum()),
            'bigram_bits_per_byte': float(np.mean(values)),
            'shift_vs_unselected': float(np.mean(values) - np.mean(reference)),
        }
    out = {'scope': 'CPU proxy on training shards 0 (selection pool) and 1 (first 12,000 unfiltered documents); '
                    'no evaluation shard, model training or CORE data',
           'token_budget_per_rule': budget, 'interpolation_beta': BETA, 'seeds': list(SEEDS),
           'unselected_seed_spread': float(max(reference) - min(reference)),
           'rules': results}
    (RUN / 'artifacts/selection-proxy.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
