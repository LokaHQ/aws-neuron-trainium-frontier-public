"""Uniform source-document exposure cap; original tokens and fixed BOS only."""


def _r117_rng(rank=0):
    """Use independent data randomness without advancing the model RNG."""
    import numpy as np
    return np.random.default_rng(np.random.SeedSequence([42, int(rank)]))


def _r117_units(tokens, rng, weights=None):
    """Retain short documents, or two disjoint source spans totaling 2048 tokens."""
    if not tokens:
        raise ValueError("Expected a nonempty BOS-prefixed source document")
    if weights is not None and len(tokens) != len(weights):
        raise ValueError("Source token/weight length mismatch")
    if len(tokens) <= 2048:
        yield tokens, weights
        return
    body = len(tokens) - 1
    for part in range(2):
        lo, hi = part * body // 2, (part + 1) * body // 2
        start = int(rng.integers(lo, hi - 1023 + 1)) + 1
        unit = [tokens[0]] + list(tokens[start:start + 1023])
        selected = None if weights is None else [0.0] + list(weights[start:start + 1023])
        yield unit, selected
