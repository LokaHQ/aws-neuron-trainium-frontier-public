"""Derive a proper-byte-prefix target map from an existing fixed vocabulary."""


def build_prefix_map(byte_to_id: dict[bytes, int], vocab_size: int) -> list[int]:
    """Return longest proper token prefixes, with -1 for absent/special entries.

    Args:
        byte_to_id: Existing mergeable vocabulary; never decoded Unicode strings.
        vocab_size: Size of the complete vocabulary, including special tokens.

    Returns:
        A dense ID-indexed map. Unlisted IDs, empty tokens and tokens without a
        nonempty proper vocabulary prefix have target -1.

    Raises:
        ValueError: The vocabulary has duplicate or out-of-range token IDs.
    """
    ids = list(byte_to_id.values())
    if vocab_size <= 0 or len(set(ids)) != len(ids):
        raise ValueError("Vocabulary size must be positive and mergeable IDs unique")
    if any(not isinstance(b, bytes) for b in byte_to_id):
        raise ValueError("Prefix mapping requires byte vocabulary keys")
    if any(not isinstance(i, int) or not 0 <= i < vocab_size for i in ids):
        raise ValueError("Mergeable token ID outside the fixed vocabulary")
    table = [-1] * vocab_size
    ancestors: list[tuple[bytes, int]] = []
    for token, token_id in sorted(byte_to_id.items()):
        if not token:
            continue
        while ancestors and not token.startswith(ancestors[-1][0]):
            ancestors.pop()
        if ancestors:
            table[token_id] = ancestors[-1][1]
        ancestors.append((token, token_id))
    return table


def prefix_weight(elapsed_seconds: float, budget_seconds: float) -> float:
    """Use .25 for the first third, linearly end at two thirds, then zero."""
    if budget_seconds <= 0:
        raise ValueError("Training budget must be positive")
    fraction = max(0.0, elapsed_seconds) / budget_seconds
    return 0.25 * min(1.0, max(0.0, 2.0 - 3.0 * fraction))
