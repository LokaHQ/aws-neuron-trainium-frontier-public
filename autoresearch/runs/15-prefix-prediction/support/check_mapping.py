"""Check only the static vocabulary map and proposed objective mathematics."""

import hashlib
import json
import struct
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from prefix_map import build_prefix_map, prefix_weight

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from prepare import TOKENIZER_DIR, Tokenizer, verify_tokenizer_cache  # noqa: E402


def brute_force(vocabulary, size):
    """Independent descending byte-length search, without sorted ancestors."""
    table = [-1] * size
    for token, token_id in vocabulary.items():
        for length in range(len(token) - 1, 0, -1):
            if token[:length] in vocabulary:
                table[token_id] = vocabulary[token[:length]]
                break
    return table


def check_objective():
    """Compare proposed weighted CE gradients to an independent FP64 formula."""
    generator = torch.Generator().manual_seed(511)
    z = torch.randn(7, 11, generator=generator, dtype=torch.float64) * 19
    primary = torch.tensor([0, 1, 2, 3, 4, 5, 6])
    auxiliary = torch.tensor([-1, 1, 3, -1, 4, 0, 8])
    valid = auxiliary >= 0
    for weight in (0.0, 0.125, 0.25):
        logits = z.clone().requires_grad_()
        capped = 10 * torch.tanh(logits / 10)
        rows = F.cross_entropy(capped, primary, reduction="none")
        aux_rows = F.cross_entropy(capped, auxiliary, ignore_index=-1, reduction="none")
        loss = (rows + weight * aux_rows).mean()
        loss.backward()
        p = capped.detach().softmax(-1)
        reference = p * (1 + weight * valid[:, None])
        reference[torch.arange(7), primary] -= 1
        reference[torch.arange(7)[valid], auxiliary[valid]] -= weight
        reference *= (1 - torch.tanh(z / 10).square()) / 7
        torch.testing.assert_close(logits.grad, reference, rtol=2e-12, atol=2e-12)
        expected = (
            capped.detach().logsumexp(-1) - capped.detach()[torch.arange(7), primary]
        )
        expected[valid] += weight * (
            capped.detach().logsumexp(-1)[valid]
            - capped.detach()[torch.arange(7)[valid], auxiliary[valid]]
        )
        torch.testing.assert_close(
            loss.detach(), expected.mean(), rtol=2e-12, atol=2e-12
        )
        assert torch.isfinite(logits.grad).all()
        if weight == 0:
            torch.testing.assert_close(
                loss, F.cross_entropy(capped, primary), rtol=0, atol=0
            )
    for budget in (1800, 14400):
        assert [
            prefix_weight(t * budget, budget) for t in (0, 1 / 3, 1 / 2, 2 / 3, 1)
        ] == [0.25, 0.25, 0.125, 0, 0]


def main():
    """Read verified organizer tokenizer only; no corpus or accelerator access."""
    verify_tokenizer_cache()
    enc = Tokenizer.from_directory(TOKENIZER_DIR).enc
    vocab = enc._mergeable_ranks
    before = torch.random.get_rng_state().clone()
    started = time.perf_counter()
    table = build_prefix_map(vocab, enc.n_vocab)
    build_seconds = time.perf_counter() - started
    assert table == brute_force(vocab, enc.n_vocab)
    by_id = {i: b for b, i in vocab.items()}
    for token_id, parent in enumerate(table):
        if parent >= 0:
            assert parent != token_id
            assert by_id[token_id].startswith(by_id[parent])
            assert 0 < len(by_id[parent]) < len(by_id[token_id])
    for special_id in enc._special_tokens.values():
        assert table[special_id] == -1
    # Byte prefixes can end within a Unicode character; replacement decoding
    # must not collapse distinct invalid UTF-8 byte tokens.
    fixture = {
        b"": 0,
        b"a": 1,
        b"ab": 2,
        b"abc": 3,
        b"b": 4,
        b"\xe2": 5,
        b"\xe2\x82": 6,
        b"\xe2\x82\xac": 7,
        b"\xff": 8,
    }
    assert build_prefix_map(fixture, 10) == [-1, -1, 1, 2, -1, -1, 5, 6, -1, -1]
    assert build_prefix_map({}, 3) == [-1, -1, -1]
    for invalid in ({b"a": 0, b"b": 0}, {b"a": -1}, {b"a": 3}):
        try:
            build_prefix_map(invalid, 3)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid vocabulary was accepted")
    assert torch.equal(before, torch.random.get_rng_state())
    check_objective()
    receipt = {
        "status": "passed-static-map-and-FP64-objective-only",
        "vocab_size": enc.n_vocab,
        "mergeable_tokens": len(vocab),
        "special_tokens": len(enc._special_tokens),
        "eligible_prefix_targets": sum(i >= 0 for i in table),
        "ineligible_prefix_targets": sum(i < 0 for i in table),
        "prefix_map_int32_le_sha256": hashlib.sha256(
            struct.pack(f"<{len(table)}i", *table)
        ).hexdigest(),
        "tokenizer_sha256": hashlib.sha256(
            (TOKENIZER_DIR / "tokenizer.pkl").read_bytes()
        ).hexdigest(),
        "token_bytes_sha256": hashlib.sha256(
            (TOKENIZER_DIR / "token_bytes.pt").read_bytes()
        ).hexdigest(),
        "local_build_seconds": build_seconds,
        "checks": [
            "All fixed vocabulary entries match independent descending byte-prefix reference",
            "Special/empty/one-byte/missing/multibyte/invalid-UTF8/duplicate/out-of-range cases",
            "No corpus access, tokenizer edits, global RNG advancement or accelerator work",
            "FP64 weighted CE/loss/gradient with missing and duplicate target columns; weight-zero exact",
            "1800/14400 elapsed-time weight endpoints and midpoint",
        ],
        "limitations": "No trainer/NKI integration, native/device fixture, gradient/rankhash, memory, speed or quality evidence",
    }
    Path(__file__).with_name("mapping-checks.json").write_text(
        json.dumps(receipt, indent=2) + "\n"
    )
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
