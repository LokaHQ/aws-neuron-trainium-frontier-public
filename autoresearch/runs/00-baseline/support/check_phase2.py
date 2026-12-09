"""Run a small CPU-only Phase 2 checkpoint and inference contract probe.

The probe creates a temporary 32K tokenizer cache and checkpoint, so it does not
download data or depend on a training shard. It exercises the baseline's sibling
training source through the same inference adapter used by CORE scoring.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[4]
TRAIN_PATH = ROOT / "autoresearch" / "runs" / "00-baseline" / "train.py"
INFERENCE_PATH = ROOT / "autoresearch" / "runs" / "00-baseline" / "inference.py"


def import_source(name: str, path: Path):
    """Import a source file under an isolated module name."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_test_tokenizer(prepare, cache_dir: Path):
    """Unpack and verify the shipped official 32K tokenizer into a temp cache."""
    tokenizer = prepare.ensure_tokenizer(build_if_missing=False)
    if tokenizer.get_vocab_size() != prepare.TOKENIZER_VOCAB_SIZE:
        raise RuntimeError("official tokenizer did not produce the Phase 2 vocabulary size")
    sample = "Phase 2 tokenizer round-trip: hello, world."
    if tokenizer.decode(tokenizer.encode(sample)) != sample:
        raise RuntimeError("official tokenizer encode/decode round-trip failed")
    data_dir = cache_dir / "data"
    if data_dir.exists() and list(data_dir.glob("*.parquet")):
        raise RuntimeError("CPU probe unexpectedly created training data files")
    return tokenizer


def main() -> None:
    """Validate baseline checkpoint loading, causality and CORE invariants."""
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(prefix="phase2-baseline-probe-") as temp_dir:
        cache_dir = Path(temp_dir) / "cache"
        cache_dir.mkdir()
        os.environ["NEURON_COMPETITION_R2_CACHE_DIR"] = str(cache_dir)

        # Import prepare only after the temporary cache path is configured.
        sys.path.insert(0, str(ROOT))
        import prepare

        tokenizer = load_test_tokenizer(prepare, cache_dir)
        train = import_source("_phase2_cpu_probe_train", TRAIN_PATH)
        inference = import_source("_phase2_cpu_probe_inference", INFERENCE_PATH)

        config = train.GPTConfig(
            sequence_len=1024,
            vocab_size=train.TOKENIZER_VOCAB_SIZE,
            n_layer=2,
            n_head=1,
            n_embd=16,
            use_bigram_hash=False,
            xsa_last_n=1,
            use_smear=True,
            use_ortho_init=False,
            value_embeds=1,
        )
        torch.manual_seed(42)
        source_model = train.GPT(config)
        source_model.init_weights()
        source_model.eval()

        checkpoint_path = cache_dir / "tiny.pt"
        torch.save(
            {
                "model_state": {
                    key: value.detach().cpu()
                    for key, value in source_model.state_dict().items()
                },
                "model_config": train.asdict(source_model.config),
                "meta": {"probe": True},
            },
            checkpoint_path,
        )

        wrapped = inference.load_for_eval(str(checkpoint_path), torch.device("cpu"))
        direct = train.load_for_eval(str(checkpoint_path), torch.device("cpu"))
        if wrapped.get_eval_worker() != {
            "worker_id": 0,
            "worker_count": 1,
            "is_leader": True,
        }:
            raise RuntimeError("unexpected single-rank CORE worker declaration")
        if wrapped.max_seq_len != config.sequence_len:
            raise RuntimeError("inference wrapper exposed the wrong maximum sequence length")
        try:
            wrapped(torch.zeros((1, 1025), dtype=torch.long))
        except ValueError:
            pass
        else:
            raise RuntimeError("inference wrapper accepted more than 1024 tokens")

        sibling_module = sys.modules[wrapped.model.__class__.__module__]
        if Path(sibling_module.__file__).resolve() != TRAIN_PATH.resolve():
            raise RuntimeError("inference adapter did not load its sibling baseline train.py")

        input_ids = torch.tensor(
            [[1, 2, 3, 4, 5, 6, 7, 8], [11, 12, 13, 14, 15, 16, 17, 18]],
            dtype=torch.long,
        )
        with torch.no_grad():
            torch.testing.assert_close(
                wrapped(input_ids), direct(input_ids), rtol=0, atol=0
            )

            future_changed = input_ids[:1].clone()
            future_changed[0, 6] += 1
            torch.testing.assert_close(
                wrapped(input_ids[:1])[:, :6], wrapped(future_changed)[:, :6], rtol=0, atol=0
            )

        from core_eval import evaluator

        snapshot = evaluator.snapshot_model_state(wrapped)
        evaluator.validate_inference_behavior(
            wrapped,
            torch.device("cpu"),
            tokenizer.get_vocab_size(),
            batch_sizes=(2,),
        )
        evaluator.assert_model_state_unchanged(wrapped, snapshot)

        print("CPU Phase 2 baseline probe: PASS")
        print("  tokenizer_vocab=32768")
        print("  evaluation_seq_len=1024")
        print("  checkpoint_logits=PASS")
        print("  causality=PASS")
        print("  official_validate_inference_behavior=PASS")
        print("  official_state_invariance=PASS")
        print("  numpy=" + np.__version__)


if __name__ == "__main__":
    main()
