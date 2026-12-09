"""Check the frozen f5r package on CPU without training data or device work."""

from __future__ import annotations

import ast
import builtins
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[4]
PACKAGE = ROOT / "autoresearch/runs/153-qapack-152/artifacts/submission-f5r-20261103-01"
sys.path.insert(0, str(ROOT))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    """Verify file identity, adaptive reserves, and active inference contracts."""
    torch.set_num_threads(2)
    manifest = json.loads((PACKAGE / "manifest.json").read_text())
    for name in ("train.py", "inference.py"):
        data = (PACKAGE / name).read_bytes()
        assert len(data) == manifest[name]["bytes"]
        assert hashlib.sha256(data).hexdigest() == manifest[name]["sha256"]
        ast.parse(data, feature_version=(3, 11))
    with tempfile.TemporaryDirectory(prefix="f5r-cpu-") as temp:
        os.environ["NEURON_COMPETITION_R2_CACHE_DIR"] = temp
        import prepare
        from core_eval import evaluator

        prepare.ensure_tokenizer(build_if_missing=False)
        byte_counts = prepare.get_token_bytes(device="cpu")
        assert torch.where(byte_counts == 0)[0].tolist() == list(range(32759, 32768))
        # CPU hosts lack NKI; these decorators are never executed by this check.
        # Leave _NKI_AVAILABLE false so all model computation follows CPU paths.
        try:
            import nki  # noqa: F401
        except ImportError:
            builtins.nki = SimpleNamespace(jit=lambda function: function)
        train = load("_f5r_review_train", PACKAGE / "train.py")
        inference = load("_f5r_review_inference", PACKAGE / "inference.py")
        assert train.COMPUTE_DTYPE == torch.bfloat16
        assert train.EVAL_COMPUTE_DTYPE == torch.float32
        assert train.R153_SAVE_PROBE_GB == 8
        assert train.R153_LOGIT_T == 1
        assert train.R153_ZB_MASK

        # Simulate elapsed disk-write times; write only 8 KiB to disposable storage.
        fake = SimpleNamespace(
            named_parameters=lambda: [], named_buffers=lambda: [],
            config=SimpleNamespace(hostmem_heads=len(train.HOSTMEM_HEADS)),
        )
        size = train._r153_ckpt_bytes(fake)
        assert size == 16 * 201326592 * 64
        reserves = {}
        for speed in (0.1, 0.3, 0.57, 1.5, 3.0):
            duration = (8 << 30) / (speed * 1e9)
            with patch.object(train.torch, "randint", return_value=torch.zeros(256, dtype=torch.uint8)), patch.object(
                train.time, "monotonic", side_effect=[0.0, duration]
            ):
                reserve = train._r153_save_reserve(Path(temp), fake, 396.33)
            expected = max(396.33, 120 + 1.3 * size / 1e9 / min(speed, 1.5))
            assert abs(reserve - expected) < 1e-8
            assert not list(Path(temp).glob(".r153-save-probe-*"))
            reserves[str(speed)] = reserve
        with patch.object(train, "_r153_ckpt_bytes", side_effect=OSError("simulated probe failure")):
            assert train._r153_save_reserve(Path(temp), fake, 396.33) == 396.33

        config = train.GPTConfig(
            sequence_len=1024, vocab_size=32768, n_layer=2, n_head=1, n_embd=16,
            use_bigram_hash=False, xsa_last_n=1, use_smear=True, use_ortho_init=False,
            value_embeds=1, hostmem_heads=1, hostmem_rows=32, hostmem_dim=8,
            hostmem_prime=31, hostmem_spec=((3, 5),), hostmem_table_fp8=True,
            ngram_orders=(2,), ngram_buckets=64, ngram_topm=1, ngram_format="v2+prev",
        )
        torch.manual_seed(42)
        model = train.GPT(config)
        model.init_weights()
        with torch.no_grad():
            model.hostmem[0].weight.copy_(torch.randn(32, 8).to(torch.float8_e4m3fn))
            ids = np.array([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=np.int64)
            hashes, valid = train.ngram_hashes(ids, (2,))
            keys = hashes[2][valid[2]] & np.uint64(0xFFFFFFFFFFFF8000)
            table, _ = train.ngram2_build_table(64, keys, np.full(keys.size, 9), np.full(keys.size, 20), np.ones(keys.size))
            model.ngram.table.copy_(torch.from_numpy(table))
            model.ngram.weights.zero_()
            assert model.ngram.ready()
            assert train.ngram21_lookup(table, ids, 2, False)[0].any()
        checkpoint = Path(temp) / "tiny.pt"
        train.save_checkpoint(checkpoint, model, {"cpu_review": True})
        wrapped = inference.load_for_eval(str(checkpoint), torch.device("cpu"))
        assert wrapped.get_eval_worker() == {"worker_id": 0, "worker_count": 1, "is_leader": True}
        snapshot = evaluator.snapshot_model_state(wrapped)
        with torch.no_grad():
            x = torch.from_numpy(ids)
            logits = wrapped(x)
            assert logits.dtype == torch.float32 and logits.shape == (1, 8, 32768)
            assert (logits[..., 32759:] == -10000).all()
            changed = x.clone()
            changed[0, 6] += 1
            torch.testing.assert_close(logits[:, :6], wrapped(changed)[:, :6], rtol=0, atol=0)
            evaluator.validate_inference_behavior(wrapped, torch.device("cpu"), 32768, batch_sizes=(2,))
        evaluator.assert_model_state_unchanged(wrapped, snapshot)
        try:
            wrapped(torch.zeros((1, 1025), dtype=torch.long))
        except ValueError:
            pass
        else:
            raise AssertionError("accepted sequence length above 1024")
        print(json.dumps({"status": "PASS", "reserves_seconds_host_tables_only": reserves,
                          "inference": "FP32; causal; batch-independent; state-preserving; active FP8 host and v2+prev store",
                          "limitations": "CPU checks; simulated I/O speeds; no full f5r checkpoint or CORE timing"}, indent=2))


if __name__ == "__main__":
    main()
