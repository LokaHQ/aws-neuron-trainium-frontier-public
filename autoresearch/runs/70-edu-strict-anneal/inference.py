"""Phase 2 CORE inference adapter for the baseline checkpoint.

The trusted scorer owns prompt construction, batching and metric computation. This
module only loads the submitted causal model and exposes the worker metadata required
by the official evaluator.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

import torch
import torch.distributed as dist

import prepare


EVAL_SEQ_LEN = 1024


def _load_training_module():
    """Import this run's training source without relying on the process cwd."""
    source = Path(__file__).resolve().with_name("train.py")
    name = "_inference_train_" + hashlib.sha256(str(source).encode()).hexdigest()[:16]
    spec = importlib.util.spec_from_file_location(name, source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import this run's training source: {source}")
    module = importlib.util.module_from_spec(spec)
    # Dataclasses in train.py resolve their annotations through sys.modules.
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return module


class ModelWrapper(torch.nn.Module):
    """Minimal interface consumed by the trusted CORE evaluator."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model
        self.max_seq_len = EVAL_SEQ_LEN

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.shape[1] > EVAL_SEQ_LEN:
            raise ValueError("competition evaluation is limited to 1024 tokens")
        return self.model(input_ids)

    def get_eval_worker(self) -> dict[str, int | bool]:
        """Expose one replicated evaluation worker per distributed rank."""
        if dist.is_available() and dist.is_initialized():
            rank = dist.get_rank()
            world_size = dist.get_world_size()
        else:
            rank = 0
            world_size = 1
        return {
            "worker_id": rank,
            "worker_count": world_size,
            "is_leader": True,
        }


def load_for_eval(checkpoint_path: str, device: torch.device) -> ModelWrapper:
    """Load the same model trained by this run for trusted CORE scoring.

    The wrapper performs no evaluation or participant-controlled warmup. The strong
    training source documents whole-model Neuron compilation as unsupported, so CORE
    uses its safe eager inference path and owns any fixed-shape warmup it needs.
    """
    prepare.ensure_tokenizer(build_if_missing=False)
    source = Path(__file__).resolve().with_name("train.py")
    try:
        train = _load_training_module()
        hook = getattr(train, "load_for_eval", None)
        if not callable(hook):
            raise RuntimeError("train.py must provide load_for_eval(checkpoint_path, device)")
        model = hook(checkpoint_path, device)
        if model.config.sequence_len < EVAL_SEQ_LEN:
            raise ValueError("checkpoint must support the fixed 1024-token evaluation length")
    except Exception as exc:
        raise RuntimeError(f"Cannot load checkpoint {checkpoint_path!r} with {source}") from exc
    return ModelWrapper(model)
