"""Per-example CORE dump for run 99 (analysis only, no scoring change).

Wraps the unchanged ``core_eval.score`` entry point. The only difference from the
trusted path is that ``evaluate_examples_batched`` is replaced by a copy that also
records, for every example, what the model chose. The returned correctness list is
computed exactly as in ``core_eval/evaluator.py``; language-modeling examples use the
already-warmed ``need_losses=True`` batch-1 graph so that gold-token NLL is available.

Each worker leader appends JSON lines to ``$CORE_DUMP_DIR/rank<R>.jsonl``.
Run with torchrun exactly like ``support/evaluate_core.sh`` (see ``core_dump99.sh``).
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist

from core_eval import evaluator, score

_OUT_DIR = Path(os.environ["CORE_DUMP_DIR"])
_FILES: dict[int, object] = {}


def _sink():
    rank = dist.get_rank() if dist.is_initialized() else 0
    if rank not in _FILES:
        _OUT_DIR.mkdir(parents=True, exist_ok=True)
        _FILES[rank] = (_OUT_DIR / f"rank{rank}.jsonl").open("a", encoding="utf-8")
    return _FILES[rank]


@torch.no_grad()
def evaluate_examples_batched_dump(
    model, tokenizer, data, device, task_meta, indices, max_tokens,
    deadline=None, require_outputs=True,
):
    ev = evaluator
    ev._check_deadline(deadline)
    task_type = task_meta["task_type"]
    prepared = [ev.prepare_example(i, tokenizer, data, task_meta, max_tokens) for i in indices]
    all_tokens, info = [], []
    for tokens, starts, ends, gold in prepared:
        info.append((len(all_tokens), len(tokens), starts, ends, gold))
        all_tokens.extend(tokens)
    pad_to = max_tokens if device.type == "neuron" else None
    input_ids_cpu = ev.stack_sequences(all_tokens, tokenizer.get_bos_token_id(), pad_to=pad_to)
    dtype = torch.int32 if device.type == "neuron" else input_ids_cpu.dtype
    input_ids = input_ids_cpu.to(dtype=dtype, device=device)
    is_lm = task_type == "language_modeling"
    # LM examples also take the loss path (batch 1, warmed by warm_compile) for gold NLL.
    need_losses = True
    target_ids = input_ids_cpu[:, 1:].contiguous().to(dtype=dtype, device=device)
    losses, outputs = ev.forward_model(
        model, input_ids, tokenizer.get_vocab_size(), target_ids=target_ids,
        need_losses=need_losses, require_outputs=require_outputs,
    )
    ev._check_deadline(deadline)
    if not require_outputs:
        return []
    results = []
    sink = _sink()
    for example, (row_start, row_count, starts, ends, gold) in zip(indices, info):
        record = {
            "task": task_meta["dataset_uri"], "type": task_type, "idx": example,
            "gold": gold, "seq_len": [e for e in ends],
            "cropped": [len(all_tokens[row_start + j]) >= max_tokens for j in range(row_count)],
        }
        if is_lm:
            si, ei = starts[0], ends[0]
            preds = outputs[row_start].argmax(dim=-1).cpu()[si - 1:ei - 1]
            actual = input_ids_cpu[row_start, si:ei]
            ok = bool((preds == actual).all().item())
            record.update(
                correct=ok, start=si, end=ei, pred=preds.tolist(), actual=actual.tolist(),
                nll=losses[row_start, si - 1:ei - 1].tolist(),
            )
        else:
            mean_losses = [losses[row_start + j, si - 1:ei - 1].mean().item()
                           for j, (si, ei) in enumerate(zip(starts, ends))]
            if not all(math.isfinite(v) for v in mean_losses):
                raise FloatingPointError("CORE answer selection received non-finite losses")
            ok = mean_losses.index(min(mean_losses)) == gold
            sum_losses = [losses[row_start + j, si - 1:ei - 1].sum().item()
                          for j, (si, ei) in enumerate(zip(starts, ends))]
            record.update(
                correct=bool(ok), pred=mean_losses.index(min(mean_losses)),
                mean_loss=mean_losses, sum_loss=sum_losses,
                span=[e - s for s, e in zip(starts, ends)],
            )
        sink.write(json.dumps(record) + "\n")
        results.append(ok)
    sink.flush()
    return results


evaluator.evaluate_examples_batched = evaluate_examples_batched_dump

if __name__ == "__main__":
    score.main()
