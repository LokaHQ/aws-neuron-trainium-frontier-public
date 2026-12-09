"""(153: copy of run 146's core_traces.py with an optional --tasks filter; otherwise unchanged)
Per-example CORE traces of one checkpoint (the collaborator’s order 2026-10-29: "analyse the traces of the CORE results"). Uses the
trusted scorer's own setup and helpers unchanged (core_eval.score: runtime, task list, the 1337 shuffle, batch sizes, warm
compilation; core_eval.evaluator: EvalWorker assignment, prepare_example, stack_sequences, forward_model) and reproduces
evaluate_task's batch-size-1 scoring for every example, recording what the scorer discards: for multiple-choice and schema
tasks the chosen option and every option's mean loss, for language-modelling tasks the predicted and gold continuation
and the first wrong token. Analysis only: the checkpoint is not changed, nothing is trained, nothing from CORE enters any
training data. Each worker leader writes OUT_DIR/rank<r>.jsonl. Not a score: core.json from evaluate_core.sh is the score.
Usage (repository root): torchrun --standalone --nproc_per_node=64 -m ... core_traces.py --checkpoint P --out-dir D
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.distributed as dist

import prepare
from core_eval.evaluator import EvalWorker, forward_model, get_max_tokens, prepare_example, stack_sequences
from core_eval.score import compile_batch_sizes, import_inference_module, init_runtime, load_tasks, warm_compile


@torch.no_grad()
def trace(model, tokenizer, data, device, meta, idx, max_tokens, leader):
    tokens, start_idxs, end_idxs, gold = prepare_example(idx, tokenizer, data, meta, max_tokens)
    pad_to = max_tokens if device.type == "neuron" else None
    ids_cpu = stack_sequences(tokens, tokenizer.get_bos_token_id(), pad_to=pad_to)
    dtype = torch.int32 if device.type == "neuron" else ids_cpu.dtype
    ids = ids_cpu.to(dtype=dtype, device=device)
    lm = meta["task_type"] == "language_modeling"
    target = None if lm else ids_cpu[:, 1:].contiguous().to(dtype=dtype, device=device)
    losses, outputs = forward_model(model, ids, tokenizer.get_vocab_size(), target_ids=target, need_losses=not lm,
                                    require_outputs=leader)
    if not leader:
        return None
    if lm:
        si, ei = start_idxs[0], end_idxs[0]
        pred = outputs[0].argmax(dim=-1).cpu()[si - 1:ei - 1]
        gold_ids = ids_cpu[0, si:ei]
        wrong = (pred != gold_ids).nonzero().flatten().tolist()
        return {"correct": not wrong, "pred": tokenizer.decode(pred.tolist()), "gold": tokenizer.decode(gold_ids.tolist()),
                "gold_tokens": ei - si, "first_wrong": wrong[0] if wrong else None, "context_tokens": si}
    means = [losses[j, si - 1:ei - 1].mean().item() for j, (si, ei) in enumerate(zip(start_idxs, end_idxs))]
    if not all(math.isfinite(v) for v in means):
        raise FloatingPointError("non-finite option losses")
    choice = means.index(min(means))
    return {"correct": choice == gold, "choice": choice, "gold": gold, "losses": [round(v, 5) for v in means],
            "context_tokens": len(tokens[0])}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--inference-py", default="autoresearch/runs/146-xolt3-hm8-119/inference.py")
    ap.add_argument("--bundle-dir", type=Path, default=Path.home() / ".cache/neuron_competition_r2/eval_bundle")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tasks", default="", help="(153) comma list of task labels to trace (default all)")
    args = ap.parse_args()
    device = init_runtime("")
    bundle = args.bundle_dir.resolve()
    tasks, _ = load_tasks(bundle)
    if args.tasks:   # (153) subset; warm compile then covers only their batch sizes
        keep = set(args.tasks.split(","))
        tasks = [t for t in tasks if t["label"] in keep]
        assert {t["label"] for t in tasks} == keep, keep
    tokenizer = prepare.ensure_tokenizer(build_if_missing=False)
    model = import_inference_module(Path(args.inference_py)).load_for_eval(args.checkpoint, device)
    worker = EvalWorker.from_model(model)
    worker.validate_global(device)
    warm_compile(model, device, compile_batch_sizes(tasks, bundle, -1), prepare.TOKENIZER_VOCAB_SIZE, worker)
    max_tokens = get_max_tokens(model, device)
    rank = dist.get_rank() if dist.is_initialized() else 0
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = open(args.out_dir / f"rank{rank}.jsonl", "w") if worker.is_leader else None
    t0 = time.time()
    for task in tasks:
        meta = {"task_type": task["icl_task_type"], "dataset_uri": task["dataset_uri"],
                "num_fewshot": task["num_fewshot"][0], "continuation_delimiter": task.get("continuation_delimiter", " ")}
        with (bundle / "eval_data" / meta["dataset_uri"]).open(encoding="utf-8") as handle:
            data = [json.loads(line) for line in handle if line.strip()]
        random.Random(1337).shuffle(data)
        for idx in worker.example_indices(len(data)):
            row = trace(model, tokenizer, data, device, meta, idx, max_tokens, worker.is_leader)
            if out is not None:
                out.write(json.dumps({"task": task["label"], "idx": idx, **row}) + "\n")
        if out is not None:
            out.flush()
        if rank == 0:
            print(f"{time.time() - t0:7.1f}s {task['label']}", flush=True)
    if out is not None:
        out.close()
    if dist.is_initialized():
        dist.barrier()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
