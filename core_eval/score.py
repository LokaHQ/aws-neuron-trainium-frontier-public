"""
Trusted Round 2 CORE scorer.

The participant supplies train.py, inference.py, and a checkpoint. Prompt
construction, task data, batching, centered-score computation, and aggregation
remain organizer-owned.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import random
import sys
import threading
import time
from pathlib import Path

import torch
import torch.distributed as dist
import yaml

ROUND2_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROUND2_ROOT))

import prepare
from core_eval.evaluator import (
    EvalWorker,
    assert_model_state_unchanged,
    evaluate_task,
    forward_model,
    get_max_tokens,
    snapshot_model_state,
    validate_inference_behavior,
)


DEFAULT_SETUP_TIMEOUT_SECONDS = 60 * 60


def init_runtime(requested_device: str) -> torch.device:
    if requested_device:
        device = torch.device(requested_device)
    elif torch.cuda.is_available():
        device = torch.device("cuda", int(__import__("os").environ.get("LOCAL_RANK", "0")))
    else:
        try:
            device = torch.device("neuron")
        except Exception:
            device = torch.device("cpu")

    have_dist_env = all(key in __import__("os").environ for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE"))
    if have_dist_env and not dist.is_initialized():
        if device.type == "cuda":
            torch.cuda.set_device(device)
            dist.init_process_group("nccl", device_id=device)
        elif device.type == "neuron":
            dist.init_process_group("neuron")
        else:
            dist.init_process_group("gloo")
    return device


def import_inference_module(path: Path):
    path = path.resolve()
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("neuron_competition_r2_inference", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import inference module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_tasks(bundle_dir: Path):
    with (bundle_dir / "core.yaml").open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    baselines = {}
    with (bundle_dir / "eval_meta_data.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            baselines[row["Eval Task"]] = float(row["Random baseline"])
    return config["icl_tasks"], baselines


def compile_batch_sizes(tasks, bundle_dir: Path, max_per_task: int) -> list[int]:
    """Return the distinct model batch sizes used by the fixed CORE bundle."""
    # Batch size 2 is also used by the trusted batch-independence gate.
    batch_sizes = {1, 2}
    for task in tasks:
        data_path = bundle_dir / "eval_data" / task["dataset_uri"]
        with data_path.open(encoding="utf-8") as handle:
            data = [json.loads(line) for line in handle if line.strip()]
        random.Random(1337).shuffle(data)
        if max_per_task > 0:
            data = data[:max_per_task]
        task_type = task["icl_task_type"]
        if task_type == "multiple_choice":
            batch_sizes.update(len(item["choices"]) for item in data)
        elif task_type == "schema":
            batch_sizes.update(len(item["context_options"]) for item in data)
    return sorted(batch_sizes)


@torch.no_grad()
def warm_compile(
    model,
    device: torch.device,
    batch_sizes: list[int],
    vocab_size: int,
    worker: EvalWorker,
) -> None:
    """Warm every device path used by timed CORE scoring."""
    max_seq_len = get_max_tokens(model, device)
    if not isinstance(max_seq_len, int) or max_seq_len <= 1:
        raise RuntimeError(
            "inference wrapper must expose max_seq_len or config.sequence_len > 1"
        )
    for batch_size in batch_sizes:
        inputs_cpu = torch.zeros((batch_size, max_seq_len), dtype=torch.long)
        input_dtype = torch.int32 if device.type == "neuron" else inputs_cpu.dtype
        inputs = inputs_cpu.to(dtype=input_dtype, device=device)
        targets = inputs_cpu[:, 1:].contiguous().to(dtype=input_dtype, device=device)
        _losses, outputs = forward_model(
            model,
            inputs,
            vocab_size,
            target_ids=targets,
            need_losses=True,
            require_outputs=worker.is_leader,
        )
        if batch_size == 1:
            # LM scoring omits CE, runs fixed-shape argmax on device, and
            # transfers token IDs. Warm that separate lazy graph explicitly.
            _unused, lm_outputs = forward_model(
                model,
                inputs,
                vocab_size,
                need_losses=False,
                require_outputs=worker.is_leader,
            )
            if worker.is_leader:
                lm_outputs[0].argmax(dim=-1).cpu()
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "neuron" and hasattr(torch, "neuron"):
        torch.neuron.synchronize()


def score_core(
    model,
    tokenizer,
    device,
    bundle_dir: Path,
    max_per_task: int,
    worker: EvalWorker,
    deadline: float,
) -> dict:
    tasks, random_baselines = load_tasks(bundle_dir)
    raw_results = {}
    centered_results = {}

    for task in tasks:
        if time.monotonic() >= deadline:
            raise TimeoutError("CORE evaluation exceeded its wall-clock budget")
        label = task["label"]
        task_meta = {
            "task_type": task["icl_task_type"],
            "dataset_uri": task["dataset_uri"],
            "num_fewshot": task["num_fewshot"][0],
            "continuation_delimiter": task.get("continuation_delimiter", " "),
        }
        data_path = bundle_dir / "eval_data" / task_meta["dataset_uri"]
        with data_path.open(encoding="utf-8") as handle:
            data = [json.loads(line) for line in handle if line.strip()]
        random.Random(1337).shuffle(data)
        max_examples = max_per_task if max_per_task > 0 else None

        accuracy = evaluate_task(
            model,
            tokenizer,
            data,
            device,
            task_meta,
            worker=worker,
            deadline=deadline,
            max_examples=max_examples,
        )
        if time.monotonic() >= deadline:
            raise TimeoutError("CORE evaluation exceeded its wall-clock budget")
        centered = (accuracy - 0.01 * random_baselines[label]) / (1.0 - 0.01 * random_baselines[label])
        raw_results[label] = float(accuracy)
        centered_results[label] = float(centered)

    return {
        "results": raw_results,
        "centered_results": centered_results,
        "core_metric": sum(centered_results.values()) / len(centered_results),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Trusted Round 2 CORE scorer")
    parser.add_argument("--inference-py", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--device", default="")
    parser.add_argument("--max-per-task", type=int, default=-1)
    parser.add_argument("--timeout-seconds", type=int, default=prepare.CORE_EVAL_TIMEOUT_SECONDS)
    parser.add_argument(
        "--setup-timeout-seconds",
        type=int,
        default=DEFAULT_SETUP_TIMEOUT_SECONDS,
        help="hard safety cap for excluded one-time compilation",
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.timeout_seconds <= 0:
        raise ValueError("--timeout-seconds must be positive")
    if args.setup_timeout_seconds <= 0:
        raise ValueError("--setup-timeout-seconds must be positive")

    device = init_runtime(args.device)
    tasks, _baselines = load_tasks(args.bundle_dir.resolve())
    batch_sizes = compile_batch_sizes(
        tasks,
        args.bundle_dir.resolve(),
        args.max_per_task,
    )

    def terminate_on_timeout(phase: str, seconds: int) -> None:
        print(
            f"CORE {phase} exceeded {seconds}s; terminating rank",
            file=sys.stderr,
            flush=True,
        )
        os._exit(124)

    # Model import and checkpoint loading are charged to the published CORE
    # budget. Only the explicit one-time warm-compilation phase is excluded.
    charged_started = time.monotonic()
    load_watchdog = threading.Timer(
        args.timeout_seconds,
        terminate_on_timeout,
        args=("model loading", args.timeout_seconds),
    )
    load_watchdog.daemon = True
    load_watchdog.start()
    try:
        inference_module = import_inference_module(args.inference_py)
        if not hasattr(inference_module, "load_for_eval"):
            raise RuntimeError("inference.py must define load_for_eval(checkpoint_path, device)")
        tokenizer = prepare.ensure_tokenizer(build_if_missing=False)
        model = inference_module.load_for_eval(args.checkpoint, device)
        worker = EvalWorker.from_model(model)
        initial_state = snapshot_model_state(model)
    finally:
        load_watchdog.cancel()

    charged_before_compile = time.monotonic() - charged_started
    if charged_before_compile >= args.timeout_seconds:
        raise TimeoutError("CORE model loading exceeded its wall-clock budget")

    compile_started = time.monotonic()
    compile_watchdog = threading.Timer(
        args.setup_timeout_seconds,
        terminate_on_timeout,
        args=("compilation", args.setup_timeout_seconds),
    )
    compile_watchdog.daemon = True
    compile_watchdog.start()
    try:
        worker.validate_global(device)
        warm_compile(
            model,
            device,
            batch_sizes,
            prepare.TOKENIZER_VOCAB_SIZE,
            worker,
        )
        validate_inference_behavior(
            model,
            device,
            prepare.TOKENIZER_VOCAB_SIZE,
            batch_sizes=batch_sizes,
            require_outputs=worker.is_leader,
        )
        assert_model_state_unchanged(model, initial_state)
        if dist.is_initialized():
            dist.barrier()
    finally:
        compile_watchdog.cancel()
    compile_seconds = time.monotonic() - compile_started

    remaining_seconds = args.timeout_seconds - charged_before_compile
    started = time.monotonic()
    deadline = started + remaining_seconds
    watchdog = threading.Timer(
        remaining_seconds,
        terminate_on_timeout,
        args=("scoring", args.timeout_seconds),
    )
    watchdog.daemon = True
    watchdog.start()
    try:
        # Re-run the already-compiled behavioral gate inside the charged
        # window. The excluded pass above exists only to compile its fixed
        # shapes and trusted comparison operations.
        validate_inference_behavior(
            model,
            device,
            prepare.TOKENIZER_VOCAB_SIZE,
            batch_sizes=batch_sizes,
            require_outputs=worker.is_leader,
        )
        assert_model_state_unchanged(model, initial_state)
        result = score_core(
            model,
            tokenizer,
            device,
            args.bundle_dir.resolve(),
            args.max_per_task,
            worker,
            deadline=deadline,
        )
        assert_model_state_unchanged(model, initial_state)
    finally:
        watchdog.cancel()
    scoring_seconds = time.monotonic() - started
    result["eval_seconds"] = charged_before_compile + scoring_seconds
    result["compile_seconds"] = compile_seconds
    result["wall_seconds"] = result["eval_seconds"] + compile_seconds
    if result["eval_seconds"] > args.timeout_seconds:
        raise TimeoutError("CORE evaluation exceeded its wall-clock budget")
    result["timeout_seconds"] = args.timeout_seconds
    result["setup_timeout_seconds"] = args.setup_timeout_seconds
    result["world_size"] = worker.world_size
    result["worker_count"] = worker.worker_count

    if not dist.is_initialized() or dist.get_rank() == 0:
        text = json.dumps(result, indent=2, sort_keys=True)
        print(text)
        if args.out:
            args.out.write_text(text, encoding="utf-8")
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
