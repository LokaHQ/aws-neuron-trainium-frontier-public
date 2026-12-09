"""
Functions for evaluating the CORE metric, as described in the DCLM paper.
https://arxiv.org/abs/2406.11794

TODOs:
- All tasks ~match except for squad. We get 31% reference is 37%. Figure out why.
"""
from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import math
import random
import time

from jinja2 import Template
import torch
import torch.distributed as dist


@dataclass(frozen=True)
class EvalWorker:
    """Opaque work assignment supplied by the participant inference wrapper.

    Ranks with the same ``worker_id`` receive identical examples and may use any
    participant-defined tensor, pipeline, or other model-parallel strategy.
    Exactly one rank per worker contributes trusted scoring results.
    """

    rank: int
    world_size: int
    worker_id: int
    worker_count: int
    is_leader: bool

    def example_indices(self, total_examples: int) -> list[int]:
        return list(range(self.worker_id, total_examples, self.worker_count))

    @classmethod
    def from_model(cls, model) -> "EvalWorker":
        rank = dist.get_rank() if dist.is_initialized() else 0
        world_size = dist.get_world_size() if dist.is_initialized() else 1

        get_worker = getattr(model, "get_eval_worker", None)
        if get_worker is None:
            if dist.is_initialized() and world_size > 1:
                raise RuntimeError(
                    "distributed inference wrapper must define get_eval_worker()"
                )
            worker_info = {
                "worker_id": 0,
                "worker_count": 1,
                "is_leader": True,
            }
        else:
            worker_info = get_worker()
        if not isinstance(worker_info, Mapping):
            raise TypeError("get_eval_worker() must return a mapping")

        worker_id = worker_info.get("worker_id")
        worker_count = worker_info.get("worker_count")
        is_leader = worker_info.get("is_leader")
        if not isinstance(worker_id, int) or isinstance(worker_id, bool):
            raise TypeError("worker_id must be an integer")
        if not isinstance(worker_count, int) or isinstance(worker_count, bool):
            raise TypeError("worker_count must be an integer")
        if not isinstance(is_leader, bool):
            raise TypeError("is_leader must be a boolean")
        if worker_count <= 0:
            raise ValueError("worker_count must be positive")
        if worker_count > world_size:
            raise ValueError("worker_count cannot exceed the distributed world size")
        if not 0 <= worker_id < worker_count:
            raise ValueError("worker_id must be in [0, worker_count)")

        if not dist.is_initialized():
            if (worker_id, worker_count, is_leader) != (0, 1, True):
                raise ValueError(
                    "a non-distributed launch must expose one leader worker with id 0"
                )
        return cls(
            rank=rank,
            world_size=world_size,
            worker_id=worker_id,
            worker_count=worker_count,
            is_leader=is_leader,
        )

    def validate_global(self, device: torch.device) -> None:
        """Validate worker declarations with fixed-shape, SUM-only collectives."""
        if self.world_size == 1:
            return

        count_cpu = torch.tensor(
            [float(self.worker_count), float(self.worker_count**2)],
            dtype=torch.float32,
        )
        count_stats = count_cpu.to(device=device)
        dist.all_reduce(count_stats, op=dist.ReduceOp.SUM)
        count_sum, square_sum = count_stats.cpu().tolist()
        # Zero variance iff all ranks declared the same count:
        #   n * sum(x^2) == sum(x)^2
        if abs(self.world_size * square_sum - count_sum**2) > 0.5:
            raise ValueError("all ranks must report the same worker_count")
        global_count = int(round(count_sum / self.world_size))
        if global_count != self.worker_count:
            raise ValueError("all ranks must report the same worker_count")

        membership_cpu = torch.zeros((2, self.worker_count), dtype=torch.float32)
        membership_cpu[0, self.worker_id] = 1.0
        membership_cpu[1, self.worker_id] = float(self.is_leader)
        membership = membership_cpu.to(device=device)
        dist.all_reduce(membership, op=dist.ReduceOp.SUM)
        membership_cpu = membership.cpu()
        for index in range(self.worker_count):
            members = int(membership_cpu[0, index].item())
            leaders = int(membership_cpu[1, index].item())
            if members <= 0:
                raise ValueError(f"evaluation worker {index} has no ranks")
            if leaders != 1:
                raise ValueError(
                    f"evaluation worker {index} must have exactly one leader, got {leaders}"
                )


# -----------------------------------------------------------------------------
# Prompt rendering utilities


def _check_deadline(deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("CORE evaluation exceeded its wall-clock budget")


def render_prompts_mc(item, continuation_delimiter, fewshot_examples=None):
    """Render complete prompts for a multiple choice question"""
    template_str = """
{%- for example in fewshot_examples -%}
{{ example.query }}{{ continuation_delimiter }}{{ example.choices[example.gold] }}

{% endfor -%}
{{ item.query }}{{ continuation_delimiter }}{{ choice }}""".strip()
    template = Template(template_str)
    fewshot_examples = fewshot_examples or []
    context = {
        'fewshot_examples': fewshot_examples,
        'continuation_delimiter': continuation_delimiter,
        'item': item
    }
    prompts = [template.render(choice=choice, **context) for choice in item['choices']]
    return prompts


def render_context_mc(item, continuation_delimiter, fewshot_examples=None):
    """Render the bytes preceding a multiple-choice continuation."""
    template_str = """
{%- for example in fewshot_examples -%}
{{ example.query }}{{ continuation_delimiter }}{{ example.choices[example.gold] }}

{% endfor -%}
{{ item.query }}{{ continuation_delimiter }}{{ choice }}""".strip()
    template = Template(template_str)
    return template.render(
        choice="",
        fewshot_examples=fewshot_examples or [],
        continuation_delimiter=continuation_delimiter,
        item=item,
    )


def render_prompts_schema(item, continuation_delimiter, fewshot_examples=None):
    """Render complete prompts for a schema question"""
    template_str = """
{%- for example in fewshot_examples -%}
{{ example.context_options[example.gold] }}{{ continuation_delimiter }}{{ example.continuation }}

{% endfor -%}
{{ context }}{{ continuation_delimiter }}{{ item.continuation }}""".strip()
    template = Template(template_str)
    fewshot_examples = fewshot_examples or []
    context = {
        'fewshot_examples': fewshot_examples,
        'continuation_delimiter': continuation_delimiter,
        'item': item
    }
    prompts = [template.render(context=context_option, **context)
               for context_option in item['context_options']]
    return prompts


def render_prompts_lm(item, continuation_delimiter, fewshot_examples=None):
    """
    Render complete prompt for a language modeling task.
    Notice that we manually trim the context in the template,
    which in some datasets seems to have trailing whitespace (which we don't want).
    """
    template_str = """
{%- for example in fewshot_examples -%}
{{ example.context | trim }}{{ continuation_delimiter }}{{ example.continuation }}

{% endfor -%}
{{ item.context | trim }}{{ continuation_delimiter }}{% if include_continuation %}{{ item.continuation }}{% endif %}""".strip()
    template = Template(template_str)
    fewshot_examples = fewshot_examples or []
    context = {
        'fewshot_examples': fewshot_examples,
        'continuation_delimiter': continuation_delimiter,
        'item': item
    }
    # Return two prompts: without and with the continuation
    prompt_without = template.render(include_continuation=False, **context)
    prompt_with = template.render(include_continuation=True, **context)
    # Due to the way the data seems to be stored, I think I need to strip in the case of LM here.
    # Otherwise we may get trailing whitespaces in prompt_without (which get absorbed into the next
    # token in prompt_with), meaning we don't get a nice and clean prefix in the token space
    # to detect the final continuation. Tokenizers...
    prompt_without = prompt_without.strip()
    return [prompt_without, prompt_with]


def find_common_length(token_sequences, direction='left'):
    """
    Find the length of the common prefix or suffix across token sequences
    - direction: 'left' for prefix, 'right' for suffix
    """
    min_len = min(len(seq) for seq in token_sequences)
    indices = {
        'left': range(min_len),
        'right': range(-1, -min_len-1, -1)
    }[direction]
    # Find the first position where the token sequences differ
    for i, idx in enumerate(indices):
        token = token_sequences[0][idx]
        if not all(seq[idx] == token for seq in token_sequences):
            return i
    return min_len


def stack_sequences(tokens, pad_token_id, pad_to=None):
    """Stack up a list of token sequences, pad to longest (or pad_to) on the right.

    Passing pad_to keeps every batch at a fixed seq_len regardless of example — required
    on Neuron so the model's forward graph has one compiled NEFF per (B, pad_to) instead
    of a fresh compile per batch."""
    bsz, seq_len = len(tokens), max(len(x) for x in tokens)
    if pad_to is not None:
        seq_len = max(seq_len, pad_to)
    input_ids = torch.full((bsz, seq_len), pad_token_id, dtype=torch.long)
    for i, x in enumerate(tokens):
        input_ids[i, :len(x)] = torch.tensor(x, dtype=torch.long)
    return input_ids


def batch_sequences_mc(tokenizer, prompts, context_prompt=None):
    # Tokenize the context separately so a choice that is a strict prefix of
    # another choice still receives a non-empty scoring span. Comparing token
    # prefixes also backs up over any tokenizer merge at the context boundary.
    tokens = tokenizer(prompts, prepend=tokenizer.get_bos_token_id())
    if context_prompt is None:
        answer_start_idx = find_common_length(tokens, direction='left')
        start_indices = [answer_start_idx] * len(prompts)
    else:
        context_tokens = tokenizer(
            [context_prompt],
            prepend=tokenizer.get_bos_token_id(),
        )[0]
        start_indices = [
            find_common_length([context_tokens, choice_tokens], direction='left')
            for choice_tokens in tokens
        ]
    end_indices = [len(x) for x in tokens]
    if any(start >= end for start, end in zip(start_indices, end_indices)):
        raise ValueError("multiple-choice continuation must contain at least one token")
    return tokens, start_indices, end_indices


def batch_sequences_schema(tokenizer, prompts):
    # In schema tasks, contexts vary but continuation is the same (common suffix)
    tokens = tokenizer(prompts, prepend=tokenizer.get_bos_token_id())
    # figure out the start and end of each context
    suffix_length = find_common_length(tokens, direction='right')
    end_indices = [len(x) for x in tokens]
    start_indices = [ei - suffix_length for ei in end_indices]
    return tokens, start_indices, end_indices


def batch_sequences_lm(tokenizer, prompts):
    # In LM tasks, we have two prompts: without and with continuation
    tokens = tokenizer(prompts, prepend=tokenizer.get_bos_token_id())
    tokens_without, tokens_with = tokens
    start_idx, end_idx = len(tokens_without), len(tokens_with)
    assert start_idx < end_idx, "prompt without is supposed to be a prefix of prompt with"
    assert tokens_without == tokens_with[:start_idx], "prompt without is supposed to be a prefix of prompt with"
    # we only need the with continuation prompt in the LM task, i.e. batch size of 1
    return [tokens_with], [start_idx], [end_idx]


@torch.no_grad()
def forward_model(
    model,
    input_ids,
    vocab_size,
    target_ids=None,
    need_losses=True,
    require_outputs=True,
):
    """
    Take BxT tensor of token ids, return:
      - losses: (B, T-1) cross-entropy loss at each position (on CPU), or None if need_losses=False
      - outputs: (B, T, V) logits (on device, for LM tasks that need argmax)
    Position t in losses corresponds to predicting input_ids[:, t+1] from position t.
    Cross-entropy runs on device to avoid transferring the full (B, T, V) tensor.
    MC/schema tasks transfer losses; LM tasks run argmax on device and transfer token IDs.
    """
    outputs = model(input_ids)  # (B, T, V) on the worker leader; followers may return None
    if not require_outputs:
        return None, None
    if outputs is None:
        raise RuntimeError("evaluation worker leader must return logits")
    if type(outputs) is not torch.Tensor:
        raise RuntimeError("model logits must be an ordinary torch.Tensor")
    if not outputs.is_floating_point():
        raise RuntimeError("model logits must use a floating-point dtype")
    if outputs.ndim != 3:
        raise RuntimeError(f"model must return [batch, seq, vocab] logits, got {outputs.shape}")
    if outputs.size(-1) < vocab_size:
        raise RuntimeError(
            f"model vocabulary is too small: {outputs.size(-1)} < fixed vocabulary {vocab_size}"
        )
    outputs = outputs[..., :vocab_size]
    outputs_finite = torch.isfinite(outputs).all()
    if not bool(outputs_finite.cpu().item()):
        raise FloatingPointError("CORE model returned non-finite logits")

    if need_losses:
        if target_ids is None:
            target_ids = input_ids[:, 1:]
        # Cross-entropy accepts [B, V, T] logits and [B, T] targets. Keeping
        # targets two-dimensional avoids reshaping a sliced Neuron tensor,
        # which would require an unsupported device-side contiguous view.
        logits = outputs[:, :-1].transpose(1, 2)
        losses = torch.nn.functional.cross_entropy(logits, target_ids, reduction='none')
        losses = losses.cpu()
        if not bool(torch.isfinite(losses).all().item()):
            raise FloatingPointError("CORE cross-entropy produced non-finite losses")
        return losses, outputs
    else:
        return None, outputs


def prepare_example(idx, tokenizer, data, task_meta, max_tokens):
    """
    Prepare one example's tokens and indices (no forward pass).
    Returns: (tokens, start_idxs, end_idxs, gold_label)
    """
    item = data[idx]
    task_type = task_meta['task_type']
    num_fewshot = task_meta['num_fewshot']
    continuation_delimiter = task_meta['continuation_delimiter']

    # Sample few-shot examples (excluding current item)
    fewshot_examples = []
    if num_fewshot > 0:
        rng = random.Random(1234 + idx)
        available_indices = [i for i in range(len(data)) if i != idx]
        fewshot_indices = rng.sample(available_indices, num_fewshot)
        fewshot_examples = [data[i] for i in fewshot_indices]

    # Render prompts and batch sequences based on task type
    if task_type == 'multiple_choice':
        prompts = render_prompts_mc(item, continuation_delimiter, fewshot_examples)
        context_prompt = render_context_mc(
            item,
            continuation_delimiter,
            fewshot_examples,
        )
        tokens, start_idxs, end_idxs = batch_sequences_mc(
            tokenizer,
            prompts,
            context_prompt,
        )
    elif task_type == 'schema':
        prompts = render_prompts_schema(item, continuation_delimiter, fewshot_examples)
        tokens, start_idxs, end_idxs = batch_sequences_schema(tokenizer, prompts)
    elif task_type == 'language_modeling':
        prompts = render_prompts_lm(item, continuation_delimiter, fewshot_examples)
        tokens, start_idxs, end_idxs = batch_sequences_lm(tokenizer, prompts)
    else:
        raise ValueError(f"Unsupported task type: {task_type}")

    # Truncate sequences to max length and adjust indices
    if max_tokens is not None:
        new_tokens, new_start_idxs, new_end_idxs = [], [], []
        for t, s, e in zip(tokens, start_idxs, end_idxs):
            if len(t) > max_tokens:
                num_to_crop = len(t) - max_tokens
                new_tokens.append(t[-max_tokens:])  # take the last max_tokens tokens
                new_start_idxs.append(s - num_to_crop)  # shift the indices down
                new_end_idxs.append(e - num_to_crop)
                assert s - num_to_crop >= 0, "this should never happen right?"
                assert e - num_to_crop >= 0, "this should never happen right?"
            else:
                new_tokens.append(t)  # keep unchanged
                new_start_idxs.append(s)
                new_end_idxs.append(e)
        tokens, start_idxs, end_idxs = new_tokens, new_start_idxs, new_end_idxs

    gold = item.get('gold', None)
    return tokens, start_idxs, end_idxs, gold


@torch.no_grad()
def evaluate_examples_batched(
    model,
    tokenizer,
    data,
    device,
    task_meta,
    indices,
    max_tokens,
    deadline=None,
    require_outputs=True,
):
    """Evaluate a batch of examples in a single forward pass."""
    _check_deadline(deadline)
    task_type = task_meta['task_type']

    # 1. Prepare all examples
    prepared = [prepare_example(idx, tokenizer, data, task_meta, max_tokens) for idx in indices]

    # 2. Concatenate token lists and track row→example mapping
    all_tokens = []
    example_info = []  # (row_start, row_count, start_idxs, end_idxs, gold)
    for tokens, start_idxs, end_idxs, gold in prepared:
        row_start = len(all_tokens)
        all_tokens.extend(tokens)
        example_info.append((row_start, len(tokens), start_idxs, end_idxs, gold))

    # 3. Stack and forward. On Neuron we pad to max_tokens so the forward graph has one
    # compiled NEFF per (B_total, max_tokens) — fresh padding per batch is the difference
    # between a 40-min CORE run and one that never finishes compiling.
    pad_to = max_tokens if device.type == "neuron" else None
    pad_token_id = tokenizer.get_bos_token_id()
    input_ids_cpu = stack_sequences(all_tokens, pad_token_id, pad_to=pad_to)
    input_dtype = torch.int32 if device.type == "neuron" else input_ids_cpu.dtype
    input_ids = input_ids_cpu.to(dtype=input_dtype, device=device)

    need_losses = task_type in ('multiple_choice', 'schema')
    target_ids = None
    if need_losses:
        target_ids = input_ids_cpu[:, 1:].contiguous().to(dtype=input_dtype, device=device)
    losses, outputs = forward_model(
        model,
        input_ids,
        tokenizer.get_vocab_size(),
        target_ids=target_ids,
        need_losses=need_losses,
        require_outputs=require_outputs,
    )
    _check_deadline(deadline)
    if not require_outputs:
        return []

    # 4. Score each example from its rows in the batch
    results = []
    for row_start, row_count, start_idxs, end_idxs, gold in example_info:
        if task_type == 'language_modeling':
            si, ei = start_idxs[0], end_idxs[0]
            # Run argmax on the fixed-shape device output, then transfer token
            # IDs. This avoids compiling a new device slice for every
            # continuation length.
            row_predictions = outputs[row_start].argmax(dim=-1).cpu()
            predictions = row_predictions[si-1:ei-1]
            actual = input_ids_cpu[row_start, si:ei]
            is_correct = (predictions == actual).all().item()
        elif task_type in ['multiple_choice', 'schema']:
            mean_losses = [losses[row_start + j, si-1:ei-1].mean().item()
                           for j, (si, ei) in enumerate(zip(start_idxs, end_idxs))]
            if not all(math.isfinite(value) for value in mean_losses):
                raise FloatingPointError("CORE answer selection received non-finite losses")
            is_correct = mean_losses.index(min(mean_losses)) == gold
        else:
            raise ValueError(f"Unsupported task type: {task_type}")
        results.append(is_correct)
    return results


def get_max_tokens(model, device):
    """Get the wrapper's fixed maximum sequence length."""
    max_tokens = getattr(model, 'max_seq_len', None)
    if max_tokens is None:
        config = getattr(model, 'config', None)
        if config is not None:
            max_tokens = getattr(config, 'sequence_len', None)
    return max_tokens


def get_state_tensors(model) -> Mapping[str, torch.Tensor]:
    """Return all registered parameters and buffers from the wrapper."""
    if not isinstance(model, torch.nn.Module):
        raise TypeError("inference wrapper must be a torch.nn.Module")
    tensors = {
        **dict(model.named_parameters()),
        **dict(model.named_buffers()),
    }
    if not tensors:
        raise RuntimeError("inference wrapper exposed no model state tensors")
    return tensors


def _tensor_digest(tensor: torch.Tensor) -> str:
    """Hash one registered state tensor exactly, including BF16 bit patterns."""
    cpu_tensor = tensor.detach().to(device="cpu").contiguous()
    byte_view = cpu_tensor.view(torch.uint8).numpy()
    digest = hashlib.sha256()
    digest.update(memoryview(byte_view))
    return digest.hexdigest()


def snapshot_model_state(model) -> dict[str, tuple]:
    """Capture exact registered model state for mutation detection."""
    snapshot = {}
    for name, tensor in get_state_tensors(model).items():
        snapshot[name] = (
            tuple(tensor.shape),
            tensor.dtype,
            tensor.device,
            _tensor_digest(tensor),
        )
    return snapshot


def assert_model_state_unchanged(model, snapshot: Mapping[str, tuple]) -> None:
    current = snapshot_model_state(model)
    if current != dict(snapshot):
        changed = sorted(set(current) ^ set(snapshot))
        if not changed:
            changed = [name for name in current if current[name] != snapshot[name]]
        preview = ", ".join(changed[:5])
        raise RuntimeError(f"inference mutated model parameters or buffers: {preview}")


def _outputs_close(lhs: torch.Tensor, rhs: torch.Tensor) -> bool:
    if lhs.shape != rhs.shape:
        return False
    close = torch.isclose(lhs, rhs, rtol=2e-3, atol=2e-2).all()
    return bool(close.cpu().item())


@torch.no_grad()
def validate_inference_behavior(
    model,
    device: torch.device,
    vocab_size: int,
    batch_sizes: list[int] | tuple[int, ...] = (2,),
    require_outputs: bool = True,
) -> None:
    """Check deterministic, stateless, example-independent inference."""
    max_seq_len = get_max_tokens(model, device)
    if not isinstance(max_seq_len, int) or max_seq_len <= 1:
        raise RuntimeError(
            "inference wrapper must expose max_seq_len or config.sequence_len > 1"
        )

    modulus = max(vocab_size, 1)
    positions = torch.arange(max_seq_len, dtype=torch.long)
    input_dtype = torch.int32 if device.type == "neuron" else torch.long
    checked_sizes = sorted({int(size) for size in batch_sizes if int(size) > 1})
    if not checked_sizes:
        checked_sizes = [2]

    for batch_size in checked_sizes:
        base_cpu = torch.stack(
            [
                positions.mul(2 * row + 3).add(11 * row + 1).remainder(modulus)
                for row in range(batch_size)
            ]
        )
        base = base_cpu.to(dtype=input_dtype, device=device)
        _unused, base_outputs = forward_model(
            model,
            base,
            vocab_size,
            need_losses=False,
            require_outputs=require_outputs,
        )

        for target_row in range(batch_size):
            peer_changed_cpu = torch.stack(
                [
                    base_cpu[row]
                    if row == target_row
                    else positions.mul(2 * row + 19).add(23 * row + 7).remainder(modulus)
                    for row in range(batch_size)
                ]
            )
            peer_changed = peer_changed_cpu.to(dtype=input_dtype, device=device)
            _unused, changed_outputs = forward_model(
                model,
                peer_changed,
                vocab_size,
                need_losses=False,
                require_outputs=require_outputs,
            )
            if require_outputs and not _outputs_close(
                base_outputs[target_row],
                changed_outputs[target_row],
            ):
                raise RuntimeError(
                    "inference output depends on other examples in the batch"
                )

        _unused, repeated = forward_model(
            model,
            base,
            vocab_size,
            need_losses=False,
            require_outputs=require_outputs,
        )
        if require_outputs and not _outputs_close(base_outputs, repeated):
            raise RuntimeError(
                "inference is stateful or nondeterministic across repeated calls"
            )


@torch.no_grad()
def evaluate_example(idx, model, tokenizer, data, device, task_meta, deadline=None):
    """Evaluate a single example, return True if correct, False otherwise"""
    max_tokens = get_max_tokens(model, device)
    results = evaluate_examples_batched(
        model, tokenizer, data, device, task_meta, [idx], max_tokens, deadline=deadline
    )
    return results[0]


def evaluate_task(
    model,
    tokenizer,
    data,
    device,
    task_meta,
    worker=None,
    deadline=None,
    max_examples=None,
):
    """
    This function is responsible for evaluating one task across many examples.
    It also handles dispatch to all processes if the script is run with torchrun.
    """
    worker = worker or EvalWorker.from_model(model)
    max_tokens = get_max_tokens(model, device)
    total_examples = len(data) if max_examples is None else min(max_examples, len(data))
    if total_examples <= 0:
        raise ValueError("CORE task must score at least one example")
    # The participant wrapper owns rank grouping. Trusted scoring only assigns
    # examples to opaque workers and sends identical inputs to every rank that
    # reported the same worker_id.
    my_indices = worker.example_indices(total_examples)
    local_correct = 0
    local_evaluated = 0

    # batch_size=1 everywhere: on Neuron it keeps f32 logits under the
    # neuronx-cc 4GB tensor limit; elsewhere it matches upstream memory use.
    # MC tasks expand to B*num_choices sequences.
    batch_size = 1
    for batch_start in range(0, len(my_indices), batch_size):
        _check_deadline(deadline)
        batch_indices = my_indices[batch_start:batch_start + batch_size]
        results = evaluate_examples_batched(
            model,
            tokenizer,
            data,
            device,
            task_meta,
            batch_indices,
            max_tokens,
            deadline=deadline,
            require_outputs=worker.is_leader,
        )
        if worker.is_leader:
            local_correct += sum(bool(result) for result in results)
            local_evaluated += len(results)

    # Only worker leaders contribute counts. This fixed two-scalar collective
    # avoids task-sized result tensors and keeps the timed reduction shape
    # independent of the number of examples in a task.
    counts_cpu = torch.tensor(
        [float(local_correct), float(local_evaluated)],
        dtype=torch.float32,
    )
    if worker.world_size > 1:
        counts = counts_cpu.to(device=device)
        dist.all_reduce(counts, op=dist.ReduceOp.SUM)
        counts_cpu = counts.cpu()
    _check_deadline(deadline)
    total_correct, evaluated = counts_cpu.tolist()
    if int(round(evaluated)) != total_examples:
        raise RuntimeError(
            "CORE worker assignment did not evaluate every example exactly once: "
            f"expected {total_examples}, got {evaluated:g}"
        )
    return total_correct / evaluated
