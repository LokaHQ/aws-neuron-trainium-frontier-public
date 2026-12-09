"""Prepare and check run 77's standalone submission without editing its source."""

from __future__ import annotations

import ast
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import torch


RUN = Path(__file__).resolve().parents[1]
REPO = RUN.parents[2]
COMMAND = 'NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py'
EXPECTED_SOURCE = '2e3fb301b990931512553933e0a8d7e8e402b1752c2473398da356bd15af878a'
EXPECTED_INFERENCE = '8f310afc0c12b6c2a56b6395edd07ee1e8f86c84ed43751d4255027e75e105c3'
CHANGES = (
    ('DEVICE_BATCH_SIZE = 32\n', 'DEVICE_BATCH_SIZE = 16\n'),
    ('TOTAL_BATCH_SIZE = 2_097_152\n', 'TOTAL_BATCH_SIZE = 1_048_576\n'),
    ('import torch\n',
     '# Run 77 launch configuration, applied before Neuron runtime imports.\n'
     'os.environ["TORCH_NEURONX_SEGMENT_ALLOCATOR_CONFIG"] = (\n'
     '    "kMaxSplitSizeBytes=536870912,kMaxNonSplitRoundingBytes=67108864"\n'
     ')\n'
     'os.environ["NEURON_CC_FLAGS"] = (\n'
     '    os.environ.get("NEURON_CC_FLAGS", "") + " --logical-nc-config=2"\n'
     ').strip()\n\n'
     'import torch\n'),
    ('COMPUTE_DTYPE: torch.dtype = torch.bfloat16\n',
     'COMPUTE_DTYPE: torch.dtype = torch.bfloat16\n'
     '# Frozen inference precision; training retains compute_dtype_for unchanged.\n'
     'EVAL_COMPUTE_DTYPE = torch.float32\n'),
    ('def load_for_eval(checkpoint_path: str, device: torch.device) -> nn.Module:\n'
     '    global COMPUTE_DTYPE, _HOSTMEM_BUILD_DEVICE\n'
     '    COMPUTE_DTYPE = compute_dtype_for(device)\n',
     'def load_for_eval(checkpoint_path: str, device: torch.device) -> nn.Module:\n'
     '    global COMPUTE_DTYPE, _HOSTMEM_BUILD_DEVICE\n'
     '    COMPUTE_DTYPE = EVAL_COMPUTE_DTYPE\n'),
)


def digest(data: bytes) -> str:
    """Return a byte sequence's SHA256."""
    return hashlib.sha256(data).hexdigest()


def load(name: str, path: Path):
    """Import a source snapshot with dataclass module registration."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Cannot import submission source: {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def cpu_checks(output: Path) -> dict:
    """Check unchanged training and FP32 inference on a disposable small model."""
    sys.path.insert(0, str(REPO))
    from core_eval.evaluator import validate_inference_behavior

    torch.set_num_threads(4)
    original = load('_run77_original', RUN / 'train.py')
    submitted = load('_run77_submitted', output / 'train.py')
    wrapper_module = load('_run77_wrapper', output / 'inference.py')
    assert submitted.compute_dtype_for(SimpleNamespace(type='neuron')) == torch.bfloat16
    assert submitted.EVAL_COMPUTE_DTYPE == torch.float32
    assert submitted.resolve_batch(64, 16, 1048576) == (1048576, 1)
    assert asdict(original.build_config()) == asdict(submitted.build_config())
    config_values = dict(sequence_len=16, vocab_size=32768, n_layer=3, n_head=2,
                         n_embd=64, xsa_last_n=1, value_embeds=1, ngram_tables=1,
                         hostmem_heads=8, hostmem_rows=37, hostmem_dim=4,
                         hostmem_prime=31, hostmem_spec=((3, 5),) * 4 + ((7, 11, 13),) * 4,
                         hostmem_case_heads=original.HOSTMEM_CASE_HEADS)
    models = []
    for module in [original, submitted]:
        module.COMPUTE_DTYPE = torch.bfloat16
        torch.manual_seed(42)
        model = module.GPT(module.GPTConfig(**config_values))
        model.init_weights()
        with torch.no_grad():
            for table in model.hostmem:
                table.weight.normal_(std=0.03)
        model.train()
        models.append(model)
    mapping = original._HOSTMEM_CASE_IDS.long()
    aliases = (mapping != torch.arange(mapping.numel())).nonzero().flatten()[:4]
    row = torch.stack((aliases, mapping[aliases]), dim=1).flatten()
    tokens = torch.stack((row, row.flip(0)))
    targets = tokens.add(1)
    losses = []
    for model in models:
        loss = model(tokens, targets)
        loss.backward()
        losses.append(loss.detach())
    assert torch.equal(losses[0], losses[1])
    for (name, left), (other, right) in zip(models[0].named_parameters(), models[1].named_parameters()):
        assert name == other and torch.equal(left, right), name
        assert (left.grad is None) == (right.grad is None), name
        if left.grad is not None:
            assert torch.equal(left.grad, right.grad), name
    with tempfile.TemporaryDirectory(prefix='run77-submission-') as folder:
        checkpoint = Path(folder) / 'tiny.pt'
        original.save_checkpoint(checkpoint, models[0], {'scope': 'disposable CPU fixture'})
        baseline = original.load_for_eval(str(checkpoint), torch.device('cpu'))
        candidate = submitted.load_for_eval(str(checkpoint), torch.device('cpu'))
        wrapper = wrapper_module.ModelWrapper(candidate)
        assert wrapper.get_eval_worker() == {'worker_id': 0, 'worker_count': 1, 'is_leader': True}
        assert wrapper.max_seq_len == 1024
        # The unchanged official validator uses the exposed context length.
        # Bound only this tiny fixture to its 16-token checkpoint context.
        wrapper.max_seq_len = 16
        before = {name: tensor.clone() for name, tensor in wrapper.state_dict().items()}
        seen = []

        def check_linear(_module, inputs, result):
            assert inputs[0].dtype == result.dtype == torch.float32
            seen.append(_module.__class__.__name__)

        hooks = [module.register_forward_hook(check_linear) for module in candidate.modules()
                 if isinstance(module, torch.nn.Linear)]
        try:
            with torch.no_grad():
                expected = baseline(tokens)
                actual = wrapper(tokens)
                assert actual.dtype == torch.float32 and actual.shape == (2, 8, 32768)
                assert torch.equal(expected, actual)
                changed = tokens.clone()
                changed[:, 4:] = changed[:, 4:].flip(1)
                assert torch.equal(actual[:, :4], wrapper(changed)[:, :4])
                validate_inference_behavior(wrapper, torch.device('cpu'), 32768)
        finally:
            for hook in hooks:
                hook.remove()
        assert seen and all(torch.equal(value, before[name]) for name, value in wrapper.state_dict().items())
        assert not candidate.use_nki_glue
        assert candidate.hostmem_keys.ids.device.type == 'cpu'
        assert candidate.hostmem_keys.ids.dtype == torch.int32
        assert torch.equal(candidate.hostmem_keys.ids, original._HOSTMEM_CASE_IDS)
        import prepare
        size_report = prepare.checkpoint_size_report(checkpoint, candidate)
        assert size_report['within_cap'] and size_report['non_param_bytes'] >= 131072
    timing = json.loads((REPO / 'autoresearch/runs/57-inference-precision/artifacts/eval-results.json').read_text())
    reference = timing['variants']['fp32']
    assert reference['core_eval_seconds'] < 3600
    return {'scope': 'CPU small fixture; no new device run or local full training',
            'training_bf16_loss_and_all_gradients_bitwise': True,
            'config_and_data_selection_unchanged': True,
            'fp32_logits_bitwise_equal_to_canonical_cpu_eval': True,
            'all_linear_inputs_outputs_fp32': True,
            'causality_batch_independence_determinism_state_invariance': True,
            'official_worker_contract': True,
            'case_key_map_roundtrip_and_non_parameter_allowance': size_report,
            'core_time_reference': {'run': '57-inference-precision', 'variant': 'fp32',
                                    'seconds': reference['core_eval_seconds'], 'limit_seconds': 3600,
                                    'scope': 'Existing run46 checkpoint, same inference architecture; run77 full-score timing unmeasured'}}


def main() -> None:
    """Create a unique submission snapshot and its inspectable provenance receipt."""
    if len(sys.argv) != 2 or Path(sys.argv[1]).name != sys.argv[1]:
        raise SystemExit('Pass one plain submission attempt name')
    attempt = sys.argv[1]
    output = RUN / 'out/full' / attempt
    receipt = RUN / 'artifacts' / f'{attempt}.json'
    assert not output.exists() and not receipt.exists(), 'Preserve existing submission evidence'
    source = (RUN / 'train.py').read_bytes()
    inference = (RUN / 'inference.py').read_bytes()
    assert digest(source) == EXPECTED_SOURCE and digest(inference) == EXPECTED_INFERENCE
    text = source.decode()
    for old, new in CHANGES:
        assert text.count(old) == 1, old[:80]
        text = text.replace(old, new)
    restored = text
    for old, new in reversed(CHANGES):
        assert restored.count(new) == 1
        restored = restored.replace(new, old)
    assert restored.encode() == source and text.count('EVAL_COMPUTE_DTYPE') == 2
    old_tree, new_tree = ast.parse(source), ast.parse(text)
    for name in ['main', 'compute_dtype_for', '_select_documents', '_stream_rows', 'hostmem_rows']:
        old_node = next(n for n in old_tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        new_node = next(n for n in new_tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        assert ast.dump(old_node) == ast.dump(new_node), name
    output.mkdir(parents=True, exist_ok=False)
    (output / 'train.py').write_text(text)
    (output / 'inference.py').write_bytes(inference)
    checked = cpu_checks(output)
    result = subprocess.run([sys.executable, 'prepare.py', 'check', '--train-py', str(output / 'train.py'),
                             '--inference-py', str(output / 'inference.py'), '--launch-command', COMMAND],
                            cwd=REPO, capture_output=True, text=True, check=True)
    data = {'run_id': RUN.name, 'attempt_id': attempt, 'status': 'prepared',
            'prepared_at_utc': datetime.now(timezone.utc).isoformat(),
            'canonical_source_sha256': EXPECTED_SOURCE, 'source_sha256': digest(text.encode()),
            'inference_sha256': EXPECTED_INFERENCE, 'launch_command': COMMAND,
            'budget_seconds': 14400, 'local_scores': {'val_bpb': None, 'core': None},
            'source': str((output / 'train.py').relative_to(REPO)),
            'inference': str((output / 'inference.py').relative_to(REPO)),
            'changes': 'Batch16/1048576 launch defaults; allocator/compiler LNC2 settings; frozen inference-only FP32. Canonical training source unchanged.',
            'cpu_checks': checked, 'prepare_check': result.stdout.strip(),
            'portal': 'https://d3n62br6wsx257.cloudfront.net/'}
    receipt.write_text(json.dumps(data, indent=2) + '\n')
    (RUN / 'support/submission-launch-command.txt').write_text(COMMAND + '\n')
    print(json.dumps(data, indent=2))


if __name__ == '__main__':
    main()
