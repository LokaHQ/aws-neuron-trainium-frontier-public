"""Package run 92's exact canonical source and validate its scoring contract."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

import torch


RUN = Path(__file__).resolve().parents[1]
REPO = RUN.parents[2]
COMMAND = 'NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py'
SOURCE_SHA = '0eb640c3eb530e37b1b09cb228866b3875c2622d6b2c0a9a401b09b09767fe7f'
INFERENCE_SHA = '8f310afc0c12b6c2a56b6395edd07ee1e8f86c84ed43751d4255027e75e105c3'


def digest(data: bytes) -> str:
    """Return the SHA256 of exact file bytes."""
    return hashlib.sha256(data).hexdigest()


def load(name: str, path: Path):
    """Import a snapshot with the registration required by dataclasses."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Cannot import {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def cpu_checks(output: Path) -> dict:
    """Exercise nonzero memory gains, checkpoint loading and official validation."""
    sys.path.insert(0, str(REPO))
    from core_eval.evaluator import validate_inference_behavior

    torch.set_num_threads(4)
    source = load('_run92_submission', output / 'train.py')
    wrapper_module = load('_run92_submission_wrapper', output / 'inference.py')
    assert source.COMPUTE_DTYPE == torch.bfloat16
    assert source.EVAL_COMPUTE_DTYPE == torch.float32
    assert source.HOSTMEM_ALL_LAYERS and not source.HOSTMEM_OUT
    assert source.ENGRAM_GATE and source.SKIP_WEIGHTS and not source.NORM_SCALES
    assert source.GRAD_GUARD and source.ANVIL_MAX_STEP == 4.0
    assert source.DEPTH == 19 and source.HOSTMEM_ROWS == 67108864
    assert source.DEVICE_BATCH_SIZE == 16 and source.TOTAL_BATCH_SIZE == 1048576
    values = {**source.asdict(source.build_config()), 'sequence_len': 16,
              'n_layer': 6, 'n_head': 2, 'n_embd': 64, 'value_embeds': 2,
              'hostmem_heads': 2, 'hostmem_rows': 37, 'hostmem_dim': 4,
              'hostmem_prime': 31, 'hostmem_spec': ((3, 5), (7, 11, 13))}
    config = source.GPTConfig(**values)
    torch.manual_seed(42)
    source.COMPUTE_DTYPE = torch.float32
    model = source.GPT(config)
    model.init_weights()
    with torch.no_grad():
        # Zero output projections at initialization otherwise mask gain gradients.
        for parameter in model.parameters():
            if parameter.ndim == 2 and parameter.abs().sum() == 0:
                parameter.normal_(std=0.02)
        for table in model.hostmem:
            table.weight.normal_(std=0.03)
        for block in model.transformer.h:
            if block.attn.mem_gain is not None:
                block.attn.mem_gain.fill_(0.2)
    tokens = torch.arange(16).reshape(2, 8).long()
    loss = model(tokens, tokens.add(1))
    loss.backward()
    gains = [block.attn.mem_gain for block in model.transformer.h
             if block.attn.mem_gain is not None]
    assert len(gains) == 4 and all(g.grad is not None and g.grad.abs().sum() > 0 for g in gains)
    gates = [block.attn.mem_ctx for block in model.transformer.h if block.attn.mem_ctx is not None]
    assert len(gates) == 4 and all(g.grad is not None and g.grad.abs().sum() > 0 for g in gates)
    assert model.skip_weights.grad is not None and model.skip_weights.grad.abs().sum() > 0
    model.eval()
    with tempfile.TemporaryDirectory(prefix='run92-submission-') as folder:
        checkpoint = Path(folder) / 'tiny.pt'
        source.save_checkpoint(checkpoint, model, {'scope': 'disposable CPU fixture'})
        candidate = source.load_for_eval(str(checkpoint), torch.device('cpu'))
        wrapper = wrapper_module.ModelWrapper(candidate)
        assert wrapper.max_seq_len == 1024
        assert wrapper.get_eval_worker() == {'worker_id': 0, 'worker_count': 1, 'is_leader': True}
        wrapper.max_seq_len = 16  # Only this fixture has a 16-token context.
        seen = []

        def check_linear(_module, inputs, result):
            assert inputs[0].dtype == result.dtype == torch.float32
            seen.append(_module.__class__.__name__)

        hooks = [layer.register_forward_hook(check_linear) for layer in candidate.modules()
                 if isinstance(layer, torch.nn.Linear)]
        try:
            with torch.no_grad():
                logits = wrapper(tokens)
                assert logits.shape == (2, 8, 32768) and logits.dtype == torch.float32
                assert torch.equal(model(tokens), logits)
                validate_inference_behavior(wrapper, torch.device('cpu'), 32768)
        finally:
            for hook in hooks:
                hook.remove()
        assert seen and not candidate.use_nki_glue
    return {'scope': 'Disposable six-block CPU fixture; no new device execution',
            'nonzero_memory_gains_receive_gradients': True,
            'engram_gate_and_skip_weights_receive_gradients': True,
            'checkpoint_roundtrip_logits_bitwise_equal': True,
            'linear_inputs_outputs_and_logits_fp32': True,
            'official_causality_batch_independence_determinism_state_checks': True,
            'worker_contract': True,
            'limitations': 'CPU fixture does not establish device parity. Exact-source full-14400-01 completed both pinned scorers; CORE wall 729.64s. Full checkpoint remains on the server; local handoff pending.'}


def main() -> None:
    """Create one immutable upload snapshot, ZIP and validation receipt."""
    if len(sys.argv) != 2 or Path(sys.argv[1]).name != sys.argv[1]:
        raise SystemExit('Pass one plain submission attempt name')
    attempt = sys.argv[1]
    output = RUN / 'out/full' / attempt
    receipt = RUN / 'artifacts' / f'{attempt}.json'
    archive = RUN / 'artifacts' / f'submission-{attempt.removeprefix("official-")}.zip'
    assert not output.exists() and not receipt.exists() and not archive.exists()
    files = {name: (RUN / name).read_bytes() for name in ('train.py', 'inference.py')}
    assert digest(files['train.py']) == SOURCE_SHA
    assert digest(files['inference.py']) == INFERENCE_SHA
    measured = json.loads((RUN / 'artifacts/full-14400-01.json').read_text())
    assert measured['source_sha256'] == SOURCE_SHA
    assert measured['inference_sha256'] == INFERENCE_SHA
    assert measured['status']['phase'] == 'complete'
    assert measured['core']['wall_seconds'] < 3600
    assert measured['public']['checkpoint_size']['within_cap']
    output.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        (output / name).write_bytes(data)
    checks = cpu_checks(output)
    result = subprocess.run([sys.executable, 'prepare.py', 'check', '--train-py', str(output / 'train.py'),
                             '--inference-py', str(output / 'inference.py'), '--launch-command', COMMAND],
                            cwd=REPO, capture_output=True, text=True, check=True)
    manifest = {name: {'sha256': digest(data), 'bytes': len(data)} for name, data in files.items()}
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as package:
        for name, data in files.items():
            package.writestr(name, data)
        package.writestr('launch-command.txt', COMMAND + '\n')
        package.writestr('manifest.json', json.dumps(manifest, indent=2) + '\n')
    data = {'run_id': RUN.name, 'attempt_id': attempt, 'status': 'prepared',
            'prepared_at_utc': datetime.now(timezone.utc).isoformat(),
            'source_sha256': SOURCE_SHA, 'inference_sha256': INFERENCE_SHA,
            'source_changes': 'None: upload bytes identical to canonical run 92.',
            'measured_attempt': 'full-14400-01',
            'measured_evidence': 'runs/92-engram-unet-87/artifacts/full-14400-01.json',
            'local_val_bpb': measured['public']['val_bpb'],
            'local_core': measured['core']['core_metric'],
            'local_core_wall_seconds': measured['core']['wall_seconds'],
            'source': str((output / 'train.py').relative_to(REPO)),
            'inference': str((output / 'inference.py').relative_to(REPO)),
            'budget_seconds': 14400, 'launch_command': COMMAND, 'files': manifest,
            'cpu_checks': checks, 'prepare_check': result.stdout.strip(),
            'archive': {'path': str(archive.relative_to(REPO)), 'bytes': archive.stat().st_size,
                        'sha256': digest(archive.read_bytes())}}
    receipt.write_text(json.dumps(data, indent=2) + '\n')
    (RUN / 'support/submission-launch-command.txt').write_text(COMMAND + '\n')
    print(json.dumps(data, indent=2))


if __name__ == '__main__':
    main()
