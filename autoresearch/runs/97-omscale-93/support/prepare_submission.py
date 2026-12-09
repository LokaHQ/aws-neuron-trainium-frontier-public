"""Package run 97's measured source with disposable CPU contract checks."""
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
SOURCE_SHA = '0b95fb15576605ae475ec70ebb2a8b03ec9340e1bdd9e8b7016896a2caef8c2b'
INFERENCE_SHA = '8f310afc0c12b6c2a56b6395edd07ee1e8f86c84ed43751d4255027e75e105c3'
COMMAND = 'NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def sha(data):
    return hashlib.sha256(data).hexdigest()


def cpu_checks(output):
    """Check nonzero output memory, fp32 scoring and a disposable checkpoint."""
    sys.path.insert(0, str(REPO))
    from core_eval.evaluator import validate_inference_behavior

    torch.set_num_threads(4)
    source = load('_run97_submission', output / 'train.py')
    wrapper_module = load('_run97_submission_wrapper', output / 'inference.py')
    fixture = load('_run97_fixture', RUN / 'support/check_97.py')
    assert source.COMPUTE_DTYPE == torch.bfloat16
    assert source.EVAL_COMPUTE_DTYPE == torch.float32
    assert source.build_config().om_orders == (12, 16, 24, 32)
    assert source.BRACKETS and source.RELAY and source.QA_REPEAT
    model = fixture.build(source, om=True)
    model.eval()
    with torch.no_grad():
        for table in model.hostmem:
            table.weight.normal_(std=0.02)
        for table in model.hostmem_om:
            table.weight.normal_(std=0.03)
        tokens = torch.arange(64).reshape(2, 32).long()
        slot, tag, valid = source.om_slot_tag(tokens, model.config.om_orders,
                                           model.config.om_primes, model.config.om_seed)
        for k, tags in enumerate(model.om_tags):
            tags.tags[slot[..., k][valid[..., k]]] = tag[..., k][valid[..., k]].to(torch.uint8)
        assert model.hostmem_lookup(tokens)[..., 128:].abs().sum() > 0
        expected = model(tokens)
    with tempfile.TemporaryDirectory(prefix='run97-submission-') as folder:
        checkpoint = Path(folder) / 'tiny.pt'
        source.save_checkpoint(checkpoint, model, {'scope': 'disposable CPU fixture'})
        candidate = source.load_for_eval(str(checkpoint), torch.device('cpu'))
        wrapper = wrapper_module.ModelWrapper(candidate)
        assert wrapper.max_seq_len == 1024
        assert wrapper.get_eval_worker() == {'worker_id': 0, 'worker_count': 1, 'is_leader': True}
        wrapper.max_seq_len = model.config.sequence_len
        seen = []

        def check_linear(module, inputs, result):
            assert inputs[0].dtype == result.dtype == torch.float32
            seen.append(type(module).__name__)

        hooks = [layer.register_forward_hook(check_linear) for layer in candidate.modules()
                 if isinstance(layer, torch.nn.Linear)]
        try:
            with torch.no_grad():
                logits = wrapper(tokens)
                assert logits.shape == (2, 32, 32768) and logits.dtype == torch.float32
                assert torch.equal(expected, logits)
                validate_inference_behavior(wrapper, torch.device('cpu'), 32768)
                changed = tokens.clone()
                changed[:, 16:] += 71
                assert torch.equal(logits[:, :16], wrapper(changed)[:, :16])
        finally:
            for hook in hooks:
                hook.remove()
        assert seen and not candidate.use_nki_glue
    return {'scope': 'Disposable six-block CPU fixture, 64-token context, nonzero hashed/OM rows and tags',
            'checkpoint_roundtrip_logits_bitwise_equal': True,
            'linear_inputs_outputs_and_logits_fp32': True,
            'causality_batch_independence_determinism_worker_contract': True,
            'limitations': 'CPU fixture; full 1024-token device scorer evidence retained separately; full checkpoint local handoff pending.'}


def main():
    """Create an immutable submission snapshot and checksum manifest."""
    if len(sys.argv) != 2 or Path(sys.argv[1]).name != sys.argv[1]:
        raise SystemExit('Pass a plain submission attempt name')
    attempt = sys.argv[1]
    output = RUN / 'out/full' / attempt
    receipt = RUN / 'artifacts' / f'{attempt}.json'
    archive = RUN / 'artifacts' / f'submission-{attempt.removeprefix("official-")}.zip'
    assert not receipt.exists()
    files = {name: (RUN / name).read_bytes() for name in ('train.py', 'inference.py')}
    assert sha(files['train.py']) == SOURCE_SHA and sha(files['inference.py']) == INFERENCE_SHA
    measured = RUN / 'out/full/full-14400-01'
    assert json.loads((measured / 'status.json').read_text())['phase'] == 'complete'
    core = json.loads((measured / 'core.json').read_text())
    assert len(core['results']) == 22 and core['wall_seconds'] < 3600
    text = (measured / 'eval-public.log').read_text()
    public, _ = json.JSONDecoder().raw_decode(text[text.index('{\n  "checkpoint_size"'):])
    assert public['checkpoint_size']['within_cap'] and not public['eval_over_timeout']
    preflight = (measured / 'preflight.log').read_text()
    assert SOURCE_SHA in preflight and INFERENCE_SHA in preflight
    output.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        target = output / name
        if target.exists():
            assert target.read_bytes() == data
        else:
            target.write_bytes(data)
    checks = cpu_checks(output)
    result = subprocess.run([sys.executable, 'prepare.py', 'check', '--train-py', str(output / 'train.py'),
                             '--inference-py', str(output / 'inference.py'), '--launch-command', COMMAND],
                            cwd=REPO, capture_output=True, text=True, check=True)
    manifest = {name: {'sha256': sha(data), 'bytes': len(data)} for name, data in files.items()}
    if archive.exists():
        with zipfile.ZipFile(archive) as package:
            for name, data in files.items():
                assert package.read(name) == data
            assert package.read('launch-command.txt').decode() == COMMAND + '\n'
    else:
        with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as package:
            for name, data in files.items():
                package.writestr(name, data)
            package.writestr('launch-command.txt', COMMAND + '\n')
            package.writestr('manifest.json', json.dumps(manifest, indent=2) + '\n')
    data = {'run_id': RUN.name, 'attempt_id': attempt, 'status': 'prepared',
            'prepared_at_utc': datetime.now(timezone.utc).isoformat(),
            'source_sha256': SOURCE_SHA, 'inference_sha256': INFERENCE_SHA,
            'source_changes': 'None: identical to measured full-14400-01 source.',
            'source': str((output / 'train.py').relative_to(REPO)),
            'inference': str((output / 'inference.py').relative_to(REPO)),
            'budget_seconds': 14400, 'launch_command': COMMAND, 'files': manifest,
            'local_val_bpb': public['val_bpb'], 'local_core': core['core_metric'],
            'local_core_wall_seconds': core['wall_seconds'], 'checkpoint_size': public['checkpoint_size'],
            'compliance': {'eligible_parameters': 'Backbone, hashed rows and OM rows initialize without training statistics and update via model output-loss gradients. Count scratch discarded. OM tags classified as stored data.',
                           'eligible_parameter_bytes': public['checkpoint_size']['param_bytes'],
                           'non_parameter_bytes': public['checkpoint_size']['non_param_bytes'],
                           'label_confirmation': 'the user explicitly waived pending AWS fixed-label confirmation in this submission chat on October 24, 2026; no organizer approval claimed.'},
            'cpu_checks': checks, 'prepare_check': result.stdout.strip(),
            'archive': {'path': str(archive.relative_to(REPO)), 'bytes': archive.stat().st_size,
                        'sha256': sha(archive.read_bytes())}}
    receipt.write_text(json.dumps(data, indent=2) + '\n')
    (RUN / 'support/submission-launch-command.txt').write_text(COMMAND + '\n')
    print(json.dumps(data, indent=2))


if __name__ == '__main__':
    main()
