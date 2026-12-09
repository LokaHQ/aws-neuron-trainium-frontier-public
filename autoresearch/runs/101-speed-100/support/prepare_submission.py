"""Package run 101's exact 2048x10 source with disposable CPU contract checks."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

import torch

RUN = Path(__file__).resolve().parents[1]
REPO = RUN.parents[2]
SOURCE_SHA = '6df895c1800ba2c8e97ce22621232346f381019fbca814a81c7acaccb66576aa'
INFERENCE_SHA = '8f310afc0c12b6c2a56b6395edd07ee1e8f86c84ed43751d4255027e75e105c3'
COMMAND = 'R101_WIDTH=2048 R101_DEPTH=10 NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py'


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
    os.environ['R101_WIDTH'] = '2048'
    os.environ['R101_DEPTH'] = '10'
    source = load('_run100_submission', output / 'train.py')
    wrapper_module = load('_run100_submission_wrapper', output / 'inference.py')
    fixture = load('_run100_fixture', RUN / 'support/check_98.py')
    assert source.COMPUTE_DTYPE == torch.bfloat16
    assert source.EVAL_COMPUTE_DTYPE == torch.float32
    assert source.build_config().om_orders == (12, 16, 24, 32)
    assert source.BRACKETS and source.RELAY and source.QA_REPEAT
    assert source.build_config().n_embd == 2048 and source.build_config().backout
    assert source.build_config().n_layer == 10 and source.build_config().n_head == 16
    assert source.QUOTA_SCALE == 2.0 and source.MULTI_SPAN == 3
    assert source.HARVEST_SHARDS == 6000 and source.HARVEST_ROW_GROUPS == 4
    model = fixture.build(source, om=True)
    model.eval()
    with torch.no_grad():
        model.backout_raw.fill_(0.8)
    with torch.no_grad():
        for table in model.hostmem:
            table.weight.copy_(torch.randn(table.weight.shape, dtype=torch.float32) * 0.02)
        for table in model.hostmem_om:
            table.weight.copy_(torch.randn(table.weight.shape, dtype=torch.float32) * 0.03)
        tokens = torch.arange(64).reshape(2, 32).long()
        slot, tag, valid = source.om_slot_tag(tokens, model.config.om_orders,
                                           model.config.om_primes, model.config.om_seed)
        for k, tags in enumerate(model.om_tags):
            tags.tags[slot[..., k][valid[..., k]]] = tag[..., k][valid[..., k]].to(torch.uint8)
        assert model.hostmem_lookup(tokens)[..., 128:].abs().sum() > 0
        expected = model(tokens)
    with tempfile.TemporaryDirectory(prefix='run100-submission-') as folder:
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
    return {'scope': 'Disposable six-block CPU fixture, 64-token context, nonzero backout scalar, hashed/OM rows and tags',
            'checkpoint_roundtrip_logits_bitwise_equal': True,
            'nonzero_backout_checkpoint_roundtrip': True,
            'linear_inputs_outputs_and_logits_fp32': True,
            'causality_batch_independence_determinism_worker_contract': True,
            'limitations': 'CPU fixture; run 101 full-size device scoring and checkpoint handoff pending.'}


def main():
    """Create an immutable submission snapshot and checksum manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('attempt')
    parser.add_argument('--in-progress', action='store_true',
                        help='Package an explicitly ordered submission before local scoring completes; scores stay null.')
    args = parser.parse_args()
    if Path(args.attempt).name != args.attempt:
        raise SystemExit('Pass a plain submission attempt name')
    attempt = args.attempt
    output = RUN / 'out/full' / attempt
    receipt = RUN / 'artifacts' / f'{attempt}.json'
    archive = RUN / 'artifacts' / f'submission-{attempt.removeprefix("official-")}.zip'
    assert not receipt.exists()
    files = {name: (RUN / name).read_bytes() for name in ('train.py', 'inference.py')}
    assert sha(files['train.py']) == SOURCE_SHA and sha(files['inference.py']) == INFERENCE_SHA
    measured = RUN / 'out/full/full-14400-01'
    core = {'core_metric': None, 'wall_seconds': None}
    public = {'val_bpb': None, 'checkpoint_size': None}
    if not args.in_progress:
        assert json.loads((measured / 'status.json').read_text())['phase'] == 'complete'
        core = json.loads((measured / 'core.json').read_text())
        assert len(core['results']) == 22 and core['wall_seconds'] < 3600
        text = (measured / 'eval-public.log').read_text()
        public, _ = json.JSONDecoder().raw_decode(text[text.index('{\n  "checkpoint_size"'):])
        assert public['checkpoint_size']['within_cap'] and not public['eval_over_timeout']
    else:
        assert (measured / 'training-started.txt').is_file()
    preflight = (measured / 'preflight.log').read_text()
    assert SOURCE_SHA in preflight and INFERENCE_SHA in preflight
    assert (measured / 'width.txt').read_text().strip() == '2048 x 10'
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
            'source_changes': 'None: identical to full-14400-01 preflight source.',
            'local_scoring_pending': args.in_progress,
            'source': str((output / 'train.py').relative_to(REPO)),
            'inference': str((output / 'inference.py').relative_to(REPO)),
            'budget_seconds': 14400, 'launch_command': COMMAND, 'files': manifest,
            'local_val_bpb': public['val_bpb'], 'local_core': core['core_metric'],
            'local_core_wall_seconds': core['wall_seconds'], 'checkpoint_size': public['checkpoint_size'],
            'compliance': {'eligible_parameters': 'Backbone, hashed rows and OM rows initialize without training statistics and update via model output-loss gradients. Count scratch discarded. OM tags classified as stored data.',
                           'eligible_parameter_bytes': (public['checkpoint_size'] or {}).get('param_bytes'),
                           'non_parameter_bytes': (public['checkpoint_size'] or {}).get('non_param_bytes'),
                           'stored_data_plan': '1,006,632,960 uint8 OM tags plus small buffers/metadata; below 1 GiB by plan, final checkpoint unmeasured.',
                           'label_confirmation': 'Fixed-label wording remains unconfirmed by AWS; prior run 97 waiver retained in memory. the user explicitly ordered run 101 2048x10 submission October 26, 2026; no organizer approval claimed.'},
            'cpu_checks': checks, 'prepare_check': result.stdout.strip(),
            'archive': {'path': str(archive.relative_to(REPO)), 'bytes': archive.stat().st_size,
                        'sha256': sha(archive.read_bytes())}}
    receipt.write_text(json.dumps(data, indent=2) + '\n')
    (RUN / 'support/submission-launch-command.txt').write_text(COMMAND + '\n')
    print(json.dumps(data, indent=2))


if __name__ == '__main__':
    main()
