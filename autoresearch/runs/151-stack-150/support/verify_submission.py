"""Verify imported run 151 upload provenance and its CPU inference contract."""

import ast
import builtins
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[4]
RUN = Path(__file__).resolve().parents[1]
PACKAGE = RUN / 'artifacts/submission-151-nm-20261102-01'
LAUNCH = ('NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py'
          ' --device-type neuron --expected-world-size 64 --device-batch-size 16'
          ' --global-batch-tokens 1048576 --max-train-seconds 14400 --num-steps 1000000 --no-eval-public')


def load(name, path):
    """Import a source without running its entrypoint."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def active_store_check(train, inference_path):
    """Check an FP8-host checkpoint with a nonempty v2 store and trusted invariants."""
    import numpy as np
    import torch
    from core_eval import evaluator

    config = train.GPTConfig(
        sequence_len=1024, vocab_size=32768, n_layer=2, n_head=1, n_embd=16,
        use_bigram_hash=False, use_ortho_init=False, xsa_last_n=1, value_embeds=1,
        hostmem_heads=1, hostmem_rows=32, hostmem_dim=8, hostmem_prime=31,
        hostmem_spec=((3, 5),), hostmem_table_fp8=True, hostmem_fp8_exp=0,
        ngram_orders=(2,), ngram_buckets=64, ngram_topm=1, ngram_format="v2+prev",
    )
    torch.manual_seed(42)
    model = train.GPT(config)
    model.init_weights()
    ids = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]])
    hashes, _ = train.ngram_hashes(ids.numpy(), (2,))
    context = np.array([hashes[2][0, 1] & np.uint64(0xFFFFFFFFFFFF8000)], dtype=np.uint64)
    table, _ = train.ngram2_build_table(64, context, np.array([3]), np.array([8]), np.array([1.0]))
    with torch.no_grad():
        model.hostmem[0].weight.copy_(torch.linspace(-1, 1, 256).reshape(32, 8))
        model.ngram.table.copy_(torch.from_numpy(table))
        model.ngram.weights.fill_(-1)
    assert train.ngram2_lookup(table, ids.numpy(), 2)[0][0, 1]
    with tempfile.TemporaryDirectory(prefix="run151-submission-check-") as temp:
        checkpoint = Path(temp) / "tiny.pt"
        train.save_checkpoint(checkpoint, model, {"probe": "CPU FP8 host and active v2 store"})
        inference = load("_run151_inference", inference_path)
        wrapped = inference.load_for_eval(str(checkpoint), torch.device("cpu"))
        assert wrapped.model.hostmem[0].weight.dtype == torch.float8_e4m3fn
        assert wrapped.model.ngram.ready() and wrapped.model.config.ngram_format == "v2+prev"
        assert wrapped.get_eval_worker() == {"worker_id": 0, "worker_count": 1, "is_leader": True}
        with torch.no_grad():
            logits = wrapped(ids)
            assert logits.dtype == torch.float32 and logits.shape == (2, 4, 32768)
            assert torch.isfinite(logits).all()
            torch.testing.assert_close(logits[:1], wrapped(ids[:1]), rtol=0, atol=0)
            changed = ids[:1].clone()
            changed[0, 3] = 7
            torch.testing.assert_close(logits[:1, :3], wrapped(changed)[:, :3], rtol=0, atol=0)
        state = evaluator.snapshot_model_state(wrapped)
        evaluator.validate_inference_behavior(wrapped, torch.device("cpu"), 32768, batch_sizes=(2,))
        evaluator.assert_model_state_unchanged(wrapped, state)


def main():
    """Check exact transferred bytes and small active-store inference behavior."""
    sys.path.insert(0, str(REPO))
    import torch
    import prepare
    torch.set_num_threads(2)
    manifest = json.loads((PACKAGE / 'manifest.json').read_text())
    for name in ('train.py', 'inference.py'):
        data = (PACKAGE / name).read_bytes()
        assert len(data) == manifest[name]['bytes'] < 1048576
        assert hashlib.sha256(data).hexdigest() == manifest[name]['sha256']
        ast.parse(data, feature_version=(3, 11))
    source = REPO / manifest['source']
    assert hashlib.sha256(source.read_bytes()).hexdigest() == manifest['source_sha256']
    assert hashlib.sha256((REPO / manifest['env_file']).read_bytes()).hexdigest() == manifest['env_sha256']
    for key in list(os.environ):
        if re.match(r'R\d+_', key):
            del os.environ[key]
    # CPU hosts lack NKI. These unused decorators are never executed here.
    try:
        import nki  # noqa: F401
        fixture = False
    except ImportError:
        builtins.nki = SimpleNamespace(jit=lambda function: function)
        fixture = True
    os.environ.update(manifest['frozen_switches'])
    original = load('_run151_original', source)
    for key in manifest['frozen_switches']:
        del os.environ[key]
    packaged = load('_run151_packaged', PACKAGE / 'train.py')
    assert original.asdict(original.build_config()) == packaged.asdict(packaged.build_config())
    primitive = (str, int, float, bool, type(None))
    compared = []
    for key, value in vars(original).items():
        if key.isupper() and not key.startswith('_') and (isinstance(value, primitive) or
                isinstance(value, tuple) and all(isinstance(v, primitive) for v in value)):
            assert value == getattr(packaged, key), key
            compared.append(key)
    assert not packaged.XOLT_SCREEN_STEPS and not packaged.TIMING150
    assert packaged.SPDD_MIX_KEEP in ('', '0')
    assert 'R119_SPDD_MIX_KEEP' not in manifest['frozen_switches']
    assert 'mcspan' not in packaged.TASKMIX_KINDS
    assert packaged.NGRAM_OVERFILL and packaged.NGRAM_GATE == 'prev'
    assert packaged.build_config().ngram_format == 'v2+prev'
    assert packaged.EVAL_COMPUTE_DTYPE == torch.float32
    assert packaged.compute_dtype_for(SimpleNamespace(type='neuron')) == torch.bfloat16
    assert not prepare.check_submission(str(PACKAGE / 'train.py'), LAUNCH,
                                       inference_py_path=str(PACKAGE / 'inference.py'))
    # Reuse the trusted contract, including FP8 host checkpoint round-trip.
    checker = load('_run151_contract', REPO / 'autoresearch/runs/00-baseline/support/check_phase2.py')
    checker.TRAIN_PATH, checker.INFERENCE_PATH = PACKAGE / 'train.py', PACKAGE / 'inference.py'
    checker.main()
    active_store_check(packaged, PACKAGE / 'inference.py')
    (PACKAGE / 'launch-command.txt').write_text(LAUNCH + '\n')
    result = {'run_id': RUN.name, 'train_sha256': manifest['train.py']['sha256'],
              'inference_sha256': manifest['inference.py']['sha256'],
              'primitive_globals_compared': len(compared), 'cpu_decorator_fixture': fixture,
              'checks': ['source/env/upload SHA256', 'Python 3.11 syntax', 'model and training configuration equality',
                         'screen/diagnostic flags disabled', 'official static check', 'trusted CPU inference contract',
                         'active v2+prev store and FP8 host: causal, batch-independent, FP32, state-preserving'],
              'limitations': 'CPU checks here; server package device check changes reserve/build-point for a 1200s budget. Exact four-hour upload has no completed native run.'}
    (PACKAGE / 'checks/local-verification.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
