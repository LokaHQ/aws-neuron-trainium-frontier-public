"""Check the transferred trained checkpoint through its actual CORE adapter on CPU."""

import hashlib
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / 'autoresearch/runs/00-baseline'
ATTEMPT = 'probe-600-01'


def state_sha256(model: torch.nn.Module) -> str:
    """Hash registered CPU state before and after inference."""
    checksum = hashlib.sha256()
    for name, value in model.state_dict().items():
        checksum.update(name.encode())
        checksum.update(value.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return checksum.hexdigest()


def main() -> None:
    """Verify strict loading, finite logits, causality and batch/state invariance."""
    torch.set_num_threads(4)
    checkpoint = RUN / 'out/probe' / ATTEMPT / 'final.pt'
    with tempfile.TemporaryDirectory(prefix='phase2-trained-checkpoint-') as cache:
        os.environ['NEURON_COMPETITION_R2_CACHE_DIR'] = cache
        sys.path.insert(0, str(ROOT))
        spec = importlib.util.spec_from_file_location('_probe_checkpoint_inference', RUN / 'inference.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        model = module.load_for_eval(str(checkpoint), torch.device('cpu'))
        assert model.max_seq_len == 1024
        assert model.get_eval_worker() == {'worker_id': 0, 'worker_count': 1, 'is_leader': True}
        parameters = sum(p.numel() for p in model.parameters())
        assert parameters == 195036182
        assert all(torch.isfinite(p).all().item() for p in model.parameters())
        before = state_sha256(model)
        torch.manual_seed(42)
        inputs = torch.randint(0, 32768, (2, 32))
        changed = inputs.clone()
        changed[:, 16:] = (changed[:, 16:] + 17) % 32768
        with torch.no_grad():
            together = model(inputs)
            alone = model(inputs[:1])
            suffix_changed = model(changed)
        assert together.shape == (2, 32, 32768)
        assert torch.isfinite(together).all().item()
        torch.testing.assert_close(together[:1], alone, atol=2e-4, rtol=2e-4)
        torch.testing.assert_close(together[:, :16], suffix_changed[:, :16], atol=2e-4, rtol=2e-4)
        after = state_sha256(model)
        assert before == after
        try:
            model(torch.zeros((1, 1025), dtype=torch.long))
        except ValueError:
            pass
        else:
            raise AssertionError('Adapter accepted more than 1024 tokens')
        result = {
            'attempt_id': ATTEMPT, 'device': 'cpu', 'checkpoint_loaded': True,
            'registered_parameters': parameters, 'parameters_finite': True, 'logits_finite': True,
            'synthetic_input_shape': [2, 32], 'evaluation_limit': 1024,
            'atol': 2e-4, 'rtol': 2e-4,
            'batch_independence_max_abs': (together[:1] - alone).abs().max().item(),
            'causality_max_abs': (together[:, :16] - suffix_changed[:, :16]).abs().max().item(),
            'state_sha256_before': before, 'state_sha256_after': after,
            'state_invariant': True, 'overlength_rejected': True,
            'limitations': 'CPU synthetic 32-token contract check; not CPU/Trainium parity, 1024-token performance, or a CORE score.',
        }
    (RUN / f'artifacts/{ATTEMPT}-checkpoint-check.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
