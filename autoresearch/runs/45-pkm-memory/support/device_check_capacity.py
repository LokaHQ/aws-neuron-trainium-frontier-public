"""Exercise the full consolidated9B scoring model without creating a checkpoint."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import time

import torch

RUN = Path(__file__).resolve().parents[1]


def main():
    receipt = RUN / 'artifacts/scoring-capacity-05.json'
    assert not receipt.exists(), 'Preserve device evidence'
    spec = importlib.util.spec_from_file_location('memory46_capacity', RUN / 'train.py')
    t = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = t
    spec.loader.exec_module(t)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    device = torch.device('neuron')
    t.COMPUTE_DTYPE = torch.bfloat16
    t._MEMORY_BUILD_DEVICE = 'meta'
    model = t.GPT(t.build_config())
    model.init_weights()
    t._MEMORY_BUILD_DEVICE = 'cpu'
    start = time.monotonic()
    result = {'passed': False, 'scope': 'One native scoring replica, full consolidatedbf16 table,1/2/4x1024 causal forwards; no checkpoint'}
    try:
        model.memory.values = torch.nn.Parameter(torch.zeros(8388608, 1024, dtype=torch.bfloat16, device=device))
        model.to(device)
        model.eval()
        count = sum(p.numel() for p in model.parameters())
        assert count == 8995210284
        with torch.no_grad():
            for batch in (1, 2, 4):
                x = torch.arange(batch * 1024, device=device, dtype=torch.int32).reshape(batch, -1) % 32768
                logits = model(x)
                t.synchronize(device)
                assert logits.shape == (batch, 1024, 32768)
                assert torch.isfinite(logits).all().item()
                del logits
        result.update(passed=True, unique_parameters=count, parameter_bytes=sum(p.numel() * p.element_size() for p in model.parameters()), checked_batch_sizes=[1, 2, 4])
    except Exception as error:
        result['error'] = repr(error)
        raise
    finally:
        result['wall_seconds'] = time.monotonic() - start
        receipt.write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
