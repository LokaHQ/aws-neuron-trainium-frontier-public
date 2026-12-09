"""Exercise public capture APIs and four collective executions on all64 ranks."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

from nrt_capture import NrtCapture


def main():
    """Fail before expensive training if capture/serialization cannot complete."""
    run = Path(__file__).resolve().parents[1]
    out = Path(sys.argv[1]).resolve()
    rank = int(os.environ['RANK'])
    root = out / f'rank{rank:02d}'
    root.mkdir(parents=True, exist_ok=False)
    cache = root / 'neff-cache'
    cache.mkdir()
    os.environ['TORCH_NEURONX_NEFF_CACHE_DIR'] = str(cache)
    spec = importlib.util.spec_from_file_location('capture_native60', run / 'train.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    _, _, _, world, device = module.init_runtime('neuron')
    assert world == 64 and os.environ['NEURON_LOGICAL_NC_CONFIG'] == '2'
    tensor = module.torch.ones(128, device=device)
    module.dist.all_reduce(tensor)
    module.synchronize(device)
    module.torch.neuron.empty_cache()
    module.dist.barrier()
    (root / 'capture').mkdir()
    capture = NrtCapture(root / 'capture', cache, rank, rank == 0) if rank in (0, 63) else None
    try:
        if capture is not None:
            capture.start()
        module.dist.barrier()
        for _ in range(4):
            module.dist.all_reduce(tensor)
            module.synchronize(device)
        module.dist.barrier()
        if capture is not None:
            capture.stop()
            session = capture.session_dir
            assert (session / 'ntrace.pb').stat().st_size > 0
            if rank == 0:
                assert (session / 'selected-vnc.ntff').stat().st_size > 0
            (root / 'capture-proof.json').write_text(json.dumps(capture.record, indent=2) + '\n')
        module.dist.barrier()
        (root / 'result.json').write_text(json.dumps({'status': 'PASS', 'world': world,
             'rank': rank, 'collective_executions': 4, 'scope': 'Capture API smoke; no training or throughput claim'}) + '\n')
    finally:
        if capture is not None:
            if capture.runtime_started or capture.device_started:
                capture.stop()
            else:
                capture.close()
        module.cleanup_runtime()


if __name__ == '__main__':
    main()
