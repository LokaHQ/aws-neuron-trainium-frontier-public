"""Run the draft's final gather on disposable local Gloo processes."""

import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from late_ema import LateGroupEMA


def worker(rank, world_size, init_file, output_dir):
    dist.init_process_group('gloo', init_method='file://' + init_file,
                            rank=rank, world_size=world_size)
    try:
        initial = torch.arange(24, dtype=torch.float32).view(8, 3)
        model = torch.nn.Module()
        model.register_parameter('selected', torch.nn.Parameter(initial.clone()))
        model.register_parameter('unselected', torch.nn.Parameter(torch.ones(2)))
        model.register_buffer('buffer', torch.tensor([42]))
        ema = LateGroupEMA([('selected', model.selected)], rank, world_size)
        ema.prime()
        assert torch.equal(model.selected, initial)
        assert ema.samples == 0
        ema.update(0, .9)
        with torch.no_grad():
            model.selected.add_(2)
        ema.update(1, .92, force=True)
        ema.finalize()
        torch.testing.assert_close(model.selected, initial + 1.35, rtol=2e-6, atol=2e-6)
        assert torch.equal(model.unselected, torch.ones(2))
        assert model.buffer.item() == 42
        gathered = [torch.empty_like(model.selected) for _ in range(world_size)]
        dist.all_gather(gathered, model.selected.detach())
        assert all(torch.equal(gathered[0], replica) for replica in gathered)
        if rank == 0:
            path = Path(output_dir) / 'checkpoint.pt'
            torch.save({'model_state': model.state_dict()}, path)
            restored = torch.load(path, weights_only=True)['model_state']
            torch.testing.assert_close(restored['selected'], initial + 1.35)
            assert restored['buffer'].item() == 42
    finally:
        dist.destroy_process_group()


def main():
    with tempfile.TemporaryDirectory(prefix='frontier-ema-gloo-') as directory:
        mp.spawn(worker, args=(2, str(Path(directory)/'rendezvous'), directory),
                 nprocs=2, join=True)
    result = {'status': 'passed', 'verified_at_utc': datetime.now(timezone.utc).isoformat(),
              'checks': ['Real two-rank Gloo final all-gather', 'Exact replica agreement',
                         'Analytic terminal blend', 'Checkpoint round trip',
                         'Unselected parameters and buffers unchanged'],
              'limitations': 'Local CPU collective only; Neuron collective compilation, memory and cost unmeasured.'}
    (Path(__file__).parent/'collective-checks.json').write_text(json.dumps(result, indent=2)+'\n')
    print('Late EMA two-rank Gloo and checkpoint: PASS')


if __name__ == '__main__':
    main()
