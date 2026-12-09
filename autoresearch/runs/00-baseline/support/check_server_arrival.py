"""Check 64-rank LNC2 device math, autograd and collectives without training data."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist


def main():
    """Run exact synthetic checks on the complete reserved Trainium host."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get('NEURON_LOGICAL_NC_CONFIG') != '2':
        raise RuntimeError('Arrival check requires NEURON_LOGICAL_NC_CONFIG=2')
    if int(os.environ.get('WORLD_SIZE', '0')) != 64:
        raise RuntimeError('Arrival check requires all 64 ranks')
    started = time.monotonic()
    dist.init_process_group('neuron')
    try:
        rank, world_size = dist.get_rank(), dist.get_world_size()
        device = torch.device('neuron')
        left = torch.ones((128, 128), dtype=torch.bfloat16, device=device,
                          requires_grad=True)
        right = torch.full((128, 128), 2.0, dtype=torch.bfloat16, device=device,
                           requires_grad=True)
        operation = torch.compile(lambda x, y: (x @ y).sum(), backend='neuron',
                                  fullgraph=True)
        loss = operation(left, right)
        loss.backward()
        torch.neuron.synchronize()
        torch.testing.assert_close(loss.detach().cpu().float(), torch.tensor(4194304.0),
                                   rtol=0, atol=0)
        torch.testing.assert_close(left.grad.cpu().float(), torch.full((128, 128), 256.0),
                                   rtol=0, atol=0)
        torch.testing.assert_close(right.grad.cpu().float(), torch.full((128, 128), 128.0),
                                   rtol=0, atol=0)
        value = torch.tensor([rank + 1.0], dtype=torch.float32, device=device)
        dist.all_reduce(value)
        torch.neuron.synchronize()
        torch.testing.assert_close(value.cpu(), torch.tensor([2080.0]), rtol=0, atol=0)
        identity = torch.tensor([float(rank)], dtype=torch.float32, device=device)
        gathered = [torch.empty_like(identity) for _ in range(world_size)]
        dist.all_gather(gathered, identity)
        torch.neuron.synchronize()
        actual = torch.cat([item.cpu() for item in gathered])
        torch.testing.assert_close(actual, torch.arange(64, dtype=torch.float32),
                                   rtol=0, atol=0)
        dist.barrier()
        if rank == 0:
            result = {
                'status': 'passed', 'verified_at_utc': datetime.now(timezone.utc).isoformat(),
                'world_size': world_size, 'logical_neuroncore_config': 2,
                'elapsed_seconds': time.monotonic() - started,
                'checks': ['Compiled BF16 matmul/reduction', 'Exact autograd on both inputs',
                           '64-rank FP32 all-reduce', '64-rank all-gather and rank agreement',
                           'Distributed barrier'],
                'limitations': 'Synthetic hardware readiness only; no model training, data, checkpoint or scores.',
            }
            with args.output.open('x') as stream:
                json.dump(result, stream, indent=2)
                stream.write('\n')
            print(json.dumps(result), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
