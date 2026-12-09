"""Restore selected averaged matrices to their final-iterate global norms."""

import torch
import torch.distributed as dist


@torch.no_grad()
def restore_group_norms(parameters, shards, rank, world_size):
    """Rescale owned blended shards using one global reduction of squared norms.

    Args:
        parameters: Named replicated matrices, evenly row-partitioned by rank.
        shards: Owned blended shards already cast to the stored parameter dtype.
        rank: Owner rank.
        world_size: Number of row partitions and distributed ranks.

    Returns:
        Rescaled contiguous owned shards, without mutating live parameters.
    """
    if world_size > 1 and (not dist.is_initialized()
                          or dist.get_world_size() != world_size
                          or dist.get_rank() != rank):
        raise RuntimeError('Norm restoration partition does not match process group')
    parameters = list(parameters)
    if not parameters:
        return {}
    sums = []
    for name, parameter in parameters:
        if parameter.ndim != 2 or parameter.shape[0] % world_size:
            raise ValueError(f'{name}: expected evenly row-partitioned matrix')
        rows = parameter.shape[0] // world_size
        live = parameter.narrow(0, rank * rows, rows)
        blended = shards[name]
        if blended.shape != live.shape or blended.dtype != live.dtype:
            raise ValueError(f'{name}: blended shard shape/dtype does not match')
        sums.append(torch.stack([live.float().square().sum(),
                                 blended.float().square().sum()]))
    energies = torch.stack(sums)
    if world_size > 1:
        dist.all_reduce(energies, op=dist.ReduceOp.SUM)
    norms = energies.sqrt()
    # Match upstream's zero-current-norm rule: leave a zero blend unchanged.
    ratios = torch.where(norms[:, 1] > 0, norms[:, 0] / norms[:, 1],
                         torch.ones_like(norms[:, 1]))
    return {name: (shards[name].float() * ratios[index]).to(parameter.dtype).contiguous()
            for index, (name, parameter) in enumerate(parameters)}
