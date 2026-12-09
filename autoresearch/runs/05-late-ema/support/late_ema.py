"""Draft shard-local tail EMA; not yet selected or integrated into a run."""

import math

import torch
import torch.distributed as dist


class LateGroupEMA:
    """Average owned row shards and assemble a final blended checkpoint.

    Args:
        parameters: Named, replicated, contiguous two-dimensional parameters.
        rank: Owner rank for an equal row partition.
        world_size: Number of equal row partitions.
        start_fraction: Charged-budget fraction at which averaging starts.
        half_life_fraction: EMA half-life as a fraction of the charged budget.
        period: Optimizer updates between EMA samples.
        blend: Fraction of the EMA in the final checkpoint weights.
    """

    def __init__(self, parameters, rank, world_size, start_fraction=0.9,
                 half_life_fraction=0.02, period=10, blend=0.65):
        if not (0 <= rank < world_size and 0 <= start_fraction < 1
                and half_life_fraction > 0 and period >= 1 and 0 <= blend <= 1):
            raise ValueError('Invalid EMA partition or schedule')
        self.rank, self.world_size = rank, world_size
        self.start_fraction, self.half_life_fraction = start_fraction, half_life_fraction
        self.period, self.blend = period, blend
        self.parameters = list(parameters)
        self.averages = {}
        for name, parameter in self.parameters:
            if parameter.ndim != 2 or parameter.shape[0] % world_size or not parameter.is_contiguous():
                raise ValueError(f'{name}: EMA requires contiguous2D and evenly divisible rows')
            if name in self.averages:
                raise ValueError(f'Duplicate EMA parameter {name}')
            self.averages[name] = torch.empty_like(self.shard(parameter), dtype=torch.float32)
        # A mutable scalar avoids compiling a distinct EMA graph per wall-time rate.
        self.rate_host = torch.zeros((), dtype=torch.float32)
        self.rate = self.rate_host.to(self.parameters[0][1].device) if self.parameters else self.rate_host
        self.last_progress = None
        self.last_step = None
        self.samples = 0

    def shard(self, parameter):
        """Return the live row shard owned by this rank."""
        rows = parameter.shape[0] // self.world_size
        return parameter.narrow(0, self.rank * rows, rows)

    @torch.no_grad()
    def prime(self):
        """Exercise averaging and gather shapes at the first real optimizer step.

        Live weights are reassembled from exact copies, preserving their values.
        The caller must synchronize before recording that optimizer boundary.
        This work belongs to the existing five-step startup allowance.
        """
        if self.samples:
            raise RuntimeError('Cannot prime after averaging starts')
        self.rate.zero_()
        for name, parameter in self.parameters:
            source = self.shard(parameter).float()
            self.averages[name].copy_(source)
            self.averages[name].lerp_(source, self.rate)
        self.samples = 1
        self.finalize()
        self.samples = 0

    @torch.no_grad()
    def update(self, step, progress, force=False):
        """Sample post-update weights at agreed charged progress.

        Forced terminal sampling includes the final optimizer iterate. No averaging
        operation writes live parameters or optimizer state before finalization.
        """
        if not math.isfinite(progress) or progress < 0:
            raise ValueError('EMA progress must be finite and nonnegative')
        if self.last_progress is not None and progress < self.last_progress:
            raise ValueError('EMA progress moved backwards')
        if progress < self.start_fraction or step == self.last_step:
            return
        if self.last_step is not None and not force and step - self.last_step < self.period:
            return
        rate = None if self.last_progress is None else -math.expm1(
            -math.log(2) * (progress - self.last_progress) / self.half_life_fraction)
        if rate is not None:
            self.rate_host.fill_(rate)
            self.rate.copy_(self.rate_host)
        for name, parameter in self.parameters:
            source = self.shard(parameter).float()
            if rate is None:
                self.averages[name].copy_(source)
            else:
                self.averages[name].lerp_(source, self.rate)
        self.last_step, self.last_progress = step, progress
        self.samples += 1

    @torch.no_grad()
    def blended_shards(self):
        """Return final blends without changing live model parameters."""
        if self.samples == 0:
            raise RuntimeError('No tail EMA samples; refuse an unaveraged result')
        return {name: torch.lerp(self.shard(parameter).float(), self.averages[name], self.blend)
                .to(parameter.dtype).contiguous() for name, parameter in self.parameters}

    @torch.no_grad()
    def finalize(self):
        """Blend selected groups and replicate them once, inside the training clock."""
        if self.world_size > 1:
            if not dist.is_initialized() or dist.get_world_size() != self.world_size or dist.get_rank() != self.rank:
                raise RuntimeError('EMA distributed partition does not match the process group')
        shards = self.blended_shards()
        for name, parameter in self.parameters:
            if self.world_size == 1:
                parameter.copy_(shards[name])
            else:
                dist.all_gather_into_tensor(parameter, shards[name])
