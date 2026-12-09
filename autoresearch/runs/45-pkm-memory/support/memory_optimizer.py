"""Chunkedfp32 memory-bank AdamW; time/averaging each advance once per update."""

def _memory_adamw_chunk(ps, grads, moments, squares, lrm, step, world: int):
    lr = lrm * .001
    bias1 = 1.0 - torch.pow(torch.full_like(step, .8), step)
    bias2 = 1.0 - torch.pow(torch.full_like(step, .995), step)
    for p, raw, m, v in zip(ps, grads, moments, squares):
        grad = raw.float() / world
        m.lerp_(grad, 1.0 - .8)
        v.lerp_(grad.square(), 1.0 - .995)
        p.sub_((lr / bias1) * m / ((v / bias2).sqrt() + 1e-10))


class ColumnMemoryOptimizer(PackedAnvilAdamW):
    """Inherited backbone optimizer plus local memory columns, with bounded update graphs."""
    def __init__(self, groups, values):
        super().__init__(groups)
        self.memory_parameters = [values]
        self.add_param_group(dict(kind='column_memory', params=self.memory_parameters, lr=.001,
                                 initial_lr=.001, betas=(.8,.995),eps=1e-10,weight_decay=0.))
        self.memory_m = [torch.zeros_like(p) for p in self.memory_parameters]
        self.memory_v = [torch.zeros_like(p) for p in self.memory_parameters]
        self.memory_t = torch.zeros((), dtype=torch.float32, device=self.memory_parameters[0].device)

    @torch.no_grad()
    def step(self):
        super().step()
        if any(p.grad is None for p in self.memory_parameters):
            raise RuntimeError('Every memory bank must have a gradient')
        self.memory_t.add_(1)
        native = self.memory_parameters[0].device.type == 'neuron'
        fn = _compiled('memory_adamw_chunk', _memory_adamw_chunk) if native else _memory_adamw_chunk
        size = self.memory_parameters[0].numel()
        assert all(p.numel() == size for p in self.memory_parameters)
        for start in range(0, size, 524288):
            end = min(size, start + 524288)
            view = lambda tensors: [x.reshape(-1)[start:end] for x in tensors]
            fn(view(self.memory_parameters), view([p.grad for p in self.memory_parameters]),
               view(self.memory_m), view(self.memory_v), self._lrm_dev, self.memory_t, self.world)
