"""Column-sharded product-key memory, following Meta Memory Layers at Scale.

The submitted train.py embeds this fragment via support/render_candidate.py.
Values are trainable parameters, never a corpus index. Scoring uses consolidated
values and makes no cross-example collective or persistent state change.
"""

# These names are supplied by the sealed parent trainer: torch, nn, F, dist, math.
_MEMORY_SHARDED_TRAINING = False
_MEMORY_BUILD_DEVICE = 'cpu'
_MEMORY_CHECKPOINT_GROUP = None
_MEMORY_POOL_FORWARD = None
_MEMORY_POOL_BACKWARD = None
_MEMORY_ROWS_BACKWARD = None
_MEMORY_POOL_TILE = 8192


def _memory_select(h, query_weight, keys_a, keys_b, top_k: int):
    """Exact product-key top-k without instantiating the Cartesian key bank."""
    n, hidden = h.shape
    heads, n_a, half = keys_a.shape
    n_b = keys_b.shape[1]
    # A higher-precision CPU oracle removes batch-shape GEMM rounding from reference routing.
    # Native execution retains fp32 routing arithmetic and the fixed device parity bounds.
    dtype = torch.float64 if h.device.type == 'cpu' else torch.float32
    query = F.linear(F.rms_norm(h.to(dtype), (hidden,), eps=1e-6), query_weight.to(dtype))
    query = query.reshape(n, heads, 2, half)
    ids, weights = [], []
    for head in range(heads):
        sa = query[:, head, 0] @ keys_a[head].to(dtype).t()
        sb = query[:, head, 1] @ keys_b[head].to(dtype).t()
        va, ia = torch.topk(sa, top_k, dim=-1)
        vb, ib = torch.topk(sb, top_k, dim=-1)
        pairs = (va[:, :, None] + vb[:, None, :]).reshape(n, top_k * top_k)
        pair_ids = (ia[:, :, None] * n_b + ib[:, None, :]).reshape(n, top_k * top_k)
        chosen_scores, chosen = torch.topk(pairs, top_k, dim=-1)
        ids.append(torch.gather(pair_ids, 1, chosen).to(torch.int32))
        weights.append(torch.softmax(chosen_scores.float(), dim=-1))
    return torch.cat(ids, dim=-1), torch.cat(weights, dim=-1)



def _memory_select_tiled(h, query_weight, keys_a, keys_b, top_k, select_fn, chunk_size=512):
    """Evaluate every token against the full key bank using bounded compiled token blocks."""
    ids, scores = [], []
    for start in range(0, h.shape[0], chunk_size):
        part_ids, part_scores = select_fn(h[start:start + chunk_size], query_weight, keys_a, keys_b, top_k)
        ids.append(part_ids)
        scores.append(part_scores)
    return torch.cat(ids, dim=0), torch.cat(scores, dim=0)


def _memory_pool(values, ids, scores):
    # A bf16 forward representation and fp32 accumulation, matching the saved parameter representation.
    chosen = F.embedding(ids, values.to(torch.bfloat16)).float()
    return (chosen * scores.float().unsqueeze(-1)).sum(dim=1)


def _memory_pool_bwd(values, ids, scores, dy):
    chosen = F.embedding(ids, values.to(torch.bfloat16)).float()
    score_grad = (chosen * dy.float().unsqueeze(1)).sum(dim=-1)
    row_grad = (scores.float().unsqueeze(-1) * dy.float().unsqueeze(1)).reshape(-1, values.shape[1])
    # Keep table gradient accumulation fp32; bf16 reductions are unsafe for per-element AdamW tables.
    value_grad = torch.ops.aten.embedding_dense_backward(
        row_grad, ids.reshape(-1).long(), values.shape[0], -1, False)
    return value_grad.float(), score_grad


def _memory_rows_bwd(values, ids, scores, dy):
    """Compute request gradients without compiling a full-table scatter."""
    chosen = F.embedding(ids, values).float()
    score_grad = (chosen * dy.float().unsqueeze(1)).sum(dim=-1)
    row_grad = (scores.float().unsqueeze(-1) * dy.float().unsqueeze(1)).reshape(-1, values.shape[1])
    return row_grad, score_grad


def _memory_pool_tiled(values, ids, scores):
    fn = _MEMORY_POOL_FORWARD or _memory_pool
    return torch.cat([fn(values, ids[start:start + _MEMORY_POOL_TILE],
                         scores[start:start + _MEMORY_POOL_TILE])
                      for start in range(0, ids.shape[0], _MEMORY_POOL_TILE)], dim=0)


def _memory_pool_bwd_native(values, ids, scores, dy):
    """Accumulate every request in fp32 with duplicate-safe native scatter."""
    storage = memory_gradient_zero[1](values, values.shape[0])
    score_parts = []
    fn = _MEMORY_ROWS_BACKWARD or _memory_rows_bwd
    for start in range(0, ids.shape[0], _MEMORY_POOL_TILE):
        selected = ids[start:start + _MEMORY_POOL_TILE]
        row_grad, score_grad = fn(values, selected, scores[start:start + _MEMORY_POOL_TILE],
                                  dy[start:start + _MEMORY_POOL_TILE])
        storage = memory_gradient_scatter[2](storage, selected.reshape(-1), row_grad)
        score_parts.append(score_grad)
    return storage[:values.shape[0]], torch.cat(score_parts, dim=0)


class _ColumnMemoryLookup(torch.autograd.Function):
    """All-gather requests, pool each column shard, and exchange answers with their owners."""

    @staticmethod
    def forward(ctx, ids, scores, values, world: int):
        n, count = ids.shape
        width = values.shape[1]
        if world > 1:
            all_ids = torch.empty((world * n, count), dtype=torch.int32, device=ids.device)
            all_scores = torch.empty((world * n, count), dtype=torch.float32, device=scores.device)
            dist.all_gather_into_tensor(all_ids, ids.contiguous())
            dist.all_gather_into_tensor(all_scores, scores.float().contiguous())
        else:
            all_ids, all_scores = ids, scores.float()
        fn = _MEMORY_POOL_FORWARD if values.device.type == 'neuron' else None
        # Keep the whole-bank conversion outside the compiled gather graph.
        # The master parameter remainsfp32; backward returns itsfp32 gradient.
        forward_values = values.to(torch.bfloat16)
        pooled = (_memory_pool_tiled if fn else _memory_pool)(forward_values, all_ids, all_scores)
        if world > 1:
            received = torch.empty_like(pooled)
            dist.all_to_all_single(received, pooled.contiguous())
            result = received.reshape(world, n, width).permute(1, 0, 2).reshape(n, world * width)
        else:
            result = pooled
        ctx.save_for_backward(all_ids, all_scores, forward_values)
        ctx.world, ctx.n, ctx.width = world, n, width
        return result

    @staticmethod
    def backward(ctx, dy):
        ids, scores, values = ctx.saved_tensors
        world, n, width = ctx.world, ctx.n, ctx.width
        if world > 1:
            parts = dy.reshape(n, world, width).permute(1, 0, 2).contiguous().reshape(world * n, width)
            all_dy = torch.empty_like(parts)
            dist.all_to_all_single(all_dy, parts)
        else:
            all_dy = dy
        fn = _MEMORY_POOL_BACKWARD if values.device.type == 'neuron' else None
        value_grad, score_grad_all = (fn or _memory_pool_bwd)(values, ids, scores, all_dy)
        if world > 1:
            score_grad = torch.empty((n, scores.shape[1]), dtype=torch.float32, device=dy.device)
            dist.reduce_scatter_tensor(score_grad, score_grad_all.contiguous(), op=dist.ReduceOp.SUM)
        else:
            score_grad = score_grad_all
        # This is the sum of local-loss gradients; the local value optimizer averages it once by world.
        return None, score_grad, value_grad, None


class ProductKeyMemory(nn.Module):
    """A shared learned value bank selected by hidden-state product keys and a SwiLU projection."""

    compiled_select = None
    compiled_output = None

    def __init__(self, hidden: int, value_width: int, keys_a: int, keys_b: int, heads: int, half: int, top_k: int):
        super().__init__()
        world = dist.get_world_size() if _MEMORY_SHARDED_TRAINING and dist.is_initialized() else 1
        if value_width % world:
            raise ValueError('Value width must divide the memory-parallel allocation')
        if not 0 < top_k <= min(keys_a, keys_b):
            raise ValueError('Invalid top-k for product keys')
        self.parallel_world, self.hidden, self.value_width = world, hidden, value_width
        self.heads, self.half, self.top_k = heads, half, top_k
        self.query_weight = nn.Parameter(torch.zeros(heads * 2 * half, hidden))
        self.keys_a = nn.Parameter(torch.zeros(heads, keys_a, half))
        self.keys_b = nn.Parameter(torch.zeros(heads, keys_b, half))
        self.values = nn.Parameter(torch.zeros(keys_a * keys_b, value_width // world,
                                              device=_MEMORY_BUILD_DEVICE))
        self.output_weight = nn.Parameter(torch.zeros(hidden, value_width))
        self.swilu_weight = nn.Parameter(torch.zeros(value_width, hidden))

    @torch.no_grad()
    def initialize(self):
        # A private generator leaves every shared backbone initialization bitwise equal to the parent.
        gen = torch.Generator().manual_seed(42)
        self.query_weight.normal_(0.0, self.hidden ** -0.5, generator=gen)
        self.keys_a.uniform_(-1 / math.sqrt(2 * self.half), 1 / math.sqrt(2 * self.half), generator=gen)
        self.keys_b.uniform_(-1 / math.sqrt(2 * self.half), 1 / math.sqrt(2 * self.half), generator=gen)
        self.output_weight.copy_(torch.eye(self.hidden, self.value_width))
        self.swilu_weight.normal_(0.0, self.hidden ** -0.5, generator=gen)
        if self.values.device.type != 'meta':
            self.values.zero_()

    def forward(self, h):
        shape = h.shape
        flat = h.reshape(-1, shape[-1])
        if self.compiled_select is None:
            ids, scores = _memory_select(flat, self.query_weight, self.keys_a, self.keys_b, self.top_k)
        else:
            ids, scores = _memory_select_tiled(flat, self.query_weight, self.keys_a, self.keys_b,
                                              self.top_k, self.compiled_select)
        pooled = _ColumnMemoryLookup.apply(ids, scores, self.values, self.parallel_world)
        out = (self.compiled_output or _memory_output)(flat, pooled, self.output_weight, self.swilu_weight)
        return out.reshape(shape)

    @torch.no_grad()
    def export_values(self):
        """Consolidate columns on rank0 as bf16 parameters, charging copy/serialization to the run."""
        part = self.values.detach().cpu().to(torch.bfloat16).contiguous()
        if self.parallel_world == 1:
            return part
        rank = dist.get_rank()
        pieces = [torch.empty_like(part) for _ in range(self.parallel_world)] if rank == 0 else None
        dist.gather(part, pieces, dst=0, group=_MEMORY_CHECKPOINT_GROUP)
        return torch.cat(pieces, dim=1) if rank == 0 else None


def _memory_output(h, pooled, output_weight, swilu_weight):
    dtype = h.dtype
    gate = F.silu(F.linear(h, swilu_weight.to(dtype)))
    return F.linear(pooled.to(dtype) * gate, output_weight.to(dtype))
