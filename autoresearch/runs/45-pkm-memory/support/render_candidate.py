"""Render the canonical candidate from the exact successful33 source and declared replacements."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
REPO = RUN.parents[2]
PARENT = REPO/'autoresearch/runs/33-bigram-ve'


def expected_source():
    layer = (RUN/'support/memory_layer.py').read_text()
    optimizer = (RUN/'support/memory_optimizer.py').read_text()
    kernel = (RUN/'support/memory_scatter_nki.py').read_text()
    kernel = '\nif _NKI_AVAILABLE:\n' + '\n'.join('    '+line for line in kernel.splitlines()) + '\n'
    changes = [
        ('CHECKPOINT_RESERVE_SECONDS = 15.0', 'CHECKPOINT_RESERVE_SECONDS = 90.0'),
        ('NGRAM_HASHES = ((31337, 27191), (30011, 19997))',
         'NGRAM_HASHES = ((31337, 27191), (30011, 19997))\nMEMORY_LAYER = 8\nMEMORY_KEYS_A = 2048\nMEMORY_KEYS_B = 4096\nMEMORY_HEADS = 2\nMEMORY_HALF = 32\nMEMORY_TOP_K = 8\nMEMORY_VALUE_WIDTH = 1024'),
        ('    num_params = sum(p.numel() for p in model.parameters())\n',
         '    num_params = sum(p.numel() for p in model.parameters())\n    if model.memory is not None:\n        num_params += model.memory.values.numel() * (model.memory.parallel_world - 1)\n'),
        ('        print0("compile-only synthetic training step completed")',
         '''        if model.memory is not None:
            gather_started = time.monotonic()
            synthetic_values = model.memory.export_values()
            if dist.is_initialized():
                dist.barrier()
            print0(f"synthetic memory consolidation seconds={time.monotonic() - gather_started:.3f}")
            del synthetic_values
        print0("compile-only synthetic training step completed")'''),
        ('    ngram_tables: int = 0\n', '    ngram_tables: int = 0\n    memory_layer: int = -1\n    memory_keys_a: int = 0\n    memory_keys_b: int = 0\n    memory_heads: int = 0\n    memory_half: int = 0\n    memory_top_k: int = 0\n    memory_value_width: int = 0\n'),
        ('\nclass GPT(nn.Module):', '\n'+kernel+layer+'\n\nclass GPT(nn.Module):'),
        ('        self.block_scales = nn.Parameter(torch.empty(config.n_layer, 2))',
         '''        self.memory = ProductKeyMemory(config.n_embd, config.memory_value_width,
            config.memory_keys_a, config.memory_keys_b, config.memory_heads,
            config.memory_half, config.memory_top_k) if config.memory_layer >= 0 else None
        self.block_scales = nn.Parameter(torch.empty(config.n_layer, 2))'''),
        ('        self.sin.copy_(sin)\n', '        self.sin.copy_(sin)\n        if self.memory is not None:\n            self.memory.initialize()\n'),
        ('        by_unit: dict[tuple[int, int], list] = {}',
         '''        if self.memory is not None:
            matrix_specs.extend([(self.memory.output_weight, 1), (self.memory.swilu_weight, 1)])
        by_unit: dict[tuple[int, int], list] = {}'''),
        ('        param_groups = [\n', '''        param_groups = [
            *([dict(kind="adamw", params=[self.memory.query_weight, self.memory.keys_a, self.memory.keys_b],
                    lr=0.001, betas=(0.9, 0.95), eps=1e-10, weight_decay=0.0)] if self.memory is not None else []),
'''),
        ('        opt = (PackedAnvilAdamW if packed else AnvilAdamW)(param_groups)',
         '''        if self.memory is not None and not packed:
            param_groups.append(dict(kind="adamw", params=[self.memory.values], lr=0.001,
                                     initial_lr=0.001, betas=(0.8, 0.995), eps=1e-10, weight_decay=0.0))
        opt = (ColumnMemoryOptimizer(param_groups, self.memory.values) if packed and self.memory is not None
               else (PackedAnvilAdamW if packed else AnvilAdamW)(param_groups))'''),
        ('            vi = block.attn.ve_index\n', '            if self.memory is not None and layer_idx == self.config.memory_layer:\n                x = x + self.memory(x)\n            vi = block.attn.ve_index\n'),
        ('    for block in model.blocks:\n        # The whole attention island is not installed:',
         '''    global _MEMORY_POOL_FORWARD, _MEMORY_POOL_BACKWARD, _MEMORY_ROWS_BACKWARD
    if model.memory is not None:
        model.memory.compiled_select = torch.compile(_memory_select, backend="neuron", dynamic=False)
        model.memory.compiled_output = torch.compile(_memory_output, backend="neuron", dynamic=False)
        _MEMORY_POOL_FORWARD = torch.compile(_memory_pool, backend="neuron", dynamic=False)
        _MEMORY_ROWS_BACKWARD = torch.compile(_memory_rows_bwd, backend="neuron", dynamic=False)
        _MEMORY_POOL_BACKWARD = _memory_pool_bwd_native
    for block in model.blocks:
        # The whole attention island is not installed:'''),
        ('    for block in model.blocks:\n        block.attn.compiled_preamble = None',
         '''    global _MEMORY_POOL_FORWARD, _MEMORY_POOL_BACKWARD, _MEMORY_ROWS_BACKWARD
    if model.memory is not None:
        model.memory.compiled_select = model.memory.compiled_output = None
    _MEMORY_POOL_FORWARD = _MEMORY_POOL_BACKWARD = _MEMORY_ROWS_BACKWARD = None
    for block in model.blocks:
        block.attn.compiled_preamble = None'''),
        ('        ngram_tables=NGRAM_TABLES,\n', '''        ngram_tables=NGRAM_TABLES,
        memory_layer=MEMORY_LAYER, memory_keys_a=MEMORY_KEYS_A, memory_keys_b=MEMORY_KEYS_B,
        memory_heads=MEMORY_HEADS, memory_half=MEMORY_HALF, memory_top_k=MEMORY_TOP_K,
        memory_value_width=MEMORY_VALUE_WIDTH,
'''),
        ('\n_COMPILED_FNS: dict = {}', '\n'+optimizer+'\n\n_COMPILED_FNS: dict = {}'),
        ('def save_checkpoint(path: Path, model: GPT, meta: dict) -> None:',
         'def save_checkpoint(path: Path, model: GPT, meta: dict, memory_values=None) -> None:'),
        ('    torch.save({\n        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},',
         '    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}\n    if memory_values is not None:\n        state["memory.values"] = memory_values\n    torch.save({\n        "model_state": state,'),
        ('''    global COMPUTE_DTYPE
    COMPUTE_DTYPE = compute_dtype_for(device)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = GPT(GPTConfig(**payload["model_config"]))
    model.init_weights()
    model.load_state_dict(payload["model_state"], strict=True)''',
         '''    global COMPUTE_DTYPE, _MEMORY_BUILD_DEVICE, _MEMORY_SHARDED_TRAINING
    COMPUTE_DTYPE = compute_dtype_for(device)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
    config = GPTConfig(**payload["model_config"])
    _MEMORY_SHARDED_TRAINING = False
    _MEMORY_BUILD_DEVICE = "meta" if config.memory_layer >= 0 else "cpu"
    try:
        model = GPT(config)
    finally:
        _MEMORY_BUILD_DEVICE = "cpu"
    model.init_weights()
    model.load_state_dict(payload["model_state"], strict=True, assign=True)'''),
        ('''    config = build_config()
    print0(f"model_config={asdict(config)}")
    model = GPT(config)''',
         '''    config = build_config()
    print0(f"model_config={asdict(config)}")
    global _MEMORY_SHARDED_TRAINING, _MEMORY_CHECKPOINT_GROUP
    _MEMORY_SHARDED_TRAINING = True
    if config.memory_layer >= 0 and dist.is_initialized():
        _MEMORY_CHECKPOINT_GROUP = dist.new_group(backend="gloo")
    model = GPT(config)'''),
        ('    checkpoint_path = Path(args.out_dir) / "final.pt"\n',
         '    memory_values = model.memory.export_values() if model.memory is not None else None\n    checkpoint_path = Path(args.out_dir) / "final.pt"\n'),
        ('            "late_ema_samples": late_ema.samples,\n        })',
         '            "late_ema_samples": late_ema.samples,\n        }, memory_values=memory_values)'),
    ]
    text = (PARENT/'train.py').read_text()
    for old,new in changes:
        assert text.count(old)==1,(old[:120],text.count(old))
        text=text.replace(old,new)
    return text


if __name__=='__main__':
    text=expected_source();(RUN/'train.py').write_text(text)
    (RUN/'artifacts/source-render.json').write_text(json.dumps({
        'parent_source_sha256': hashlib.sha256((PARENT/'train.py').read_bytes()).hexdigest(),
        'candidate_source_sha256': hashlib.sha256(text.encode()).hexdigest(),
        'mechanism': 'Column-sharded product-key lookup with SwiLU value projection; exact parent33',
    },indent=2)+'\n')
    print('Rendered46-pkm-memory')
