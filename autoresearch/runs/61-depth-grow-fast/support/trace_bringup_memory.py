"""Record allocator memory around full-shape compile-only phases, without fences."""
import functools
import json
import os
import sys
import time
import types
from pathlib import Path


def main():
    """Execute the unchanged synthetic step with per-rank allocator observations."""
    source = Path(sys.argv[1])
    separator = sys.argv.index('--')
    arguments = sys.argv[separator + 1:]
    if '--compile-only' not in arguments:
        raise ValueError('Memory instrumentation is restricted to compile-only bring-up')
    module = types.ModuleType('run60_memory_bringup')
    module.__file__ = str(source)
    sys.modules[module.__name__] = module
    sys.argv = [str(source), *arguments]
    exec(compile(source.read_text(), str(source), 'exec'), module.__dict__)
    rank = int(os.environ['RANK'])
    path = Path(os.environ['RUN60_MEMORY_OUT']) / f'rank{rank:02d}.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open('x')
    indices = {}

    def snapshot(phase):
        row = {'rank': rank, 'phase': phase, 'monotonic': time.monotonic(),
               'allocated': module.torch.neuron.memory_allocated(),
               'reserved': module.torch.neuron.memory_reserved(),
               'peak_allocated': module.torch.neuron.max_memory_allocated()}
        handle.write(json.dumps(row) + '\n')
        handle.flush()

    def wrap(owner, name, label):
        original = getattr(owner, name)

        @functools.wraps(original)
        def wrapped(*args, **kwargs):
            snapshot(label + '/before')
            result = original(*args, **kwargs)
            snapshot(label + '/after')
            return result

        setattr(owner, name, wrapped)

    original_forward = module.GPT.forward

    def forward(self, *args, **kwargs):
        indices.update({id(block): i for i, block in enumerate(self.blocks)})
        snapshot('forward/start')
        result = original_forward(self, *args, **kwargs)
        snapshot('forward/end')
        result.register_hook(lambda grad: snapshot('backward/start'))
        return result

    module.GPT.forward = forward
    original_block = module.Block.forward

    def block(self, *args, **kwargs):
        index = indices[id(self)]
        snapshot(f'block{index}/before')
        result = original_block(self, *args, **kwargs)
        snapshot(f'block{index}/after')
        result.register_hook(lambda grad: snapshot(f'block{index}/backward'))
        return result

    module.Block.forward = block
    wrap(module.PackedAnvilAdamW, '__init__', 'optimizer-allocation')
    wrap(module.PackedAnvilAdamW, 'sync_gradients', 'gradient-sync')
    wrap(module.PackedAnvilAdamW, 'step', 'optimizer-step')
    try:
        module.main()
    finally:
        handle.close()


if __name__ == '__main__':
    main()
