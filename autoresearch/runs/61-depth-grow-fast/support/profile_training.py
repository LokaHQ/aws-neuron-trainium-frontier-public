"""Profile low/high-depth windows of the unchanged, checkpoint-free 600s trainer.

All 64 ranks train normally. Ranks 0/63 capture host/runtime timelines; rank 0
also captures device, CPU-utilization and host-memory traces. Instrumentation
changes timing, so this attempt cannot qualify as the unprofiled launch gate.
The official boundary function is called exactly once for each optimizer step.
"""
from __future__ import annotations

import functools
import hashlib
import json
import os
import sys
import time
import types
from pathlib import Path

import prepare


def main():
    """Execute the canonical source with two bounded profiler windows."""
    train = Path(sys.argv[1]).resolve()
    separator = sys.argv.index('--')
    arguments = sys.argv[separator + 1:]
    if sys.argv[2:separator] or '--probe-only' not in arguments:
        raise ValueError('Only unchanged checkpoint-free probe arguments are accepted')
    rank = int(os.environ['RANK'])
    selected = rank in {0, 63}
    module = types.ModuleType('profile_trainer60')
    module.__file__ = str(train)
    sys.modules[module.__name__] = module
    state = {'profiler': None, 'phase': None, 'growth_step': None, 'completed': []}
    official_boundary = prepare.record_step_boundary

    if selected:
        root = Path(os.environ['PROFILE_OUT']) / f'rank{rank:02d}'
        root.mkdir(parents=True, exist_ok=False)
        cache = root / 'neff-cache'
        cache.mkdir()
        # PersistentCacheBackend reads this when constructed. Set it before
        # importing/registering the Neuron backend or loading the first NEFF.
        os.environ['TORCH_NEURONX_NEFF_CACHE_DIR'] = str(cache)
        from torch.profiler import ProfilerActivity, profile, record_function, schedule
        # Keep the shared SDK unchanged. Its enable-only core list leaves the
        # default all-core buffers enabled; use the public scoped NRT API.
        helper = Path(__file__).resolve().with_name('executed-nrt-capture.py')
        if not helper.exists():
            helper = train.parent / 'support/nrt_capture.py'
        import importlib.util
        spec = importlib.util.spec_from_file_location('run60_nrt_capture', helper)
        capture_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(capture_module)
        NrtCapture = capture_module.NrtCapture

        records = []
        modes = ['runtime', 'device', 'cpu_util', 'host_memory'] if rank == 0 else ['runtime']
        # NRT enumerates 64 virtual NCs under LNC2; each rank owns one VNC.
        # Its two physical cores remain the runtime's assignment.
        capture_cores = str(rank)
        metadata = {'rank': rank, 'source_sha256': hashlib.sha256(train.read_bytes()).hexdigest(),
                    'source': str(train), 'argv': arguments, 'modes': modes,
                    'warmup_updates': 1, 'active_updates': 4, 'low_first_update': 150,
                    'high_first_update': 'growth_step + 40', 'max_events_per_nc': 4000000,
                    'capture_enabled_for_nc': capture_cores,
                    'scope_implementation': 'Explicit NRT disable of other63VNCs; separate single-VNC device session',
                    'framework_capture': 'CPU profiler with named ranges; no SDK PrivateUse1 event hooks',
                    'capture_helper_sha256': hashlib.sha256(helper.read_bytes()).hexdigest(),
                    'world': int(os.environ['WORLD_SIZE']), 'lnc': os.environ['NEURON_LOGICAL_NC_CONFIG'],
                    'windows': records, 'boundaries': [], 'allocator_updates': []}

        def persist():
            (root / 'capture.json').write_text(json.dumps(metadata, indent=2) + '\n')

        def start_window(phase, first):
            folder = root / phase
            folder.mkdir()
            capture = NrtCapture(folder, cache, rank, device=rank == 0)
            row = {'phase': phase, 'first_update': first, 'status': 'recording',
                   'active_boundary_ids': [], 'runtime_warmup_boundary_id': first - 1}
            row['nrt'] = capture.record
            records.append(row)
            state['capture'] = capture

            def ready(profiler):
                started = time.monotonic()
                capture.stop()
                session = capture.session_dir
                profiler.export_chrome_trace(str(session / 'trace.json'))
                (session / 'key_averages.txt').write_text(profiler.key_averages().table(
                    sort_by='self_cpu_time_total', row_limit=100))
                if state.get('aborting'):
                    row['status'] = 'aborted'
                    persist()
                    return
                if row['active_boundary_ids'] != list(range(first, first + 4)):
                    row['status'] = 'incomplete'
                    persist()
                    raise RuntimeError(f'Incomplete active update coverage: {row["active_boundary_ids"]}')
                if not (session / 'ntrace.pb').is_file():
                    raise RuntimeError('NRT returned success but runtime trace is missing')
                if rank == 0 and not (session / 'selected-vnc.ntff').is_file():
                    raise RuntimeError('NRT returned success but device trace is missing')
                row.update(status='captured', session_dir=str(session),
                           export_seconds=time.monotonic() - started)
                persist()

            state['phase'] = phase
            state['profiler'] = profile(
                activities=[ProfilerActivity.CPU],
                schedule=schedule(wait=0, warmup=1, active=4, repeat=1),
                on_trace_ready=ready, record_shapes=False)
            state['profiler'].start()
            # Reserve device/collective notification buffers while every rank
            # is parked after releasing unused allocator blocks. Runtime data
            # includes one warmup update; only the next four are analyzed.
            capture.start()
            persist()

        def boundary(step):
            before = time.monotonic()
            metadata['boundaries'].append([step, before, time.monotonic()])
            # Observations only: no synchronization fences. This instrumented
            # attempt never qualifies throughput, including outside trace windows.
            metadata['allocator_updates'].append({
                'step': step, 'monotonic': time.monotonic(),
                'allocated_bytes': module.torch.neuron.memory_allocated(),
                'reserved_bytes': module.torch.neuron.memory_reserved(),
                'peak_allocated_bytes': module.torch.neuron.max_memory_allocated()})
            if step < 30 or step % 10 == 0:
                persist()
            if state['profiler'] is not None:
                if state['capture'].runtime_started and step >= records[-1]['first_update']:
                    records[-1]['active_boundary_ids'].append(step)
                state['profiler'].step()
                if records[-1]['status'] == 'captured':
                    state['profiler'].stop()
                    state['completed'].append(state['phase'])
                    state['profiler'] = None
                    persist()
            if state['profiler'] is None:
                if 'low' not in state['completed'] and step == 148:
                    start_window('low', 150)
                elif ('low' in state['completed'] and 'high' not in state['completed']
                      and state['growth_step'] is not None and step == state['growth_step'] + 38):
                    start_window('high', state['growth_step'] + 40)

        prepare.record_step_boundary = boundary

        def annotate(owner, name, label):
            original = getattr(owner, name)

            @functools.wraps(original)
            def wrapped(*args, **kwargs):
                if state['profiler'] is None:
                    return original(*args, **kwargs)
                with record_function(label):
                    return original(*args, **kwargs)

            setattr(owner, name, wrapped)

    sys.argv = [str(train), *arguments]
    exec(compile(train.read_text(), str(train), 'exec'), module.__dict__)
    original_growth_all = module.GPT.activate_growth

    @functools.wraps(original_growth_all)
    def track_growth(self, optimizer, step):
        result = original_growth_all(self, optimizer, step)
        state['growth_step'] = step
        return result

    module.GPT.activate_growth = track_growth
    if selected:
        original_growth = module.GPT.activate_growth

        @functools.wraps(original_growth)
        def growth(self, optimizer, step):
            with record_function('run60/growth-copy'):
                result = original_growth(self, optimizer, step)
            state['growth_step'] = step
            metadata['growth_step'] = step
            persist()
            return result

        module.GPT.activate_growth = growth
        for owner, name, label in [
            (module.GPT, 'forward', 'run60/forward'),
            (module.Block, 'forward', 'run60/block'),
            (module.PackedAnvilAdamW, 'step', 'run60/optimizer'),
            (module.HostMemory, 'gather', 'run60/host-gather'),
            (module.HostMemory, 'push', 'run60/host-gradient-publish'),
            (module.HostMemory, '_update', 'run60/host-async-update'),
            (module, 'refresh_fp8_preps', 'run60/fp8-weight-preparation'),
            (module, 'synchronize', 'run60/device-wait'),
        ]:
            annotate(owner, name, label)
        original_loader = module.make_stream_dataloader

        def loader(*args, **kwargs):
            iterator = original_loader(*args, **kwargs)
            while True:
                if state['profiler'] is not None:
                    with record_function('run60/next-batch-and-host-publish'):
                        item = next(iterator)
                else:
                    item = next(iterator)
                yield item

        module.make_stream_dataloader = loader
        original_sync = module.make_gradient_sync

        def make_sync(*args, **kwargs):
            function = original_sync(*args, **kwargs)

            def sync():
                if state['profiler'] is not None:
                    with record_function('run60/gradient-sync'):
                        return function()
                return function()

            return sync

        module.make_gradient_sync = make_sync
    selected_boundary = prepare.record_step_boundary if selected else None

    def coordinated_boundary(step):
        """Reserve capture buffers before warmup, with all64 ranks parked."""
        official_boundary(step)
        starting = step == 148 or (
            state['growth_step'] is not None and step == state['growth_step'] + 38)
        if starting:
            module.dist.barrier()
            before = {'allocated': module.torch.neuron.memory_allocated(),
                      'reserved': module.torch.neuron.memory_reserved()}
            # Per-process unused tensor allocations only; live tensors, model,
            # optimizer states and filesystem/compiler caches are preserved.
            module.torch.neuron.empty_cache()
            module.dist.barrier()
            after = {'allocated': module.torch.neuron.memory_allocated(),
                     'reserved': module.torch.neuron.memory_reserved()}
            release = Path(os.environ['PROFILE_OUT']) / f'allocator-release-rank{rank:02d}.jsonl'
            with release.open('a') as handle:
                handle.write(json.dumps({'step': step, 'before': before, 'after': after}) + '\n')
        if selected:
            selected_boundary(step)
        if starting:
            # The selected ranks have now reserved notification buffers on all
            # associated resources, including collective cores owned by peers.
            module.dist.barrier()

    prepare.record_step_boundary = coordinated_boundary
    try:
        module.main()
    except BaseException as error:
        if selected:
            state['aborting'] = True
            metadata['training_error'] = repr(error)
            persist()
        raise
    finally:
        if selected:
            if state['profiler'] is not None:
                capture = state.get('capture')
                try:
                    state['profiler'].stop()
                finally:
                    if capture is not None:
                        if capture.runtime_started or capture.device_started:
                            capture.stop()
                        else:
                            capture.close()
            metadata['completed_windows'] = state['completed']
            persist()
    if selected and set(state['completed']) != {'low', 'high'}:
        raise RuntimeError(f'Incomplete training profile: {state["completed"]}')


if __name__ == '__main__':
    main()
