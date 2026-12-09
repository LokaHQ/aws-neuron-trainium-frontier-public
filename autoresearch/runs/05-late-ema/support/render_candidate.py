"""Render an unregistered candidate source against an explicitly chosen parent."""

from pathlib import Path


def replace_once(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f'Expected exactly one integration anchor: {before[:80]}')
    return text.replace(before, after, 1)


def render(parent_source):
    """Return the parent source plus isolated EMA and charged finalization."""
    helper = (Path(__file__).parent/'late_ema.py').read_text()
    helper = helper[helper.index('class LateGroupEMA:'):]
    text = replace_once(parent_source, 'def save_checkpoint(path: Path, model: GPT, meta: dict) -> None:',
                        helper + '\n\ndef save_checkpoint(path: Path, model: GPT, meta: dict) -> None:')
    text = replace_once(text, 'CHECKPOINT_RESERVE_SECONDS = 5.0',
                        '# Final averaging/gathers and checkpoint are charged; reserve explicitly.\nCHECKPOINT_RESERVE_SECONDS = 15.0')
    anchor = '''    optimizer = model.setup_optimizer()
    sync_gradients = make_gradient_sync(model, optimizer)
    distributed = dist.is_available() and dist.is_initialized()
'''
    text = replace_once(text, anchor, anchor + '''    late_ema = LateGroupEMA([
        ("transformer.wte.weight", model.transformer.wte.weight),
        ("lm_head.weight", model.lm_head.weight),
    ], rank, world_size)
''')
    anchor = '''        optimizer.set_schedule(lrm, anvil_momentum(step, synced_progress))
        optimizer.step()
        synchronize(device)
        record_step_boundary(step)'''
    text = replace_once(text, anchor, '''        optimizer.set_schedule(lrm, anvil_momentum(step, synced_progress))
        optimizer.step()
        if step == 0:
            late_ema.prime()
        late_ema.update(step, synced_progress)
        synchronize(device)
        record_step_boundary(step)''')
    anchor = '''    # Back to the fully eager forward before the model is checkpointed or scored.
    remove_compiled_islands(model)'''
    text = replace_once(text, anchor, '''    # Final sample, blend and gathers all remain inside the charged training clock.
    late_ema.update(step - 1, synced_progress, force=True)
    late_ema.finalize()
    synchronize(device)
    print0(f"late_ema: samples={late_ema.samples} start_fraction=0.9 half_life_fraction=0.02 period=10 blend=0.65")

''' + anchor)
    text = replace_once(text, '"world_size": world_size,\n        })',
                        '"world_size": world_size,\n            "late_ema_samples": late_ema.samples,\n        })')
    return text
