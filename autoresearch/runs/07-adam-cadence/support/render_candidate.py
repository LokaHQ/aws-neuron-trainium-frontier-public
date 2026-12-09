"""Draft an isolated two-batch auxiliary Adam cadence against a selected parent."""


def replace_once(source, before, after):
    """Require a unique frozen-source anchor before changing it."""
    if source.count(before) != 1:
        raise ValueError(f'Expected one source anchor: {before[:100]!r}')
    return source.replace(before, after, 1)


def render(source):
    """Keep matrix updates per batch and sum two local batches for each Adam event."""
    source = replace_once(
        source,
        '    def zero_grad(self, set_to_none: bool = True) -> None:\n',
        '    def zero_grad(self, set_to_none: bool = True, *, accumulate_adam: bool = False) -> None:\n'
        '        if accumulate_adam:\n'
        '            # Keep the previous local Adam gradients; matrix gradients stay per batch.\n'
        '            for group in self._anvil_groups:\n'
        '                for parameter in group["params"]:\n'
        '                    parameter.grad = None\n'
        '            return\n')
    source = replace_once(source, '    def step(self):\n',
                          '    def step(self, do_adam: bool = True):\n')
    source = replace_once(source, '            if not is_anvil:\n                self._adamw_step(group)',
                          '            if not is_anvil and do_adam:\n                self._adamw_step(group)')
    start = source.index('def make_gradient_sync(')
    end = source.index('# Checkpoint / scoring hook', start)
    sync = source[start:end]
    sync = replace_once(sync, 'return lambda: None', 'return lambda do_adam=True: None')
    sync = replace_once(sync, '    params = list(model.parameters())\n',
                        '    params = list(model.parameters())\n'
                        '    adam_ids = {id(p) for g in optimizer._adamw_groups for p in g["params"]} if optimizer else set()\n')
    sync = replace_once(sync, 'def sync_gradients_rs() -> None:',
                        'def sync_gradients_rs(do_adam: bool = True) -> None:')
    sync = replace_once(sync, '            for p in big:',
                        '            for p in (big if do_adam else []):')
    sync = replace_once(sync, 'owners = [p for p in small if p.grad is not None]',
                        'owners = [p for p in (small if do_adam else []) if p.grad is not None]')
    sync = replace_once(sync, 'def sync_gradients() -> None:',
                        'def sync_gradients(do_adam: bool = True) -> None:')
    sync = replace_once(sync, '            if p.grad is not None:\n                all_reduce(p.grad, op=avg)',
                        '            if p.grad is not None and (do_adam or id(p) not in adam_ids):\n'
                        '                all_reduce(p.grad, op=avg)')
    source = source[:start] + sync + source[end:]
    source = replace_once(source,
                          '        t0 = time.monotonic()\n        optimizer.zero_grad(set_to_none=True)',
                          '        t0 = time.monotonic()\n'
                          '        do_adam = step % 2 == 1\n'
                          '        optimizer.zero_grad(set_to_none=True, accumulate_adam=do_adam)')
    source = replace_once(source, '        sync_gradients()\n        lrm = lr_multiplier',
                          '        sync_gradients(do_adam=do_adam)\n        lrm = lr_multiplier')
    source = replace_once(source,
                          '        optimizer.set_schedule(lrm, anvil_momentum(step, synced_progress))\n        optimizer.step()',
                          '        optimizer.set_schedule(lrm, anvil_momentum(step, synced_progress))\n'
                          '        optimizer.step(do_adam=do_adam)')
    source = replace_once(source, '        print(f"num_steps:         {step}")',
                          '        print(f"num_steps:         {step}")\n'
                          '        print(f"adamw_update_events: {step // 2}")\n'
                          '        print(f"adamw_pending_batches: {step % 2}")')
    return source
