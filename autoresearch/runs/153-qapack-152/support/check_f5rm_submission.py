"""Check the imported f5rm package and end-of-run schedule using disposable CPU data."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import torch

import check_f5r_submission as previous


PACKAGE = previous.ROOT / 'autoresearch/runs/153-qapack-152/artifacts/submission-f5rm-20261104-01'


def main():
    """Verify inference, actual schedule code, ZIP identity and EMA fallback behavior."""
    previous.PACKAGE = PACKAGE
    previous.main()
    with zipfile.ZipFile(PACKAGE / 'f5rm.zip') as archive:
        assert set(archive.namelist()) == {'train.py', 'inference.py'}
        for name in archive.namelist():
            assert archive.read(name) == (PACKAGE / name).read_bytes()
    train = previous.sys.modules['_f5r_review_train']
    assert train.F5RM_END_MARGIN == 400
    assert train.CONTROL_ASYNC
    original = ast.parse((previous.ROOT / 'autoresearch/runs/153-qapack-152/artifacts/submission-f5r-20261103-01/train.py').read_text())
    updated = ast.parse((PACKAGE / 'train.py').read_text())
    old_functions = {n.name: ast.dump(n) for n in original.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    new_functions = {n.name: ast.dump(n) for n in updated.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    changed = sorted(n for n in old_functions.keys() | new_functions.keys() if old_functions.get(n) != new_functions.get(n))
    assert changed == ['LateGroupEMA', 'main'], changed
    main_ast = next(n for n in updated.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
    first = next(i for i, n in enumerate(main_ast.body) if isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name) and n.target.id == 'reserve_seconds' and isinstance(n.value, ast.Name) and n.value.id == 'F5RM_END_MARGIN')
    last = next(i for i in range(first, len(main_ast.body)) if isinstance(main_ast.body[i], ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'pending_control' for t in main_ast.body[i].targets))
    schedule = compile(ast.Module(body=main_ast.body[first:last], type_ignores=[]), str(PACKAGE / 'train.py'), 'exec')
    rows = []
    for speed in (0.05, 0.1, 0.3, 0.57, 1.5, 3.0):
        initial = max(396.33, 120 + 1.3 * 210.7 / min(speed, 1.5))
        shared = {}
        class Broadcast:
            @staticmethod
            def broadcast(tensor, src, group):
                assert src == 0 and group == 'cpu-gloo-fixture'
                if 'reserve' not in shared:
                    shared['reserve'] = tensor.clone()
                else:
                    tensor.copy_(shared['reserve'])
        for rank in (0, 1):
            scope = dict(reserve_seconds=initial if rank == 0 else 396.33,
                         F5RM_END_MARGIN=400, distributed=True, control_group='cpu-gloo-fixture',
                         dist=Broadcast, torch=torch, args=SimpleNamespace(max_train_seconds=14400),
                         late_ema=SimpleNamespace(start_fraction=0.9), NGRAM_BUILD_AT=0.95,
                         NGRAM_FIT_START=0.8, print0=lambda message: None)
            exec(schedule, scope)
            assert scope['reserve_seconds'] == initial + 400
            stop = scope['_f5rm_stop']
            assert 0.5 <= scope['late_ema'].start_fraction < stop
            assert 0.5 <= scope['_f5rm_build_at'] < stop
            assert 0.5 <= scope['NGRAM_FIT_START'] < stop
            assert abs((stop - scope['late_ema'].start_fraction) * 14400 - 1152) < 1e-8
            assert abs((stop - scope['_f5rm_build_at']) * 14400 - 600) < 1e-8
        rows.append(dict(disk_GB_s=speed, reserve_seconds=initial + 400,
                         planned_stop_fraction=stop, ema_start=scope['late_ema'].start_fraction,
                         build_start=scope['_f5rm_build_at'], fit_start=scope['NGRAM_FIT_START'],
                         lr_at_stop=train.lr_multiplier(10000, stop)))
    # Regression: no samples must yield finite live/master weights, never uninitialized EMA memory.
    parameter = torch.nn.Parameter(torch.arange(8, dtype=torch.float32).reshape(2, 4))
    master = parameter.detach().clone() + 1
    ema = train.LateGroupEMA([('weight', parameter)], 0, 1, masters={'weight': master})
    torch.testing.assert_close(ema.blended_shards()['weight'], master, rtol=0, atol=0)
    ema.finalize()
    torch.testing.assert_close(parameter, master, rtol=0, atol=0)
    ema.update(100, 0.91)
    assert ema.samples == 1
    assert torch.isfinite(ema.blended_shards()['weight']).all()
    print(json.dumps(dict(status='PASS', changed_definitions=changed, schedule=rows,
                         reserve_broadcast='CPU fixture executes actual main code; no distributed native proof',
                         fallback='live optimizer master used with zero samples',
                         limitations='No four-hour exact-package checkpoint, official cutoff or fresh scorer measurement'), indent=2))


if __name__ == '__main__':
    main()
