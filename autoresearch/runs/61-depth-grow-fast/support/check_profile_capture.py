"""Disposable CPU checks of explicit core scoping and capture failure cleanup."""
from __future__ import annotations

import ctypes as ct
import ast
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

from nrt_capture import NrtCapture


class Function:
    def __init__(self, owner, name):
        self.owner, self.name = owner, name

    def __call__(self, *args):
        return self.owner.call(self.name, args)


class Runtime:
    """Model the documented all-core defaults; execute no device operations."""
    def __init__(self, fail=None):
        self.fail = fail
        self.cores, self.modes = set(), set()
        self.freed = self.stopped = self.serialized = self.precached = False
        self.device_rank = None

    def __getattr__(self, name):
        fn = Function(self, name)
        setattr(self, name, fn)
        return fn

    def call(self, name, args):
        if name == self.fail:
            return 9
        if name == 'nrt_get_total_nc_count':
            ct.cast(args[0], ct.POINTER(ct.c_uint32))[0] = 64
        elif name == 'nrt_inspect_config_allocate':
            ct.cast(args[0], ct.POINTER(ct.c_void_p))[0] = 1
        elif name == 'nrt_inspect_config_set_defaults':
            self.cores = set(range(64))
            self.modes = {'system_profile', 'device_profile', 'cpu_util', 'host_memory'}
        elif name == 'nrt_inspect_config_set_capture_enabled_for_nc':
            self.cores.add(args[1]) if args[2] else self.cores.discard(args[1])
        elif name == 'nrt_inspect_config_set_activity':
            mode = args[1].decode()
            if mode == 'all' and not args[2]:
                self.modes.clear()
            else:
                self.modes.add(mode) if args[2] else self.modes.discard(mode)
        elif name == 'nrt_inspect_config_set_output_dir':
            self.folder = Path(args[1].decode())
        elif name == 'nrt_inspect_begin_with_options':
            assert len(self.cores) == 1 and 'device_profile' not in self.modes
        elif name == 'nrt_inspect_get_instance_output_dir':
            session = self.folder / 'session'
            session.mkdir(parents=True)
            args[1].value = str(session).encode()
        elif name == 'nrt_profile_session_start':
            self.device_rank = args[0]
        elif name == 'nrt_profile_session_stop':
            assert args[0] == self.device_rank
            ct.cast(args[1], ct.POINTER(ct.c_uint64))[0] = 123
        elif name == 'nrt_profile_session_serialize':
            self.serialized = True
        elif name == 'nrt_inspect_stop':
            self.stopped = True
        elif name == 'nrt_inspect_config_free':
            self.freed = True
        elif name == 'nrt_inspect_precache_enable':
            self.precached = True
        elif name == 'nrt_inspect_precache_disable':
            self.precached = False
        return 0


def main():
    """Verify scope and cleanup against defaults plus explicit C API failures."""
    with tempfile.TemporaryDirectory(prefix='run60-capture-check-') as tmp:
        # Extract the actual hook without importing/running the distributed
        # trainer. Check all-rank ordering and exactly one official boundary.
        tree = ast.parse(Path(__file__).with_name('profile_training.py').read_text())
        hook = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                    and n.name == 'coordinated_boundary')
        for rank in (0, 17, 63):
            for step, growth_step, starting in ((147, None, False), (148, None, True), (138, 100, True)):
                events = []
                reserved = [100]

                def release():
                    events.append('release')
                    reserved[0] = 40

                neuron = SimpleNamespace(empty_cache=release, memory_allocated=lambda: 20,
                                         memory_reserved=lambda: reserved[0])
                namespace = {'module': SimpleNamespace(torch=SimpleNamespace(neuron=neuron),
                                dist=SimpleNamespace(barrier=lambda: events.append('barrier'))),
                    'state': {'growth_step': growth_step}, 'rank': rank, 'selected': rank in (0, 63),
                    'official_boundary': lambda s: events.append('official'),
                    'selected_boundary': lambda s: events.append('selected'),
                    'Path': Path, 'json': json, 'os': SimpleNamespace(environ={'PROFILE_OUT': tmp})}
                exec(compile(ast.Module(body=[hook], type_ignores=[]), '<actual-boundary-hook>', 'exec'), namespace)
                namespace['coordinated_boundary'](step)
                expected = ['official'] + (['barrier', 'release', 'barrier'] if starting else [])
                expected += ['selected'] if rank in (0, 63) else []
                expected += ['barrier'] if starting else []
                assert events == expected, (rank, step, events)
        for rank in (0, 63):
            fake = Runtime()
            capture = NrtCapture(Path(tmp) / str(rank), tmp, rank, rank == 0, library=fake)
            assert fake.cores == {rank}
            capture.start()
            capture.stop()
            assert fake.stopped and fake.freed and not fake.precached
            assert fake.serialized == (rank == 0)
        for name in ('nrt_profile_session_start', 'nrt_profile_session_serialize', 'nrt_inspect_stop'):
            fake = Runtime(fail=name)
            capture = NrtCapture(Path(tmp) / name, tmp, 0, True, library=fake)
            try:
                try:
                    capture.start()
                finally:
                    capture.stop()
            except RuntimeError as error:
                assert name in str(error)
            else:
                raise AssertionError(f'Failed C API status was accepted: {name}')
            assert fake.freed and not fake.precached
    print(json.dumps({'scope': 'CPU fake C API only; no device execution',
                      'explicit_single_vnc_scope': 'PASS', 'capture_fail_closed_and_cleanup': 'PASS',
                      'all64_boundary_ordering_and_one_official_boundary': 'PASS'}))


if __name__ == '__main__':
    main()
