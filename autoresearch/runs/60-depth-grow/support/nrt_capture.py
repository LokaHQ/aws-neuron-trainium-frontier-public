"""Explicitly scoped captures using the installed NRT 2.33 public C API."""
from __future__ import annotations

import ctypes as ct
import hashlib
import time
from pathlib import Path


class NrtCapture:
    """Own one runtime trace and, optionally, one virtual-core device session.

    Args:
        folder: Fresh window output directory.
        cache: NEFF cache enabled before the first model load.
        rank: This training rank's virtual NC under the unchanged LNC2 topology.
        device: Whether to capture this virtual NC's hardware instructions.
        library: Test-only injected C API; production loads the provided runtime.
    """

    def __init__(self, folder, cache, rank, device, library=None):
        self.folder, self.cache = Path(folder).resolve(), Path(cache).resolve()
        self.rank, self.device = rank, device
        runtime_maps = []
        if library is None:
            runtime_maps = [line for line in Path('/proc/self/maps').read_text().splitlines()
                            if '/libnrt.so' in line]
            paths = {line.split()[-1] for line in runtime_maps}
            if len(paths) != 1:
                raise RuntimeError(f'Expected exactly one already-loaded training NRT: {paths}')
            library_path = paths.pop()
            self.lib = ct.CDLL(library_path)
        else:
            self.lib = library
        self.config = ct.c_void_p()
        self.runtime_started = self.device_started = False
        self.precache_enabled = False
        self.calls = []
        self.session_dir = None
        self.record = {'rank': rank, 'max_events_per_nc': 4000000,
                       'enabled_runtime_virtual_ncs': [rank],
                       'device_virtual_nc': rank if device else None,
                       'calls': self.calls}
        signatures = {
            'nrt_get_total_nc_count': [ct.POINTER(ct.c_uint32)],
            'nrt_inspect_config_allocate': [ct.POINTER(ct.c_void_p)],
            'nrt_inspect_config_set_defaults': [ct.c_void_p],
            'nrt_inspect_config_free': [ct.c_void_p],
            'nrt_inspect_config_set_enable_inspect': [ct.c_void_p, ct.c_bool],
            'nrt_inspect_config_set_activity': [ct.c_void_p, ct.c_char_p, ct.c_bool],
            'nrt_inspect_config_set_capture_enabled_for_nc': [ct.c_void_p, ct.c_uint32, ct.c_bool],
            'nrt_inspect_config_set_sys_trace_max_events_per_nc': [ct.c_void_p, ct.c_uint64],
            'nrt_inspect_config_set_output_dir': [ct.c_void_p, ct.c_char_p],
            'nrt_inspect_config_set_neff_cache_dir': [ct.c_void_p, ct.c_char_p],
            'nrt_inspect_begin_with_options': [ct.c_void_p],
            'nrt_inspect_stop': [],
            'nrt_inspect_get_instance_output_dir': [ct.c_char_p, ct.POINTER(ct.c_char), ct.c_size_t],
            'nrt_profile_session_start': [ct.c_int32],
            'nrt_profile_session_stop': [ct.c_int32, ct.POINTER(ct.c_uint64)],
            'nrt_profile_session_serialize': [ct.c_uint64, ct.c_char_p],
        }
        for name, args in signatures.items():
            fn = getattr(self.lib, name)
            fn.argtypes, fn.restype = args, ct.c_int
        for name in ('nrt_inspect_precache_enable', 'nrt_inspect_precache_disable'):
            fn = getattr(self.lib, name)
            fn.argtypes, fn.restype = [], None
        if library is None:
            header = Path('/opt/aws/neuron/include/nrt/nrt_profile.h')
            self.record['header_sha256'] = hashlib.sha256(header.read_bytes()).hexdigest()
            self.record['loaded_runtime_maps'] = runtime_maps
            self.record['runtime_library_sha256'] = hashlib.sha256(Path(library_path).read_bytes()).hexdigest()
        count = ct.c_uint32()
        self.call('nrt_get_total_nc_count', ct.byref(count))
        if count.value != 64 or rank not in (0, 63):
            raise RuntimeError(f'Expected full64 LNC2 and selected rank0/63: {count.value}, {rank}')
        self.call('nrt_inspect_config_allocate', ct.byref(self.config))
        try:
            self.call('nrt_inspect_config_set_defaults', self.config)
            self.call('nrt_inspect_config_set_activity', self.config, b'all', False)
            for mode in (b'system_profile', b'cpu_util', b'host_memory') if device else (b'system_profile',):
                self.call('nrt_inspect_config_set_activity', self.config, mode, True)
            self.call('nrt_inspect_config_set_enable_inspect', self.config, True)
            # Defaults enable every core. The SDK's enable-only list cannot
            # restrict that allocation: explicitly disable all other VNCs.
            for nc in range(count.value):
                self.call('nrt_inspect_config_set_capture_enabled_for_nc', self.config, nc, nc == rank)
            self.call('nrt_inspect_config_set_sys_trace_max_events_per_nc', self.config, 4000000)
            self.call('nrt_inspect_config_set_output_dir', self.config, str(self.folder).encode())
            self.call('nrt_inspect_config_set_neff_cache_dir', self.config, str(self.cache).encode())
            # Device capture uses the separate explicitly single-VNC API. The
            # inspect config's device_profile activity remains disabled.
            self.lib.nrt_inspect_precache_enable()
            self.precache_enabled = True
        except BaseException:
            self.close()
            raise

    def call(self, name, *args):
        """Record and enforce each C API status instead of accepting partial traces."""
        status = int(getattr(self.lib, name)(*args))
        row = {'function': name, 'status': status, 'monotonic_ns': time.monotonic_ns()}
        if name == 'nrt_inspect_config_set_capture_enabled_for_nc':
            row.update(virtual_nc=args[1], enabled=args[2])
        self.calls.append(row)
        if status != 0:
            raise RuntimeError(f'{name} failed with NRT status {status}; capture incomplete')

    def start(self):
        """Start after the warmup boundary, before the four measured updates."""
        self.record['start_clock'] = {'monotonic_ns': time.monotonic_ns(), 'unix_ns': time.time_ns()}
        self.call('nrt_inspect_begin_with_options', self.config)
        self.runtime_started = True
        buffer = ct.create_string_buffer(4096)
        self.call('nrt_inspect_get_instance_output_dir', str(self.folder).encode(), buffer, len(buffer))
        self.session_dir = Path(buffer.value.decode()).resolve()
        if not self.session_dir.is_relative_to(self.folder):
            raise RuntimeError(f'Unexpected capture output: {self.session_dir}')
        if self.device:
            self.call('nrt_profile_session_start', self.rank)
            self.device_started = True

    def stop(self):
        """Stop and serialize only this capture, preserving a failed capture's files."""
        try:
            try:
                if self.device_started:
                    identity = ct.c_uint64()
                    self.call('nrt_profile_session_stop', self.rank, ct.byref(identity))
                    self.device_started = False
                    self.record['device_session_id'] = identity.value
                    self.call('nrt_profile_session_serialize', identity,
                              str(self.session_dir / 'selected-vnc.ntff').encode())
            finally:
                if self.runtime_started:
                    try:
                        self.call('nrt_inspect_stop')
                    finally:
                        self.runtime_started = False
                        self.record['stop_clock'] = {'monotonic_ns': time.monotonic_ns(), 'unix_ns': time.time_ns()}
        finally:
            self.close()

    def close(self):
        """Release configuration and metadata caching, without changing the runtime."""
        if self.precache_enabled:
            self.lib.nrt_inspect_precache_disable()
            self.precache_enabled = False
        if self.config.value:
            self.call('nrt_inspect_config_free', self.config)
            self.config = ct.c_void_p()
