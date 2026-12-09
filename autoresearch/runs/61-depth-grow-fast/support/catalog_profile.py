"""Preserve installed schema, capture provenance and exact profile/binary inventory."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path


def main():
    """Catalog completed low/high windows before CPU-only analysis."""
    out = Path(sys.argv[1]).resolve()
    profiles = out / 'profiles'
    sha = hashlib.sha256((out / 'train.py').read_bytes()).hexdigest()
    settings = []
    for rank in (0, 63):
        item = json.loads((profiles / f'rank{rank:02d}' / 'capture.json').read_text())
        assert item['source_sha256'] == sha and item['world'] == 64 and item['lnc'] == '2'
        assert set(item['completed_windows']) == {'low', 'high'}, item
        for window in item['windows']:
            assert window['status'] == 'captured'
            first = window['first_update']
            assert window['active_boundary_ids'] == list(range(first, first + 4)), window
            assert window['runtime_warmup_boundary_id'] == first - 1
            nrt = window['nrt']
            assert nrt['enabled_runtime_virtual_ncs'] == [rank]
            assert nrt['device_virtual_nc'] == (rank if rank == 0 else None)
            assert all(call['status'] == 0 for call in nrt['calls']), nrt
            scope = [call for call in nrt['calls']
                     if call['function'] == 'nrt_inspect_config_set_capture_enabled_for_nc']
            assert len(scope) == 64 and {call['virtual_nc'] for call in scope} == set(range(64))
            assert [call['virtual_nc'] for call in scope if call['enabled']] == [rank]
            session = Path(window['session_dir']).resolve()
            assert session.is_relative_to(profiles)
            assert (session / 'trace.json').stat().st_size > 0 and (session / 'ntrace.pb').stat().st_size > 0
            if rank == 0:
                assert (session / 'selected-vnc.ntff').stat().st_size > 0
                assert nrt['device_session_id'] >= 0
        assert any((profiles / f'rank{rank:02d}' / 'neff-cache').rglob('*.neff')), 'NEFF cache empty'
        settings.append(item)
    version = subprocess.run(['neuron-explorer', '--version'], text=True, capture_output=True, timeout=30)
    (profiles / 'explorer-version.txt').write_text(version.stdout + version.stderr)
    schema = profiles / 'profile-schema-stream.yaml'
    with schema.open('w') as handle:
        subprocess.run(['neuron-explorer', 'view', '--show-profile-schema'], stdout=handle,
                       stderr=subprocess.STDOUT, timeout=90, check=True)
    with (profiles / 'profile-schema-json.txt').open('w') as handle:
        subprocess.run(['neuron-explorer', 'view', '--show-profile-schema', '--output-format', 'json'],
                       stdout=handle, stderr=subprocess.STDOUT, timeout=90, check=True)
    helper = Path('.agents/skills/neuron-explorer-profile-schema/scripts/'
                  'write_profile_schema_to_separate_yaml_files.py')
    subprocess.run([sys.executable, str(helper), '--input', str(schema),
                    '--out', str(profiles / 'schema')], check=True, timeout=90)
    binaries = []
    for path in sorted(profiles.rglob('*.neff')):
        binaries.append({'path': str(path.relative_to(out)), 'bytes': path.stat().st_size,
                         'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    files = [{'path': str(p.relative_to(out)), 'bytes': p.stat().st_size}
             for p in sorted(profiles.rglob('*')) if p.is_file()]
    result = {'source_sha256': sha, 'settings': settings, 'files': files, 'binaries': binaries,
              'status': 'CAPTURED_ANALYSIS_PENDING',
              'launch_eligible': False,
              'pairing': 'Runtime session metadata must establish NEFF/NTFF identity; inventory alone does not',
              'coverage_pending': ['CPU and host-memory sample counts', 'NTFF overflow and instruction coverage',
                                   'Runtime execution/binary identity pairing and low/high completeness'],
              'timing': 'Instrumented probe; throughput must be measured in a fresh unprofiled probe'}
    (out / 'profile-catalog.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'source_sha256': sha, 'files': len(files), 'binaries': len(binaries),
                      'status': result['status']}))


if __name__ == '__main__':
    main()
