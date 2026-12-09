"""Deduplicate immutable run60 compiler JSON after explicit volume-cleanup authority."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from wait_slot import active_jobs


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as handle:
        for data in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            result.update(data)
    return result.hexdigest()


def main():
    """Preserve every raw file, replacing only verified duplicate inodes."""
    run = Path(__file__).resolve().parents[1]
    assert run == Path('/home/ubuntu/aws-neuron-trainium-frontier/autoresearch/runs/60-depth-grow')
    audit_path = run / 'artifacts/volume-cleanup-20261015.json'
    assert not audit_path.exists()
    assert not active_jobs(), 'Never deduplicate an executing training attempt'
    receipts = json.loads(Path(sys.argv[1]).read_text())
    assert set(receipts) == {f'probe-600-{i:02d}' for i in range(1, 7)}
    root = Path('/mnt/frontier-data/frontier-tmp/60-depth-grow')
    groups = defaultdict(list)
    for attempt, receipt in receipts.items():
        status = json.loads((run / 'out/probe' / attempt / 'status.json').read_text())
        assert 'exit_code' in status and receipt['local_files_reverified'] is True
        folder = root / attempt
        assert folder.is_dir() and not folder.is_symlink()
        for path in folder.rglob('*.json'):
            assert not path.is_symlink()
            groups[(path.name, path.stat().st_size)].append(path)
    before = shutil.disk_usage(root).free

    def deduplicate(paths):
        canonical = {}
        changes = []
        for path in paths:
            original = path.stat()
            sha = digest(path)
            current = path.stat()
            assert (current.st_ino, current.st_size, current.st_mtime_ns) == (
                original.st_ino, original.st_size, original.st_mtime_ns), path
            if sha not in canonical:
                canonical[sha] = path
                continue
            target = canonical[sha]
            if os.path.samefile(path, target):
                continue
            temporary = path.with_name(path.name + '.run60-dedup-link')
            assert not temporary.exists()
            os.link(target, temporary)
            os.replace(temporary, path)
            assert os.path.samefile(path, target) and path.stat().st_size == original.st_size
            changes.append({'path': str(path.relative_to(root)),
                            'canonical': str(target.relative_to(root)), 'sha256': sha,
                            'bytes': original.st_size, 'original_mtime_ns': original.st_mtime_ns,
                            'reclaimed_blocks_bytes': original.st_blocks * 512 if original.st_nlink == 1 else 0})
        return changes

    candidates = [paths for paths in groups.values() if len(paths) > 1]
    # Independent, disjoint filename/size groups; limit disk readers to four.
    with ThreadPoolExecutor(max_workers=4) as pool:
        changes = [item for batch in pool.map(deduplicate, candidates) for item in batch]
    result = {'authority': 'the user explicit request: Clean the volume from old stuff',
              'at_utc': datetime.now(timezone.utc).isoformat(),
              'scope': 'Only stopped01..06 run60 compiler JSON; identical bytes and every original path retained',
              'receipts': receipts, 'files_deduplicated': len(changes),
              'reclaimed_blocks_bytes': sum(item['reclaimed_blocks_bytes'] for item in changes),
              'free_before_bytes': before, 'free_after_bytes': shutil.disk_usage(root).free,
              'other_sessions_checkpoints_source_logs_profiles_unchanged': True,
              'changes': changes}
    audit_path.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: value for key, value in result.items() if key not in ('changes', 'receipts')}), flush=True)


if __name__ == '__main__':
    main()
