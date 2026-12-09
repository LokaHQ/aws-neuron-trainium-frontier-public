"""Snapshot existing live runs and receive them without overwriting local edits.

Stopped-run exporters require a terminal status and cannot snapshot an active
run. This helper uses their SHA256 and SSM transport utilities while explicitly
recording live-file prefixes and retaining conflicting bytes separately.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor


def checksum(path: Path) -> str:
    """Return a streamed file SHA256."""
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for data in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(data)
    return digest.hexdigest()


def snapshot(repo: Path, run_id: str, identity: str, destination: Path,
             metadata_only: bool = False, selected_paths: tuple[str, ...] = (),
             exclude_checkpoints: bool = False) -> dict:
    """Copy bounded file snapshots, dereferencing run output symlinks."""
    assert Path(run_id).name == run_id and run_id.split('-')[0] in {'59', '60', '61', '62', '63'}
    assert run_id.split('-')[0] != '59' or metadata_only or exclude_checkpoints, (
        'Run 59 requires metadata-only or explicit checkpoint exclusion')
    run = repo / 'autoresearch/runs' / run_id
    destination.mkdir(parents=True, exist_ok=False)
    tree = destination / 'tree'
    paths = []
    excluded = []
    for relative in selected_paths:
        assert not Path(relative).is_absolute() and '..' not in Path(relative).parts
        assert relative.startswith(f'autoresearch/runs/{run_id}/')
    for folder, dirs, names in os.walk(run, followlinks=True):
        dirs[:] = sorted(d for d in dirs if d != '__pycache__' and not (metadata_only and d == 'out'))
        for name in sorted(names):
            path = Path(folder) / name
            if path.is_file() and path.suffix != '.pyc':
                relative = path.relative_to(repo)
                if exclude_checkpoints and path.suffix == '.pt':
                    excluded.append({'path': str(relative), 'bytes': path.stat().st_size,
                                     'sha256': checksum(path),
                                     'server_path': str(path.resolve()),
                                     'reason': 'Checkpoint omitted from information-only transfer; local handoff remains incomplete.'})
                elif not selected_paths or str(relative) in selected_paths:
                    paths.append((path, relative))
    paths.extend((repo / name, Path(name)) for name in (
        'autoresearch/runs.jsonl', 'autoresearch/core-bundle.json'))
    external = list(Path('/home/ubuntu').glob(f'frontier-{run_id.split("-")[0]}*driver.log'))
    scratch = Path('/home/ubuntu/claude-scratch')
    if scratch.exists():
        external.extend(p for p in scratch.iterdir() if p.is_file()
                        and any(number in p.name for number in (
                            ['61', '62'] if run_id.split('-')[0] != '63' else ['63'])))
    for path in sorted(set(external)):
        relative = run.relative_to(repo) / 'out/backup' / identity / 'external' / path.name
        paths.append((path, relative))
    files = []
    for source, relative in paths:
        before = source.stat()
        target = tree / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        # Bounded reads cannot chase an indefinitely growing training log.
        remaining = before.st_size
        with source.open('rb') as stream, target.open('xb') as output:
            while remaining:
                data = stream.read(min(8 * 1024 * 1024, remaining))
                if not data:
                    break
                output.write(data)
                remaining -= len(data)
        after = source.stat()
        files.append({'path': str(relative), 'bytes': target.stat().st_size,
                      'sha256': checksum(target), 'server_path': str(source),
                      'resolved_server_path': str(source.resolve()),
                      'server_size_before': before.st_size,
                      'server_size_after': after.st_size,
                      'changed_during_copy': (before.st_size, before.st_mtime_ns)
                      != (after.st_size, after.st_mtime_ns),
                      'short_read': remaining != 0})
    archive = destination / f'{identity}.tar.gz'
    with tarfile.open(archive, 'w:gz', compresslevel=1) as bundle:
        for item in files:
            bundle.add(tree / item['path'], arcname=item['path'], recursive=False)
    chunks = []
    chunk_size = (archive.stat().st_size + 7) // 8
    with archive.open('rb') as stream:
        for index in range(8):
            part = destination / f'{archive.name}.part-{index:02d}'
            remaining = chunk_size
            with part.open('xb') as output:
                while remaining:
                    data = stream.read(min(8 * 1024 * 1024, remaining))
                    if not data:
                        break
                    output.write(data)
                    remaining -= len(data)
            chunks.append({'name': part.name, 'bytes': part.stat().st_size,
                           'sha256': checksum(part)})
    manifest = {'run_id': run_id, 'attempt_id': identity, 'stage': 'probe',
                'snapshot_kind': 'Point-in-time backup; active outputs are incomplete.',
                'selected_paths': list(selected_paths), 'metadata_only': metadata_only,
                'excluded_checkpoints': excluded,
                'instance_id': 'i-REDACTED', 'server_checkout': str(repo),
                'server_commit': subprocess.check_output(
                    ['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip(),
                'exported_at_utc': datetime.now(timezone.utc).isoformat(),
                'files': files, 'chunks': chunks,
                'archive': {'name': archive.name, 'bytes': archive.stat().st_size,
                            'sha256': checksum(archive)}}
    (destination / f'{identity}-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


def receive(repo: Path, staging: Path, base_port: int, attempt: str, stage: str,
            run_id: str) -> dict:
    """Verify every snapshot byte and preserve divergent existing local files."""
    staging.mkdir(parents=True, exist_ok=False)
    with urllib.request.urlopen(f'http://127.0.0.1:{base_port}/{attempt}-manifest.json', timeout=30) as response:
        manifest = json.load(response)
    assert manifest['run_id'] == run_id and manifest['attempt_id'] == attempt
    assert manifest['stage'] == stage and len(manifest['chunks']) == 8
    prefix = f'autoresearch/runs/{run_id}/'
    expected = {item['path']: item for item in manifest['files']}
    assert len(expected) == len(manifest['files'])
    assert all(not Path(p).is_absolute() and '..' not in Path(p).parts and (
        p.startswith(prefix) or p in {'autoresearch/runs.jsonl', 'autoresearch/core-bundle.json'})
        for p in expected)

    def download(index, chunk):
        assert Path(chunk['name']).name == chunk['name']
        target = staging / chunk['name']
        with urllib.request.urlopen(f'http://127.0.0.1:{base_port + index}/{target.name}', timeout=600) as response, target.open('xb') as output:
            shutil.copyfileobj(response, output, length=8 * 1024 * 1024)
        assert target.stat().st_size == chunk['bytes'] and checksum(target) == chunk['sha256']
        return target

    with ThreadPoolExecutor(max_workers=8) as pool:
        parts = list(pool.map(lambda pair: download(*pair), enumerate(manifest['chunks'])))
    assert Path(manifest['archive']['name']).name == manifest['archive']['name']
    archive = staging / manifest['archive']['name']
    with archive.open('xb') as output:
        for part in parts:
            with part.open('rb') as source:
                shutil.copyfileobj(source, output, length=8 * 1024 * 1024)
    assert archive.stat().st_size == manifest['archive']['bytes']
    assert checksum(archive) == manifest['archive']['sha256']
    tree = staging / 'verified-tree'
    with tarfile.open(archive, 'r:gz') as bundle:
        members = bundle.getmembers()
        assert len(members) == len(expected) and {m.name for m in members} == set(expected)
        assert all(m.isfile() for m in members)
        bundle.extractall(tree, filter='data')
    for relative, item in expected.items():
        source = tree / relative
        assert source.stat().st_size == item['bytes'] and checksum(source) == item['sha256']
    records = repo / prefix / 'out/backup' / attempt / 'server-records'
    reconciled = []
    for relative, item in expected.items():
        source = tree / relative
        target = repo / relative
        conflict = target.exists() and checksum(target) != item['sha256']
        shared = not relative.startswith(prefix)
        # Keep immutable metadata even when canonical files will subsequently be
        # reconciled for the dashboard. Receipts must survive those local edits.
        metadata = 'out' not in Path(relative).parts
        if metadata and not shared and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        if conflict or shared or metadata:
            target = records / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            assert checksum(target) == item['sha256']
        else:
            shutil.copy2(source, target)
        assert target.stat().st_size == item['bytes'] and checksum(target) == item['sha256']
        reconciled.append({**item, 'local_path': str(target.relative_to(repo)),
                           'verified': True, 'local_conflict_preserved': conflict})
    result = {**manifest, 'files': reconciled,
              'verified_at_utc': datetime.now(timezone.utc).isoformat(),
              'server_copies_retained': True, 'ui_verification': 'pending',
              'transport': 'Existing receive_via_ssm eight authenticated loopback tunnels.'}
    receipt = repo / prefix / 'artifacts' / f'{attempt}-backup.json'
    assert not receipt.exists()
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text(json.dumps(result, indent=2) + '\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['snapshot', 'receive'])
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--identity', required=True)
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--server-port', type=int, default=6017)
    parser.add_argument('--base-port', type=int, default=17017)
    parser.add_argument('--metadata-only', action='store_true')
    parser.add_argument('--include', action='append', default=[])
    parser.add_argument('--exclude-checkpoints', action='store_true')
    args = parser.parse_args()
    if args.mode == 'snapshot':
        result = snapshot(args.repo, args.run_id, args.identity, args.destination,
                          metadata_only=args.metadata_only, selected_paths=tuple(args.include),
                          exclude_checkpoints=args.exclude_checkpoints)
    else:
        sys.path.insert(0, str(args.repo / 'autoresearch/runs/00-baseline/support'))
        import receive_via_ssm
        receive_via_ssm.receive = receive
        args.attempt, args.stage, args.staging = args.identity, 'probe', args.destination
        args.profile, args.region, args.instance = 'aws-profile', 'us-east-2', 'i-REDACTED'
        result = receive_via_ssm.pull(args)
    print(json.dumps({'run': result['run_id'], 'files': len(result['files']),
                      'bytes': sum(f['bytes'] for f in result['files']),
                      'archive': result['archive']}), flush=True)
