"""Receive a complete baseline control through parallel localhost SSM tunnels and verify it."""

import argparse
import hashlib
import json
import shutil
import tarfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from export_attempt import sha256


def receive(repo: Path, staging: Path, base_port: int, attempt: str, stage: str,
            run_id: str = '00-baseline') -> dict:
    """Verify the complete export before reconciling it into local run paths.

    Args:
        repo: Local repository root.
        staging: New temporary directory for downloaded archives and extracted files.
        base_port: First of eight localhost SSM-forwarded ports.
        attempt: Exact stopped attempt ID.
        stage: Probe or full output directory.
        run_id: Matching experiment directory; defaults to the original baseline.

    Returns:
        The verified handoff manifest, including conflict-preserving local paths.
    """
    assert Path(attempt).name == attempt and stage in {'probe', 'full'}
    assert Path(run_id).name == run_id and run_id not in {'.', '..'}
    staging.mkdir(parents=True, exist_ok=False)
    url = f'http://127.0.0.1:{base_port}/{attempt}-manifest.json'
    with urllib.request.urlopen(url, timeout=30) as response:
        manifest = json.load(response)
    assert manifest['run_id'] == run_id and manifest['attempt_id'] == attempt and manifest['stage'] == stage
    (staging / 'server-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    chunks = manifest['chunks']
    assert len(chunks) == 8

    def download(index, chunk):
        name = chunk['name']
        assert Path(name).name == name
        partial = staging / (name + '.partial')
        checksum = hashlib.sha256()
        with urllib.request.urlopen(f'http://127.0.0.1:{base_port + index}/{name}', timeout=600) as response, partial.open('xb') as output:
            while data := response.read(1024 * 1024):
                checksum.update(data)
                output.write(data)
        assert partial.stat().st_size == chunk['bytes'], name
        assert checksum.hexdigest() == chunk['sha256'], name
        partial.rename(staging / name)

    total = sum(chunk['bytes'] for chunk in chunks)
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(download, index, chunk) for index, chunk in enumerate(chunks)]
        while not all(f.done() for f in futures):
            received = 0
            for path in staging.glob('*.part-*'):
                try:
                    received += path.stat().st_size
                except FileNotFoundError:
                    # A download atomically renamed its partial file during progress sampling.
                    pass
            print(f'Downloaded {received}/{total} bytes ({100 * received / total:.1f}%)', flush=True)
            time.sleep(5)
        for future in futures:
            future.result()
    archive = staging / manifest['archive']['name']
    with archive.open('xb') as output:
        for chunk in chunks:
            with (staging / chunk['name']).open('rb') as source:
                shutil.copyfileobj(source, output, length=8 * 1024 * 1024)
    assert archive.stat().st_size == manifest['archive']['bytes']
    assert sha256(archive) == manifest['archive']['sha256']
    expected = {item['path'] for item in manifest['files']}
    assert len(expected) == len(manifest['files'])
    assert all(not Path(p).is_absolute() and '..' not in Path(p).parts for p in expected)
    assert all(p.startswith(f'autoresearch/runs/{run_id}/') or p in {
        'autoresearch/runs.jsonl', 'autoresearch/core-bundle.json'} for p in expected)
    tree = staging / 'verified-tree'
    with tarfile.open(archive, 'r:gz') as bundle:
        members = bundle.getmembers()
        assert {m.name for m in members} == expected
        assert all(m.isfile() for m in members)
        bundle.extractall(tree, filter='data')
    for item in manifest['files']:
        path = tree / item['path']
        assert path.stat().st_size == item['bytes'], path
        assert sha256(path) == item['sha256'], path
    run_relative = Path('autoresearch/runs') / run_id
    records = repo / run_relative / 'out' / stage / attempt / 'server-records'
    reconciled = []
    for item in manifest['files']:
        relative = Path(item['path'])
        source = tree / relative
        if 'out' not in relative.parts:
            # Snapshot every metadata/source byte now, including identical local
            # files: later canonical edits must not invalidate a stopped receipt.
            target = records / relative
        else:
            target = repo / relative
            if target.exists():
                assert sha256(target) == item['sha256'], f'Execution output changed locally: {target}'
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            assert sha256(target) == item['sha256'], target
        else:
            shutil.copy2(source, target)
        reconciled.append({**item, 'local_path': str(target.relative_to(repo)), 'verified': True})
    out = repo / run_relative / 'out' / stage / attempt
    shutil.copy2(staging / 'server-manifest.json', out / 'server-export-manifest.json')
    result = {
        **{key: manifest[key] for key in ['run_id', 'attempt_id', 'stage', 'instance_id', 'server_checkout', 'server_commit', 'exported_at_utc', 'archive']},
        'verified_at_utc': datetime.now(timezone.utc).isoformat(),
        'transport': 'Eight loopback HTTP streams through authenticated AWS SSM port-forwarding sessions.',
        'local_run_path': str(run_relative), 'files': reconciled,
        'server_copies_retained': True, 'ui_verification': 'pending',
        'reconciliation': 'Divergent report/config/derived metrics and server ledger preserved in per-attempt server-records; local canonical records are updated from verified outputs.',
    }
    path = repo / run_relative / 'artifacts' / f'{attempt}-transfer.json'
    assert not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + '\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path.cwd())
    parser.add_argument('--staging', type=Path, required=True)
    parser.add_argument('--base-port', type=int, default=16006)
    parser.add_argument('--attempt', required=True)
    parser.add_argument('--stage', choices=['probe', 'full'], required=True)
    parser.add_argument('--run-id', default='00-baseline')
    args = parser.parse_args()
    result = receive(args.repo, args.staging, args.base_port, args.attempt, args.stage, args.run_id)
    print(f'Verified and reconciled {len(result["files"])} server files into {result["local_run_path"]}', flush=True)
