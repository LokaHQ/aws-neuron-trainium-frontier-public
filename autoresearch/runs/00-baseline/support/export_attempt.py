"""Export immutable server run files and a checksum manifest for local handoff."""

import argparse
import hashlib
import json
import subprocess
import tarfile
from datetime import datetime, timezone
from pathlib import Path


def sha256(path: Path) -> str:
    """Return a streamed file checksum."""
    checksum = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def export(repo: Path, run_id: str, attempt: str, destination: Path) -> dict:
    """Archive a stopped attempt's run directory without copying shared caches.

    Args:
        repo: Server repository root.
        run_id: Existing run directory name.
        attempt: Existing probe attempt ID.
        destination: Private loopback transfer directory outside the checkout.

    Returns:
        The archive metadata and original per-file checksums.
    """
    run = repo / 'autoresearch' / 'runs' / run_id
    out = run / 'out' / 'probe' / attempt
    status = json.loads((out / 'status.json').read_text())
    assert 'exit_code' in status, 'Attempt must have exited before export'
    paths = sorted(p for p in run.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc')
    paths.append(repo / 'autoresearch' / 'runs.jsonl')
    files = [{'path': str(p.relative_to(repo)), 'bytes': p.stat().st_size,
              'sha256': sha256(p)} for p in paths]
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / f'{attempt}.tar.gz'
    assert not archive.exists(), 'Preserve any existing export'
    with tarfile.open(archive, 'w:gz', compresslevel=1) as bundle:
        for path in paths:
            bundle.add(path, arcname=str(path.relative_to(repo)), recursive=False)
    chunks = []
    chunk_size = (archive.stat().st_size + 7) // 8
    with archive.open('rb') as stream:
        for index in range(8):
            chunk_path = destination / f'{archive.name}.part-{index:02d}'
            remaining = chunk_size
            with chunk_path.open('xb') as chunk_file:
                while remaining:
                    data = stream.read(min(8 * 1024 * 1024, remaining))
                    if not data:
                        break
                    chunk_file.write(data)
                    remaining -= len(data)
            chunks.append({'name': chunk_path.name, 'bytes': chunk_path.stat().st_size,
                           'sha256': sha256(chunk_path)})
    result = {
        'run_id': run_id, 'attempt_id': attempt,
        'instance_id': 'i-REDACTED', 'server_checkout': str(repo),
        'server_commit': subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip(),
        'exported_at_utc': datetime.now(timezone.utc).isoformat(),
        'status': status, 'files': files, 'chunks': chunks,
        'archive': {'name': archive.name, 'bytes': archive.stat().st_size, 'sha256': sha256(archive)},
    }
    (destination / f'{attempt}-manifest.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path.cwd())
    parser.add_argument('--run-id', default='00-baseline')
    parser.add_argument('--attempt', default='probe-600-01')
    parser.add_argument('--destination', type=Path, required=True)
    args = parser.parse_args()
    result = export(args.repo, args.run_id, args.attempt, args.destination)
    print(json.dumps({'files': len(result['files']), 'archive': result['archive']}, indent=2))
