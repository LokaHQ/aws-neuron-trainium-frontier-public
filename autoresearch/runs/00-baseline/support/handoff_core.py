"""Export and verify the small CORE follow-up without retransferring the checkpoint."""

import argparse
import base64
import hashlib
import io
import json
import shutil
import subprocess
import tarfile
from datetime import datetime, timezone
from pathlib import Path


RUN = Path('autoresearch/runs/00-baseline')
OUT = RUN / 'out/probe/probe-600-01'


def checksum(path: Path) -> str:
    """Return a streamed SHA256 for an original file."""
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def export_core(repo: Path, destination: Path) -> dict:
    """Bundle stopped CORE outputs and source/configuration provenance."""
    status = json.loads((repo / OUT / 'core-status.json').read_text())
    assert 'exit_code' in status
    if status['exit_code'] == 0:
        assert (repo / OUT / 'core.json').is_file()
    paths = sorted(path for path in (repo / OUT).glob('core*') if path.is_file())
    paths += [repo / 'autoresearch/core-bundle.json', repo / RUN / 'support/evaluate_core.sh',
              repo / RUN / 'support/handoff_core.py']
    files = [{'path': str(path.relative_to(repo)), 'bytes': path.stat().st_size,
              'sha256': checksum(path)} for path in paths]
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / 'probe-600-01-core.tar.gz'
    assert not archive.exists(), 'Preserve an existing CORE export'
    with tarfile.open(archive, 'w:gz', compresslevel=9) as bundle:
        for path in paths:
            bundle.add(path, arcname=str(path.relative_to(repo)), recursive=False)
    manifest = {
        'run_id': 'baseline', 'attempt_id': 'probe-600-01', 'evaluation_id': 'core-01',
        'instance_id': 'i-REDACTED', 'server_checkout': str(repo),
        'server_commit': subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip(),
        'exported_at_utc': datetime.now(timezone.utc).isoformat(), 'status': status,
        'files': files, 'archive': {'name': archive.name, 'bytes': archive.stat().st_size,
                                  'sha256': checksum(archive)},
    }
    (destination / 'probe-600-01-core-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    assert archive.stat().st_size <= 14000, 'Archive exceeds inline SSM limit; download retained archive through SSM port forwarding'
    return {'manifest': manifest, 'archive_base64': base64.b64encode(archive.read_bytes()).decode()}


def receive_core(repo: Path, output: Path, staging: Path) -> dict:
    """Verify the complete SSM payload before reconciling files into the local run."""
    text = output.read_text()
    payload, _ = json.JSONDecoder().raw_decode(text[text.index('{'):])
    manifest = payload['manifest']
    assert (manifest['run_id'], manifest['attempt_id'], manifest['evaluation_id']) == ('baseline', 'probe-600-01', 'core-01')
    data = base64.b64decode(payload['archive_base64'], validate=True)
    assert len(data) == manifest['archive']['bytes']
    assert hashlib.sha256(data).hexdigest() == manifest['archive']['sha256']
    staging.mkdir(parents=True, exist_ok=False)
    (staging / manifest['archive']['name']).write_bytes(data)
    expected = {item['path'] for item in manifest['files']}
    assert len(expected) == len(manifest['files'])
    assert all(not Path(path).is_absolute() and '..' not in Path(path).parts for path in expected)
    assert all(path.startswith(str(RUN) + '/') or path == 'autoresearch/core-bundle.json' for path in expected)
    tree = staging / 'verified-tree'
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as bundle:
        members = bundle.getmembers()
        assert {member.name for member in members} == expected
        assert all(member.isfile() for member in members)
        bundle.extractall(tree, filter='data')
    for item in manifest['files']:
        source = tree / item['path']
        assert source.stat().st_size == item['bytes'] and checksum(source) == item['sha256']
        target = repo / item['path']
        if target.exists():
            assert checksum(target) == item['sha256'], f'Unexpected local collision: {target}'
    for item in manifest['files']:
        target = repo / item['path']
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copy2(tree / item['path'], target)
        item.update(local_path=item['path'], verified=True)
    manifest.update(verified_at_utc=datetime.now(timezone.utc).isoformat(),
                    transport='Checksum-verified gzip payload through authenticated AWS SSM Run Command',
                    server_copies_retained=True, ui_verification='pending')
    receipt = repo / RUN / 'artifacts/probe-600-01-core-transfer.json'
    assert not receipt.exists()
    receipt.write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['export', 'receive'])
    parser.add_argument('--repo', type=Path, default=Path.cwd())
    parser.add_argument('--destination', type=Path)
    parser.add_argument('--ssm-output', type=Path)
    parser.add_argument('--staging', type=Path)
    args = parser.parse_args()
    if args.mode == 'export':
        assert args.destination is not None
        print(json.dumps(export_core(args.repo, args.destination)))
    else:
        assert args.ssm_output is not None and args.staging is not None
        result = receive_core(args.repo, args.ssm_output, args.staging)
        print(f'Verified {len(result["files"])} CORE files into {RUN}')
