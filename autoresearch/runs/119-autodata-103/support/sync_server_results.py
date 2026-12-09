"""Receive explicit results-only snapshots over the configured SSH-over-SSM alias.

This complements export_control/receive_control for inventories containing short,
interrupted and preparation-only attempts. Checkpoints and compiler scratch must
be excluded in the input inventory. Existing divergent local files are preserved.
"""

from __future__ import annotations

import argparse
import io
import json
import shlex
import shutil
import subprocess
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "autoresearch/runs/00-baseline/support"))
from export_attempt import sha256

REMOTE = r'''
import hashlib, io, json, subprocess, sys, tarfile
from pathlib import Path
from datetime import datetime, timezone
repo = Path('/home/ubuntu/aws-neuron-trainium-frontier')
request = json.load(sys.stdin)
files = []
for row in request:
    p = Path(row.get('server_path', str(repo / row['path'])))
    assert p.is_file(), str(p)
    assert p.suffix not in {'.pt', '.pth', '.ckpt', '.safetensors', '.bin'}
    h = hashlib.sha256()
    with p.open('rb') as stream:
        for b in iter(lambda: stream.read(8 * 1024 * 1024), b''): h.update(b)
    files.append({**row, 'bytes': p.stat().st_size, 'sha256': h.hexdigest()})
manifest = {'files': files, 'instance_id': 'i-REDACTED',
            'server_checkout': str(repo),
            'server_commit': subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip(),
            'exported_at_utc': datetime.now(timezone.utc).isoformat(),
            'checkpoint_policy': 'Excluded by the user on 2026-11-01; checkpoint bytes not read or transferred.'}
with tarfile.open(fileobj=sys.stdout.buffer, mode='w|gz', compresslevel=1, dereference=True) as tar:
    b = json.dumps(manifest).encode()
    info = tarfile.TarInfo('_handoff-manifest.json'); info.size = len(b)
    tar.addfile(info, io.BytesIO(b))
    for row in files:
        tar.add(row.get('server_path', str(repo / row['path'])), arcname=row['path'], recursive=False)
'''


def receive(run_id: str, files: list[dict], tag: str, host: str) -> dict:
    """Verify an immutable snapshot and copy missing files without replacing conflicts."""
    run = REPO / 'autoresearch/runs' / run_id
    artifacts = run / 'artifacts'
    artifacts.mkdir(parents=True, exist_ok=True)
    archive = artifacts / f'server-snapshot-{tag}.tar.gz'
    receipt = artifacts / f'source-transfer-{tag}.json'
    if receipt.exists():
        return json.loads(receipt.read_text())
    assert not archive.exists(), f'Preserve existing export: {archive}'
    partial = archive.with_suffix('.gz.partial')
    with partial.open('xb') as output:
        subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20', host,
                        'python3 -c ' + shlex.quote(REMOTE)],
                       input=json.dumps(files).encode(), stdout=output, check=True)
    prefix = f'autoresearch/runs/{run_id}/'
    reconciled = []
    with tarfile.open(partial, 'r:gz') as tar:
        members = tar.getmembers()
        raw = tar.extractfile('_handoff-manifest.json')
        assert raw is not None
        manifest = json.load(raw)
        expected = {row['path']: row for row in manifest['files']}
        assert len(expected) == len(files)
        assert {m.name for m in members} == set(expected) | {'_handoff-manifest.json'}
        assert all(m.isfile() for m in members)
        for name, row in expected.items():
            relative = Path(name)
            assert name.startswith(prefix) and '..' not in relative.parts
            source = tar.extractfile(name)
            assert source is not None
            data = source.read()
            import hashlib
            assert len(data) == row['bytes'] and hashlib.sha256(data).hexdigest() == row['sha256'], name
            target = REPO / relative
            disposition = 'copied'
            if target.exists():
                if sha256(target) == row['sha256']:
                    disposition = 'already-identical'
                else:
                    disposition = 'server-conflict-preserved'
                    target = run / f'out/import-{tag}/server-records' / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                with target.open('xb') as output:
                    shutil.copyfileobj(io.BytesIO(data), output)
            assert sha256(target) == row['sha256']
            reconciled.append({**row, 'verified': True,
                               'local_path': str(target.relative_to(REPO)), 'disposition': disposition})
    partial.rename(archive)
    result = {**manifest, 'run_id': run_id, 'files': reconciled,
              'archive': {'path': str(archive.relative_to(REPO)), 'bytes': archive.stat().st_size,
                          'sha256': sha256(archive)},
              'verified_at_utc': datetime.now(timezone.utc).isoformat(),
              'transport': 'Compressed regular-file snapshot through existing SSH-over-SSM alias; every size/SHA256 verified.',
              'server_copies_retained': True}
    receipt.write_text(json.dumps(result, indent=2) + '\n')
    return result


def main() -> None:
    """Receive explicitly inventoried files for each selected canonical run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory', type=Path, required=True)
    parser.add_argument('--tag', required=True)
    parser.add_argument('--host', default='trainium-frontier-ssm')
    args = parser.parse_args()
    files = json.loads(args.inventory.read_text())
    for run_id in sorted({Path(row['path']).parts[2] for row in files}, key=lambda x: int(x.split('-')[0])):
        rows = [row for row in files if Path(row['path']).parts[2] == run_id]
        result = receive(run_id, rows, args.tag, args.host)
        print(run_id, len(result['files']), result['archive']['bytes'], flush=True)


if __name__ == '__main__':
    main()
