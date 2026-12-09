"""Export one stopped baseline control, with immutable files and SHA256 manifest."""

import argparse
import json
import subprocess
import tarfile
from datetime import datetime, timezone
from pathlib import Path

from export_attempt import sha256


def export(repo: Path, attempt: str, stage: str, destination: Path, campaign: str | None = None,
           run_id: str = '00-baseline', profiles: tuple[str, ...] = ()) -> dict:
    """Archive this attempt and run records without other checkpoints or caches."""
    assert Path(attempt).name == attempt and stage in {'probe', 'full'}
    assert Path(run_id).name == run_id and run_id not in {'.', '..'}
    run = repo / 'autoresearch/runs' / run_id
    out = run / 'out' / stage / attempt
    status = json.loads((out / 'status.json').read_text())
    assert 'exit_code' in status, 'Attempt must have stopped before export'
    paths = [p for p in run.rglob('*') if p.is_file()
             and 'out' not in p.relative_to(run).parts
             and '__pycache__' not in p.parts and p.suffix != '.pyc']
    paths += [p for p in out.rglob('*') if p.is_file()
              and '__pycache__' not in p.parts and p.suffix != '.pyc']
    for profile in profiles:
        assert Path(profile).name == profile and profile not in {'.', '..'}
        profile_out = run / 'out' / 'profile' / profile
        assert profile_out.is_dir(), f'Missing profile capture: {profile_out}'
        paths += [p for p in profile_out.rglob('*') if p.is_file()
                  and '__pycache__' not in p.parts and p.suffix != '.pyc']
    if campaign is not None:
        assert Path(campaign).name == campaign and campaign.startswith('campaign-full-corpus-')
        campaign_out = run / 'out' / campaign
        campaign_status = json.loads((campaign_out / 'status.json').read_text())
        assert 'exit_code' in campaign_status, 'Campaign must have stopped before export'
        paths += [p for p in campaign_out.rglob('*') if p.is_file()]
    paths += [repo / 'autoresearch/runs.jsonl', repo / 'autoresearch/core-bundle.json']
    paths = sorted(set(paths))
    files = [{'path': str(p.relative_to(repo)), 'bytes': p.stat().st_size,
              'sha256': sha256(p)} for p in paths]
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / f'{attempt}.tar.gz'
    assert not archive.exists(), 'Preserve existing exports'
    # The manifest hashes file contents. Evaluation-only outputs can link to
    # an earlier immutable checkpoint, so archive those bytes rather than a
    # server-absolute symlink that cannot be safely extracted off-server.
    with tarfile.open(archive, 'w:gz', compresslevel=1, dereference=True) as bundle:
        for path in paths:
            bundle.add(path, arcname=str(path.relative_to(repo)), recursive=False)
    chunks = []
    chunk_size = (archive.stat().st_size + 7) // 8
    with archive.open('rb') as stream:
        for index in range(8):
            chunk_path = destination / f'{archive.name}.part-{index:02d}'
            remaining = chunk_size
            with chunk_path.open('xb') as target:
                while remaining:
                    data = stream.read(min(8 * 1024 * 1024, remaining))
                    if not data:
                        break
                    target.write(data)
                    remaining -= len(data)
            chunks.append({'name': chunk_path.name, 'bytes': chunk_path.stat().st_size,
                           'sha256': sha256(chunk_path)})
    manifest = {
        'run_id': run_id, 'attempt_id': attempt, 'stage': stage,
        'instance_id': 'i-REDACTED', 'server_checkout': str(repo),
        'server_commit': subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip(),
        'exported_at_utc': datetime.now(timezone.utc).isoformat(),
        'status': status, 'files': files, 'chunks': chunks,
        'archive': {'name': archive.name, 'bytes': archive.stat().st_size, 'sha256': sha256(archive)},
    }
    (destination / f'{attempt}-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path.cwd())
    parser.add_argument('--attempt', required=True)
    parser.add_argument('--stage', choices=['probe', 'full'], required=True)
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--campaign', help='Also include a stopped setup/sequence directory')
    parser.add_argument('--run-id', default='00-baseline')
    parser.add_argument('--profile', action='append', default=[], help='Also include this stopped profile capture')
    args = parser.parse_args()
    result = export(args.repo, args.attempt, args.stage, args.destination, args.campaign, args.run_id,
                    tuple(args.profile))
    print(json.dumps({'files': len(result['files']), 'archive': result['archive']}))
