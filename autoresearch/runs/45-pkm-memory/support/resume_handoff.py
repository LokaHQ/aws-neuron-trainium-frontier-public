"""Resume a failed transport, then reuse the unchanged receipt verifier."""

import argparse
import hashlib
import json
import shutil
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / '00-baseline/support'))
import receive_control
import receive_via_ssm


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        while data := source.read(8 * 1024 * 1024):
            digest.update(data)
    return digest.hexdigest()


def resume_receive(repo, staging, base_port, attempt, stage, run_id):
    staging.mkdir(exist_ok=False)
    cache = staging / 'resumed-chunks'
    cache.mkdir()
    original = args.previous
    manifest_path = original / 'server-manifest.json'
    manifest = json.loads(manifest_path.read_text())
    with urllib.request.urlopen(f'http://127.0.0.1:{base_port}/{attempt}-manifest.json', timeout=60) as response:
        assert json.load(response) == manifest, 'Immutable export manifest changed'
    shutil.copy2(manifest_path, cache / manifest_path.name)
    records = []

    def restore(indexed):
        index, item = indexed
        name = item['name']
        source = original / name
        if not source.exists():
            source = original / (name + '.partial')
        target = cache / name
        shutil.copy2(source, target)
        initial = target.stat().st_size
        assert initial <= item['bytes']
        for retry in range(8):
            offset = target.stat().st_size
            if offset == item['bytes']:
                break
            request = urllib.request.Request(f'http://127.0.0.1:{base_port + index}/{name}', headers={'Range': f'bytes={offset}-'})
            try:
                with urllib.request.urlopen(request, timeout=90) as response, target.open('ab') as output:
                    assert response.status == 206
                    assert response.headers['Content-Range'] == f'bytes {offset}-{item["bytes"] - 1}/{item["bytes"]}'
                    while data := response.read(1024 * 1024):
                        output.write(data)
                print(f'{name}: {target.stat().st_size}/{item["bytes"]}', flush=True)
            except (TimeoutError, ConnectionError, OSError) as error:
                print(f'{name}: retry{retry + 1}, {type(error).__name__}: {error}', flush=True)
                time.sleep(2)
        assert target.stat().st_size == item['bytes'], f'Incomplete resumed chunk: {name}'
        assert sha256(target) == item['sha256'], f'Resumed chunk checksum mismatch: {name}'
        return {'name': name, 'initial_bytes': initial, 'resumed_bytes': item['bytes'] - initial, 'sha256': item['sha256']}

    # Two streams avoid the stalled connections observed in the first transfer.
    with ThreadPoolExecutor(max_workers=2) as executor:
        records.extend(executor.map(restore, enumerate(manifest['chunks'])))
    (staging / 'resume-transport.json').write_text(json.dumps({'previous_staging_preserved': str(original), 'chunks': records}, indent=2) + '\n')
    opener = urllib.request.urlopen

    def cached_open(url, *unused, **kwargs):
        parsed = urlsplit(url)
        assert parsed.hostname == '127.0.0.1' and base_port <= parsed.port < base_port + 8
        name = parsed.path.removeprefix('/')
        if name == f'{attempt}-manifest.json':
            return (cache / 'server-manifest.json').open('rb')
        assert name in {item['name'] for item in manifest['chunks']}
        return (cache / name).open('rb')

    try:
        urllib.request.urlopen = cached_open
        result = receive_control.receive(repo, staging / 'verified-receive', base_port, attempt, stage, run_id)
    finally:
        urllib.request.urlopen = opener
    result['transport'] = 'Authenticated AWS SSM loopback HTTP; immutable byte-range resume of two incomplete chunks; unchanged receive_control verification/reconciliation over verified local chunk cache.'
    result['resume_transport'] = {'previous_staging_preserved': str(original), 'record': str(staging / 'resume-transport.json'), 'downloaded_bytes': sum(row['resumed_bytes'] for row in records)}
    receipt = repo / f'autoresearch/runs/{run_id}/artifacts/{attempt}-transfer.json'
    receipt.write_text(json.dumps(result, indent=2) + '\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--staging', type=Path, required=True)
    parser.add_argument('--attempt', default='probe-1800-01')
    parser.add_argument('--stage', default='probe')
    parser.add_argument('--run-id', default='45-pkm-memory')
    parser.add_argument('--base-port', type=int, default=16156)
    parser.add_argument('--server-port', type=int, default=6147)
    parser.add_argument('--profile', default='aws-profile')
    parser.add_argument('--region', default='us-east-2')
    parser.add_argument('--instance', default='i-REDACTED')
    args = parser.parse_args()
    receive_via_ssm.receive = resume_receive
    result = receive_via_ssm.pull(args)
    print(f'CHECKSUM_HANDOFF_COMPLETE: {len(result["files"])} verified files', flush=True)
