"""Restore one compiler IR from a fresh compilation only on an exact original SHA."""
from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path


def main():
    """Watch the authorized07 synthetic compilation; never execute device work."""
    run = Path(__file__).resolve().parents[1]
    assert run == Path('/home/ubuntu/aws-neuron-trainium-frontier/autoresearch/runs/60-depth-grow')
    repair_path = run / 'artifacts/volume-cleanup-audit-repair.json'
    repair = json.loads(repair_path.read_text())
    expected = repair['entries'][0]['sha256']
    assert expected == '5cbd04eee031184d46c076b1ad869a6e4f0cf0f9aad490da9b53d73e0a1d3744'
    target = Path(repair['affected_paths'][0])
    name = target.name
    root = Path('/mnt/frontier-data/frontier-tmp/60-depth-grow/probe-600-07')
    deadline = time.monotonic() + 1800
    print('Waiting for exact original IR from07 synthetic compilation', flush=True)
    while time.monotonic() < deadline:
        for source in root.rglob(name):
            if source.stat().st_size != repair['entries'][0]['bytes']:
                continue
            raw = source.read_bytes()
            if hashlib.sha256(raw).hexdigest() != expected:
                continue
            target.write_bytes(raw)
            assert hashlib.sha256(target.read_bytes()).hexdigest() == expected
            stat = target.stat()
            assert all(Path(p).stat().st_ino == stat.st_ino and Path(p).stat().st_size == len(raw)
                       for p in repair['affected_paths'])
            repair.update(status='RESTORED_EXACT_ORIGINAL_SHA256', original_sha256=expected,
                          restored_from=str(source), restored_at_utc=datetime.now(timezone.utc).isoformat(),
                          transformation='None; fresh compiled bytes match original pre-cleanup SHA256')
            repair_path.write_text(json.dumps(repair, indent=2) + '\n')
            audit_path = run / 'artifacts/volume-cleanup-20261015.json'
            audit = json.loads(audit_path.read_text())
            audit.update(compiler_json_restoration_pending=False,
                         compiler_json_restoration_sha256=expected,
                         scope='Stopped01..06 scratchJSON dedup; all original raw bytes/paths retained after checksum-verified audit-writer repair')
            audit_path.write_text(json.dumps(audit, indent=2) + '\n')
            print(json.dumps({'status': repair['status'], 'sha256': expected,
                              'restored_paths': len(repair['affected_paths'])}), flush=True)
            return
        time.sleep(5)
    raise TimeoutError('Exact old compiler IR not regenerated; training stays blocked by restoration guard')


if __name__ == '__main__':
    main()
