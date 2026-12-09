"""Verify the frozen run157 package without invoking training or a device."""
import hashlib
import json
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]


def main():
    manifest = json.loads((RUN/'artifacts/package-manifest.json').read_text())
    for relative,item in manifest['files'].items():
        path = RUN/relative
        if path.stat().st_size != item['bytes'] or hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
            raise RuntimeError(f'run157 prepared source changed: {relative}')
    if manifest['budget_seconds'] != 1800 or manifest['status'] != 'prepared-not-launched':
        raise RuntimeError('run157 does not have a valid preparation-only probe manifest')
    print(json.dumps({'status':'PASS','files':len(manifest['files']),
                      'train_sha256':manifest['files']['train.py']['sha256'],'training_started':False}))


if __name__=='__main__':
    main()
