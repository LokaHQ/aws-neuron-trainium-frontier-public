"""Require completed native correctness evidence before an explicitly ordered full run."""
import argparse
import json
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-source',required=True)
    args = parser.parse_args()
    accepted = []
    for status in (RUN/'out/probe').glob('*/status.json'):
        record = json.loads(status.read_text())
        if record.get('phase')!='complete' or record.get('exit_code')!=0 or record.get('train_sha256')!=args.require_source:
            continue
        folder = status.parent
        parity = [json.loads(p.read_text()) for p in folder.glob('rank155-native-parity-*.json')]
        if len(parity)!=64 or {p['rank'] for p in parity}!=set(range(64)):
            continue
        if not all(p.get('status')=='PASS' and p.get('train_sha256')==args.require_source and p.get('signed_bitwise') and p.get('all_ones_bitwise') for p in parity):
            continue
        if not all((folder/name).is_file() for name in ('core.json','eval-public.log','final-pt-sha256.txt','rank155-census.json')):
            continue
        accepted.append(str(folder))
    if not accepted:
        raise SystemExit('No completed, both-scored, source-matched 64-rank native probe; full run is not ready.')
    print(json.dumps({'native_probe':accepted,'source':args.require_source,
        'note':'This verifies native probe completion, not performance/quality promotion or authority to launch.'},indent=2))


if __name__=='__main__':
    main()
