"""Evaluate predeclared 600-second learning/system gates without producing a checkpoint."""
import argparse
import hashlib
import json
import statistics
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    rows=[json.loads(line) for line in (args.out/'diagnostics.jsonl').read_text().splitlines()]
    native=json.loads((args.out/'native-check.json').read_text())
    growth=next((r for r in rows if r['growth_step'] is not None),None)
    low=[r['dt'] for r in rows if r['step']>=100 and r['growth_step'] is None]
    high=[r['dt'] for r in rows if r['growth_step'] is not None and r['step']>=r['growth_step']+40]
    tail=[r['raw_loss'] for r in rows[-100:]]
    before=[r['raw_loss'] for r in rows if growth and growth['step']-30<=r['step']<growth['step']]
    after=[r['raw_loss'] for r in rows if growth and growth['step']+32<=r['step']<growth['step']+62]
    steps=[int(s) for s in (args.out/'steps.log').read_text().splitlines()]
    values={'loss_update20':rows[19]['raw_loss'],
            'loss_update100':rows[99]['raw_loss'],
            'tail_100_loss':statistics.mean(tail),
            'low_median_seconds':statistics.median(low),
            'high_median_seconds':statistics.median(high) if high else None,
            'growth_step':None if growth is None else growth['step'],
            'post_growth_loss_jump':None if not before or not after else statistics.mean(after)-statistics.mean(before),
            'updates':len(rows)}
    gates={'native_numerics':native['status']=='PASS',
           'unprofiled':not (args.out/'profiles').exists(),
           'step_boundaries':steps==list(range(len(rows))),
           'finite_losses':all(0<r['raw_loss']<20 for r in rows),
           'early_loss20':values['loss_update20']<=7.5,
           'early_loss100':values['loss_update100']<=4.8,
           'tail_loss':values['tail_100_loss']<=3.35,
           'low_step_time':values['low_median_seconds']<=1.15,
           'high_step_time':values['high_median_seconds'] is not None and values['high_median_seconds']<=1.35,
           'minimum_high_samples':len(high)>=40,
           'growth_recovered':values['post_growth_loss_jump'] is not None and values['post_growth_loss_jump']<=.30,
           'no_probe_checkpoint':not (args.out/'final.pt').exists()}
    result={'values':values,'gates':gates,'passed':all(gates.values()),
            'source_sha256':hashlib.sha256((args.out/'train.py').read_bytes()).hexdigest()}
    (args.out/'probe-gates.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    if not result['passed']:raise SystemExit(1)


if __name__=='__main__':main()
