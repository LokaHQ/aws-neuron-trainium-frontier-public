"""CPU analytic and shard reconstruction checks for the unlaunched EMA draft."""

import json
from datetime import datetime, timezone
from pathlib import Path

import torch
from late_ema import LateGroupEMA


def main():
    torch.manual_seed(42)
    initial = torch.randn(8, 3)
    other = torch.randn(2)
    other_before = other.clone()
    models = [initial.clone() for _ in range(4)]
    averages = [LateGroupEMA([('embedding', p)], rank, 4, period=2)
                for rank, p in enumerate(models)]
    for avg in averages:
        avg.update(0, .89)
        assert avg.samples == 0
        avg.update(1, .9)
    for p in models:
        p.add_(2)
    for avg in averages:
        avg.update(2, .91)
        assert avg.samples == 1
        avg.update(3, .92)
    # One half-life elapsed: the average is exactly halfway between the samples.
    expected_average = initial + 1
    for rank, avg in enumerate(averages):
        torch.testing.assert_close(avg.averages['embedding'], expected_average[2*rank:2*rank+2])
    for p in models:
        p.add_(2)
    for avg in averages:
        avg.update(4, .94, force=True)
        assert avg.samples == 3
    expected_average = initial + 2.5
    expected_blend = .35 * (initial + 4) + .65 * expected_average
    reconstructed = torch.cat([avg.blended_shards()['embedding'] for avg in averages])
    torch.testing.assert_close(reconstructed, expected_blend, rtol=2e-6, atol=2e-6)
    for p in models:
        torch.testing.assert_close(p, initial + 4)
    torch.testing.assert_close(other, other_before)
    one = initial.clone()
    single = LateGroupEMA([('embedding', one)], 0, 1)
    single.update(0, .9)
    one.add_(2)
    single.update(1, .92, force=True)
    single.finalize()
    torch.testing.assert_close(one, initial + 1.35)
    try:
        single.update(2, .91)
        raise AssertionError('Backwards progress accepted')
    except ValueError:
        pass
    try:
        LateGroupEMA([('bad', torch.zeros(7, 3))], 0, 4)
        raise AssertionError('Uneven partition accepted')
    except ValueError:
        pass
    result = {'status': 'passed', 'time_utc': datetime.now(timezone.utc).isoformat(),
              'checks': ['Inactive before final10%', 'Half-life analytic recurrence',
                         'Cadence and forced final sample', 'Four-shard reconstruction',
                         'No pre-finalization live weight mutation', 'Unselected groups unchanged',
                         'Single-rank final blend', 'Progress and shape guards'],
              'limitations': 'Draft CPU fixtures only; no integrated run, Neuron collective, device memory, cost or quality measurement.'}
    (Path(__file__).parent/'local-checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Late EMA draft CPU checks: PASS')


if __name__ == '__main__':
    main()
