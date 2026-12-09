"""Reuse immutable native/synthetic proof only for an identical training source."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    """Attest exact-source native checks and both complete64-rank synthetic steps."""
    run, out, identity = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    assert identity == 'probe-600-07', 'Only the declared immutable validation is eligible'
    reference = run / 'out/probe' / identity
    assert json.loads((reference / 'status.json').read_text())['exit_code'] == 1
    assert sha(run / 'train.py') == sha(reference / 'train.py')
    assert sha(run / 'inference.py') == sha(reference / 'inference.py')
    assert sha(run / 'support/check_native.py') == sha(reference / 'executed-native-check.py')
    assert sha(run / 'support/trace_bringup_memory.py') == sha(reference / 'executed-memory-wrapper.py')
    old = json.loads((reference / 'experiment-plan.json').read_text())
    current = json.loads((run / 'artifacts/experiment-plan.json').read_text())
    assert old['fixed'] == current['fixed']
    assert old['prepare_sha256'] == current['prepare_sha256']
    assert old['evaluator_sha256'] == current['evaluator_sha256']
    native = json.loads((reference / 'native-check.json').read_text())
    assert native['status'] == 'PASS' and native['world'] == 64 and len(native['checks']) == 23
    assert all(c['finite'] and c['relative_rms_error_worst_rank'] <= c['bound']
               for c in native['checks'].values())
    proofs = {'native-check.json': sha(reference / 'native-check.json')}
    for depth in ('low', 'high'):
        log = reference / f'compile-{depth}.log'
        assert 'compile-only synthetic training step completed' in log.read_text()
        proofs[f'compile-{depth}.log'] = sha(log)
        for rank in range(64):
            path = reference / f'compile-{depth}-memory/rank{rank:02d}.jsonl'
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            assert rows[-1]['phase'] == 'optimizer-step/after' and rows[-1]['rank'] == rank
            proofs[str(path.relative_to(reference))] = sha(path)
    runtime = Path('/opt/aws/neuron/lib/libnrt.so.2.33.10.0')
    assert sha(runtime) == '3ae6d767352dd6270880c6164faeefe7f394d24b6dedce889d0184397b791dda'
    (out / 'native-check.json').write_bytes((reference / 'native-check.json').read_bytes())
    proof = {'status': 'PASS', 'reference_attempt': identity, 'source_sha256': sha(run / 'train.py'),
             'runtime_library_sha256': sha(runtime), 'proof_sha256': proofs,
             'scope': 'Reuse unchanged arithmetic validation; new capture preflight and fresh600s still required'}
    (out / 'validation-reuse.json').write_text(json.dumps(proof, indent=2) + '\n')
    print(json.dumps({'status': 'PASS', 'reference_attempt': identity, 'proof_files': len(proofs)}))


if __name__ == '__main__':
    main()
