"""Wait for the reserved slot after run 59; never preempt or overlap device jobs."""
import json
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path('/home/ubuntu/aws-neuron-trainium-frontier')


def active_jobs():
    """Inspect actual process argv, excluding stale tmux server command strings."""
    jobs=[]
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            args=[s.decode(errors='replace') for s in (proc/'cmdline').read_bytes().split(b'\0') if s]
        except (OSError,PermissionError):continue
        if not args or not ('python' in Path(args[0]).name or Path(args[0]).name=='torchrun'):
            continue
        if any(Path(a).name in ('train.py','check_native.py','torchrun') for a in args[1:]) or 'core_eval.score' in args or ('prepare.py' in args and 'eval-public' in args):
            jobs.append({'pid':proc.name,'argv':args[:8]})
    return jobs


def main():
    status=ROOT/'autoresearch/runs/59-hostmem-ema05/out/full/full-14400-01/status.json'
    coordination=Path('/tmp/frontier-collaborator-coordination.txt')
    marker='the user priority reservation 60-depth-grow'
    if marker not in coordination.read_text():raise RuntimeError('Priority reservation is missing')
    printed=False
    while True:
        ready=status.is_file() and json.loads(status.read_text()).get('phase')=='complete'
        jobs=active_jobs()
        if ready and not jobs:break
        if not printed:
            print(json.dumps({'waiting_for':'run59 training and both scorers','active_jobs':len(jobs)}),flush=True)
            printed=True
        if datetime.now(timezone.utc)>=datetime(2026,10,16,6,tzinfo=timezone.utc):
            raise TimeoutError('Insufficient remaining reservation time for a four-hour run and handoff')
        time.sleep(15)
    now=datetime.now(timezone.utc).isoformat()
    notice=f'\n=== {now} Codex (the user session): CLAIM 60-depth-grow reserved slot for native validation and 600s probes; fresh14400s only if recorded gates pass. User order October15. Run59 status complete and no device jobs. Two-minute conflict window begins now. ===\n'
    with coordination.open('a') as f:
        f.write(notice)
    time.sleep(120)
    if active_jobs():raise RuntimeError('Device became occupied in claim window; no job launched')
    tail=coordination.read_text().split(notice,1)[-1]
    if any(word in tail.upper() for word in ('CONFLICT','OBJECT','HOLD 60','CANCEL 60')):
        raise RuntimeError('Coordination conflict posted during claim window')
    print('RESERVED_SLOT_READY',flush=True)


if __name__=='__main__':main()
