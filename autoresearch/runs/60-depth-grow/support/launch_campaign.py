"""Register only run60 remotely and start its authorized, occupancy-guarded campaign."""
import json
from pathlib import Path

from remote import command

RUN=Path(__file__).resolve().parents[1]
REPO=RUN.parents[2]


def main():
    records=[json.loads(x) for x in (REPO/'autoresearch/runs.jsonl').read_text().splitlines()]
    record=next(r for r in records if r.get('id')=='60-depth-grow')
    payload=json.dumps(record,separators=(',',':'))
    script=f'''sudo -u ubuntu python3 - <<'PY'
from pathlib import Path
import fcntl,hashlib,json,subprocess
root=Path('/home/ubuntu/aws-neuron-trainium-frontier')
record=json.loads({payload!r})
run=root/'autoresearch/runs/60-depth-grow'
assert hashlib.sha256((run/'train.py').read_bytes()).hexdigest()==record['source_sha256']
assert hashlib.sha256((run/'inference.py').read_bytes()).hexdigest()==record['inference_sha256']
checks=json.loads((run/'artifacts/local-checks.json').read_text())
assert checks['source_sha256']==record['source_sha256']
assert checks['four_rank_cpu_cross_owner_master_and_state_copy']=='PASS'
with (root/'autoresearch/runs.jsonl').open('a+') as f:
 fcntl.flock(f,fcntl.LOCK_EX);f.seek(0)
 rows=[json.loads(x) for x in f.read().splitlines()]
 existing=[x for x in rows if x.get('id')=='60-depth-grow']
 if existing:assert existing[0]['source_sha256']==record['source_sha256']
 else:f.write(json.dumps(record,separators=(',',':'))+'\\n');f.flush()
subprocess.run(['python3','autoresearch/runner.py','graph'],cwd=root,check=True)
session='frontier-60-depth-grow'
if subprocess.run(['tmux','has-session','-t',session],capture_output=True).returncode==0:
 print('Existing campaign session retained')
else:
 subprocess.run(['tmux','new-session','-d','-s',session,'-c',str(root),
   'bash','-lc','bash autoresearch/runs/60-depth-grow/support/campaign.sh > /home/ubuntu/frontier-60-depth-grow-driver.log 2>&1'],check=True)
 print('Campaign started: waits for59 training+scorers and empty device, then claims with conflict window')
PY'''
    print(command(script),flush=True)


if __name__=='__main__':main()
