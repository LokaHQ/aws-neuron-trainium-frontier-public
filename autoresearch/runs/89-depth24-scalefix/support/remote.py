"""Authenticated SSM inspection/staging helper restricted to run 89 task operations."""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import subprocess
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RUN=Path(__file__).resolve().parents[1]
AWS=['aws','--profile','aws-profile','--region','us-east-2','ssm']
INSTANCE='i-REDACTED'


def command(script: str, timeout=60, check=True):
    """Execute an explicit script through SSM and preserve its complete result locally."""
    args=[*AWS,'send-command','--instance-ids',INSTANCE,'--document-name','AWS-RunShellScript',
          '--parameters',json.dumps({'commands':[script],'executionTimeout':[str(timeout)]}),
          '--comment','Authorized run 89 probes and run',
          '--query','Command.CommandId','--output','text']
    identity=subprocess.check_output(args,text=True).strip()
    deadline=time.monotonic()+timeout+90
    while time.monotonic()<deadline:
        p=subprocess.run([*AWS,'get-command-invocation','--command-id',identity,
                          '--instance-id',INSTANCE,'--output','json'],text=True,capture_output=True)
        if p.returncode:
            if 'InvocationDoesNotExist' not in p.stderr:raise RuntimeError(p.stderr)
        else:
            result=json.loads(p.stdout)
            if result['Status'] not in ('Pending','InProgress','Delayed'):
                path=RUN/'out'/'ssm'/f'ssm-{identity}.json'
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_text(json.dumps(result,indent=2)+'\n')
                if check and result['Status']!='Success':raise RuntimeError(json.dumps(result,indent=2))
                return result.get('StandardOutputContent','')
        time.sleep(2)
    raise TimeoutError(f'SSM did not finish: {identity}')


def stage():
    """Transfer only our canonical run; refuse unknown remote bytes and preserve snapshots."""
    buffer=io.BytesIO()
    paths=[p for p in RUN.rglob('*') if p.is_file() and 'out' not in p.relative_to(RUN).parts
           and '__pycache__' not in p.parts and not p.name.startswith('ssm-')]
    with tarfile.open(fileobj=buffer,mode='w:gz',compresslevel=6) as archive:
        for p in paths:archive.add(p,arcname=str(p.relative_to(RUN)),recursive=False)
    raw=buffer.getvalue();sha=hashlib.sha256(raw).hexdigest()
    encoded=base64.b64encode(raw).decode();parts=[encoded[i:i+14000] for i in range(0,len(encoded),14000)]
    destination=f'/mnt/frontier-data/frontier-tmp/89-depth24-scalefix/stage-{sha}'
    print(command(f"sudo -u ubuntu mkdir -p {destination}"),flush=True)
    def put_part(item):
        i,part=item
        script=f"sudo -u ubuntu python3 - <<'PY'\nfrom pathlib import Path\np=Path('{destination}/part-{i:03d}')\ndata={part!r}.encode()\nif p.exists():assert p.read_bytes()==data\nelse:p.write_bytes(data)\nPY"
        command(script)
    # Distinct immutable chunks are independent. Keep archive validation and
    # every checkout mutation sequential after all uploads have succeeded.
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(put_part,enumerate(parts)))
    script=f'''sudo -u ubuntu python3 - <<'PY'
from pathlib import Path
import base64,hashlib,io,tarfile,json
folder=Path('{destination}')
raw=base64.b64decode(b''.join(p.read_bytes() for p in sorted(folder.glob('part-*'))))
assert hashlib.sha256(raw).hexdigest()=='{sha}'
root=Path('/home/ubuntu/aws-neuron-trainium-frontier/autoresearch/runs/89-depth24-scalefix')
old_manifest=root/'artifacts/staged-files.json'
owned=json.loads(old_manifest.read_text()) if old_manifest.exists() else {{}}
with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as a:
 members=a.getmembers()
 # Validate every overwrite before writing any file. A later ownership conflict
 # must not leave partially staged source with an old ownership manifest.
 for m in members:
  assert m.isfile() and not Path(m.name).is_absolute() and '..' not in Path(m.name).parts
  data=a.extractfile(m).read();target=root/m.name
  if target.exists() and target.read_bytes()!=data:
   assert m.name in owned and hashlib.sha256(target.read_bytes()).hexdigest()==owned[m.name], f'Unknown remote change: {{target}}'
 for m in members:
  assert m.isfile() and not Path(m.name).is_absolute() and '..' not in Path(m.name).parts
  data=a.extractfile(m).read();target=root/m.name
  if target.exists() and target.read_bytes()!=data:
   assert m.name in owned and hashlib.sha256(target.read_bytes()).hexdigest()==owned[m.name], f'Unknown remote change: {{target}}'
   snapshot=folder/'previous'/m.name;snapshot.parent.mkdir(parents=True,exist_ok=True);snapshot.write_bytes(target.read_bytes())
  target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
  owned[m.name]=hashlib.sha256(data).hexdigest()
old_manifest.parent.mkdir(parents=True,exist_ok=True)
old_manifest.write_text(json.dumps(owned,indent=2)+'\\n')
print(json.dumps({{'files':len(owned),'archive_sha256':'{sha}','destination':str(root)}}))
PY'''
    print(command(script),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',action='store_true')
    parser.add_argument('--script',type=Path)
    parser.add_argument('--timeout',type=int,default=600)
    args=parser.parse_args()
    if args.stage:stage()
    elif args.script:print(command(args.script.read_text(),args.timeout))
    else:parser.error('Select --stage or --script')
