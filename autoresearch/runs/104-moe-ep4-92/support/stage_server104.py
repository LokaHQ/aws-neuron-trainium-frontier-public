"""Stage only run104's source/support/evidence through authenticated SSM.

No device work, package installation, server ledger rewrite or unrelated transfer
is performed. Existing versions are preserved and unknown server bytes abort.
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import inspect
import json
from pathlib import Path
import re
import shlex
import subprocess
import tarfile
import time

RUN = Path(__file__).resolve().parents[1]
REMOTE = "/home/ubuntu/aws-neuron-trainium-frontier/autoresearch/runs/104-moe-ep4-92"
OWNER = "the user-Codex-104-moe-ep4-92"
AWS = ["aws", "--profile", "aws-profile", "--region", "us-east-2", "ssm"]
INSTANCE = "i-REDACTED"


def validate_incoming_targets(root: Path, previous: dict | None, incoming: list[dict]) -> None:
    """Refuse unknown existing bytes before extracting any incoming member."""
    known = {entry["path"] for entry in previous["files"]} if previous else set()
    mutable = {"artifacts/staging-manifest.json", "artifacts/device-window.json"}
    for entry in [*(previous["files"] if previous else []), *incoming]:
        relative = Path(entry["path"])
        if relative.is_absolute() or ".." in relative.parts or relative == Path("."):
            raise RuntimeError(f"Unsafe staging path: {relative}")
        # Never follow a pre-existing alias into evidence or another checkout.
        if any((root / part).is_symlink() for part in [relative, *relative.parents]):
            raise RuntimeError(f"Staging target contains a symlink: {relative}")
    for entry in incoming:
        target = root / entry["path"]
        if not target.exists() or entry["path"] in known or entry["path"] in mutable:
            continue
        if (not target.is_file() or target.stat().st_size != entry["bytes"]
                or hashlib.sha256(target.read_bytes()).hexdigest() != entry["sha256"]):
            raise RuntimeError(f"Unknown existing staging target: {entry['path']}")


def invoke(source: str) -> dict:
    command = "sudo -u ubuntu /usr/bin/python3 -c " + shlex.quote(source)
    result = subprocess.run([*AWS, "send-command", "--instance-ids", INSTANCE,
                             "--document-name", "AWS-RunShellScript", "--parameters",
                             json.dumps({"commands": [command]}), "--query", "Command.CommandId", "--output", "text"],
                            capture_output=True, text=True, check=True)
    command_id = result.stdout.strip()
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        result = subprocess.run([*AWS, "get-command-invocation", "--command-id", command_id,
                                 "--instance-id", INSTANCE, "--output", "json"],
                                capture_output=True, text=True)
        if result.returncode:
            if "InvocationDoesNotExist" in result.stderr:
                time.sleep(0.5)
                continue
            raise RuntimeError(result.stderr)
        receipt = json.loads(result.stdout)
        if receipt["Status"] not in ("Pending", "InProgress", "Delayed"):
            if receipt["Status"] != "Success":
                raise RuntimeError(f"SSM {command_id}: {receipt['StandardErrorContent']}")
            return receipt
        time.sleep(0.5)
    raise TimeoutError(f"SSM staging command timed out: {command_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("identity", help="Fresh stage-YYYYMMDD-NN identity")
    args = parser.parse_args()
    if not re.fullmatch(r"stage-\d{8}-\d{2}", args.identity):
        parser.error("Invalid staging identity")
    receipt_path = RUN / "artifacts" / f"{args.identity}-receipt.json"
    if receipt_path.exists():
        raise FileExistsError("Preserve prior transfer receipt")
    paths = [p for p in RUN.rglob("*") if p.is_file() and "out" not in p.relative_to(RUN).parts
             and "__pycache__" not in p.parts and p.suffix != ".pyc"
             and p.name not in ("staging-manifest.json", "controller.lock", "device-window.json")]
    manifest = {"run_id": RUN.name, "owner": OWNER, "stage_identity": args.identity,
                "files": [{"path": str(p.relative_to(RUN)), "bytes": p.stat().st_size,
                           "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(paths)]}
    manifest_path = RUN / "artifacts/staging-manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as bundle:
        # Window state is mutable coordination evidence, checked separately by
        # the controller rather than pinned as an immutable source dependency.
        for path in sorted([*paths, manifest_path, RUN / "artifacts/device-window.json"]):
            bundle.add(path, arcname=str(path.relative_to(RUN)), recursive=False)
    payload = archive.getvalue()
    chunks = [payload[i:i + 20_000] for i in range(0, len(payload), 20_000)]
    initial = invoke(f"""from pathlib import Path
import json
r=Path({REMOTE!r});owner=r/'artifacts/staging-owner.json'
if r.exists():
 assert owner.is_file() and json.loads(owner.read_text())['owner']=={OWNER!r}, 'Unknown server run104; preserve it'
else:
 r.mkdir();(r/'artifacts').mkdir();(r/'support').mkdir()
 owner.write_text(json.dumps({{'owner':{OWNER!r}}})+'\\n')
p=r/'artifacts'/{('.'+args.identity)!r};p.mkdir()
print('owned canonical run104 transfer ready')
""")

    def upload(item):
        index, data = item
        return invoke(f"""from pathlib import Path
import base64
p=Path({REMOTE!r})/'artifacts'/{('.'+args.identity)!r}/{('part-'+str(index))!r}
with p.open('xb') as f:f.write(base64.b64decode({base64.b64encode(data).decode()!r}))
print('chunk {index} received')
""")

    with ThreadPoolExecutor(max_workers=4) as pool:
        uploads = list(pool.map(upload, enumerate(chunks)))
    final = invoke(f"""from pathlib import Path
import hashlib,io,json,tarfile,shutil
r=Path({REMOTE!r});incoming=r/'artifacts'/{('.'+args.identity)!r}
b=b''.join((incoming/('part-'+str(i))).read_bytes() for i in range({len(chunks)}))
assert hashlib.sha256(b).hexdigest()=={hashlib.sha256(payload).hexdigest()!r}, 'Archive hash mismatch'
old=r/'artifacts/staging-manifest.json';before=json.loads(old.read_text()) if old.exists() else None
{inspect.getsource(validate_incoming_targets)}
with tarfile.open(fileobj=io.BytesIO(b),mode='r:gz') as t:
 entries=[]
 for member in t.getmembers():
  p=Path(member.name);assert not p.is_absolute() and '..' not in p.parts and member.isfile(), 'Unsafe transfer member'
  entries.append({{'path':member.name,'bytes':member.size,'sha256':hashlib.sha256(t.extractfile(member).read()).hexdigest()}})
 validate_incoming_targets(r,before,entries)
if before:
 for row in before['files']:
  p=r/row['path'];assert p.stat().st_size==row['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256'], 'Unknown changed server source: '+str(p)
 preserve=incoming/'previous-source';preserve.mkdir()
 for row in before['files']:
  p=r/row['path'];q=preserve/row['path'];q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
with tarfile.open(fileobj=io.BytesIO(b),mode='r:gz') as t:
 for member in t.getmembers():
  p=Path(member.name);assert not p.is_absolute() and '..' not in p.parts and member.isfile(), 'Unsafe transfer member'
 t.extractall(r,filter='data')
m=json.loads((r/'artifacts/staging-manifest.json').read_text())
for row in m['files']:
 p=r/row['path'];assert p.stat().st_size==row['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256'], 'Staged hash mismatch: '+str(p)
print(json.dumps({{'status':'passed','files':len(m['files']),'archive_sha256':hashlib.sha256(b).hexdigest(),'source_sha256':hashlib.sha256((r/'train.py').read_bytes()).hexdigest(),'server_root':str(r)}}))
""")
    receipt = {"status": "passed", "stage_identity": args.identity, "instance_id": INSTANCE,
               "server_root": REMOTE, "files": manifest["files"], "initial": initial,
               "chunk_command_ids": [r["CommandId"] for r in uploads], "final": final}
    with receipt_path.open("x") as handle:
        json.dump(receipt, handle, indent=2)
        handle.write("\n")
    print(final["StandardOutputContent"])


if __name__ == "__main__":
    main()
