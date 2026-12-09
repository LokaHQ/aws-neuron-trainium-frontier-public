"""Copy small attempt outputs from the server into the local run's out/ tree and write a verified evidence record.

Usage (repository root, valid aws-profile SSO):
    python3 autoresearch/runs/90-depth20-memroutes/support/export_evidence.py RUN_ID STAGE ATTEMPT FILE [FILE ...]
        [--record artifacts/<attempt>-evidence-YYYYMMDD.json]
Each server file /mnt/frontier-data/frontier-attempts/RUN_ID/STAGE/ATTEMPT/FILE is read through authenticated SSM
output as zlib + base64 in 20,000-character chunks (the SSM stdout limit is 24,000), written to
autoresearch/runs/RUN_ID/out/STAGE/ATTEMPT/FILE and accepted only if its size and SHA256 equal the server's.
Checkpoints are not copied (they stay on the server until a separate handoff).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import remote  # noqa: E402

REPO = Path(__file__).resolve().parents[4]
CHUNK = 20_000


def fetch(server: Path) -> tuple[bytes, int, str]:
    head = remote.command(f"stat -c %s '{server}'; sha256sum '{server}' | cut -d' ' -f1; python3 - <<'P'\n"
                          f"import base64, zlib\n"
                          f"b = base64.b64encode(zlib.compress(open('{server}', 'rb').read(), 9))\n"
                          f"print(len(b))\nP", 120).split()
    size, sha, encoded_len = int(head[0]), head[1], int(head[2])
    parts = []
    for start in range(0, encoded_len, CHUNK):
        parts.append(remote.command(f"python3 - <<'P'\nimport base64, zlib, sys\n"
                                    f"b = base64.b64encode(zlib.compress(open('{server}', 'rb').read(), 9))\n"
                                    f"sys.stdout.write(b[{start}:{start + CHUNK}].decode())\nP", 120).strip())
    data = zlib.decompress(base64.b64decode("".join(parts)))
    return data, size, sha


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_id")
    parser.add_argument("stage")
    parser.add_argument("attempt")
    parser.add_argument("files", nargs="+")
    parser.add_argument("--record", help="evidence record path relative to the run directory")
    args = parser.parse_args()
    server_dir = Path("/mnt/frontier-data/frontier-attempts") / args.run_id / args.stage / args.attempt
    local_dir = REPO / "autoresearch" / "runs" / args.run_id / "out" / args.stage / args.attempt
    local_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in args.files:
        data, size, sha = fetch(server_dir / name)
        ok = len(data) == size and hashlib.sha256(data).hexdigest() == sha
        if not ok:
            raise SystemExit(f"{name}: local {len(data)} bytes / {hashlib.sha256(data).hexdigest()} "
                             f"!= server {size} / {sha}")
        (local_dir / name).write_bytes(data)
        rel = (local_dir / name).relative_to(REPO).as_posix()
        rows.append({"path": rel, "verified": True, "bytes": size, "sha256": sha})
        print(f"{rel}: {size} bytes, sha256 {sha[:16]}... verified", flush=True)
    if args.record:
        record = {"transport": "Authenticated SSM output, zlib/base64 in 20,000-character chunks; exact file bytes "
                               "verified against server SHA256 and size",
                  "instance_id": remote.INSTANCE, "server_dir": str(server_dir), "files": rows}
        path = REPO / "autoresearch" / "runs" / args.run_id / args.record
        path.write_text(json.dumps(record, indent=1) + "\n")
        print(f"record: {path.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
