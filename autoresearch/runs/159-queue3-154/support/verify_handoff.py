"""Verify the November 5 results-only server inventory against local files."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path


def main() -> None:
    """Check the compressed manifest and every retained source/evidence file."""
    run = Path(__file__).resolve().parents[1]
    repo = run.parents[2]
    package = json.loads((run / "artifacts/server-inventory-package-20261105.json").read_text())
    blocks = []
    for part in package["parts"]:
        data = (run / "artifacts" / part["name"]).read_bytes()
        assert len(data) == part["bytes"], part["name"]
        assert hashlib.sha256(data).hexdigest() == part["sha256"], part["name"]
        blocks.append(data)
    compressed = b"".join(blocks)
    assert hashlib.sha256(compressed).hexdigest() == package["gzip_sha256"]
    raw = gzip.decompress(compressed)
    assert hashlib.sha256(raw).hexdigest() == package["json_sha256"]
    inventory = json.loads(raw)
    assert not inventory["unresolved"]
    total = 0
    for row in inventory["files"]:
        relative = Path(row["local_path"])
        assert not relative.is_absolute() and ".." not in relative.parts, relative
        path = repo / relative
        assert path.stat().st_size == row["bytes"], path
        with path.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == row["sha256"], path
        total += row["bytes"]
    assert total == package["verified_bytes"]
    assert len(inventory["files"]) == package["verified_files"]
    print(f"Verified {len(inventory['files'])} server files / {total} bytes; checkpoints excluded")


if __name__ == "__main__":
    main()
