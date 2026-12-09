"""Export terminal run 148 evidence; retain the checkpoint on the server by user order.

The manifest/chunks use the existing receive_via_ssm.py / receive_control.py
format. Run from the server checkout; no device work or training is launched.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import tarfile


def main():
    """Hash the retained checkpoint and export its source, logs and score records."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    repo = args.repo.resolve()
    sys.path.insert(0, str(repo / "autoresearch/runs/00-baseline/support"))
    from export_control import sha256

    run_id, attempt = "148-best-147", "full-14400-best-a-full-01"
    run = repo / "autoresearch/runs" / run_id
    out = run / "out/full" / attempt
    status = json.loads((out / "status.json").read_text())
    assert status["exit_code"] == 0 and status["phase"] == "complete", status
    core = json.loads((out / "core.json").read_text())
    assert len(core["centered_results"]) == 22 and core["eval_seconds"] < 3600
    checkpoint = out / "final.pt"
    checksum = {"path": str(checkpoint.relative_to(repo)), "bytes": checkpoint.stat().st_size,
                "sha256": sha256(checkpoint), "local_copy": False,
                "reason": "Prior user order keeps checkpoints server-only; local free space below checkpoint size."}
    checksum_path = out / "submission-checkpoint-sha256.json"
    if checksum_path.exists():
        assert json.loads(checksum_path.read_text()) == checksum
    else:
        checksum_path.write_text(json.dumps(checksum, indent=2) + "\n")
    paths = [run / name for name in ("train.py", "inference.py", "report.md")]
    paths += [p for p in (run / "support").rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    paths += [p for p in out.rglob("*") if p.is_file() and not
              {"runtime-deps", "__pycache__", "tmpdir-logs"}.intersection(p.relative_to(out).parts)
              and p.suffix not in {".pt", ".pyc", ".neff", ".ntff"}]
    paths += [repo / "autoresearch/runs.jsonl", repo / "autoresearch/core-bundle.json"]
    paths = sorted(set(paths))
    files = [{"path": str(p.relative_to(repo)), "bytes": p.stat().st_size, "sha256": sha256(p)} for p in paths]
    args.destination.mkdir(parents=True, exist_ok=False)
    archive = args.destination / f"{attempt}.tar.gz"
    with tarfile.open(archive, "w:gz", compresslevel=1, dereference=True) as bundle:
        for path in paths:
            bundle.add(path, arcname=str(path.relative_to(repo)), recursive=False)
    chunks = []
    size = (archive.stat().st_size + 7) // 8
    with archive.open("rb") as stream:
        for index in range(8):
            part = args.destination / f"{archive.name}.part-{index:02d}"
            part.write_bytes(stream.read(size))
            chunks.append({"name": part.name, "bytes": part.stat().st_size, "sha256": sha256(part)})
    manifest = {"run_id": run_id, "attempt_id": attempt, "stage": "full",
                "instance_id": "i-REDACTED", "server_checkout": str(repo),
                "server_commit": subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip(),
                "exported_at_utc": datetime.now(timezone.utc).isoformat(), "status": status,
                "checkpoint_retained_on_server": checksum, "files": files, "chunks": chunks,
                "archive": {"name": archive.name, "bytes": archive.stat().st_size, "sha256": sha256(archive)}}
    (args.destination / f"{attempt}-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"files": len(files), "archive": manifest["archive"], "checkpoint": checksum}))


if __name__ == "__main__":
    main()
