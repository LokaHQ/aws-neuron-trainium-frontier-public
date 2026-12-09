"""Download and verify the pinned Round 2 CORE evaluation bundle."""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import urllib.request
import zipfile
from pathlib import Path


DEFAULT_URL = os.environ.get("NEURON_COMPETITION_R2_CORE_BUNDLE_URL", "")
DEFAULT_SHA256 = os.environ.get("NEURON_COMPETITION_R2_CORE_BUNDLE_SHA256", "")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def install_bundle(destination: Path, *, url: str = DEFAULT_URL, expected_sha256: str = DEFAULT_SHA256) -> Path:
    if not url:
        raise RuntimeError("CORE bundle URL is not configured")
    if not expected_sha256:
        raise RuntimeError("CORE bundle SHA256 is not configured")

    destination = destination.resolve()
    archive = destination.with_suffix(".zip")
    archive.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, archive)

    actual = sha256_file(archive)
    if actual != expected_sha256:
        archive.unlink(missing_ok=True)
        raise RuntimeError(f"CORE bundle SHA256 mismatch: expected {expected_sha256}, got {actual}")

    tmp = destination.with_name(destination.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    with zipfile.ZipFile(archive) as bundle_zip:
        bundle_zip.extractall(tmp)

    extracted = tmp / "eval_bundle"
    source = extracted if extracted.is_dir() else tmp
    if destination.exists():
        shutil.rmtree(destination)
    source.rename(destination)
    if tmp.exists():
        shutil.rmtree(tmp)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description="Install the pinned Round 2 CORE bundle")
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--sha256", default=DEFAULT_SHA256)
    args = parser.parse_args()
    installed = install_bundle(args.destination, url=args.url, expected_sha256=args.sha256)
    print(installed)


if __name__ == "__main__":
    main()
