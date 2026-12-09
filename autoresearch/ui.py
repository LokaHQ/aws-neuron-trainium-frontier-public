"""Local research UI. Launch from the repository root with ``make research-ui``."""

from __future__ import annotations

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import shutil
import subprocess
import threading
from urllib.parse import unquote, urlparse
import webbrowser

import runner


DOCUMENTS = ("AGENTS.md", "README.md", "report-template.md")


def fingerprint(research: Path) -> tuple:
    """Watch ledger and run input metadata without reading large artifact contents."""
    paths = [research / "runs.jsonl", research / "graph" / "leaderboard.json"]
    paths.extend(path for path in (research / "runs").rglob("*")
                 if "__pycache__" not in path.parts and path.name not in {"metrics.json", "metrics.json.tmp"})
    return tuple((path.relative_to(research).as_posix(), path.stat().st_mtime_ns, path.stat().st_size)
                 for path in sorted(paths) if path.exists())


class ResearchServer(ThreadingHTTPServer):
    """Keep one validated graph snapshot while the ledger is edited."""

    daemon_threads = True

    def __init__(self, research: Path, dist: Path, port: int):
        self.research = research
        self.lock = threading.RLock()
        self.error = None
        self.data = runner.generate(research)
        self.stop = threading.Event()
        super().__init__(("127.0.0.1", port), partial(Handler, directory=str(dist)))
        self.worker = threading.Thread(target=self.watch, daemon=True)
        self.worker.start()

    def watch(self):
        previous = None
        while not self.stop.wait(1):
            try:
                current = fingerprint(self.research)
                if current != previous:
                    with self.lock:
                        data = runner.generate(self.research)
                        self.data, self.error = data, None
                    previous = current
            except (ValueError, OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
                # Retain the last valid snapshot during partial or invalid ledger edits.
                with self.lock:
                    self.error = f"Input validation failed; showing the last valid graph: {exc}"

    def server_close(self):
        self.stop.set()
        super().server_close()
        self.worker.join(timeout=3)


class Handler(SimpleHTTPRequestHandler):
    """Serve compiled UI and only graph-declared run files."""

    def log_message(self, format, *args):
        # Suppress routine polling; errors are surfaced in the UI and stderr.
        if str(args[1]) not in {"200", "304"}:
            super().log_message(format, *args)

    def allowed_host(self) -> bool:
        port = self.server.server_address[1]
        return self.headers.get("Host") in {f"localhost:{port}", f"127.0.0.1:{port}"}

    def json_response(self, value, status=200):
        encoded = json.dumps(value, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self):
        if not self.allowed_host():
            self.send_error(403, "Loopback Host required")
            return
        route = urlparse(self.path).path
        with self.server.lock:
            if route == "/api/graph":
                self.json_response({"graph": self.server.data, "error": self.server.error})
                return
            if route == "/api/layout":
                path = self.server.research / "graph" / "layout.json"
                try:
                    self.json_response(json.loads(path.read_text()) if path.exists() else {})
                except (OSError, ValueError) as exc:
                    self.json_response({"error": f"Cannot read layout: {exc}"}, 400)
                return
            if route.startswith("/api/documents/"):
                name = route[len("/api/documents/"):]
                if name not in DOCUMENTS:
                    self.send_error(404)
                    return
                document = (runner.RESEARCH / name).read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(document)))
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.wfile.write(document)
                return
            if route.startswith("/api/files/"):
                relative = unquote(route[len("/api/files/"):])
                permitted = {file for node in self.server.data["nodes"] for file in node["artifacts"]}
                try:
                    if relative not in permitted:
                        raise ValueError("File is not a graph artifact")
                    path = runner.safe_file(self.server.research, relative)
                except (ValueError, OSError) as exc:
                    self.send_error(404, str(exc))
                    return
                self.send_response(200)
                suffix = path.suffix.lower()
                image_types = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                               ".webp": "image/webp", ".gif": "image/gif", ".svg": "image/svg+xml"}
                inline = suffix in {".md", ".py", ".json", ".txt", ".log", ".csv"}
                content_type = image_types.get(suffix, "text/plain; charset=utf-8" if inline else "application/octet-stream")
                self.send_header("Content-Type", content_type)
                if suffix == ".svg":
                    # SVG figures remain inert even when opened directly in a tab.
                    self.send_header("Content-Security-Policy", "sandbox; default-src 'none'")
                if not inline and suffix not in image_types:
                    self.send_header("Content-Disposition", 'attachment; filename="artifact"')
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Content-Length", str(path.stat().st_size))
                self.end_headers()
                with path.open("rb") as stream:
                    shutil.copyfileobj(stream, self.wfile)
                return
        if route.startswith("/api/"):
            self.send_error(404)
        else:
            super().do_GET()

    def do_POST(self):
        port = self.server.server_address[1]
        if not self.allowed_host() or self.headers.get("Origin") not in {f"http://localhost:{port}", f"http://127.0.0.1:{port}"}:
            self.send_error(403, "Same-origin loopback request required")
            return
        if self.path != "/api/layout":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 1_000_000:
                raise ValueError("Invalid layout payload size")
            positions = json.loads(self.rfile.read(length))
            with self.server.lock:
                allowed = {node["id"] for node in self.server.data["nodes"]}
                if not isinstance(positions, dict) or positions.keys() - allowed:
                    raise ValueError("Layout must contain known node IDs")
                for position in positions.values():
                    if not isinstance(position, dict) or set(position) != {"x", "y"} or any(
                        isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
                        or abs(value) > 1_000_000 for value in position.values()
                    ):
                        raise ValueError("Layout requires finite x/y coordinates")
                runner.write_json(self.server.research / "graph" / "layout.json", positions)
            self.json_response({"saved": True})
        except (ValueError, OSError) as exc:
            self.json_response({"error": str(exc)}, 400)


def serve(args) -> None:
    """Prepare local frontend dependencies, build as needed and serve the ledger."""
    ui = runner.RESEARCH / "ui"
    dist = ui / "dist"
    if shutil.which("yarn"):
        command = ["yarn"]
    elif shutil.which("corepack"):
        command = ["corepack", "yarn"]
    else:
        raise ValueError("UI tooling missing: install Node 22.12+ and Corepack/Yarn, then run make research-ui")
    if not (ui / "node_modules").exists():
        print("Installing pinned UI dependencies in autoresearch/ui...", flush=True)
        try:
            subprocess.run([*command, "install", "--frozen-lockfile"], cwd=ui, check=True)
        except subprocess.CalledProcessError as exc:
            raise ValueError("UI dependency installation failed; fix the diagnostics above and retry make research-ui") from exc
    source_files = list((ui / "src").rglob("*")) + [ui / "package.json", ui / "yarn.lock", ui / "index.html", ui / "vite.config.ts", ui / "tsconfig.json"]
    if not (dist / "index.html").exists() or any(path.is_file() and path.stat().st_mtime > (dist / "index.html").stat().st_mtime for path in source_files):
        try:
            subprocess.run([*command, "build"], cwd=ui, check=True)
        except subprocess.CalledProcessError as exc:
            raise ValueError("UI build failed; fix the diagnostics above and retry") from exc
    with ResearchServer(runner.RESEARCH, dist, args.port) as server:
        url = f"http://localhost:{server.server_address[1]}"
        print(f"AutoResearch UI: {url}", flush=True)
        if not args.no_open:
            webbrowser.open(url)
        try:
            server.serve_forever(poll_interval=0.25)
        except KeyboardInterrupt:
            print("\nUI stopped; no training jobs were launched.")


def configure_parser(parser: argparse.ArgumentParser) -> None:
    """Add shared options for the direct UI entry point and runner subcommand."""
    parser.add_argument("--port", type=int, default=8765, help="Local port (default: 8765)")
    parser.add_argument("--no-open", action="store_true", help="Start without opening the browser")


def export_pages(dist: Path) -> None:
    """Add the committed research snapshot to a fresh Pages frontend build."""
    research = runner.RESEARCH
    if not (dist / "index.html").is_file():
        raise ValueError(f"Build the Pages frontend before exporting: {dist}")
    inputs = ("runs", "runs.jsonl", "graph/leaderboard.json", *DOCUMENTS)
    status = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *inputs], cwd=research, check=False)
    if status.returncode == 1:
        raise ValueError("Pages requires a clean checkout of the research archive")
    status.check_returncode()
    tracked = subprocess.run(["git", "ls-files", "-z", "--", *inputs], cwd=research, check=True, capture_output=True)
    files = set(tracked.stdout.decode().split("\0"))

    records = runner.read_records(research)
    runner.validate_layout(records, research)
    graph = runner.graph_data(records, research)
    metrics = {f"runs/{record['id']}/metrics.json": runner.metrics_snapshot(record) for record in records}
    artifacts = {path for node in graph["nodes"] for path in node["artifacts"]}
    required = (artifacts - metrics.keys()) | set(DOCUMENTS)
    if missing := required - files:
        raise ValueError(f"Pages cannot export untracked research files: {sorted(missing)}")

    api = dist / "api"
    api.mkdir()
    for path in sorted(artifacts - metrics.keys()):
        source = runner.safe_file(research, path)
        if source != research / path:
            raise ValueError(f"Pages cannot export a symlink: {path}")
        target = api / "files" / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    for path, snapshot in metrics.items():
        runner.write_json(api / "files" / path, snapshot)
    documents = api / "documents"
    documents.mkdir()
    for name in DOCUMENTS:
        source = research / name
        if source.is_symlink():
            raise ValueError(f"Pages cannot export a symlink: {name}")
        shutil.copyfile(source, documents / name)
    runner.write_json(api / "graph.json", {"graph": graph, "error": None})
    print(f"Exported {len(graph['nodes'])} runs and {len(artifacts)} run files to {dist}")


def main() -> None:
    """Start the local UI or export its static GitHub Pages data."""
    parser = argparse.ArgumentParser(description=__doc__)
    configure_parser(parser)
    parser.add_argument("--export-pages", type=Path, metavar="DIST", help="Add static data to the Pages build")
    args = parser.parse_args()
    try:
        if args.export_pages:
            export_pages(args.export_pages)
        else:
            serve(args)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"autoresearch UI: {exc}\n")


if __name__ == "__main__":
    main()
