"""Serve immutable handoff chunks with byte-range resume on loopback only."""

import argparse
import re
import shutil
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit


class ChunkHandler(BaseHTTPRequestHandler):
    """Expose only the selected manifest and its eight immutable chunks."""

    root: Path
    allowed: set[str]

    def do_GET(self):
        name = urlsplit(self.path).path.removeprefix('/')
        if name not in self.allowed:
            self.send_error(404)
            return
        path = self.root / name
        size = path.stat().st_size
        header = self.headers.get('Range')
        match = re.fullmatch(r'bytes=(\d+)-', header or '')
        if header and (not match or int(match[1]) >= size):
            self.send_error(416)
            return
        start = int(match[1]) if match else 0
        self.send_response(206 if match else 200)
        self.send_header('Content-Length', str(size - start))
        self.send_header('Accept-Ranges', 'bytes')
        if match:
            self.send_header('Content-Range', f'bytes {start}-{size - 1}/{size}')
        self.end_headers()
        try:
            with path.open('rb') as source:
                source.seek(start)
                shutil.copyfileobj(source, self.wfile, length=1024 * 1024)
        except (BrokenPipeError, ConnectionResetError):
            # A disconnected client retries from its durable local byte offset.
            return


if __name__ == '__main__':
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--port', type=int, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.root / args.manifest).read_text())
    ChunkHandler.root = args.root
    ChunkHandler.allowed = {args.manifest, *(item['name'] for item in manifest['chunks'])}
    ThreadingHTTPServer(('127.0.0.1', args.port), ChunkHandler).serve_forever()
