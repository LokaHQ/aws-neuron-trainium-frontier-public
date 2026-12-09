"""Serve this attempt's upload/export files on server loopback through SSM."""

import argparse
import os
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class TransferHandler(SimpleHTTPRequestHandler):
    """Accept one bounded checkout archive and serve the attempt export folder."""

    def do_PUT(self):
        """Receive the checkout archive without replacing an existing upload."""
        if self.path != "/checkout.tar":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        if not 0 < length <= 256 * 1024 * 1024:
            self.send_error(413)
            return
        destination = Path(self.directory) / "checkout.tar"
        try:
            with destination.open("xb") as stream:
                remaining = length
                while remaining:
                    data = self.rfile.read(min(1024 * 1024, remaining))
                    if not data:
                        raise ConnectionError("Upload ended before Content-Length")
                    stream.write(data)
                    remaining -= len(data)
                stream.flush()
                os.fsync(stream.fileno())
        except FileExistsError:
            self.send_error(409)
            return
        self.send_response(201)
        self.end_headers()
        self.wfile.write(b"Stored checkout.tar\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--port", type=int, default=6006)
    args = parser.parse_args()
    handler = partial(TransferHandler, directory=str(args.directory.resolve()))
    ThreadingHTTPServer(("127.0.0.1", args.port), handler).serve_forever()
