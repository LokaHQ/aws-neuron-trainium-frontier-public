"""Check resume HTTP behavior against disposable local files."""

import tempfile
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from handoff_range_server import ChunkHandler

with tempfile.TemporaryDirectory() as temporary:
    root = Path(temporary)
    (root / 'chunk').write_bytes(b'abcdefghij')
    ChunkHandler.root = root
    ChunkHandler.allowed = {'chunk'}
    server = ThreadingHTTPServer(('127.0.0.1', 0), ChunkHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f'http://127.0.0.1:{server.server_port}/chunk'
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            assert response.status == 200 and response.read() == b'abcdefghij'
        for offset in (0, 3, 9):
            request = urllib.request.Request(url, headers={'Range': f'bytes={offset}-'})
            with urllib.request.urlopen(request, timeout=5) as response:
                assert response.status == 206
                assert response.headers['Content-Range'] == f'bytes {offset}-9/10'
                assert response.read() == b'abcdefghij'[offset:]
        for path, header, expected in (('/chunk', 'bytes=10-', 416), ('/chunk', 'bytes=1-2', 416), ('/../chunk', '', 404)):
            request = urllib.request.Request(url.rsplit('/', 1)[0] + path, headers={'Range': header} if header else {})
            try:
                urllib.request.urlopen(request, timeout=5)
            except urllib.error.HTTPError as error:
                assert error.code == expected
            else:
                raise AssertionError('Invalid request unexpectedly succeeded')
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
print('PASS: complete/ranged bytes, content-range, invalid offsets and unlisted paths')
