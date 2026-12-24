"""Loopback fake server for generation tests. Routes map (method, path) to (status, body) or a callable."""

import contextlib
import http.server
from urllib.parse import urlsplit


class _Handler(http.server.BaseHTTPRequestHandler):
    def _serve(self):
        size = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(size) if size else b""
        self.server.seen.append((self.command, self.path, body))
        route = self.server.routes.get((self.command, urlsplit(self.path).path), (404, b""))
        status, data = route(body) if callable(route) else route
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        with contextlib.suppress(BrokenPipeError):
            self.wfile.write(data)

    do_GET = do_POST = _serve

    def log_message(self, *args):
        pass


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), _Handler)
        self.routes = {}
        self.seen = []


def ok(obj) -> tuple[int, bytes]:
    import json

    return 200, json.dumps(obj).encode()
