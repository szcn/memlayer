#!/usr/bin/env python3
"""A stand-in for ``llama-server --reranking`` in tests: same flags, same two endpoints.

The score of a document is the number of words it shares with the query (so tests can tell a
re-ordering from the order they gave). FAKE_RERANK_SLEEP (seconds) delays an answer,
FAKE_RERANK_BROKEN makes it malformed, FAKE_RERANK_NO_START exits at once,
FAKE_RERANK_START_SLEEP delays the start, FAKE_RERANK_DIE ends the process mid-answer.
"""

import json
import os
import re
import socketserver
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer


def words(t):
    return set(re.findall(r"\w+", t.lower()))


class LoopbackServer(HTTPServer):
    """HTTPServer without its reverse name lookup of the address (``getfqdn``): on some macOS
    Pythons that goes to mDNS and hangs, and the port is not listening until it returns."""

    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send(200 if self.path == "/health" else 404, {"status": "ok"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        req = json.loads(self.rfile.read(n))
        time.sleep(float(os.environ.get("FAKE_RERANK_SLEEP") or 0))
        if os.environ.get("FAKE_RERANK_DIE"):  # dies mid-answer: headers, then nothing
            self.send_response(200)
            self.send_header("Content-Length", "500")
            self.end_headers()
            self.wfile.write(b'{"results": [')
            self.wfile.flush()
            os._exit(9)
        if os.environ.get("FAKE_RERANK_BROKEN"):
            return self._send(200, {"results": [{"index": 0}]})
        q = words(req["query"])
        res = [
            {"index": i, "relevance_score": float(len(q & words(d)))}
            for i, d in enumerate(req["documents"])
        ]
        log = os.environ.get("FAKE_RERANK_LOG")
        if log:
            with open(log, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"n": len(req["documents"]), "argv": sys.argv[1:]}) + "\n")
        self._send(200, {"results": list(reversed(res))})  # any order: the index is what counts


if os.environ.get("FAKE_RERANK_NO_START"):
    sys.exit(3)
time.sleep(float(os.environ.get("FAKE_RERANK_START_SLEEP") or 0))  # a model that loads slowly
port = int(sys.argv[sys.argv.index("--port") + 1])
assert sys.argv[sys.argv.index("--host") + 1] == "127.0.0.1"
LoopbackServer(("127.0.0.1", port), H).serve_forever()
