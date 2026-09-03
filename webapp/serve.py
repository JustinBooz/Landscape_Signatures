"""Tiny static-file server for the landscape-signatures webapp.

Usage:
    conda activate baukultur_vpr
    python webapp/serve.py [--port 8765]

Open http://localhost:8765/ in a browser.
"""

from __future__ import annotations

import argparse
import http.server
import os
import socketserver
from pathlib import Path


HERE = Path(__file__).resolve().parent


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(HERE), **kwargs)

    def end_headers(self):
        # No cache so devs see changes immediately
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, fmt, *args):  # quieter logs
        print(f"[serve] {self.address_string()} - {fmt % args}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--bind", default="127.0.0.1")
    args = ap.parse_args()

    os.chdir(HERE)

    class Server(socketserver.ThreadingMixIn, socketserver.TCPServer):
        # Browsers open several keep-alive connections; a single-threaded server
        # serializes them and the page stalls. Thread per connection.
        daemon_threads = True
        allow_reuse_address = True

    with Server((args.bind, args.port), Handler) as httpd:
        print(f"Serving {HERE} at http://{args.bind}:{args.port}/")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped.")


if __name__ == "__main__":
    main()
