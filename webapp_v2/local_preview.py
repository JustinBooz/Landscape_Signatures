"""Loopback-only preview of the packaged v2 site with the local candidate API.

This is a development server. It never changes the published website.
"""
from __future__ import annotations

import argparse
import json
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STAGE = ROOT / "v2_data/cloudflare_main_v2_20261008"


def handler(stage: Path, upstream: str):
    class PreviewHandler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(stage), **kwargs)

        def _proxy(self, method: str):
            path = self.path.split("?", 1)[0]
            if method == "POST" and path != "/api/uploads":
                return self.send_error(405, "Only photograph upload is accepted")
            if method == "GET" and not path.startswith(("/api/", "/photos/", "/seed-photos/", "/uploads/")):
                return super().do_GET()
            size = int(self.headers.get("Content-Length", "0")) if method == "POST" else 0
            # Multipart framing adds a small amount beyond the 24 MiB file cap.
            if size < 0 or size > 25 * 1024 * 1024:
                return self.send_error(413, "Photograph exceeds the 24 MiB file limit")
            body = self.rfile.read(size) if size else None
            request = Request(
                upstream + self.path,
                data=body,
                method=method,
                headers={"Content-Type": self.headers.get("Content-Type", "application/octet-stream")},
            )
            try:
                response = urlopen(request, timeout=120)
            except HTTPError as error:
                response = error
            except (URLError, TimeoutError, ConnectionError) as error:
                payload = json.dumps({"error": f"Local candidate service unavailable: {error}"}).encode()
                self.send_response(503)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(payload)
                return
            with response:
                payload = response.read()
                self.send_response(response.status)
                self.send_header("Content-Type", response.headers.get("Content-Type", "application/octet-stream"))
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(payload)

        def do_GET(self):
            self._proxy("GET")

        def do_POST(self):
            self._proxy("POST")

    return PreviewHandler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8768)
    parser.add_argument("--stage", type=Path, default=DEFAULT_STAGE)
    parser.add_argument("--upstream", default="http://127.0.0.1:8771")
    args = parser.parse_args()
    if not (args.stage / "index.html").is_file():
        parser.error(f"Packaged v2 site is missing: {args.stage}")
    if not args.upstream.startswith("http://127.0.0.1:"):
        parser.error("The candidate service must remain on loopback")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler(args.stage, args.upstream))
    server.daemon_threads = True
    print(f"Local v2 preview: http://127.0.0.1:{args.port}/#/landscape-index", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
