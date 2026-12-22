"""Private read-only smoke check through the gateway to a loopback analysis service."""
from __future__ import annotations

import argparse
import http.client
import json
import secrets
import threading

from gateway import Gateway

TEST_JWT = "local-smoke-access-jwt"


class LocalSmokeVerifier:
    """Test-only verifier; this script never contacts Cloudflare Access."""

    def verify(self, token: str) -> str | None:
        return "smoke@usi.ch" if token == TEST_JWT else None


def request(port: int, path: str, secret: str | None = None, jwt: str | None = None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    headers = {"X-Landscape-Origin-Key": secret} if secret else {}
    if jwt is not None:
        headers["X-Landscape-Access-Jwt"] = jwt
    try:
        connection.request("GET", path, headers=headers)
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream-port", type=int, default=8771)
    args = p.parse_args()
    secret = secrets.token_urlsafe(48)
    gateway = Gateway(("127.0.0.1", 0), args.upstream_port, secret,
                      access_verifier=LocalSmokeVerifier())
    thread = threading.Thread(target=gateway.serve_forever, daemon=True)
    thread.start()
    try:
        no_key, _ = request(gateway.server_port, "/api/summary")
        no_jwt, _ = request(gateway.server_port, "/api/summary", secret)
        bad_jwt, _ = request(gateway.server_port, "/api/summary", secret, "invalid-jwt")
        allowed, raw = request(gateway.server_port, "/api/summary", secret, TEST_JWT)
        private, _ = request(gateway.server_port, "/api/predictor/status", secret, TEST_JWT)
        if (no_key, no_jwt, bad_jwt, allowed, private) != (403, 403, 403, 200, 404):
            raise RuntimeError(f"Unexpected gateway statuses: {no_key}, {no_jwt}, {bad_jwt}, {allowed}, {private}")
        summary = json.loads(raw)
        if not summary.get("capabilities", {}).get("uploads"):
            raise RuntimeError("The loopback analysis service has no upload capability")
        print(json.dumps({"gateway": "pass", "upstream": "loopback", "summary_model": summary.get("model"),
                          "no_origin_key": no_key, "no_access_jwt": no_jwt,
                          "invalid_access_jwt": bad_jwt, "authenticated": allowed,
                          "private_path": private}))
    finally:
        gateway.shutdown()
        gateway.server_close()


if __name__ == "__main__":
    main()
