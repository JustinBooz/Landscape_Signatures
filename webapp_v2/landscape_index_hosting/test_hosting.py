"""Gateway contract checks with a fake loopback analysis service."""
from __future__ import annotations

import http.client
import base64
import hashlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from tempfile import TemporaryDirectory
from pathlib import Path

from gateway import AccessVerifier, Gateway, SHA256_DIGEST_INFO, client_key, route_allowed
from public_cache import provision, expired_uploads

SECRET = "s" * 40
AUD = "a" * 64
ISSUER = "https://example.cloudflareaccess.com"
# Public, disposable RSA test key; never used for a live Access application.
TEST_RSA_N = int(
    "a791938a03f0786a2eea9715e4f230959d7acda23091097f503e8def1672d177a701350842e4c36f"
    "f9598684566e4314e3a038c3a818a0bf2f8ae440633735a1b497036dc1fb8063f830a9b6fb5fbe78c"
    "e8207ade098997e8f6fe151d6522a728afac2ba1b95a3d77dfb3b006bce3a9afdcb2816355d66d9e99"
    "4b39df93d4fd176b9b6c1cf63daf7a2b692b911fbc694e75ca4bd11ea1b5e0af7a4757ab2180ce1a27e"
    "47f49409a4e6b28a51298d2223454aae1521bb6dee655ef637e102d30eac50c4dd8156a5aee455fcf361"
    "beef5b32f601810fb2055640b22f0de6b1c7e39f298e5782759a3dde2554c0bbd46bf7eea8766e2426f"
    "acfd5f04169f61ec6b5", 16)
TEST_RSA_D = int(
    "182937de431225b29dc02a77b832a989b112b75aa6e90ab7063176d29de8814660d89e366a3ac4e93cc"
    "949498492d26e4d21d97d709bd875a89bbcac8201c06467ff0c3a03a9c949e0cbd774b04b0e5229e87a"
    "c5f9e7d6ddf63d99fdec4a9d9f3565d1b4f6ec3d1b01a9bb48a4c2b0158ff97e76b14c1ddbd6bf9fa46"
    "bff08a67dc353f8534c7d8745b1cd76781d48aa923f4aefd0c1e88b6e65d37ee43fd9ad4ff2a8c07775"
    "6a91adf8b2b2946c90cbb24648eb5b3ac89825bcf3767a365d94af7de6335c09b60d5f93ba51777c1662"
    "d2d9bcc1c349284755294202cf669e7a6dc5d5a37e76fb583818c3a1871ec89579a0b7d8b3dc373600e"
    "245a9ef1a47c3", 16)


def encode64(raw):
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def access_token(**claims):
    now = int(time.time())
    payload = {"aud": [AUD], "email": "student@usi.ch", "iss": ISSUER,
               "type": "app", "iat": now - 30, "nbf": now - 30, "exp": now + 3600}
    payload.update(claims)
    head = encode64(json.dumps({"alg": "RS256", "typ": "JWT", "kid": "test-key"}).encode())
    body = encode64(json.dumps(payload).encode())
    signed = (head + "." + body).encode()
    digest = hashlib.sha256(signed).digest()
    width = (TEST_RSA_N.bit_length() + 7) // 8
    encoded = b"\x00\x01" + b"\xff" * (width - len(SHA256_DIGEST_INFO) - len(digest) - 3)
    encoded += b"\x00" + SHA256_DIGEST_INFO + digest
    signature = pow(int.from_bytes(encoded, "big"), TEST_RSA_D, TEST_RSA_N).to_bytes(width, "big")
    return head + "." + body + "." + encode64(signature)


def make_verifier(*, owner_emails=""):
    jwks = {"keys": [{"kid": "test-key", "kty": "RSA", "alg": "RS256", "use": "sig",
                      "n": encode64(TEST_RSA_N.to_bytes(256, "big")), "e": "AQAB"}]}
    return AccessVerifier(ISSUER, AUD, owner_emails=owner_emails, fetch_jwks=lambda: jwks)


def test_access_jwt_signature_audience_time_and_email():
    verifier = make_verifier()
    assert verifier.verify(access_token()) == "student@usi.ch"
    assert verifier.verify(access_token(email="a@ethz.ch")) == "a@ethz.ch"
    assert verifier.verify(access_token(email="outsider@example.org")) is None
    assert verifier.verify(access_token(email="a@sub.usi.ch")) is None
    assert verifier.verify(access_token(email="owner@example.org")) is None
    assert make_verifier(owner_emails="owner@example.org").verify(access_token(email="owner@example.org")) == "owner@example.org"
    assert verifier.verify(access_token(email="faculty@usi.ch", aud=["b" * 64])) is None
    assert verifier.verify(access_token(iss="https://other.cloudflareaccess.com")) is None
    assert verifier.verify(access_token(exp=int(time.time()) - 1)) is None
    assert verifier.verify(access_token(type="org")) is None
    assert verifier.verify(access_token(email=None)) is None
    assert verifier.verify(access_token(nbf=None)) == "student@usi.ch"
    valid = access_token()
    assert verifier.verify(valid[:-2] + "aa") is None
    assert verifier.verify(".") is None


class FakeAnalysis(BaseHTTPRequestHandler):
    calls = []

    def log_message(self, *_args):
        pass

    def answer(self, status=200):
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length else b""
        self.calls.append((self.command, self.path, self.headers.get("Host"), self.headers.get("Origin"), body))
        raw = json.dumps({"ok": True, "bytes": len(body), "id": hashlib.sha256(body).hexdigest()[:32]}).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        self.answer()

    def do_POST(self):
        self.answer(503 if self.path == '/api/uploads?failure=1' else 202)


def test_route_contract():
    assert route_allowed("POST", "/api/uploads")
    for path in ("/api/summary", "/api/image/24", "/api/relationships/24", "/api/relationships/upload/" + "a" * 32,
                 "/api/atom/a1708/map", "/api/map/photos", "/api/geolocation/upload/" + "a" * 32,
                 "/uploads/" + "a" * 32 + "/preview.jpg", "/photos/7.jpg"):
        assert route_allowed("GET", path), path
    for path in ("/api/predictor/status", "/api/uploads/../input.image", "/api/unknown", "/photos/../data"):
        assert not route_allowed("GET", path), path
    assert client_key("203.0.113.7") == "203.0.113.7"
    assert client_key("junk") == "unknown"


def test_gateway_auth_upload_and_upstream_host():
    fake = ThreadingHTTPServer(("127.0.0.1", 0), FakeAnalysis)
    verifier = make_verifier()
    gateway = Gateway(("127.0.0.1", 0), fake.server_port, SECRET, access_verifier=verifier)
    a = threading.Thread(target=fake.serve_forever, daemon=True)
    b = threading.Thread(target=gateway.serve_forever, daemon=True)
    a.start(); b.start()
    try:
        def request(method, path, data=None, headers=None):
            conn = http.client.HTTPConnection("127.0.0.1", gateway.server_port, timeout=3)
            conn.request(method, path, data, headers or {})
            response = conn.getresponse()
            result = response.status, response.getheader("Cache-Control"), response.read()
            conn.close()
            return result

        assert request("GET", "/api/summary")[0] == 403
        assert request("GET", "/api/summary", headers={"X-Landscape-Origin-Key": SECRET})[0] == 403
        identity = {"X-Landscape-Origin-Key": SECRET, "X-Landscape-Access-Jwt": access_token()}
        assert request("GET", "/api/predictor/status", headers=identity)[0] == 404
        assert request("GET", "/api/summary", headers=identity)[:2] == (200, "no-store")
        good = dict(identity, **{"X-Landscape-Client-IP": "203.0.113.7", "Content-Type": "image/jpeg"})
        assert request("POST", "/api/uploads", b"fixture", good)[0] == 202
        assert FakeAnalysis.calls[-1] == ("POST", "/api/uploads", f"127.0.0.1:{fake.server_port}", None, b"fixture")
        assert request("POST", "/api/uploads", b"fixture", dict(good, **{"Content-Type": "text/plain"}))[0] == 415
        assert request("POST", "/api/uploads", b"x", dict(good, **{"Content-Length": str(24 * 1024 * 1024 + 1)}))[0] == 413
        for _ in range(15):
            assert request("POST", "/api/uploads", b"x", good)[0] == 202
        assert request("POST", "/api/uploads", b"x", good)[0] == 202
    finally:
        gateway.shutdown(); fake.shutdown()
        gateway.server_close(); fake.server_close()


def test_upload_count_is_unlimited_and_biel_pair_checks_matching_bytes():
    fake = ThreadingHTTPServer(("127.0.0.1", 0), FakeAnalysis)
    gateway = Gateway(("127.0.0.1", 0), fake.server_port, SECRET,
                      access_verifier=make_verifier(), biel_port=fake.server_port)
    for server in (fake, gateway):
        threading.Thread(target=server.serve_forever, daemon=True).start()
    identity = {"X-Landscape-Origin-Key": SECRET, "X-Landscape-Access-Jwt": access_token(),
                "Content-Type": "image/jpeg"}

    def upload(path, body, extra=None):
        conn = http.client.HTTPConnection("127.0.0.1", gateway.server_port, timeout=3)
        conn.request("POST", path, body, {**identity, **(extra or {})})
        result = conn.getresponse()
        status, retry, payload = result.status, result.getheader("Retry-After"), json.loads(result.read())
        conn.close()
        return status, retry, payload

    try:
        # A rejected upstream submission does not prevent the next upload.
        assert upload('/api/uploads?failure=1', b'rejected')[0] == 503
        photo = b'photo'
        national_id = hashlib.sha256(photo).hexdigest()[:32]
        assert upload('/api/uploads', photo)[0] == 202
        # A mismatched paired image is refused; the correct one still works.
        assert upload('/api/biel/v1/uploads', b'wrong', {'X-Landscape-National-Upload-Id': national_id})[0] == 400
        for i in range(20):
            assert upload('/api/uploads', f'photo-{i}'.encode())[0] == 202
        assert upload('/api/biel/v1/uploads', photo, {'X-Landscape-National-Upload-Id': national_id})[0] == 202
        assert upload('/api/biel/v1/uploads', photo, {'X-Landscape-National-Upload-Id': national_id})[0] == 202
    finally:
        for server in (gateway, fake):
            server.shutdown(); server.server_close()


def test_public_cache_only_selects_expired_completed_uploads():
    with TemporaryDirectory() as tmp:
        root = Path(tmp) / "isolated"
        provision(root)
        uploads = root / "uploads"
        uploads.mkdir()
        old = time.time() - 73 * 3600
        complete = uploads / ("a" * 32)
        complete.mkdir()
        (complete / "request.json").write_text(json.dumps({"id": complete.name, "created": old}))
        (complete / "status.json").write_text(json.dumps({"id": complete.name, "status": "complete"}))
        running = uploads / ("b" * 32)
        running.mkdir()
        (running / "request.json").write_text(json.dumps({"id": running.name, "created": old}))
        (running / "status.json").write_text(json.dumps({"id": running.name, "status": "processing"}))
        assert expired_uploads(root) == [complete]
        assert complete.exists() and running.exists()  # Selection alone never deletes.
