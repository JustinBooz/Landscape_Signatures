"""Access-authenticated loopback bridge from Cloudflare Tunnel to the Index service.

The candidate/production analysis process itself stays on loopback with its
existing Host and Origin checks. This bridge forwards only the website's exact
read routes and raw photograph uploads, and stores no photograph bytes.
"""
from __future__ import annotations

import argparse
import base64
import binascii
from dataclasses import dataclass
import hashlib
import hmac
import http.client
import ipaddress
import json
import os
import re
import shutil
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import urlsplit

MAX_UPLOAD = 24 * 1024 * 1024
MAX_RESPONSE = 32 * 1024 * 1024
ACCESS_DOMAINS = frozenset(("usi.ch", "ethz.ch"))
SHA256_DIGEST_INFO = bytes.fromhex("3031300d060960864801650304020105000420")


@dataclass
class UploadReservation:
    identity: str
    pair_id: str | None = None
    expected_digest: str | None = None


GET_ROUTES = tuple(re.compile(s) for s in (
    r"/api/summary", r"/api/image/[0-9]+", r"/api/uploads/[0-9a-f]{32}",
    r"/api/relationships/[0-9]+",
    r"/api/relationships/(?:image/[0-9]+|upload/[0-9a-f]{32})",
    r"/api/geolocation/(?:image/[0-9]+|upload/[0-9a-f]{32})",
    r"/api/atom/a[0-9]{1,5}/map", r"/api/map(?:/photos)?",
    r"/api/photo/[0-9]+", r"/uploads/[0-9a-f]{32}/preview\.jpg",
    r"/(?:photos|seed-photos)/[0-9]+\.jpg",
))


BIEL_GET = tuple(re.compile(s) for s in (
    r"/api/biel/v1/(?:health|ready|manifest|coverage)",
    r"/api/biel/v1/jobs/[A-Za-z0-9_-]{32}",
    r"/api/biel/v1/uploads/[A-Za-z0-9_-]{32}/(?:graph|visualization|crop\.png|display\.jpg)",
    r"/api/biel/v1/images/[0-9a-f]{64}/(?:graph|visualization|crop\.jpg|original\.jpg)",
    r"/api/biel/v1/searches/[A-Za-z0-9_-]{16,64}",
    r"/api/biel/v1/matches/[A-Za-z0-9_-]{16,64}/[0-9]{1,4}(?:/fields)?",
    r"/api/biel/v1/evidence/[A-Za-z0-9_-]{16,64}\.json",
))
BIEL_JSON = frozenset(('/api/biel/v1/search', '/api/biel/v1/map/observed', '/api/biel/v1/map/model'))


def biel_route(method, path):
    return ((method == 'GET' and any(r.fullmatch(path) for r in BIEL_GET))
            or (method == 'POST' and path in BIEL_JSON | {'/api/biel/v1/uploads'})
            or (method == 'DELETE' and re.fullmatch(r'/api/biel/v1/jobs/[A-Za-z0-9_-]{32}', path) is not None))


def route_allowed(method: str, path: str) -> bool:
    return biel_route(method, path) or (method == "GET" and any(r.fullmatch(path) for r in GET_ROUTES)) or (method == "POST" and path == "/api/uploads")


def client_key(value: str) -> str:
    try:
        return str(ipaddress.ip_address(value))
    except ValueError:
        return "unknown"


def _b64url(value: str) -> bytes:
    if not value or not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise ValueError("Invalid base64url value")
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON property")
        result[key] = value
    return result


class AccessVerifier:
    """Validate Cloudflare Access application JWTs against the team's live JWK set.

    The Access policy is the primary admission rule. Checking the verified email
    here also makes old immutable Pages workers, which do not forward the JWT,
    unable to reach the paid analysis service through a still-valid origin key.
    """

    def __init__(self, team_domain: str, audience: str, *, owner_emails: str = "", fetch_jwks=None):
        issuer = team_domain.rstrip("/")
        if not re.fullmatch(r"https://[a-z0-9-]+\.cloudflareaccess\.com", issuer):
            raise ValueError("LANDSCAPE_ACCESS_TEAM_DOMAIN must be a Cloudflare Access HTTPS team domain")
        if not re.fullmatch(r"[A-Za-z0-9]{32,128}", audience):
            raise ValueError("LANDSCAPE_ACCESS_AUD must be one exact Access application audience tag")
        self.issuer = issuer
        self.audience = audience
        owners = [value.strip().lower() for value in owner_emails.split(",") if value.strip()]
        if any(value.count("@") != 1 or not all(value.split("@", 1))
               or any(char.isspace() for char in value) for value in owners):
            raise ValueError("LANDSCAPE_ACCESS_OWNER_EMAILS must contain exact email addresses")
        self.owner_emails = frozenset(owners)
        self.fetch_jwks = fetch_jwks or self._fetch_jwks
        self.keys: dict[str, tuple[int, int]] = {}
        self.keys_until = 0.0
        self.unknown_kid_retry_at = 0.0
        self.lock = threading.Lock()

    def _fetch_jwks(self):
        url = self.issuer + "/cdn-cgi/access/certs"
        with urlopen(Request(url, headers={"Accept": "application/json"}), timeout=3) as response:
            if response.url != url:
                raise ValueError("Access key endpoint redirected")
            raw = response.read(65_537)
        if len(raw) > 65_536:
            raise ValueError("Access key response exceeds its limit")
        return json.loads(raw, object_pairs_hook=_unique_object)

    def _key(self, kid: str) -> tuple[int, int] | None:
        with self.lock:
            now = time.monotonic()
            if now >= self.keys_until or (kid not in self.keys and now >= self.unknown_kid_retry_at):
                document = self.fetch_jwks()
                if not isinstance(document, dict) or not isinstance(document.get("keys"), list):
                    raise ValueError("Invalid Access key set")
                keys = {}
                for item in document["keys"]:
                    if not isinstance(item, dict) or item.get("kty") != "RSA" or item.get("alg") != "RS256":
                        continue
                    key_id = item.get("kid")
                    if not isinstance(key_id, str) or not 1 <= len(key_id) <= 128 or key_id in keys:
                        raise ValueError("Invalid Access signing key ID")
                    n = int.from_bytes(_b64url(item.get("n", "")), "big")
                    e = int.from_bytes(_b64url(item.get("e", "")), "big")
                    if not 2048 <= n.bit_length() <= 4096 or e != 65537:
                        raise ValueError("Invalid Access RSA key")
                    keys[key_id] = (n, e)
                if not keys:
                    raise ValueError("No valid Access signing keys")
                self.keys = keys
                self.keys_until = now + 300
                self.unknown_kid_retry_at = now + 60
            return self.keys.get(kid)

    def verify(self, token: str) -> str | None:
        """Return the authorized email, or None; never trust unsigned claims."""
        if not isinstance(token, str) or not 1 <= len(token) <= 16_384:
            return None
        try:
            encoded_header, encoded_payload, encoded_signature = token.split(".")
            header = json.loads(_b64url(encoded_header), object_pairs_hook=_unique_object)
            payload = json.loads(_b64url(encoded_payload), object_pairs_hook=_unique_object)
            signature = _b64url(encoded_signature)
            if not isinstance(header, dict) or header.get("alg") != "RS256":
                return None
            kid = header.get("kid")
            if not isinstance(kid, str) or not 1 <= len(kid) <= 128 or not isinstance(payload, dict):
                return None
            key = self._key(kid)
            if key is None:
                return None
            n, e = key
            width = (n.bit_length() + 7) // 8
            if len(signature) != width or int.from_bytes(signature, "big") >= n:
                return None
            encoded = pow(int.from_bytes(signature, "big"), e, n).to_bytes(width, "big")
            digest = hashlib.sha256((encoded_header + "." + encoded_payload).encode("ascii")).digest()
            expected = b"\x00\x01" + b"\xff" * (width - len(SHA256_DIGEST_INFO) - len(digest) - 3)
            expected += b"\x00" + SHA256_DIGEST_INFO + digest
            if not hmac.compare_digest(encoded, expected):
                return None
            now = time.time()
            issued, not_before, expires = payload.get("iat"), payload.get("nbf"), payload.get("exp")
            if type(issued) is not int or type(expires) is not int or (not_before is not None and type(not_before) is not int):
                return None
            if issued > now + 30 or (not_before is not None and not_before > now + 30) or expires <= now or issued >= expires:
                return None
            audiences = payload.get("aud")
            if isinstance(audiences, str):
                audiences = [audiences]
            if (not isinstance(audiences, list) or self.audience not in audiences
                    or payload.get("iss") != self.issuer or payload.get("type") != "app"):
                return None
            email = payload.get("email")
            if not isinstance(email, str) or email.count("@") != 1 or any(c.isspace() for c in email):
                return None
            local, domain = email.rsplit("@", 1)
            if not local or (domain.lower() not in ACCESS_DOMAINS and email.lower() not in self.owner_emails):
                return None
            return email.lower()
        except (TypeError, ValueError, OverflowError, OSError, UnicodeError, binascii.Error, RecursionError):
            return None


class Gateway(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 16

    def __init__(self, address, upstream_port: int, secret: str, public_cache: Path | None = None,
                 access_verifier: AccessVerifier | None = None, biel_port: int = 8786):
        if len(secret) < 32:
            raise ValueError("LANDSCAPE_INDEX_ORIGIN_KEY must have at least 32 characters")
        if not 1 <= upstream_port <= 65535:
            raise ValueError("Invalid upstream port")
        super().__init__(address, GatewayHandler)
        self.upstream_port = upstream_port
        self.biel_port = biel_port
        self.secret = secret.encode()
        self.slots = threading.BoundedSemaphore(8)
        self.upload_slots = threading.BoundedSemaphore(2)
        # Keep the national/Biel same-photograph check, without charging slots.
        self.pairable_uploads: dict[tuple[str, str], dict] = {}
        self.pair_lock = threading.Lock()
        self.public_cache = public_cache
        self.access_verifier = access_verifier

    def disk_ready(self, incoming_bytes: int) -> bool:
        if self.public_cache is None:  # Only fake-service integration checks omit this.
            return True
        mount = Path("/media/jubooz/EXTERNAL_2")
        if not os.path.ismount(mount) or not self.public_cache.is_dir():
            return False
        if shutil.disk_usage(mount).free < 100 * 1024**3 + incoming_bytes:
            return False
        size = 0
        for parent, _, names in os.walk(self.public_cache, followlinks=False):
            for name in names:
                try:
                    size += (Path(parent) / name).lstat().st_size
                except FileNotFoundError:
                    continue
                if size + incoming_bytes > 50 * 1024**3:
                    return False
        return True

    def admit_upload(self, identity: str, pair_id: str | None = None) -> UploadReservation:
        now = time.monotonic()
        with self.pair_lock:
            self.pairable_uploads = {k: v for k, v in self.pairable_uploads.items() if v['at'] > now - 3600}
            pair = self.pairable_uploads.get((identity, pair_id)) if pair_id else None
            if pair and pair['state'] == 'available':
                pair['state'] = 'reserved'
                return UploadReservation(identity, pair_id=pair_id, expected_digest=pair['digest'])
            return UploadReservation(identity)

    def finish_upload(self, reservation: UploadReservation, succeeded: bool, *, national_id: str | None = None,
                      digest: str | None = None):
        with self.pair_lock:
            if reservation.pair_id:
                pair = self.pairable_uploads.get((reservation.identity, reservation.pair_id))
                if pair and pair['state'] == 'reserved':
                    pair['state'] = 'used' if succeeded else 'available'
            if succeeded and national_id and digest and re.fullmatch(r'[0-9a-f]{32}', national_id):
                self.pairable_uploads[(reservation.identity, national_id)] = dict(
                    at=time.monotonic(), digest=digest, state='available')

class GatewayHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "LandscapeIndexGateway/1"

    def log_message(self, _format, *_args):
        # Avoid recording visitor addresses, uploaded names or analysis IDs.
        pass

    def send_payload(self, code: int, raw: bytes, kind: str = "application/json; charset=utf-8",
                     retry_after: int | None = None):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        if retry_after is not None:
            self.send_header("Retry-After", str(retry_after))
        self.end_headers()
        self.wfile.write(raw)

    def fail(self, code: int, message: str, retry_after: int | None = None):
        # A rejected POST body is intentionally not read; close the connection
        # so its bytes cannot be misread as another request.
        self.close_connection = True
        self.send_payload(code, json.dumps({"error": message}).encode(), retry_after=retry_after)

    def do_GET(self):
        self.handle_proxy("GET")

    def do_POST(self):
        self.handle_proxy("POST")

    def do_DELETE(self):
        self.handle_proxy("DELETE")

    def handle_proxy(self, method: str):
        gate: Gateway = self.server  # type: ignore[assignment]
        supplied = self.headers.get("X-Landscape-Origin-Key", "").encode()
        if not hmac.compare_digest(supplied, gate.secret):
            return self.fail(403, "Unavailable")
        email = (gate.access_verifier.verify(self.headers.get("X-Landscape-Access-Jwt", ""))
                 if gate.access_verifier is not None else None)
        if email is None:
            return self.fail(403, "Sign in with a USI or ETH email to use the analysis")
        parts = urlsplit(self.path)
        if len(parts.query) > 2048 or not route_allowed(method, parts.path):
            return self.fail(404, "Not found")
        if not gate.slots.acquire(blocking=False):
            return self.fail(429, "Analysis is busy; try again shortly")
        upload = method == "POST" and parts.path in ("/api/uploads", "/api/biel/v1/uploads")
        biel = parts.path.startswith("/api/biel/v1/")
        json_post = method == "POST" and parts.path in BIEL_JSON
        acquired_upload = False
        reservation = None
        upload_digest = None
        try:
            data = None
            headers = {}
            if biel:
                key = self.headers.get('X-Upload-Key', '')
                if key and not re.fullmatch(r'[A-Za-z0-9_-]{32}', key):
                    return self.fail(400, 'Invalid upload key')
                if key: headers['X-Upload-Key'] = key
                headers['X-Forwarded-For'] = hashlib.sha256(email.encode()).hexdigest()
            if json_post:
                if self.headers.get('Transfer-Encoding') or self.headers.get('Content-Type') != 'application/json':
                    return self.fail(415, 'JSON required')
                length = self.headers.get('Content-Length', '')
                if not length.isdecimal() or not 0 < int(length) <= 16384:
                    return self.fail(413, 'Request exceeds its bound')
                self.connection.settimeout(15)
                data = self.rfile.read(int(length))
                if len(data) != int(length): return self.fail(400, 'Incomplete request')
                headers['Content-Type'] = 'application/json'

            if upload:
                if self.headers.get("Transfer-Encoding"):
                    return self.fail(400, "A fixed image size is required")
                raw_length = self.headers.get("Content-Length", "")
                if not raw_length.isdecimal():
                    return self.fail(411, "A fixed image size is required")
                length = int(raw_length)
                if not 0 < length <= (20 * 2**20 if biel else MAX_UPLOAD):
                    return self.fail(413, "Choose an image smaller than 20 MiB" if biel else "Choose an image smaller than 24 MiB")
                content_type = self.headers.get("Content-Type", "")
                if content_type not in ("image/jpeg", "image/png", "image/webp"):
                    return self.fail(415, "Choose a JPEG, PNG or WebP image")
                if not gate.upload_slots.acquire(blocking=False):
                    return self.fail(429, "Two uploads are being received; try again shortly")
                acquired_upload = True
                if not gate.disk_ready(length):
                    return self.fail(507, "Upload storage is temporarily unavailable")
                national_id = self.headers.get('X-Landscape-National-Upload-Id') if biel else None
                if national_id and not re.fullmatch(r'[0-9a-f]{32}', national_id):
                    return self.fail(400, 'Invalid national upload ID')
                reservation = gate.admit_upload(email, national_id)
                self.connection.settimeout(30)
                data = self.rfile.read(length)
                if len(data) != length:
                    return self.fail(400, "Incomplete image upload")
                upload_digest = hashlib.sha256(data).hexdigest()
                if reservation.expected_digest and not hmac.compare_digest(upload_digest, reservation.expected_digest):
                    return self.fail(400, 'This photograph does not match its national upload. Select it again.')
                headers["Content-Type"] = content_type
            target = parts.path + (("?" + parts.query) if parts.query else "")
            connection = http.client.HTTPConnection("127.0.0.1", gate.biel_port if biel else gate.upstream_port, timeout=120)
            try:
                connection.request(method, target, body=data, headers=headers)
                response = connection.getresponse()
                raw = response.read(MAX_RESPONSE + 1)
                if len(raw) > MAX_RESPONSE:
                    return self.fail(502, "Analysis response exceeds its limit")
                content_type = response.getheader("Content-Type", "application/octet-stream")
                if not (content_type.startswith("application/json") or content_type.startswith("image/jpeg") or (biel and content_type.startswith("image/png"))):
                    return self.fail(502, "Unexpected analysis response")
                if reservation:
                    national_id = None
                    if not biel and 200 <= response.status < 300:
                        try: national_id = json.loads(raw).get('id')
                        except (ValueError, AttributeError): pass
                    gate.finish_upload(reservation, 200 <= response.status < 300,
                                       national_id=national_id, digest=upload_digest)
                    reservation = None
                self.send_payload(response.status, raw, content_type)
            finally:
                connection.close()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (OSError, TimeoutError, http.client.HTTPException):
            self.fail(503, "Landscape Index analysis is temporarily unavailable")
        finally:
            if reservation:
                gate.finish_upload(reservation, False)
            if acquired_upload:
                gate.upload_slots.release()
            gate.slots.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8772)
    parser.add_argument("--upstream-port", type=int, default=8773)
    args = parser.parse_args()
    secret = os.environ.get("LANDSCAPE_INDEX_ORIGIN_KEY", "")
    verifier = AccessVerifier(os.environ.get("LANDSCAPE_ACCESS_TEAM_DOMAIN", ""),
                              os.environ.get("LANDSCAPE_ACCESS_AUD", ""),
                              owner_emails=os.environ.get("LANDSCAPE_ACCESS_OWNER_EMAILS", ""))
    public_cache = Path("/media/jubooz/EXTERNAL_2/geographic_predictor_20261021/public_upload_cache")
    server = Gateway(("127.0.0.1", args.port), args.upstream_port, secret,
                     public_cache=public_cache, access_verifier=verifier)
    print("Landscape Index gateway ready on loopback", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
