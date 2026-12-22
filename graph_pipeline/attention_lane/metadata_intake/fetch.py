"""One bounded metadata GET (provider_metadata_handoff.md; m2 preflight review PRE-M2-A2 / A3 / A4).

Endpoint boundary (A3): scheme https, default port (none or 443), no userinfo, no fragment, no query in the endpoint itself, an exact allowlisted
(scheme, host, path), and only that endpoint's allowlisted parameter keys (a token can never travel in a URL). Redirects are never followed
(http.client does not follow them; a 3xx is recorded as refused, its body unread, with the target host only).

Bounded decoding (A2): this module reads the raw body stream and decompresses gzip / deflate itself with a hard output cap (zlib max_length = the
remaining room, always > 0), so DECODED bytes never exceed the attempt's reservation and every decoded byte is charged. A body that reaches the cap is
accepted only when its end is established without decoding anything further (an identity body whose Content-Length is fully read, or a compressed
stream whose end marker was decoded); otherwise it is an overflow and no body is returned. Wire bytes after a compressed stream's end are refused.
Unsupported content encodings are refused before decoding. Content-Length is never trusted for the limit.

Absolute deadline (A4): one monotonic deadline covers name resolution (in a helper thread joined with the remaining time; the helper never connects),
connect, TLS handshake, header and body reads. Each socket timeout is the smaller of the per-read timeout and the remaining time, reads return after
at most one receive (read1), and a watchdog shuts the socket down at the deadline, so a slow handshake / header / body trickle cannot outlast it.

Request headers / tokens are passed in by the caller and never returned, logged or persisted; the record names host and path only. The body is
returned in memory for the caller's selective parser and is never written to disk here."""
import hashlib, http.client, socket, ssl, threading, time, zlib
from urllib.parse import urlsplit, urlencode

SAFE_HEADERS = ('content-type', 'content-length', 'content-encoding', 'etag', 'last-modified', 'date', 'retry-after', 'cache-control', 'age')
CHUNK = 16384


def check_endpoint(url, params, allowed):
    """allowed: {(scheme, host, path): frozenset(parameter keys)}. Returns (host, path, target) or raises."""
    u = urlsplit(url); key = (u.scheme, u.hostname, u.path)
    if u.scheme != 'https': raise RuntimeError(f'endpoint scheme {u.scheme!r} is not https: refused')
    if u.port not in (None, 443): raise RuntimeError(f'endpoint port {u.port} is not the default https port: refused')
    if u.username is not None or u.password is not None or '@' in u.netloc: raise RuntimeError('endpoint carries userinfo: refused')
    if u.fragment or u.query: raise RuntimeError('endpoint carries a query or fragment: refused (parameters are passed separately and allowlisted)')
    if key not in allowed: raise RuntimeError(f'endpoint {u.hostname}{u.path} is not allowlisted: refused')
    bad = sorted(set(params or {}) - set(allowed[key]))
    if bad: raise RuntimeError(f'parameters {bad} are not allowlisted for {u.hostname}{u.path}: refused')
    q = urlencode(params or {}); return u.hostname, u.path, u.path + (f'?{q}' if q else '')


class _Conn(http.client.HTTPSConnection):
    """HTTPS on port 443 whose connect honours the absolute deadline and exposes the raw socket to the watchdog."""
    deadline = None; raw = None

    def connect(self):
        left = lambda: self.deadline - time.monotonic()
        box = {}; t = threading.Thread(target=lambda: box.update(a=socket.getaddrinfo(self.host, 443, type=socket.SOCK_STREAM)), daemon=True); t.start(); t.join(max(left(), 0))
        if 'a' not in box: raise TimeoutError('deadline during name resolution')
        err = None
        for fam, typ, proto, _, addr in box['a']:
            if left() <= 0: raise TimeoutError('deadline during connect')
            s = socket.socket(fam, typ, proto); s.settimeout(min(self.timeout, left())); self.raw = s
            try: s.connect(addr); break
            except OSError as ex: err = ex; s.close(); self.raw = None
        else: raise err or OSError('no address')
        if left() <= 0: raise TimeoutError('deadline during connect')
        self.sock = self._context.wrap_socket(self.raw, server_hostname=self.host)


def _https(host, timeout): return _Conn(host, 443, timeout=timeout, context=ssl.create_default_context())


def _shutdown(conn):
    for s in (getattr(conn, 'raw', None), getattr(conn, 'sock', None)):
        try:
            if s is not None: s.shutdown(socket.SHUT_RDWR)
        except OSError: pass


def get(url, params, headers, allowed, max_bytes, connect_timeout=10.0, read_timeout=30.0, deadline_s=90.0, connection_factory=None):
    """Returns dict(host, path, status, headers (safe subset), decoded_bytes (== accounted_bytes, <= max_bytes), wire_bytes, sha256, outcome, body or None,
    seconds). outcome: ok | http_<code> | redirect_refused | overflow | deadline | unsupported_content_encoding | request_failed:<type> | read_failed:<type>."""
    host, path, target = check_endpoint(url, params, allowed)
    out = dict(host=host, path=path, status=None, headers={}, decoded_bytes=0, accounted_bytes=0, wire_bytes=0, sha256=None, outcome='', body=None, seconds=None)
    t0 = time.monotonic(); deadline = t0 + float(deadline_s); fired = threading.Event(); L = int(max_bytes)
    conn = (connection_factory or _https)(host, min(float(connect_timeout), float(deadline_s))); conn.deadline = deadline
    timer = threading.Timer(float(deadline_s), lambda: (fired.set(), _shutdown(conn))); timer.daemon = True; timer.start()
    def remaining(): return deadline - time.monotonic()
    def arm():
        r = remaining()
        if r <= 0 or fired.is_set(): raise TimeoutError('deadline')
        if conn.sock is not None: conn.sock.settimeout(min(float(read_timeout), r))
    stage = 'request'; acc = dict(n=0, wire=0)   # decoded / wire bytes so far: charged even when a read fails mid-stream
    try:
        hdrs = dict(headers or {}); hdrs['Accept-Encoding'] = 'gzip, deflate'; hdrs['Host'] = host
        conn.request('GET', target, headers=hdrs); arm(); resp = conn.getresponse(); stage = 'read'
        if fired.is_set(): raise TimeoutError('deadline')
        out['status'] = int(resp.status); out['headers'] = {k: resp.getheader(k) for k in SAFE_HEADERS if resp.getheader(k) is not None}
        if 300 <= resp.status < 400: out.update(outcome='redirect_refused', redirect_host=urlsplit(resp.getheader('location') or '').hostname); return out
        enc = (resp.getheader('content-encoding') or 'identity').strip().lower()
        if enc in ('gzip', 'x-gzip'): dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
        elif enc == 'deflate': dec = zlib.decompressobj(zlib.MAX_WBITS)
        elif enc == 'identity': dec = None
        else: out.update(outcome='unsupported_content_encoding'); return out
        h = hashlib.sha256(); parts = []
        def take(data): acc['n'] += len(data); h.update(data); parts.append(data)
        def inflate(data):
            room = L - acc['n']
            if room <= 0: raise AssertionError('no decode room')   # zlib treats max_length 0 as unlimited: never call it without room
            take(dec.decompress(data, room))
        done = ''
        while not done:
            room = L - acc['n']
            if room <= 0 and (dec is None or not dec.eof):
                done = 'ok' if dec is None and resp.length == 0 else 'overflow'; break   # end established without decoding further, else refused
            arm(); chunk = resp.read1(min(CHUNK, room) if dec is None else CHUNK)
            if fired.is_set(): raise TimeoutError('deadline')   # the watchdog shut the socket: whatever the read returned, the attempt hit its deadline
            if not chunk:   # read1 returns b'' at a premature end instead of raising: a body shorter than its Content-Length is truncated
                done = 'read_failed:truncated_body' if resp.length not in (None, 0) else ('ok' if dec is None or dec.eof else 'read_failed:truncated_compressed_stream'); break
            acc['wire'] += len(chunk)
            if dec is None: take(chunk); continue
            if dec.eof: done = 'read_failed:trailing_data_after_compressed_stream'; break
            inflate(chunk)
            while dec.unconsumed_tail and not dec.eof and acc['n'] < L: inflate(dec.unconsumed_tail)
            if dec.unconsumed_tail and not dec.eof: done = 'overflow'
            if dec.unused_data: done = 'read_failed:trailing_data_after_compressed_stream'
        out['outcome'] = done if done != 'ok' else ('ok' if resp.status == 200 else f'http_{resp.status}')
        if out['outcome'] == 'ok' or out['outcome'].startswith('http_'): out.update(sha256=h.hexdigest(), body=b''.join(parts))
    except Exception as ex:   # transport / parse failure: the message is not kept (it could echo request details); the type is
        out['outcome'] = 'deadline' if (fired.is_set() or (isinstance(ex, TimeoutError) and remaining() <= 0)) else f'{stage}_failed:{type(ex).__name__}'
    finally:
        out.update(decoded_bytes=acc['n'], accounted_bytes=acc['n'], wire_bytes=acc['wire'])   # every decoded byte is charged (never more than the cap)
        timer.cancel(); out['seconds'] = round(time.monotonic() - t0, 3)
        try: conn.close()
        except Exception: pass
    return out


def record(res):
    """The persistable (non-secret, body-free) part of a fetch result."""
    return {k: v for k, v in res.items() if k != 'body'}
