"""Composed a1 metadata transport (a1 handoff, remote metadata limits; transport review cases A1-T05..T07, T11). Derived from the accepted bounded GET
(metadata_intake/fetch.py, unchanged and still used for its endpoint checks) with the a1 contract changes:
  * TWO byte budgets per attempt: RECEIVED body bytes (wire, before decoding) and DECODED bytes, each capped by the attempt's reservation. A body that
    reaches either cap without an established end is an overflow and returns no body. Every received and decoded byte is charged, also on failure:
    the bytes a read returns are charged immediately, before the deadline check or any other failure handling (review A1-T1).
  * EXACT request identity: a connection is made only for a request equal to its frozen manifest entry (endpoint and every parameter VALUE), on an
    allowlisted (scheme, host, path); in metadata mode image / asset paths refuse, and asset mode (the reviewed image pilot) admits only entries frozen as
    kind 'asset' with their exact path and parameters; redirects are refused unread.
  * HIDDEN-CONNECTION GUARD: while `guard()` is active every socket connect outside this module's own transport refuses before connecting (no SDK,
    library helper or redirect can open a request that the ledger has not reserved).
  * CREDENTIAL-SAFE results: request headers / credential parameters are never returned or persisted; `redact` drops every URL that carries a query
    string or userinfo from interpreted results (signed asset URLs), keeping its host and path only.
The absolute deadline (name resolution, connect, TLS, headers, body) is the accepted one."""
import contextlib, hashlib, http.client, re, socket, ssl, threading, time, zlib
from urllib.parse import urlsplit
from metadata_intake import fetch as FE

CHUNK = 16384
_LOCAL = threading.local()
_REAL_CONNECT = socket.socket.connect
_REAL_CREATE = socket.create_connection
IMAGE_PATH = re.compile(r'\.(jpe?g|png|heic|webp|gif|tiff?)$|/(thumbs?|thumbnails?)(/|$)|/images/[^/]+/(hd|sd|thumb)(/|$)|/tiles?/\d|/faces?/\d', re.I)   # defensive: the allowlist holds metadata endpoints only


class HiddenRequestRefused(RuntimeError): pass
class RequestNotInManifest(RuntimeError): pass


# ------------------------------------------------------------------------------------------------------------------------ guard
def _guarded_connect(self, address):
    if not getattr(_LOCAL, 'authorized', False): raise HiddenRequestRefused('a socket connection outside the reserved a1 transport was attempted: refused before connecting')
    return _REAL_CONNECT(self, address)


def _guarded_create(*a, **k):
    if not getattr(_LOCAL, 'authorized', False): raise HiddenRequestRefused('a socket connection outside the reserved a1 transport was attempted: refused before connecting')
    return _REAL_CREATE(*a, **k)


@contextlib.contextmanager
def guard():
    socket.socket.connect = _guarded_connect; socket.create_connection = _guarded_create
    try: yield
    finally: socket.socket.connect = _REAL_CONNECT; socket.create_connection = _REAL_CREATE


@contextlib.contextmanager
def _authorized():
    _LOCAL.authorized = True
    try: yield
    finally: _LOCAL.authorized = False


# ------------------------------------------------------------------------------------------------------------------------ identity
def check_request(url, params, manifest_entry, allowed, asset=False):
    """The exact frozen request: endpoint and every parameter value equal the manifest entry; endpoint checks of the accepted fetch module. An image /
    asset endpoint is allowed only in asset mode, for an entry frozen as kind 'asset' (the reviewed image pilot); metadata mode refuses it."""
    if manifest_entry is None or manifest_entry.get('url') != url or manifest_entry.get('params') != {k: str(v) for k, v in (params or {}).items()}: raise RequestNotInManifest(f'request to {urlsplit(url).hostname}{urlsplit(url).path} differs from its frozen manifest entry: refused')
    host, path, target = FE.check_endpoint(url, {k: str(v) for k, v in (params or {}).items()}, allowed)
    if asset:
        if manifest_entry.get('kind') != 'asset': raise RequestNotInManifest('asset mode requires an entry frozen as kind asset: refused')
    elif IMAGE_PATH.search(path) or manifest_entry.get('kind') == 'asset': raise RequestNotInManifest(f'{host}{path} looks like an image / asset endpoint: refused (metadata only)')
    return host, path, target


# ------------------------------------------------------------------------------------------------------------------------ get
def get(url, params, headers, allowed, manifest_entry, max_decoded, max_wire, connect_timeout=10.0, read_timeout=30.0, deadline_s=90.0, connection_factory=None, asset=False):
    """Like the accepted fetch.get, with the received-byte cap and exact identity. Returns dict(host, path, status, headers (safe subset),
    decoded_bytes, wire_bytes, accounted_bytes (= decoded), sha256, outcome, body or None, seconds)."""
    host, path, target = check_request(url, params, manifest_entry, allowed, asset)
    out = dict(host=host, path=path, status=None, headers={}, decoded_bytes=0, accounted_bytes=0, wire_bytes=0, sha256=None, outcome='', body=None, seconds=None)
    t0 = time.monotonic(); deadline = t0 + float(deadline_s); fired = threading.Event(); LD, LW = int(max_decoded), int(max_wire)
    conn = (connection_factory or FE._https)(host, min(float(connect_timeout), float(deadline_s))); conn.deadline = deadline
    timer = threading.Timer(float(deadline_s), lambda: (fired.set(), FE._shutdown(conn))); timer.daemon = True; timer.start()
    def remaining(): return deadline - time.monotonic()
    def arm():
        r = remaining()
        if r <= 0 or fired.is_set(): raise TimeoutError('deadline')
        if conn.sock is not None: conn.sock.settimeout(min(float(read_timeout), r))
    stage = 'request'; acc = dict(n=0, wire=0)
    try:
        with _authorized():
            hdrs = dict(headers or {}); hdrs['Accept-Encoding'] = 'gzip, deflate'; hdrs['Host'] = host
            conn.request('GET', target, headers=hdrs); arm(); resp = conn.getresponse(); stage = 'read'
            if fired.is_set(): raise TimeoutError('deadline')
            out['status'] = int(resp.status); out['headers'] = {k: resp.getheader(k) for k in FE.SAFE_HEADERS if resp.getheader(k) is not None}
            if 300 <= resp.status < 400: out.update(outcome='redirect_refused', redirect_host=urlsplit(resp.getheader('location') or '').hostname); return out
            enc = (resp.getheader('content-encoding') or 'identity').strip().lower()
            if enc in ('gzip', 'x-gzip'): dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
            elif enc == 'deflate': dec = zlib.decompressobj(zlib.MAX_WBITS)
            elif enc == 'identity': dec = None
            else: out.update(outcome='unsupported_content_encoding'); return out
            h = hashlib.sha256(); parts = []
            def take(data): acc['n'] += len(data); h.update(data); parts.append(data)
            def inflate(data):
                room = LD - acc['n']
                if room <= 0: raise AssertionError('no decode room')
                take(dec.decompress(data, room))
            done = ''
            while not done:
                room_d, room_w = LD - acc['n'], LW - acc['wire']
                if dec is not None and dec.eof:   # end of the compressed stream: confirm the body ends without reading past the wire cap
                    if resp.length == 0: done = 'ok'; break
                    if room_w <= 0: done = 'overflow'; break   # end not established within the cap: refused
                    arm(); extra = resp.read1(1); acc['wire'] += len(extra)   # every returned byte is charged before any deadline / failure handling
                    if fired.is_set(): raise TimeoutError('deadline')
                    if extra: done = 'read_failed:trailing_data_after_compressed_stream'
                    else: done = 'ok'
                    break
                if dec is None and min(room_d, room_w) <= 0: done = 'ok' if resp.length == 0 else 'overflow'; break
                if dec is not None and (room_d <= 0 or room_w <= 0): done = 'overflow'; break
                arm(); chunk = resp.read1(min(CHUNK, room_d, room_w) if dec is None else min(CHUNK, room_w)); acc['wire'] += len(chunk)   # charged before any deadline / failure handling (A1-T1)
                if dec is None and chunk: take(chunk)   # an identity body: received bytes are its decoded bytes, charged at once as well
                if fired.is_set(): raise TimeoutError('deadline')
                if not chunk:
                    done = 'read_failed:truncated_body' if resp.length not in (None, 0) else ('ok' if dec is None else 'read_failed:truncated_compressed_stream'); break
                if dec is None: continue
                inflate(chunk)
                while dec.unconsumed_tail and not dec.eof and acc['n'] < LD: inflate(dec.unconsumed_tail)
                if dec.unconsumed_tail and not dec.eof: done = 'overflow'
                if dec.unused_data: done = 'read_failed:trailing_data_after_compressed_stream'
            out['outcome'] = done if done != 'ok' else ('ok' if resp.status == 200 else f'http_{resp.status}')
            if out['outcome'] == 'ok' or out['outcome'].startswith('http_'): out.update(sha256=h.hexdigest(), body=b''.join(parts))
    except Exception as ex:   # the message is never kept (it could echo request details); only the type
        out['outcome'] = 'deadline' if (fired.is_set() or (isinstance(ex, TimeoutError) and remaining() <= 0)) else f'{stage}_failed:{type(ex).__name__}'
    finally:
        out.update(decoded_bytes=acc['n'], accounted_bytes=acc['n'], wire_bytes=acc['wire'])
        timer.cancel(); out['seconds'] = round(time.monotonic() - t0, 3)
        try: conn.close()
        except Exception: pass
    return out


def record(res): return FE.record(res)


# ------------------------------------------------------------------------------------------------------------------------ redaction
URL_RE = re.compile(r'(?i)\b(?:https?|wss?|ftp)://[^\s"\'<>]+')


def _strip(m):
    u = urlsplit(m.group(0))
    if u.query or u.username or u.password or u.fragment: return f'{u.scheme}://{u.hostname}{u.path} [query redacted]'
    return m.group(0)


def redact(obj):
    """Drop query strings / userinfo of every URL in an interpreted result (signed asset URLs and tokens never persist)."""
    if isinstance(obj, str): return URL_RE.sub(_strip, obj)
    if isinstance(obj, dict): return {k: redact(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)): return [redact(v) for v in obj]
    return obj
