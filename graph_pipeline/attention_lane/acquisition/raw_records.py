"""Raw source-record store of the acquisition workflow (review A1-P1).

Every ADMITTED provider record keeps its source-native object, never only a projection. Admission (recorded position, positive own block, envelope)
comes first; nothing is stored for a record that is not admitted, and secondary records embedded in an admitted object are not materialised.
A record is one canonical JSON document holding:
  * provider, kind, exact provider id;
  * request identity: provider, key, host, path, parameters with credential placeholders, response body sha256 and decoded bytes;
  * parser identity: interpreter, its code digest and the pinned parser files;
  * admission evidence;
  * `source`: the source-native object (JSON value, or base64 of exact bytes for binary records);
  * `redactions`: one entry per removed subtree, with field path, reason, and the sha256 of the removed canonical value;
  * `missing`: expected source fields absent from the record.
Storage is content-addressed (sha256 of the canonical bytes) and atomic: write to a temporary file, fsync, rename, fsync the directory. An existing
file must hold identical bytes. Readers verify the digest and refuse a missing or corrupt record; a projection is never accepted as a source record.
Binary assets (image faces / tiles) use the same store with their exact bytes (`put_bytes`)."""
import base64, hashlib, json, os, re
from pathlib import Path

SCHEMA = 'a2-raw-source-record-v1'
URL_RE = re.compile(r'(?i)\b(?:https?|wss?|ftp)://[^\s"\'<>]+')
SECRET_KEYS = {'secret', 'originalsecret', 'access_token', 'accesskey', 'token', 'api_key', 'sig', 'signature', 'sid'}


class SourceRecordRefused(RuntimeError): pass


def canonical(obj): return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False, default=str).encode()
def sha(b): return hashlib.sha256(b).hexdigest()


def redact_with_paths(obj, path='$', out=None):
    """(redacted object, [redaction entries]): URLs with a query string / userinfo keep scheme, host and path only; values under secret-like keys
    are removed. Each entry names the field path, the reason and the sha256 of the original canonical value."""
    out = [] if out is None else out
    if isinstance(obj, dict):
        r = {}
        for k, v in obj.items():
            p = f'{path}.{k}'
            if str(k).lower() in SECRET_KEYS: out.append(dict(path=p, reason='secret-like key', sha256=sha(canonical(v)))); r[k] = '[redacted]'; continue
            r[k] = redact_with_paths(v, p, out)[0]
        return r, out
    if isinstance(obj, list): return [redact_with_paths(v, f'{path}[{i}]', out)[0] for i, v in enumerate(obj)], out
    if isinstance(obj, str) and URL_RE.search(obj):
        def strip(m):
            from urllib.parse import urlsplit
            u = urlsplit(m.group(0))
            if u.query or u.username or u.password or u.fragment: out.append(dict(path=path, reason='URL query / userinfo removed', sha256=sha(m.group(0).encode()))); return f'{u.scheme}://{u.hostname}{u.path} [query redacted]'
            return m.group(0)
        return URL_RE.sub(strip, obj), out
    return obj, out


def omit(obj, path_steps, reason, out, label):
    """Replace the subtree at path_steps (list of keys / indices) by a marker; records path, reason and digest. Missing paths are left alone."""
    cur = obj
    for s in path_steps[:-1]:
        try: cur = cur[s]
        except (KeyError, IndexError, TypeError): return obj
    last = path_steps[-1]
    try: v = cur[last]
    except (KeyError, IndexError, TypeError): return obj
    if v is None: return obj
    out.append(dict(path=label, reason=reason, sha256=sha(canonical(v)), items=len(v) if isinstance(v, list) else None)); cur[last] = dict(omitted=reason, sha256=sha(canonical(v)))
    return obj


class Store:
    def __init__(self, root):
        self.root = Path(root)

    def path(self, digest): return self.root / digest[:2] / f'{digest}.json'
    def bytes_path(self, digest): return self.root / 'bytes' / digest[:2] / digest

    def _atomic(self, p, data):
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists():
            if p.read_bytes() != data: raise SourceRecordRefused(f'store file {p.name} exists with other bytes: refused')
            return
        tmp = p.with_name(p.name + f'.tmp{os.getpid()}')
        with open(tmp, 'wb') as f: f.write(data); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, p); fd = os.open(p.parent, os.O_RDONLY)
        try: os.fsync(fd)
        finally: os.close(fd)

    def put(self, record):
        if record.get('schema') != SCHEMA: raise SourceRecordRefused('not a raw source record: refused')
        data = canonical(record); d = sha(data); self._atomic(self.path(d), data); return d

    def get(self, digest):
        p = self.path(digest)
        if not p.exists(): raise SourceRecordRefused(f'source record {digest[:16]} is missing: refused (a projection is not a source record)')
        data = p.read_bytes()
        if sha(data) != digest: raise SourceRecordRefused(f'source record {digest[:16]} is corrupt (digest mismatch): refused')
        return json.loads(data)

    def put_bytes(self, data):
        d = sha(data); self._atomic(self.bytes_path(d), data); return d

    def get_bytes(self, digest):
        p = self.bytes_path(digest)
        if not p.exists(): raise SourceRecordRefused(f'stored bytes {digest[:16]} are missing: refused')
        data = p.read_bytes()
        if sha(data) != digest: raise SourceRecordRefused(f'stored bytes {digest[:16]} are corrupt (digest mismatch): refused')
        return data


def record(provider, kind, provider_id, request, parser, admission, source, redactions=(), missing=(), binary=False):
    return dict(schema=SCHEMA, provider=provider, kind=kind, provider_id=str(provider_id), request=request, parser=parser, admission=admission,
                source=base64.b64encode(source).decode() if binary else source, source_encoding='base64' if binary else 'json', redactions=list(redactions), missing=sorted(missing))


def source_of(rec): return base64.b64decode(rec['source']) if rec['source_encoding'] == 'base64' else rec['source']


def parse_view(obj):
    """The source object as a pinned parser sees it: every omission marker becomes None ('not materialised', never a value)."""
    if isinstance(obj, dict):
        if set(obj) == {'omitted', 'sha256'}: return None
        return {k: parse_view(v) for k, v in obj.items()}
    if isinstance(obj, list): return [parse_view(v) for v in obj]
    return obj
