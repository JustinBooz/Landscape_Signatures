"""Offline tests of the bounded provider metadata recovery (graph_pipeline/attention_lane/metadata_intake; provider_metadata_handoff.md and the m2
preflight / recovery / join reviews). No network: every transport is a fake or a local socketpair, and name resolution / outbound connects are
patched to fail. Covered: the persistent ledger (exactly-once reconciliation, interrupted reservations, per-key / probe / aggregate caps, torn tail,
hash chain, truncation anchor, missing ledger, exclusive ownership, result digest); the HTTP boundary (scheme / port / userinfo / host / path / query /
parameter allowlist), bounded decoding (exact cap, overflow, gzip bomb, lying length, truncated stream, trailing data, redirect, unsupported encoding)
and the absolute deadline against header and body trickles; Retry-After honoured in full (numeric, HTTP-date, beyond the maximum wait -> durable
deferral across restart, unparseable); every crash window of a request through the real Apple stage (before transport, after the response before its
completion, after the completion line, mid-append, between append and anchor) with zero re-requests of a completed key; mixed-request refusal;
pilot / probe review gates; authentication stop; the independent Apple and Mapillary oracle fixtures; the join's upstream compatibility (J1),
closure-consistent protection claims (J2), source-aware disagreement (J3) and the malformed-sequence boundary; and the M1-I1 output registry."""
import base64, copy, email.utils, gzip, hashlib, http.client, importlib.util, json, os, socket, sys, threading, time, zlib
from pathlib import Path
from unittest import mock
import pandas as pd, pytest
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
from metadata_intake import common as MC, budget as BU, fetch as FE, apple_tiles as AT, mapillary_meta as MM, provider as PV, join as JN, intake as IN, closure as CL, dispatch as DS

WORK = MC.WORK; REV = WORK / 'reviews/m2'
ORACLE = REV / 'apple_oracles'; MAPO = REV / 'provider_semantics'


class Crash(BaseException): pass


@pytest.fixture(autouse=True)
def no_network():
    def refuse(*a, **k): raise AssertionError('network attempted in an offline test')
    with mock.patch.object(socket, 'create_connection', refuse), mock.patch.object(socket, 'getaddrinfo', refuse), mock.patch.object(socket.socket, 'connect', refuse): yield


@pytest.fixture(autouse=True)
def scratch_registry(tmp_path, monkeypatch):
    """Every test binds its ledgers in its own scratch registry; the real registry is never touched."""
    monkeypatch.setattr(DS, 'REGISTRY', tmp_path / 'registry'); yield tmp_path / 'registry'


class Clock:
    def __init__(self, t=1.8e9): self.now = t; self.sleeps = []
    def __call__(self): return self.now
    def sleep(self, s): self.sleeps.append(float(s)); self.now += float(s)


def res(status=200, body=b'{}', outcome=None, headers=None):
    return dict(host='h', path='/p', status=status, headers=headers or {}, decoded_bytes=len(body), accounted_bytes=len(body), wire_bytes=len(body), sha256=hashlib.sha256(body).hexdigest(), outcome=outcome or ('ok' if status == 200 else f'http_{status}'), body=body, seconds=0.0)


RATE = dict(min_interval_s=1.0, backoff_s=30.0, max_wait_s=900.0, unparsed_retry_after_s=3600.0)


# ======================================================================================================================== ledger
def test_normal_completion_reconciles_exactly_once_and_resume_is_unchanged(tmp_path):
    p = tmp_path / 'l.jsonl'
    with BU.Ledger(p) as L:
        a, per = L.reserve('apple', 'tile', 't1', dict(x=1)); assert L.totals('apple') == (1, 4194304)
        L.complete(a, 100, dict(state='parsed'), result=dict(v=1)); assert L.totals('apple') == (1, 100)
    for _ in range(2):
        with BU.Ledger(p) as L:
            assert L.totals('apple') == (1, 100) and L.damage is None
            with pytest.raises(BU.LedgerRefused): L.complete(a, 0, dict(state='parsed'))
    with BU.Ledger(p) as L:
        with pytest.raises(BU.LedgerRefused): L.complete(a, 0, {})


def test_interrupted_reservations_keep_charge_slot_and_caps(tmp_path):
    p = tmp_path / 'l.jsonl'
    for _ in range(2):
        with BU.Ledger(p) as L: L.reserve('apple', 'tile', 'ta', {})
    with BU.Ledger(p) as L:
        assert L.totals('apple') == (2, 2 * 4194304) and 'ta exhausted' in L.refusal('apple', 'tile', 'ta')
        with pytest.raises(BU.BudgetExhausted): L.reserve('apple', 'tile', 'ta', {})
        for i in range(16): L.reserve('mapillary', 'probe', f'probe_{i}', {})
        with pytest.raises(BU.BudgetExhausted, match='probe'): L.reserve('mapillary', 'probe', 'probe_x', {})
    caps = dict(apple=dict(attempts=9, bytes=10, per_attempt_bytes=6, per_key_attempts=2), mapillary=dict(attempts=9, bytes=10, per_attempt_bytes=6, per_key_attempts=2, probe_attempts=2), total=dict(attempts=18, bytes=20))
    q = tmp_path / 's.jsonl'
    with BU.Ledger(q, caps=caps) as L: a, _ = L.reserve('apple', 'tile', 'a', {})
    with BU.Ledger(q, caps=caps) as L:
        with pytest.raises(BU.BudgetExhausted): L.reserve('apple', 'tile', 'b', {})   # the interrupted reservation still holds its 6 B
        L.complete(a, 1, {}); L.reserve('apple', 'tile', 'b', {})                     # reconciliation restores bytes, never the attempt slot
        assert L.totals('apple') == (2, 7)


def test_torn_tail_refuses_without_appending_or_truncating(tmp_path):
    p = tmp_path / 'l.jsonl'
    with BU.Ledger(p) as L: L.reserve('apple', 'tile', 'ta', {})
    with p.open('ab') as f: f.write(b'{"event":"reserve","attempt":')
    before = p.read_bytes()
    with BU.Ledger(p) as L:
        assert 'torn' in L.damage
        with pytest.raises(BU.LedgerRefused): L.reserve('apple', 'tile', 'tb', {})
        with pytest.raises(BU.LedgerRefused): L.complete(1, 0, {})
    assert p.read_bytes() == before


def test_chain_edit_truncation_missing_ledger_and_result_digest_refuse(tmp_path):
    p = tmp_path / 'l.jsonl'
    with BU.Ledger(p) as L:
        for k in ('a', 'b', 'c'): x, _ = L.reserve('apple', 'tile', k, {}); L.complete(x, 5, dict(state='parsed'), result=dict(k=k))
    good = p.read_bytes(); lines = good.split(b'\n')
    p.write_bytes(good.replace(b'"measured_bytes": 5', b'"measured_bytes": 4', 1))
    with BU.Ledger(p) as L: assert L.damage and 'chain' in L.damage or 'digest' in L.damage or 'anchor' in L.damage
    p.write_bytes(b'\n'.join(lines[:4]) + b'\n')   # truncated to an earlier line boundary: the anchor is ahead
    with BU.Ledger(p) as L: assert 'truncated' in L.damage
    ev = json.loads(lines[1]); ev['result'] = dict(k='other'); p.write_bytes(lines[0] + b'\n' + json.dumps(ev, sort_keys=True).encode() + b'\n')
    with BU.Ledger(p) as L: assert L.damage
    p.unlink()
    with BU.Ledger(p) as L: assert 'missing' in L.damage
    q = tmp_path / 'r.jsonl'   # digest mismatch with a consistent chain and anchor
    with BU.Ledger(q) as L: x, _ = L.reserve('apple', 'tile', 'a', {})
    ev = dict(event='complete', attempt=x, provider='apple', key='a', measured_bytes=1, record={}, result=dict(v=1), result_sha256='0' * 64, next_allowed=None, at='')
    with BU.Ledger(q) as L: L._append(ev)
    with BU.Ledger(q) as L: assert 'digest' in L.damage


def test_in_process_events_equal_their_reloaded_form(tmp_path):
    p = tmp_path / 'l.jsonl'
    with BU.Ledger(p) as L: a, _ = L.reserve('apple', 'tile', 'k', dict(z=1, a=2)); L.complete(a, 1, dict(z=1, a=dict(y=1, b=2)), result=dict(z=[dict(y=1, b=2)], a=1)); mem = L.events
    with BU.Ledger(p) as L: assert L.events == mem and [list(e) for e in L.events] == [list(e) for e in mem] and list(mem[1]['result']) == ['a', 'z']   # same values and key order


def test_crash_between_append_and_anchor_is_accepted_and_exclusive_ownership(tmp_path):
    p = tmp_path / 'l.jsonl'
    with BU.Ledger(p) as L:
        x, _ = L.reserve('apple', 'tile', 'a', {})
        with mock.patch.object(BU.Ledger, '_write_anchor', side_effect=Crash):
            with pytest.raises(Crash): L.complete(x, 3, dict(state='parsed'), result=1)
    with BU.Ledger(p) as L:
        assert L.damage is None and L.totals('apple') == (1, 3)   # the ledger is ahead of its anchor by complete lines: accepted
        with pytest.raises(BU.LedgerRefused, match='owned by another process'): BU.Ledger(p)


# ======================================================================================================================== fetch
class SockConn:
    """A connection whose response is served by `script(peer_socket)` over a local socketpair (no network); counts requests."""
    made = []
    def __init__(self, script, host, timeout): self.script, self.host, self.sock, self.raw, self.requests = script, host, None, None, []; SockConn.made.append(self)
    def request(self, method, target, headers=None):
        self.requests.append((method, target, dict(headers or {}))); a, b = socket.socketpair(); self.sock = self.raw = a; self.peer = b
        threading.Thread(target=self._serve, daemon=True).start()
    def _serve(self):
        try: self.script(self.peer)
        except OSError: pass
    def getresponse(self):
        r = http.client.HTTPResponse(self.sock, method='GET'); r.begin(); return r
    def close(self):
        for s in (self.sock, getattr(self, 'peer', None)):
            try: s and s.close()
            except OSError: pass


def serve(body, headers=None, status='200 OK', chunked=False, length=None, gz=False, trickle_header=0.0, trickle_body=0.0):
    def script(s):
        b = gzip.compress(body) if gz else body
        h = [f'HTTP/1.1 {status}'] + [f'{k}: {v}' for k, v in (headers or {}).items()] + (['Content-Encoding: gzip'] if gz else [])
        h += ['Transfer-Encoding: chunked'] if chunked else [f'Content-Length: {len(b) if length is None else length}']
        head = ('\r\n'.join(h) + '\r\n\r\n').encode()
        if trickle_header:
            for c in head: s.sendall(bytes([c])); time.sleep(trickle_header)
        else: s.sendall(head)
        if chunked: payload = b''.join(f'{len(b[i:i + 1000]):x}\r\n'.encode() + b[i:i + 1000] + b'\r\n' for i in range(0, len(b), 1000)) + b'0\r\n\r\n'
        else: payload = b
        if trickle_body:
            for c in payload: s.sendall(bytes([c])); time.sleep(trickle_body)
        else: s.sendall(payload)
        s.shutdown(socket.SHUT_WR); time.sleep(0.2)
    return script


ALLOWED = {('https', 'graph.mapillary.com', '/images'): frozenset({'image_ids', 'fields'})}


def fetch(script, cap=64, deadline=5.0, url='https://graph.mapillary.com/images', params=None):
    SockConn.made = []
    return FE.get(url, params if params is not None else {'image_ids': '1', 'fields': 'id'}, {'Authorization': 'OAuth FAKE_TOKEN_SENTINEL'}, ALLOWED, cap, deadline_s=deadline, read_timeout=5.0, connection_factory=lambda h, t: SockConn(script, h, t))


def test_endpoint_boundary_refuses_before_any_transport():
    for url, params in [('http://graph.mapillary.com/images', None), ('https://graph.mapillary.com:444/images', None), ('https://u:p@graph.mapillary.com/images', None), ('https://evil.example/images', None),
                        ('https://graph.mapillary.com/images/thumb', None), ('https://graph.mapillary.com/images?access_token=x', None), ('https://graph.mapillary.com/images', {'image_ids': '1', 'access_token': 'x'}), ('https://graph.mapillary.com/images#f', None)]:
        with pytest.raises(RuntimeError, match='refused'): fetch(serve(b'{}'), url=url, params=params)
        assert SockConn.made == []
    r = fetch(serve(b'{}'), url='https://graph.mapillary.com:443/images'); assert r['outcome'] == 'ok'


def test_exact_cap_overflow_bomb_and_accounting():
    r = fetch(serve(b'x' * 64), cap=64); assert r['outcome'] == 'ok' and r['body'] == b'x' * 64 and r['decoded_bytes'] == r['accounted_bytes'] == 64   # end established by Content-Length
    r = fetch(serve(b'x' * 64, chunked=True), cap=64); assert r['outcome'] == 'overflow' and r['body'] is None and r['decoded_bytes'] == r['accounted_bytes'] == 64   # end not established without decoding further
    r = fetch(serve(b'x' * 63, gz=True), cap=64); assert r['outcome'] == 'ok' and r['body'] == b'x' * 63
    for kw in (dict(), dict(gz=True), dict(chunked=True), dict(gz=True, chunked=True)):
        r = fetch(serve(b'x' * 4096, **kw), cap=64); assert r['outcome'] == 'overflow' and r['body'] is None and r['decoded_bytes'] <= 64 and r['accounted_bytes'] == r['decoded_bytes']
    r = fetch(serve(b'\0' * 20_000_000, gz=True), cap=65536); assert r['outcome'] == 'overflow' and r['decoded_bytes'] == r['accounted_bytes'] == 65536 and r['wire_bytes'] < 200_000   # a gzip bomb stops at the cap
    r = fetch(serve(b'x' * 10, length=50), cap=64); assert r['outcome'].startswith('read_failed') and r['body'] is None and r['accounted_bytes'] == r['decoded_bytes'] == 10   # lying Content-Length; the 10 decoded bytes are charged
    r = fetch(serve(b'x' * 100, length=20), cap=64); assert r['outcome'] == 'ok' and r['body'] == b'x' * 20   # extra bytes beyond the stated length are never read
    trunc = gzip.compress(b'y' * 1000)[:-12]
    def tscript(s): s.sendall(b'HTTP/1.1 200 OK\r\nContent-Encoding: gzip\r\nContent-Length: %d\r\n\r\n' % len(trunc) + trunc); s.shutdown(socket.SHUT_WR); time.sleep(0.2)
    r = fetch(tscript, cap=4096); assert r['outcome'] == 'read_failed:truncated_compressed_stream' and r['body'] is None and r['accounted_bytes'] == r['decoded_bytes']
    tail = gzip.compress(b'z' * 10) + b'GARBAGE'
    def gscript(s): s.sendall(b'HTTP/1.1 200 OK\r\nContent-Encoding: gzip\r\nContent-Length: %d\r\n\r\n' % len(tail) + tail); s.shutdown(socket.SHUT_WR); time.sleep(0.2)
    r = fetch(gscript, cap=4096); assert r['outcome'] == 'read_failed:trailing_data_after_compressed_stream' and r['body'] is None
    r = fetch(serve(b'x' * 10, headers={'Content-Encoding': 'br'}), cap=64); assert r['outcome'] == 'unsupported_content_encoding' and r['decoded_bytes'] == 0
    r = fetch(serve(b'moved', status='302 Found', headers={'Location': 'https://cdn.example/img.jpg'}), cap=64); assert r['outcome'] == 'redirect_refused' and r['redirect_host'] == 'cdn.example' and r['decoded_bytes'] == 0 and r['body'] is None
    r = fetch(serve(b'{"error":{}}', status='429 Too Many Requests', headers={'Retry-After': '120'}), cap=64); assert r['outcome'] == 'http_429' and r['headers']['retry-after'] == '120'
    assert 'FAKE_TOKEN_SENTINEL' not in json.dumps(FE.record(r)) and 'body' not in FE.record(r)


def test_absolute_deadline_against_header_and_body_trickles():
    for kw in (dict(trickle_header=0.05), dict(trickle_body=0.05)):
        t0 = time.monotonic(); r = fetch(serve(b'x' * 200, **kw), cap=4096, deadline=0.4); el = time.monotonic() - t0
        assert r['outcome'] == 'deadline' and el < 1.5 and r['body'] is None and r['accounted_bytes'] == r['decoded_bytes']


# ======================================================================================================================== retry-after / one logical key
def _loop(L, responses, clock, key='k', kind='tile', provider='apple', rate=RATE, calls=None):
    calls = [] if calls is None else calls
    def call(per): calls.append(clock()); return responses[min(len(calls) - 1, len(responses) - 1)]
    def interpret(r): c = PV.classify(r); return ('parsed' if c == 'ok' else c), dict(n=len(calls)), r['outcome']
    return PV.attempt_loop(L, provider, kind, key, dict(k=key), call, interpret, rate, lambda m: None, clock.sleep, clock), calls


def test_retry_after_numeric_and_http_date_are_honoured_in_full(tmp_path):
    for i, hdr in enumerate(['120', None]):
        clock = Clock()
        if hdr is None: hdr = email.utils.formatdate(clock() + 120, usegmt=True)
        with BU.Ledger(tmp_path / f'l{i}.jsonl') as L:
            (state, comp, H), calls = _loop(L, [res(429, headers={'retry-after': hdr}), res(200)], clock)
        assert state == 'parsed' and len(calls) == 2 and calls[1] - calls[0] >= 119.0 and comp['attempt'] == 2


def test_long_server_delay_defers_durably_across_restart(tmp_path):
    clock = Clock(); p = tmp_path / 'l.jsonl'; calls = []
    with BU.Ledger(p) as L:
        with pytest.raises(BU.ProviderDeferred) as ex: _loop(L, [res(503, headers={'retry-after': '7200'}), res(200)], clock, calls=calls)
    assert len(calls) == 1 and ex.value.wait >= 7199
    with BU.Ledger(p) as L:   # a restart cannot shorten it, for this key or any other key of the provider
        with pytest.raises(BU.ProviderDeferred): _loop(L, [res(200)], clock, calls=calls)
        with pytest.raises(BU.ProviderDeferred): _loop(L, [res(200)], clock, key='other', calls=calls)
        (s, comp, H), _ = _loop(L, [res(200)], clock, provider='mapillary', kind='batch', key='m')   # another provider is not delayed by it (only spaced)
    assert len(calls) == 1
    clock.now += 7300
    with BU.Ledger(p) as L: (state, comp, H), _ = _loop(L, [res(200)], clock, calls=calls)
    assert state == 'parsed' and len(calls) == 2 and calls[1] - calls[0] >= 7200


def test_transient_backoff_unparsed_delay_and_terminal_retry_after(tmp_path):
    clock = Clock()
    with BU.Ledger(tmp_path / 'a.jsonl') as L: (state, comp, H), calls = _loop(L, [res(500), res(200)], clock)
    assert state == 'parsed' and calls[1] - calls[0] >= 30.0
    clock = Clock(); p = tmp_path / 'b.jsonl'
    with BU.Ledger(p) as L:
        with pytest.raises(BU.ProviderDeferred) as ex: _loop(L, [res(429, headers={'retry-after': 'soon-ish'}), res(200)], clock)
    assert ex.value.wait >= 3599
    clock = Clock()
    with BU.Ledger(tmp_path / 'c.jsonl') as L:
        (s1, _, _), c1 = _loop(L, [res(404, headers={'retry-after': '60'})], clock, key='k1')
        (s2, _, _), c2 = _loop(L, [res(200)], clock, key='k2')
    assert s1 == 'final_failure' and c2[0] - c1[0] >= 60.0   # a server delay on a terminal response still holds for the next key


def test_attempt_ceiling_after_two_transient_failures_and_no_retry_of_terminal(tmp_path):
    clock = Clock(); p = tmp_path / 'l.jsonl'
    with BU.Ledger(p) as L: (state, comp, H), calls = _loop(L, [res(500), res(502), res(200)], clock)
    assert state == 'unresolved_attempts_exhausted' and len(calls) == 2
    with BU.Ledger(p) as L: (state, comp, H), calls = _loop(L, [res(200)], clock)
    assert state == 'unresolved_attempts_exhausted' and calls == []
    with BU.Ledger(p) as L: (state, comp, H), calls = _loop(L, [res(404), res(200)], clock, key='t')
    assert state == 'final_failure' and len(calls) == 1
    with BU.Ledger(p) as L: (state, comp, H), calls = _loop(L, [res(200)], clock, key='t')
    assert state == 'final_failure' and calls == []   # never re-requested to select a favourable response
    with BU.Ledger(p) as L:
        with pytest.raises(RuntimeError, match='another request identity'): PV.attempt_loop(L, 'apple', 'tile', 't', dict(k='changed'), None, None, RATE, print, clock.sleep, clock)


# ======================================================================================================================== Apple stage end to end
def _oracle(name):
    m = json.loads((ORACLE / 'fixture_manifest.json').read_text()); c = next(c for c in m['cases'] if c['name'] == name); return c, (ORACLE / c['path']).read_bytes()


def make_work(tmp_path, n_map=120, name='work', register=True, network=True):
    """A synthetic WORK root: provider manifest + one-tile Apple request manifest (the oracle request) + a small Mapillary manifest; a recipe whose
    authorization ledger lives OUTSIDE every output root, registered once in the scratch registry."""
    w = tmp_path / name; (w / 'reviews').mkdir(parents=True); c, _ = _oracle('valid_selected_with_foreign_sentinel'); q = c['request']
    pd.DataFrame([dict(pano_id=q['pano_id'], build_id=q['build_id'], day=q['expected_capture_timestamp_utc'][:10], source_id='syn_apple_1', tile_x=q['tile_x'], tile_y=q['tile_y'], zoom=17, expected_captured_at_utc=q['expected_capture_timestamp_utc'], timestamp_comparison='exact_ms', timestamp_source_sha256='0' * 64)]).to_parquet(w / 'reviews/apple.parquet', index=False)
    pd.DataFrame(dict(source_id=[str(10 ** 15 + i) for i in range(n_map)], sequence_id=[f'S{i // 40}' for i in range(n_map)], provenance_path='syn')).to_parquet(w / 'reviews/map.parquet', index=False)
    files = {rel: MC.sha_file(w / rel) for rel in ('reviews/apple.parquet', 'reviews/map.parquet')}; (w / 'pm.json').write_text(json.dumps(dict(files=files, new_images=False, experiment_authorized=False, authorization=name)))   # one synthetic authorization per work root
    recipe = dict(provider=dict(manifest='pm.json', manifest_sha256=MC.sha_file(w / 'pm.json'), apple=dict(requests='reviews/apple.parquet', requests_sha256=files['reviews/apple.parquet'], endpoint='https://gspe76-ssl.ls.apple.com/api/tile?', pilot_max_tiles=4),
                                mapillary=dict(requests='reviews/map.parquet', requests_sha256=files['reviews/map.parquet'], expected_ids=n_map, batch_size=50, base_fields=MM.BASE_FIELDS, probe_fields=MM.PROBE_FIELDS), rate=RATE, timeouts=dict(connect_timeout=1.0, read_timeout=1.0, deadline_s=2.0), caps=BU.CAPS,
                                dispatch=f'syn-dispatch-{name}', ledger=dict(path=str(tmp_path / f'dispatch_{name}' / 'request_ledger.jsonl'), registered_state=dict(events=0, head=BU.GENESIS)), network_authorized=network))
    if register: DS.register(recipe, log=lambda m: None)
    return w, recipe


def LEDGER(recipe): return Path(recipe['provider']['ledger']['path'])
def ANCHOR(recipe): return DS.anchor_file(recipe)


class AppleHTTP:
    def __init__(self, body, crash_at=None): self.body, self.calls, self.crash_at, self.headers_seen = body, 0, crash_at, []
    def __call__(self, url, params, headers, allowed, per, **kw):
        FE.check_endpoint(url, params, allowed); self.calls += 1; self.headers_seen.append(dict(headers))
        if self.crash_at == self.calls: raise Crash('crash before transport')
        return res(200, self.body)


def apple_run(w, recipe, out, phase, http, clock, log=lambda m: None):
    return PV.apple(recipe, 'r' * 64, out, phase, log=log, http=http, sleep=clock.sleep, clock=clock, work=w)


def _review(out, decision='continue'):
    p = out / 'provider_apple' / 'pilot_report.json'; (out / 'provider_apple' / 'pilot_review.json').write_text(json.dumps(dict(decision=decision, pilot_report_sha256=MC.sha_file(p))))


def test_apple_pilot_rest_finalise_and_resume_with_zero_rerequests_and_no_secret(tmp_path):
    w, recipe = make_work(tmp_path); out = tmp_path / 'out'; c, body = _oracle('valid_selected_with_foreign_sentinel'); clock = Clock(); http = AppleHTTP(body)
    with pytest.raises(RuntimeError, match='pilot report'): apple_run(w, recipe, out, 'rest', http, clock)
    rep = apple_run(w, recipe, out, 'pilot', http, clock); assert http.calls == 1 and rep['tiles'][0]['state'] == 'parsed' and rep['tiles'][0]['outcome_states'] == {'selected': 1}
    (out / 'provider_apple' / 'pilot_review.json').write_text(json.dumps(dict(decision='continue', pilot_report_sha256='0' * 64)))
    with pytest.raises(RuntimeError, match='does not approve'): apple_run(w, recipe, out, 'rest', http, clock)
    _review(out); rec = apple_run(w, recipe, out, 'rest', http, clock); assert http.calls == 1 and rec['states'] == {'selected': 1} and rec['selected_camera_rows'] == 6
    digests = {p.name: MC.sha_file(p) for p in (out / 'provider_apple').glob('*.parquet')}
    rec2 = apple_run(w, recipe, out, 'rest', http, clock); assert http.calls == 1 and {p.name: MC.sha_file(p) for p in (out / 'provider_apple').glob('*.parquet')} == digests
    P = pd.read_parquet(out / 'provider_apple/apple_selected_panos.parquet'); C = pd.read_parquet(out / 'provider_apple/apple_selected_cameras.parquet'); e = c['expected_original_selected_values']
    assert P.raw_yaw.tolist() == [e['tile_position']['yaw']] and json.loads(P.camera_metadata_idx[0]) == e['camera_metadata_idx'] and C.camera_number.tolist() == [x['camera_number'] for x in e['selected_cameras']]
    secret = http.headers_seen[0]['maps-auth-token']; blob = b''.join(p.read_bytes() for p in out.rglob('*') if p.is_file())
    assert secret.encode() not in blob and not any(str(v).encode() in blob for v in c['forbidden_nonidentity_numeric_values'] if len(str(v)) > 5)


@pytest.mark.parametrize('window', ['before_transport', 'after_response_before_completion', 'after_completion_line', 'mid_append', 'between_append_and_anchor'])
def test_apple_crash_windows_never_rerequest_a_completed_key(tmp_path, window):
    w, recipe = make_work(tmp_path); out = tmp_path / 'out'; _, body = _oracle('valid_selected_with_foreign_sentinel'); clock = Clock(); http = AppleHTTP(body, crash_at=1 if window == 'before_transport' else None)
    patches = []
    if window == 'after_response_before_completion': patches.append(mock.patch.object(PV, 'apple_interpret', lambda AT_, t, exp: (lambda r: (_ for _ in ()).throw(Crash('crash while interpreting')))))
    if window == 'after_completion_line': log = lambda m: (_ for _ in ()).throw(Crash('crash after completion')) if '-> parsed' in m else None
    else: log = lambda m: None
    real_write = os.write
    if window == 'mid_append':
        def torn(fd, data):
            if b'"event": "complete"' in data: real_write(fd, data[:len(data) // 2]); raise Crash('crash mid append')
            return real_write(fd, data)
        patches.append(mock.patch.object(BU.os, 'write', torn))
    if window == 'between_append_and_anchor':
        orig = BU.Ledger._write_anchor
        def anchor(self):
            if self.events and self.events[-1]['event'] == 'complete': raise Crash('crash before the anchor update')
            return orig(self)
        patches.append(mock.patch.object(BU.Ledger, '_write_anchor', anchor))
    for p in patches: p.start()
    try:
        with pytest.raises(Crash): apple_run(w, recipe, out, 'pilot', http, clock, log)
    finally:
        for p in patches: p.stop()
    assert http.calls == 1; ledger = LEDGER(recipe); before = ledger.read_bytes()
    if window == 'mid_append':
        with pytest.raises(RuntimeError, match='torn'): apple_run(w, recipe, out, 'pilot', http, clock)
        assert http.calls == 1 and ledger.read_bytes() == before; return
    rep = apple_run(w, recipe, out, 'pilot', http, clock); t = rep['tiles'][0]
    if window in ('after_completion_line', 'between_append_and_anchor'):
        assert http.calls == 1 and t['state'] == 'parsed' and [a['attempt'] for a in t['attempts']] == [1]   # the completed key is not requested again
    else:
        assert http.calls == 2 and t['state'] == 'parsed' and t['attempts'][0]['state'] == 'interrupted_reservation_retained' and t['attempts'][0]['reserved_bytes'] == 4194304
        assert rep['accounting'] == dict(attempts=2, accounted_bytes=4194304 + len(body))
    apple_run(w, recipe, out, 'pilot', http, clock); assert http.calls == (1 if window in ('after_completion_line', 'between_append_and_anchor') else 2)


def test_missing_ledger_mixed_resume_and_auth_stop(tmp_path):
    w, recipe = make_work(tmp_path); out = tmp_path / 'out'; _, body = _oracle('valid_selected_with_foreign_sentinel'); clock = Clock(); http = AppleHTTP(body)
    apple_run(w, recipe, out, 'pilot', http, clock); _review(out)
    r2 = copy.deepcopy(recipe); r2['provider']['apple']['pilot_max_tiles'] = 3   # another config identity for the same key
    with pytest.raises(RuntimeError, match='another request identity'): apple_run(w, r2, out, 'pilot', http, clock)
    L = LEDGER(recipe); L.rename(L.with_name('moved.jsonl'))
    with pytest.raises(RuntimeError, match='missing'): apple_run(w, recipe, out, 'rest', http, clock)
    for f in (Path(str(L) + '.anchor.json'),): f.exists() and f.unlink()   # the files next to the ledger do not matter: the registry anchor still records the history
    with pytest.raises(RuntimeError, match='missing'): apple_run(w, recipe, tmp_path / 'other_root', 'pilot', http, clock)
    ANCHOR(recipe).unlink()
    with pytest.raises(RuntimeError, match='registry anchor'): apple_run(w, recipe, out, 'rest', http, clock)
    assert http.calls == 1
    w2, rec2 = make_work(tmp_path, name='auth'); out2 = tmp_path / 'out2'; calls = []
    def h(*a, **k): calls.append(1); return res(401, b'{}')
    rep = apple_run(w2, rec2, out2, 'pilot', h, clock); assert rep['tiles'][0]['state'] == 'auth_failure' and len(calls) == 1
    rep = apple_run(w2, rec2, tmp_path / 'out3', 'pilot', h, clock); assert len(calls) == 1   # the stop holds for every output root


def test_apple_oracle_fixtures_dispositions_and_no_sentinel_leak():
    m = json.loads((ORACLE / 'fixture_manifest.json').read_text()); want = dict(valid_selected_with_foreign_sentinel='selected', wrong_build='revision_mismatch', same_day_wrong_millisecond='timestamp_mismatch', missing_timestamp='timestamp_mismatch',
        camera_reference_out_of_bounds='invalid_camera_reference', negative_camera_reference='invalid_camera_reference', missing_camera_references='invalid_camera_reference', build_reference_out_of_bounds='invalid_build_reference', negative_build_reference='invalid_build_reference',
        duplicate_exact_identity_conflicting_content='duplicate_inconsistent', requested_id_absent='missing_from_tile', malformed_wire=None)
    for c in m['cases']:
        body = (ORACLE / c['path']).read_bytes(); assert hashlib.sha256(body).hexdigest() == c['sha256']; q = c['request']; t = (q['tile_x'], q['tile_y'])
        exp = {int(q['pano_id']): dict(build_id=int(q['build_id']), timestamp_ms=int(q['expected_timestamp_ms']), source_id='x')}
        if want[c['name']] is None:
            with pytest.raises(AT.MalformedTile): AT.select(body, t, exp)
            continue
        state, result, note = PV.apple_interpret(AT, t, exp)(res(200, body)); o = result['outcomes'][q['pano_id']]['state']
        assert o == want[c['name']] and len(result['selected']) == c['expected_selected_count'], c['name']
        blob = json.dumps(result); assert not any(json.dumps(v) in blob for v in c['forbidden_nonidentity_numeric_values'])


# ======================================================================================================================== Mapillary stage end to end
class MapHTTP:
    def __init__(self, ids): self.calls = []; self.ids = ids
    def __call__(self, url, params, headers, allowed, per, **kw):
        FE.check_endpoint(url, params, allowed); assert headers == {'Authorization': 'OAuth FAKE_MAP_TOKEN'}; ids = params['image_ids'].split(','); fields = params['fields'].split(','); self.calls.append(fields)
        if 'rotation' in fields: return res(400, json.dumps(dict(error=dict(type='OAuthException', code=100, message='Tried accessing nonexisting field (rotation) ECHO'))).encode())
        rows = []
        for i in ids:
            r = dict(id=i, camera_type='perspective', camera_parameters=[0.7, 0.01, -0.02], sequence=f'S{(int(i) - 10 ** 15) // 40}', captured_at=1690000000123, make='m', model='x', height=10, width=20, is_pano=False)
            r.update(computed_rotation=[0.1, 0.2, 0.3], creator=dict(id='77', username='SENTINEL_USER'), thumb_1024_url='https://SENTINEL/thumb')
            rows.append({k: v for k, v in r.items() if k in fields or k == 'id'})
        return res(200, json.dumps(dict(data=rows)).encode())


def test_mapillary_probe_review_refresh_finalise_and_no_secret(tmp_path):
    w, recipe = make_work(tmp_path); out = tmp_path / 'out'; clock = Clock(); ids = [str(10 ** 15 + i) for i in range(120)]; http = MapHTTP(ids)
    run = lambda phase: PV.mapillary(recipe, 'r' * 64, out, phase, log=lambda m: None, http=http, sleep=clock.sleep, clock=clock, tok='FAKE_MAP_TOKEN', work=w)
    with pytest.raises(RuntimeError, match='probe report'): run('refresh')
    rep = run('probe'); assert len(http.calls) == 12 and rep['useful_new_fields'] == ['computed_rotation', 'creator']
    p = {x['key']: x for x in rep['probes']}; assert p['probe_rotation']['state'] == 'final_failure' and p['probe_rotation']['error']['code'] == 100 and p['probe_altitude']['field_returned'] is False
    run('probe'); assert len(http.calls) == 12   # probes are never repeated
    (out / 'provider_mapillary/probe_review.json').write_text(json.dumps(dict(decision='skip', probe_report_sha256=MC.sha_file(out / 'provider_mapillary/probe_report.json'))))
    with pytest.raises(RuntimeError, match='does not approve'): run('refresh')
    (out / 'provider_mapillary/probe_review.json').write_text(json.dumps(dict(decision='refresh', probe_report_sha256=MC.sha_file(out / 'provider_mapillary/probe_report.json'))))
    rec = run('refresh'); assert len(http.calls) == 15 and rec['states'] == {'returned': 120}
    R = pd.read_parquet(out / 'provider_mapillary/mapillary_returned_metadata.parquet'); v = json.loads(R['values'][0]); assert v['creator'] == '77' and v['computed_rotation'] == [0.1, 0.2, 0.3] and set(v) <= set(MM.BASE_FIELDS + ['computed_rotation', 'creator'])
    run('refresh'); assert len(http.calls) == 15
    blob = b''.join(q.read_bytes() for q in out.rglob('*') if q.is_file())
    for s in (b'FAKE_MAP_TOKEN', b'SENTINEL', b'ECHO'): assert s not in blob


def test_mapillary_offline_parser_oracles():
    spec = importlib.util.spec_from_file_location('codex_mapillary_oracles', MAPO / 'run_offline_mapillary_oracles.py'); rv = importlib.util.module_from_spec(spec); spec.loader.exec_module(rv)
    fx = json.loads((MAPO / 'offline_mapillary_fixtures.json').read_text())
    for c in fx['parser_cases']: r = rv.check_case(MM, c); assert r['passed'], (c['name'], r['findings'])


def test_malformed_sequence_never_becomes_a_value_or_edge():
    body = json.dumps(dict(data=[dict(id='1', sequence=[]), dict(id='2', sequence={}), dict(id='3', sequence=None), dict(id='4', sequence='SEQ_OK'), dict(id='5', sequence='None')])).encode()
    recs, st = MM.parse(res(200, body), ['1', '2', '3', '4', '5'], ['id', 'sequence'])
    assert recs['1'] == {'id': '1'} and recs['2'] == {'id': '2'} and recs['3'] == {'id': '3'} and recs['4']['sequence'] == 'SEQ_OK' and 'sequence' not in recs['5']
    assert set(st['malformed_fields']) == {'1', '2', '5'}
    T = pd.DataFrame(dict(provider_id=list('12345'), d3_capture=[f'c{i}' for i in '12345']))
    R = pd.DataFrame(dict(provider_id=list('12345'), values=[json.dumps(recs[i]) for i in '1234'] + [json.dumps(dict(id='5', sequence=[]))]))   # the last row bypasses the parser: the join guard alone
    links = JN.refresh_links(T, R); assert links.key.tolist() == ['seq:SEQ_OK']


# ======================================================================================================================== join
def _integration():
    fx = json.loads((MAPO / 'offline_mapillary_fixtures.json').read_text())['integration_case']; ca, new = fx['cached'], fx['new']
    T = pd.DataFrame([dict(provider_id=c['provider_id'], d3_capture=c['capture'], split=c['split'], source='synthetic_cached', row_identity=c['source_sha256'], sequence_id=c['sequence'], join_sequence_id=c['sequence'], join_row_identity=c['source_sha256'], join_provenance_path='syn', raw_sequence_group=f'seq:{c["sequence"]}', quarantined=False) for c in ca])
    L = pd.DataFrame([dict(image_id=c['provider_id'], row_identity=c['source_sha256'], intrinsics_source_path=c['retrieved_by'], sequence_source_path=c['retrieved_by'], sequence=c['sequence'], census_tile_sequence_id=c['sequence'], captured_at=float(c['captured_at']), camera_type=c['camera_type'], make=None, model=None, focal=c['camera_parameters'][0], k1=c['camera_parameters'][1], k2=c['camera_parameters'][2]) for c in ca])
    R = pd.DataFrame([dict(provider_id=n['provider_id'], batch='batch_000', attempt=7, response_sha256=n['response_sha256'], retrieved_by=n['retrieved_by'], fields_requested='', values=json.dumps({k: v for k, v in n.items() if k not in ('provider_id', 'retrieved_by', 'response_sha256')}), malformed_fields='{}') for n in new])
    C = pd.DataFrame([dict(capture=c['capture'], provider='mapillary', split=c['split'], n_splits=1, capture_component=c['capture'], setting=c['capture'], group=c['capture']) for c in ca])
    return fx, T, L, R, C


def test_cached_and_new_values_are_preserved_with_source_aware_flags_and_the_combined_closure():
    fx, T, L, R, C = _integration(); e = fx['expected']; A, B = T.provider_id.tolist()
    Obs = JN.mapillary_observations(T, L, R); D = JN.disagreements(Obs, [A, B], {A: 'returned', B: 'returned'}).set_index('provider_id')
    sa = json.loads(D.sequence_sources[A]); assert sorted({v for s in sa.values() for v in s}) == sorted(json.dumps(x) for x in e['both_sequence_values_for_A']) and sa['m2_refresh'] == ['"SEQ_NEW"'] and sa['roles'] == ['"SEQ_OLD"']
    assert sorted(int(json.loads(v)) for s in json.loads(D.captured_at_sources[A]).values() for v in s) == e['both_timestamps_for_A'] and D.captured_at_refresh_status[A] == 'disagrees'
    assert D.focal_disagrees_across_sources[A] and D.focal_refresh_status[A] == 'disagrees' and not D.k1_disagrees_across_sources[A] and D.sequence_refresh_status[A] == 'disagrees'
    for f in ('sequence', 'captured_at', 'focal', 'k1', 'k2'): assert D[f'{f}_refresh_status'][B] == 'missing_in_refresh' and not D[f'{f}_disagrees_across_sources'][B]
    assert D.camera_type_refresh_status[B] == 'agrees'
    assert set(Obs[Obs.source == 'm2_refresh'].origin) == {n['response_sha256'] for n in fx['new']} and set(Obs[Obs.source != 'm2_refresh'].source_row) == {c['source_sha256'] for c in fx['cached']}   # distinct retrieval provenance
    Cq0, _, _, n0 = JN.combined_closure(C, T, L, R.iloc[0:0]); Cq, K, crec, n1 = JN.combined_closure(C, T, L, R)
    assert not Cq0.quarantined.any() and n0 == 0 and Cq.quarantined.all() and n1 == 1 and Cq.split.tolist() == C.split.tolist()
    MO = pd.DataFrame(dict(provider_id=[A, B], state='returned', batch='batch_000', attempt_used=7, response_sha256=['3' * 64, '4' * 64]))
    J = JN.mapillary_join(T, MO, R, D.reset_index(), Cq).set_index('provider_id')
    assert J.quarantined.all() and not J.baseline_intake_quarantined.any() and not J.camera_qualified.any() and not J.verified_campaign.any() and set(J.index) == {A, B}


def test_returned_sequence_equal_to_roles_but_not_join_or_lens_stays_a_disagreement():
    fx, T, L, R, C = _integration(); A = T.provider_id[0]
    T.loc[0, 'join_sequence_id'] = 'SEQ_JOIN'; R.loc[0, 'values'] = json.dumps(dict(sequence='SEQ_OLD'))
    D = JN.disagreements(JN.mapillary_observations(T, L, R), [A], {A: 'returned'}).set_index('provider_id')
    assert D.sequence_disagrees_across_sources[A] and D.sequence_refresh_status[A] == 'agrees_with_some_cached'


def test_closure_consistent_d3_effect_and_cohort_support():
    fx, T, L, R, C = _integration(); a, b = C.capture.tolist()
    P = pd.DataFrame(dict(capture_a=[a], capture_b=['zz'], qualification=['established'])); O = pd.DataFrame(dict(pair_id=['p1'], context=[a], target=['zz']))
    prot = {p: dict(principal_fit=['p1'], principal_eval=[]) for p in ('represented', 'excluded_settings')}
    Cq0, _, c0, _ = JN.combined_closure(C, T, L, R.iloc[0:0]); Cq1, _, c1, _ = JN.combined_closure(C, T, L, R)
    e0 = IN.d3_effect(Cq0, P, O, prot); e1 = IN.d3_effect(Cq1, P, O, prot)
    assert e0['established_pairs_touching_quarantine'] == 0 and e1['established_pairs_touching_quarantine'] == 1 and e1['represented_principal_fit']['touching_quarantine'] == 1
    s = IN.cohort_support(c1, e1); assert s['quarantined_captures'] == 2 and s['quarantined_components'] == 1 and s['d3_effect'] == e1 and s['ready'] is False


def _stage(folder, name, rsha, inputs):
    folder.mkdir(parents=True, exist_ok=True); outs = {}
    for k, rel in MC.OUTPUTS[name].items(): (folder / rel).write_bytes(f'{name}:{k}'.encode()); outs[k] = folder / rel
    rec = dict(stage=name, recipe_sha256=rsha); rec['receipt'] = MC.stage_receipt(name, rsha, inputs, outs, folder); rec['receipt']['ledger'] = dict(events=0, head=BU.GENESIS); MC.save_json(folder / f'{name}.json', rec)


def test_join_refuses_upstream_records_of_another_recipe_input_or_output_identity(tmp_path):
    inp = dict(provider=dict(manifest_sha256='a' * 64), config='c' * 64); f = tmp_path / 'provider_apple'; _stage(f, 'provider_apple', 'r' * 64, inp)
    rec, outs = JN.authenticate_stage(f, 'provider_apple', 'r' * 64, inp); assert set(outs) == set(MC.OUTPUTS['provider_apple'])
    with pytest.raises(RuntimeError, match='another recipe'): JN.authenticate_stage(f, 'provider_apple', 's' * 64, inp)
    for bad in (dict(inp, config='d' * 64), dict(inp, provider=dict(manifest_sha256='b' * 64))):
        with pytest.raises(RuntimeError, match='input / config identity'): JN.authenticate_stage(f, 'provider_apple', 'r' * 64, bad)
    (f / MC.OUTPUTS['provider_apple']['tiles']).write_text('changed')
    with pytest.raises(RuntimeError, match='differs from its recorded identity'): JN.authenticate_stage(f, 'provider_apple', 'r' * 64, inp)
    with pytest.raises(RuntimeError, match='missing'): JN.authenticate_stage(tmp_path / 'nothing', 'provider_apple', 'r' * 64, inp)


# ======================================================================================================================== M1-I1
def test_output_registry_refuses_missing_unknown_and_moved_outputs_on_creation_and_reuse(tmp_path):
    name = 'provider_mapillary'; reg = MC.OUTPUTS[name]; f = tmp_path / name; f.mkdir(); outs = {}
    for k, rel in reg.items(): (f / rel).write_text(k); outs[k] = f / rel
    with pytest.raises(RuntimeError, match='missing'): MC.stage_receipt(name, 'r' * 64, {}, {k: v for k, v in outs.items() if k != 'probes'}, f)
    with pytest.raises(RuntimeError, match='unknown'): MC.stage_receipt(name, 'r' * 64, {}, dict(outs, extra=f / 'x'), f)
    (f / 'sub').mkdir(); (f / 'sub' / reg['batches']).write_text('b')
    with pytest.raises(RuntimeError, match='canonical'): MC.stage_receipt(name, 'r' * 64, {}, dict(outs, batches=f / 'sub' / reg['batches']), f)
    with pytest.raises(RuntimeError, match='outside'): MC.stage_receipt(name, 'r' * 64, {}, dict(outs, batches=tmp_path / 'x'), f)
    rec = dict(receipt=MC.stage_receipt(name, 'r' * 64, {}, outs, f)); MC.save_json(f / f'{name}.json', rec)
    with pytest.raises(RuntimeError, match='does not bind its request ledger'): MC.stage_complete(f, name, 'r' * 64, {}, lambda m: None)   # M2-A2: a provider receipt without its ledger
    with BU.Ledger(tmp_path / 'l.jsonl') as L: a, _ = L.reserve('mapillary', 'batch', 'b', {}); L.complete(a, 1, {}, result=1); rec['receipt']['ledger'] = DS.stage_ledger_state(L)
    MC.save_json(f / f'{name}.json', rec); assert MC.stage_complete(f, name, 'r' * 64, {}, lambda m: None) is not None
    for mutate in ('drop', 'unknown', 'path', 'delete', 'corrupt'):
        r = copy.deepcopy(rec); o = r['receipt']['outputs']
        if mutate == 'drop': o.pop('probes')
        if mutate == 'unknown': o['extra'] = dict(o['probes'])
        if mutate == 'path': o['batches'] = dict(o['batches'], path='sub/' + reg['batches'])
        MC.save_json(f / f'{name}.json', r)
        if mutate == 'delete': (f / reg['returned']).rename(f / 'moved')
        if mutate == 'corrupt': (f / reg['outcomes']).write_text('corrupt')
        with pytest.raises(RuntimeError): MC.stage_complete(f, name, 'r' * 64, {}, lambda m: None)
        if mutate == 'delete': (f / 'moved').rename(f / reg['returned'])
        if mutate == 'corrupt': (f / reg['outcomes']).write_text('outcomes')


# ======================================================================================================================== m3: one ledger per authorization (M2-A1), verified reuse (M2-A2), migration
def _apple_full(w, recipe, out, http, clock):
    apple_run(w, recipe, out, 'pilot', http, clock); _review(out); return apple_run(w, recipe, out, 'rest', http, clock)


def test_alternate_output_root_reuses_the_one_ledger_with_zero_requests(tmp_path):
    w, recipe = make_work(tmp_path); _, body = _oracle('valid_selected_with_foreign_sentinel'); clock = Clock(); http = AppleHTTP(body)
    A, B = tmp_path / 'root_a', tmp_path / 'root_b'
    ra = apple_run(w, recipe, A, 'pilot', http, clock); assert http.calls == 1
    ev = LEDGER(recipe).read_bytes()
    rb = apple_run(w, recipe, B, 'pilot', http, clock); assert http.calls == 1 and rb == ra and LEDGER(recipe).read_bytes() == ev   # another root: same ledger, no request
    for root in (A, B): _review(root); apple_run(w, recipe, root, 'rest', http, clock)
    assert http.calls == 1 and LEDGER(recipe).read_bytes() == ev
    assert {p.name: MC.sha_file(p) for p in (A / 'provider_apple').glob('apple_*')} == {p.name: MC.sha_file(p) for p in (B / 'provider_apple').glob('apple_*')}
    assert not (A / 'request_ledger.jsonl').exists() and not (B / 'request_ledger.jsonl').exists()   # no output root holds a ledger


def test_alternate_ledger_rebinding_and_unregistered_authorization_refuse(tmp_path):
    w, recipe = make_work(tmp_path); _, body = _oracle('valid_selected_with_foreign_sentinel'); clock = Clock(); http = AppleHTTP(body); apple_run(w, recipe, tmp_path / 'a', 'pilot', http, clock)
    r2 = copy.deepcopy(recipe); r2['provider']['ledger']['path'] = str(tmp_path / 'fresh' / 'request_ledger.jsonl')
    with pytest.raises(RuntimeError, match='differ from the registered binding'): apple_run(w, r2, tmp_path / 'b', 'pilot', http, clock)
    with pytest.raises(RuntimeError, match='already bound'): DS.register(r2, log=lambda m: None)
    r3 = copy.deepcopy(recipe); r3['provider']['dispatch'] = 'another-dispatch'
    with pytest.raises(RuntimeError, match='differ from the registered binding'): apple_run(w, r3, tmp_path / 'c', 'pilot', http, clock)
    r4 = copy.deepcopy(recipe); r4['provider'].pop('ledger')
    with pytest.raises(RuntimeError, match='pins no dispatch request ledger'): apple_run(w, r4, tmp_path / 'd', 'pilot', http, clock)
    w5, r5 = make_work(tmp_path, name='unregistered', register=False)
    with pytest.raises(RuntimeError, match='no ledger binding is registered'): apple_run(w5, r5, tmp_path / 'e', 'pilot', http, clock)
    assert http.calls == 1 and DS.register(recipe, log=lambda m: None) == DS.binding(recipe)   # an identical re-registration is idempotent


def test_network_not_authorized_never_writes_a_reservation(tmp_path):
    w, recipe = make_work(tmp_path, network=False); _, body = _oracle('valid_selected_with_foreign_sentinel'); clock = Clock(); http = AppleHTTP(body)
    with pytest.raises(PV.NetworkNotAuthorized): apple_run(w, recipe, tmp_path / 'out', 'pilot', http, clock)
    assert http.calls == 0 and (not LEDGER(recipe).exists() or LEDGER(recipe).read_bytes() == b'')


def test_completed_reuse_authenticates_ledger_prefix_rebuild_and_accepts_other_provider_appends(tmp_path):
    w, recipe = make_work(tmp_path); out = tmp_path / 'out'; _, body = _oracle('valid_selected_with_foreign_sentinel'); clock = Clock(); http = AppleHTTP(body)
    _apple_full(w, recipe, out, http, clock); assert http.calls == 1
    mh = MapHTTP([str(10 ** 15 + i) for i in range(120)]); PV.mapillary(recipe, 'r' * 64, out, 'probe', log=lambda m: None, http=mh, sleep=clock.sleep, clock=clock, tok='FAKE_MAP_TOKEN', work=w)
    assert len(mh.calls) == 12
    rec = apple_run(w, recipe, out, 'rest', http, clock); assert http.calls == 1 and rec['receipt']['ledger']['events'] == 2 and LEDGER(recipe).read_bytes().count(b'\n') == 2 + 24   # reused over 24 legitimate appends by the other provider
    L = LEDGER(recipe); good = L.read_bytes(); anc = ANCHOR(recipe); good_anchor = anc.read_bytes()
    L.unlink()
    with pytest.raises(RuntimeError, match='missing'): apple_run(w, recipe, out, 'rest', http, clock)
    L.write_bytes(good + b'{"event": "reser')
    with pytest.raises(RuntimeError, match='torn'): apple_run(w, recipe, out, 'rest', http, clock)
    w2, other = make_work(tmp_path, name='other'); _apple_full(w2, other, tmp_path / 'other_out', AppleHTTP(body), Clock(1.9e9))   # another valid chain of the same length as the apple prefix (other request times)
    assert LEDGER(other).read_bytes() != good[:len(LEDGER(other).read_bytes())]
    L.write_bytes(LEDGER(other).read_bytes()); anc.write_bytes(ANCHOR(other).read_bytes())
    with pytest.raises(RuntimeError, match='not a prefix'): apple_run(w, recipe, out, 'rest', http, clock)
    L.write_bytes(good); anc.write_bytes(good_anchor); apple_run(w, recipe, out, 'rest', http, clock)
    sd = out / 'provider_apple'; t = sd / MC.OUTPUTS['provider_apple']['tiles']; t.write_text('{}'); r = json.loads((sd / 'provider_apple.json').read_text())
    r['receipt']['outputs']['tiles']['sha256'] = MC.sha_file(t); r['receipt']['outputs']['tiles']['bytes'] = t.stat().st_size; (sd / 'provider_apple.json').write_text(json.dumps(r))   # receipt-consistent, ledger-inconsistent
    with pytest.raises(RuntimeError, match='differ from their rebuild'): apple_run(w, recipe, out, 'rest', http, clock)
    assert http.calls == 1


def _fake_generation(tmp_path, recipe, stage='provider_apple'):
    """A frozen 'earlier code' generation: distinct code files attested by a manifest, plus its recipe with the same provider configuration."""
    G = tmp_path / 'generations' / 'mold'; files, code = {}, {}
    for k in MC.CODE[stage]:
        rel = ('source/graph_pipeline/attention_lane/' + k) if k.startswith('metadata_intake/') else ('source/' + k)
        (G / rel).parent.mkdir(parents=True, exist_ok=True); (G / rel).write_text(f'# earlier version of {k}\n'); files[rel] = code[k] = MC.sha_file(G / rel)
    (G / 'config').mkdir(parents=True, exist_ok=True); (G / 'config/recipe_old.json').write_text(json.dumps(dict(provider=recipe['provider']))); files['config/recipe_old.json'] = MC.sha_file(G / 'config/recipe_old.json')
    (G / 'source_manifest.json').write_text(json.dumps(dict(files=files, code={stage: code})))
    return G, code


def test_migrated_identities_replay_read_only_and_refuse_when_unauthenticated(tmp_path):
    w, recipe = make_work(tmp_path); out = tmp_path / 'out'; _, body = _oracle('valid_selected_with_foreign_sentinel'); clock = Clock(); http = AppleHTTP(body)
    G, old = _fake_generation(tmp_path, recipe)
    with mock.patch.object(PV, 'code_hashes', lambda names: old): apple_run(w, recipe, out, 'pilot', http, clock)   # executed by the earlier code
    _review(out); assert http.calls == 1
    with pytest.raises(RuntimeError, match='another request identity'): apple_run(w, recipe, out, 'rest', http, clock)   # changed code without a declared migration
    mig = dict(generation=str(G), source_manifest_sha256=MC.sha_file(G / 'source_manifest.json'), recipe='config/recipe_old.json', deps=dict(provider_apple=DS.request_deps('provider_apple', old, recipe['provider'])), executed='attempt 1')
    for bad in (dict(mig, source_manifest_sha256='0' * 64), dict(mig, deps=dict(provider_apple='1' * 64))):
        r = copy.deepcopy(recipe); r['provider']['migrations'] = [bad]
        with pytest.raises(RuntimeError, match='migration'): apple_run(w, r, out, 'rest', http, clock)
    r = copy.deepcopy(recipe); r['provider']['migrations'] = [mig]
    rec = apple_run(w, r, out, 'rest', http, clock); ex = rec['executed_by']
    assert http.calls == 1 and rec['requests_this_invocation'] == 0 and list(ex) == [str(G)] and ex[str(G)]['attempts'] == 1 and rec['replayed_by']['code'] == MC.code_hashes(MC.CODE['provider_apple'])
    k = next(iter(old)); p = G / ('source/graph_pipeline/attention_lane/' + k if k.startswith('metadata_intake/') else 'source/' + k); p.write_text('# tampered\n')
    with pytest.raises(RuntimeError, match='differs from its manifest'): apple_run(w, r, tmp_path / 'out_b', 'rest', http, clock)
    # a key holding an interrupted attempt of the earlier code is closed: no new attempt is reserved for it
    w2, rec2 = make_work(tmp_path, name='open'); G2, old2 = _fake_generation(tmp_path / 'g2', rec2); h2 = AppleHTTP(body, crash_at=1)
    with mock.patch.object(PV, 'code_hashes', lambda names: old2):
        with pytest.raises(Crash): apple_run(w2, rec2, tmp_path / 'o2', 'pilot', h2, clock)
    r2 = copy.deepcopy(rec2); r2['provider']['migrations'] = [dict(generation=str(G2), source_manifest_sha256=MC.sha_file(G2 / 'source_manifest.json'), recipe='config/recipe_old.json', deps=dict(provider_apple=DS.request_deps('provider_apple', old2, rec2['provider'])))]
    n = len(LEDGER(rec2).read_bytes())
    with pytest.raises(RuntimeError, match='earlier code version'): apple_run(w2, r2, tmp_path / 'o2', 'pilot', h2, clock)
    assert h2.calls == 1 and len(LEDGER(rec2).read_bytes()) == n


KEY_ORDER_ONLY = {'tiles', 'batches'}   # JSON receipts whose m2 bytes followed a mix of in-memory and reloaded key orders (fixed in m3: events are kept as serialised)
M3_RECIPE = MC.WORK / 'intake_recipe_m3.json'; M2_LEDGER_SHA = 'ccbc997e92bb73226b4e8c9309f6b03da592950e97a766470a180841295b8350'


@pytest.mark.skipif(not M3_RECIPE.exists(), reason='m3 recipe not written')
def test_actual_m2_records_replay_with_zero_network_through_the_cli_on_two_roots(tmp_path):
    """The real 249 m2 requests: a scratch copy of the preserved ledger (byte-identical), the real m3 recipe re-pinned to it, the supported CLI on two
    output roots. No transport exists (network not authorized; sockets blocked); outputs equal the frozen m2 outputs; the ledger bytes never change."""
    import shutil
    real = json.loads(M3_RECIPE.read_text()); L = tmp_path / 'ledger' / 'request_ledger.jsonl'; L.parent.mkdir(); shutil.copyfile(real['provider']['ledger']['path'], L); shutil.copyfile(real['provider']['ledger']['path'] + '.anchor.json', str(L) + '.anchor.json'); assert MC.sha_file(L) == M2_LEDGER_SHA
    real['provider']['ledger']['path'] = str(L); rp = tmp_path / 'recipe_m3_scratch.json'; rp.write_text(json.dumps(real))
    spec = importlib.util.spec_from_file_location('m3_cli', MC.REPO / 'scripts/metadata_intake/run_metadata_intake.py'); CLI = importlib.util.module_from_spec(spec); spec.loader.exec_module(CLI)
    def cli(*args):
        with mock.patch.object(sys, 'argv', ['run_metadata_intake.py', '--recipe', str(rp), *args]), mock.patch.object(FE, 'get', side_effect=AssertionError('transport used')): CLI.main()
    cli('--out', str(tmp_path / 'a'), 'register_ledger')
    G = MC.WORK / 'generations/m2'; man = json.loads((G / 'source_manifest.json').read_text())
    for root in ('a', 'b'):
        cli('--out', str(tmp_path / root), 'provider_apple', '--phase', 'rest'); cli('--out', str(tmp_path / root), 'provider_mapillary', '--phase', 'refresh')
        for st in ('provider_apple', 'provider_mapillary'):
            rec = json.loads((tmp_path / root / st / f'{st}.json').read_text()); assert rec['requests_this_invocation'] == 0 and list(rec['executed_by']) == [str(G)]
            for k, rel in MC.OUTPUTS[st].items():
                got = tmp_path / root / st / rel
                if k in KEY_ORDER_ONLY: assert json.loads(got.read_text()) == json.loads((G / 'outputs' / st / rel).read_text()), (root, st, k)   # m2 wrote these with in-memory key order: equal values
                else: assert MC.sha_file(got) == man['files'][f'outputs/{st}/{rel}'], (root, st, k)   # byte-identical to the frozen m2 output
        cli('--out', str(tmp_path / root), 'provider_apple', '--phase', 'rest')   # completed reuse: ledger prefix + rebuild verified
    assert MC.sha_file(L) == M2_LEDGER_SHA and sum(json.loads((tmp_path / r / st / f'{st}.json').read_text())['executed_by'][str(G)]['attempts'] for r in ('a',) for st in ('provider_apple', 'provider_mapillary')) == 249
