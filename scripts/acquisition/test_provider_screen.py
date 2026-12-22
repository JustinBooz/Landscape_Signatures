"""Composed-driver tests of the a1 provider screen (transport review cases A1-T01..T12 adapted to the actual API). The REAL authenticated inputs are
read only; every ledger, registry and output root is scratch; every response comes from a fake connection behind the real composed transport
(acquisition/transport.get); every real socket is refused. Covered:
  * end-to-end screen: every connection matches a reserved attempt; outputs built from the ledger; KartaView access denial stops the provider after one
    capability call; image endpoints never requested;
  * credential canaries never persist (ledger, outputs, records, log);
  * completed reuse and a second output root replay with zero connections and identical outputs; a fresh ledger path for the same authorization
    refuses before connecting; a changed receipt ledger prefix refuses;
  * interruption mid-run keeps the interrupted reservation (attempt + both maxima) and resumes without repeating completed keys;
  * Retry-After: honoured in full across a restart (deferral persisted, never shortened); waits charged to active retrieval;
  * wire bytes received before a deadline stay charged in the composed ledger (A1-T1)."""
import gzip, json, math, re, shutil, socket, sys
from pathlib import Path
from urllib.parse import urlsplit, parse_qs
import numpy as np, pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))   # source-relative
from acquisition import common as CO, providers as P, provider_screen as PS, screen_budget as SB, transport as TR
from metadata_intake import budget as BU

REPO = Path(__file__).resolve().parents[2]   # the source tree under test (data roots stay fixed in acquisition.common)
CANARY = dict(mapillary='CANARYTOKENmapillary0123456789', flickr='CANARYKEYflickr0123456789abcdef0')
REMOTE = pd.read_parquet(CO.BULK / 'a1/settings_plan/remote_subset.parquet'); MODS = P.pinned(P.pinned_digests())
LEGACY_MLY = dict(id='167038248755032', lat=47.134648, lon=7.314523, ms=int(pd.Timestamp('2020-07-31T13:45:16.186', tz='UTC').value // 10 ** 6), seq='suh4t2n1doa8q1kcshj5fp')   # a 2026-09-30 candidate row of represented:00:2190


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **k): raise AssertionError('real network attempted in an offline test')
    monkeypatch.setattr(socket, 'getaddrinfo', refuse); monkeypatch.setattr(TR, '_REAL_CONNECT', refuse); monkeypatch.setattr(TR, '_REAL_CREATE', refuse)


def frac_tile(lat, lon, z=17):
    n = 2 ** z; return (lon + 180.0) / 360.0 * n, (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n


def apple_tile(x, y):
    pb = MODS['lookaround.proto.GroundMetadataTile_pb2']; T = pb.GroundMetadataTile(); T.tile_coordinate.x, T.tile_coordinate.y, T.tile_coordinate.z = x, y, 17
    b = T.build_table.add(); b.build_id = 777001; b.index = 1; b.coverage_type = 2; c = T.camera_metadata.add(); c.camera_number = 1; c.lens_projection.fov_s = 1.1; c.lens_projection.fov_h = 1.3
    for i, r in enumerate(REMOTE.itertuples(index=False)):
        fx, fy = frac_tile(r.lat, r.lon)
        if int(fx) != x or int(fy) != y: continue
        p = T.pano.add(); p.panoid = 9000000000 + i; p.build_table_idx = 0; p.camera_metadata_idx.append(0); p.timestamp = 1700000000000 + i; p.revision = 1
        p.tile_position.x = int(round((fx - x) * 255 * 64)); p.tile_position.y = int(round((255 - (fy - y) * 255) * 64)); p.tile_position.yaw = 1200; p.tile_position.pitch = 40; p.tile_position.roll = -30
    q = T.pano.add(); q.panoid = 1; q.build_table_idx = 0; q.camera_metadata_idx.append(0); q.timestamp = 1600000000000; q.tile_position.x = 128 * 64; q.tile_position.y = 128 * 64   # the tile centre: far from the settings of most tiles (counted, not kept)
    return T.SerializeToString()


def google_tile(x, y):
    pans = []
    for i, r in enumerate(REMOTE.itertuples(index=False)):
        fx, fy = frac_tile(r.lat, r.lon)
        if int(fx) == x and int(fy) == y: pans.append([[[2, f'GFAKE{i:04d}'], None, [[None, None, r.lat, r.lon], [432.1], [123.0, 91.0, 0.5]]], []])
    return (")]}'\n" + json.dumps([None, [None, pans]])).encode()


def center(bbox): w, s, e, n = map(float, bbox.split(',')); return (s + n) / 2, (w + e) / 2


class Router:
    def __init__(self, crash_at=None, retry_after=None, fire_after=None):
        self.calls = []; self.crash_at = crash_at; self.retry_after = retry_after; self.fire_after = fire_after; self.retry_done = set()

    def respond(self, host, target, headers):
        u = urlsplit(target); q = {k: v[0] for k, v in parse_qs(u.query, keep_blank_values=True).items()}; path = u.path
        assert not TR.IMAGE_PATH.search(path), 'an image endpoint reached the connection'
        if host == 'gspe76-ssl.ls.apple.com': return 200, apple_tile(int(headers['maps-tile-x']), int(headers['maps-tile-y'])), {}
        if host == 'www.google.com' and path.endswith('/ac/v1'):
            x, y = map(int, re.search(r'!1i(\d+)!2i(\d+)', q['pb']).groups()); return 200, google_tile(x, y), {}
        if host == 'www.google.com':   # exact-id detail: the same panorama as its tile record (consistent observation)
            gid = re.search(r'!1e\d+!2s([^!]+)', q['pb']).group(1); i = int(gid[5:]); r = REMOTE.iloc[i]
            others = [[[None, 'SECONDARYCANARYID'], None, [[None, None, 46.0, 6.0], [1.0], [1.0, 90.0, 0.0]]]]   # a secondary panorama: never materialised
            msg = [[1], [None, gid], [None, None, None, [[[[6656, 13312]]], [512, 512]]], None, None, [[None, [[None, None, r.lat, r.lon], [432.1], [123.0, 91.0, 0.5]], None, [others]]], [None] * 7 + [[2023, 6]]]
            return 200, (")]}'\n" + json.dumps([None, [msg]])).encode(), {}
        if host == 'graph.mapillary.com':
            assert headers['Authorization'] == f'OAuth {CANARY["mapillary"]}'; lat, lon = center(q['bbox'])
            data = [dict(id='MLYFAKE' + q['bbox'][-6:], geometry=dict(type='Point', coordinates=[lon, lat]), compass_angle=91.5, captured_at=1714550000000, sequence='SEQFAKE' + q['bbox'][-6:], creator=dict(id='CREATORFAKE' + q['bbox'][-6:]), camera_type='perspective', exif_orientation=1,
                         thumb_2048_url='https://scontent.example/img.jpg?oh=CANARYSIG&oe=1'), dict(id='MLYFAR', geometry=dict(type='Point', coordinates=[0.0, 0.0]))]
            lg = LEGACY_MLY
            if abs(lat - lg['lat']) < 0.001 and abs(lon - lg['lon']) < 0.001:   # the legacy candidate itself, enriched by the Graph record (consistent observation)
                data.append(dict(id=lg['id'], geometry=dict(type='Point', coordinates=[lg['lon'], lg['lat']]), captured_at=lg['ms'], sequence=lg['seq'], creator=dict(id='CREATORFAKE2'), compass_angle=45.0, camera_type='perspective', exif_orientation=1))
            return 200, json.dumps(dict(data=data)).encode(), {}
        if host == 'api.panoramax.xyz':
            key = q['bbox']
            if self.retry_after and not self.retry_done: self.retry_done.add(key); return 429, b'{"error":"slow down"}', {'retry-after': str(self.retry_after)}   # the first Panoramax request only
            lat, lon = center(q['bbox']); return 200, json.dumps(dict(type='FeatureCollection', features=[dict(id='PXFAKE' + key[-6:], collection='COLFAKE' + key[-6:], geometry=dict(type='Point', coordinates=[lon, lat]), properties={'datetime': '2025-05-01T10:00:00+00:00', 'view:azimuth': 120}, links=[], assets=dict(hd=dict(href='https://x.example/hd.jpg?sig=CANARYSIG')))], links=[])).encode(), {}
        if host == 'api.flickr.com':
            assert q['api_key'] == CANARY['flickr']; lat, lon = center(q['bbox'])
            return 200, json.dumps(dict(stat='ok', photos=dict(page=1, pages=1, photo=[dict(id='777' + q['bbox'][-4:].replace('.', ''), owner='1@N0' + q['bbox'][-4:], latitude=str(lat), longitude=str(lon), datetaken='2019-05-01 10:00:00', license='4')]))).encode(), {}
        if host == 'commons.wikimedia.org':
            lat, lon = map(float, q['ggscoord'].split('|')); return 200, json.dumps(dict(query=dict(pages={'1': dict(pageid=int(abs(lat * 1e6)) % 10 ** 8, title='File:x.jpg', coordinates=[dict(lat=lat, lon=lon, primary='')], imageinfo=[dict(timestamp='2020-01-01T00:00:00Z', user='u', extmetadata=dict(DateTimeOriginal=dict(value='2019-12-31 12:00:00')))])}))).encode(), {}
        if host == 'api.openstreetcam.org': return 403, b'{"status":{"apiMessage":"Restricted access"}}', {}
        raise AssertionError(f'unexpected host {host}')

    def factory(self, host, timeout):
        router = self
        class Resp:
            def __init__(s, status, body, hdrs):
                s.status = status; s.data = gzip.compress(body, mtime=0) if status == 200 else body; s.h = {'content-length': str(len(s.data)), **({'content-encoding': 'gzip'} if status == 200 else {}), **hdrs}; s.length = len(s.data)
            def getheader(s, k): return s.h.get(k.lower())
            def read1(s, n):
                c = s.data[:n]; s.data = s.data[n:]; s.length = len(s.data)
                if router.fire_after and c: router.fire_after()
                return c
        class Conn:
            sock = None; raw = None; deadline = None
            def request(s, method, target, headers=None):
                router.calls.append((host, target, (headers or {}).get('maps-tile-x'), (headers or {}).get('maps-tile-y'))); n = len(router.calls)   # Apple tiles are addressed by headers
                if router.crash_at is not None and n == router.crash_at: raise KeyboardInterrupt('injected crash after reservation')
                s.r = Resp(*router.respond(host, target, headers))
            def getresponse(s): return s.r
            def close(s): pass
        return Conn()


class Clock:
    def __init__(self): self.t = 1.8e9; self.sleeps = []
    def __call__(self): return self.t
    def sleep(self, s): self.sleeps.append(s); self.t += s


def setup(tmp, **kw):
    rp = tmp / 'recipe.json'
    import subprocess
    subprocess.run([sys.executable, str(REPO / 'scripts/acquisition/make_screen_recipe.py'), '--out', str(rp), '--ledger', str(tmp / 'ledger' / 'a1.jsonl'), '--network'], check=True, capture_output=True)
    r = CO.load_json(rp)
    r['provider_screen']['raw_store_root'] = str(tmp / 'raw_source_records')
    for k, v in kw.items(): r['provider_screen'][k] = v
    CO.save_json(rp, r); SB.register(r, lambda *a: None, tmp / 'registry'); return r, CO.sha(rp)


def run(r, rsha, out, tmp, router, clock, logs):
    http = lambda *a, **k: TR.get(*a, **k, connection_factory=router.factory)
    return PS.run(r, rsha, out, log=logs.append, http=http, sleep=clock.sleep, clock=clock, secrets=CANARY, registry=tmp / 'registry')


def ledger_requests(L): return [e for e in L.events if e['event'] == 'reserve' and e['kind'] != 'wait']


@pytest.fixture(scope='module')
def screened(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('screen'); r, rsha = setup(tmp); router, clock, logs = Router(), Clock(), []
    rec = run(r, rsha, tmp / 'out1', tmp, router, clock, logs); return dict(tmp=tmp, r=r, rsha=rsha, router=router, clock=clock, logs=logs, rec=rec)


def test_end_to_end_every_connection_is_reserved(screened):
    with SB.ledger_for(screened['r'], screened['tmp'] / 'registry') as L:
        req = ledger_requests(L); assert len(req) == len(screened['router'].calls) and L.summary()['interrupted'] == 0
        assert all(e['provider'] in P.ORDER if hasattr(P, 'ORDER') else True for e in req)
    sd = screened['tmp'] / 'out1' / PS.STAGE; caps = CO.load_json(sd / 'capabilities.json'); C = pd.read_parquet(sd / 'candidates.parquet')
    assert caps['kartaview']['attempts'] == 1 and caps['kartaview']['states'] == {'auth_failure': 1}
    kept = C[C.origin.isin(['a1_remote_metadata', 'a1_remote_detail'])].provider.value_counts().to_dict(); assert {'apple', 'google', 'mapillary', 'panoramax', 'flickr', 'commons'} <= set(kept)
    assert caps['apple']['counts'].get('outside_envelope', 0) >= 1 and caps['mapillary']['counts'].get('outside_envelope', 0) >= 1   # far records counted only
    assert 'MLYFAR' not in set(C.capture_key)
    tr = CO.load_json(sd / 'proposed_tranche.json'); assert tr['captures'] > 0 and set(tr['by_provider']) <= {'apple', 'google', 'mapillary', 'panoramax'}
    assert sum(c[0] == 'api.openstreetcam.org' for c in screened['router'].calls) == 1   # one capability call, then the provider stopped on denial


def test_credentials_and_signed_urls_never_persist(screened):
    tmp = screened['tmp']; blobs = [p.read_bytes() for p in tmp.rglob('*') if p.is_file() and p.name != 'recipe.json'] + ['\n'.join(screened['logs']).encode()]
    for b in blobs:
        for c in list(CANARY.values()) + ['CANARYSIG']: assert c.encode() not in b


def test_replay_zero_connections_and_identical_outputs(screened):
    tmp, router, clock = screened['tmp'], screened['router'], screened['clock']; n0 = len(router.calls)
    run(screened['r'], screened['rsha'], tmp / 'out1', tmp, router, clock, [])   # completed reuse
    run(screened['r'], screened['rsha'], tmp / 'out2', tmp, router, clock, [])   # another output root: durable results, no new budget
    assert len(router.calls) == n0
    for k, f in PS.OUTPUTS.items(): assert CO.sha(tmp / 'out1' / PS.STAGE / f) == CO.sha(tmp / 'out2' / PS.STAGE / f), k


def test_fresh_ledger_path_for_the_same_authorization_refuses(screened):
    r = json.loads(json.dumps(screened['r'])); r['provider_screen']['ledger']['path'] = str(screened['tmp'] / 'other.jsonl'); router = Router()
    with pytest.raises(RuntimeError, match='registered binding'): run(r, screened['rsha'], screened['tmp'] / 'out3', screened['tmp'], router, Clock(), [])
    assert router.calls == []


def test_changed_receipt_prefix_refuses_completed_reuse(screened):
    sd = screened['tmp'] / 'out2' / PS.STAGE; rp = sd / f'{PS.STAGE}.json'; keep = rp.read_bytes(); rec = json.loads(keep); rec['receipt']['ledger']['head'] = 'f' * 64; rp.write_text(json.dumps(rec))
    try:
        with pytest.raises(RuntimeError, match='not a prefix'): run(screened['r'], screened['rsha'], screened['tmp'] / 'out2', screened['tmp'], Router(), Clock(), [])
    finally: rp.write_bytes(keep)


def test_interruption_keeps_the_reservation_and_resumes_without_repeats(tmp_path):
    r, rsha = setup(tmp_path); router = Router(crash_at=5); clock = Clock()
    with pytest.raises(KeyboardInterrupt): run(r, rsha, tmp_path / 'out', tmp_path, router, clock, [])
    with SB.ledger_for(r, tmp_path / 'registry') as L:
        s = L.summary(); assert s['interrupted'] == 1 and s['total']['attempts'] == 5 and s['total']['decoded_bytes'] >= 4 * (1 << 20) and s['total']['wire_bytes'] >= 4 * (1 << 20)
    done = list(router.calls); router2 = Router()
    run(r, rsha, tmp_path / 'out', tmp_path, router2, clock, [])
    assert not set(done[:4]) & set(router2.calls) and done[4] in router2.calls   # completed keys never repeated; the interrupted key retried once
    with SB.ledger_for(r, tmp_path / 'registry') as L: assert max(L.totals(e['provider'], key=e['key'])[0] for e in ledger_requests(L)) <= 2


def test_retry_after_is_honoured_in_full_across_a_restart(tmp_path):
    caps = None; r, rsha = setup(tmp_path)
    r['provider_screen']['caps']['max_wait_s'] = 60.0; CO.save_json(tmp_path / 'recipe.json', r)   # the 120 s server delay exceeds the in-process wait: deferral
    rsha = CO.sha(tmp_path / 'recipe.json'); shutil.rmtree(tmp_path / 'registry'); SB.register(r, lambda *a: None, tmp_path / 'registry')
    router = Router(retry_after=120); clock = Clock()
    with pytest.raises(BU.ProviderDeferred): run(r, rsha, tmp_path / 'out', tmp_path, router, clock, [])
    with SB.ledger_for(r, tmp_path / 'registry') as L: until = L.next_allowed('panoramax', 1.0); t429 = clock.t
    assert until >= t429 + 119.0
    clock.t += 30.0
    with pytest.raises(BU.ProviderDeferred): run(r, rsha, tmp_path / 'out', tmp_path, router, clock, [])   # restart before the delay: still deferred, not shortened
    clock.t = until + 1.0; run(r, rsha, tmp_path / 'out', tmp_path, router, clock, [])
    with SB.ledger_for(r, tmp_path / 'registry') as L: assert L.summary()['charged_waits'] >= 1 and L.active_seconds() > 0


def test_deadline_after_a_read_keeps_the_wire_charge_in_the_ledger(tmp_path):
    from metadata_intake import fetch as FE
    caps = dict(total=dict(attempts=5, decoded_bytes=1 << 20, wire_bytes=1 << 20, active_s=1000), per_attempt=dict(decoded_bytes=4096, wire_bytes=4096, deadline_s=10), per_key_attempts=2, capability_attempts=2, max_wait_s=10, providers=dict(x=dict(attempts=5, interval_s=1.0)))
    URL = 'https://metadata.invalid/records'; entry = dict(url=URL, params=dict(id='1'), kind='bbox'); allowed = {('https', 'metadata.invalid', '/records'): frozenset({'id'})}
    class Timer:
        last = None
        def __init__(s, sec, fn): s.fn = fn; Timer.last = s
        def start(s): pass
        def cancel(s): pass
    router = Router(fire_after=lambda: Timer.last.fn()); router.respond = lambda host, target, headers: (200, b'{"x": "12345678"}', {})
    old = TR.threading.Timer; TR.threading.Timer = Timer
    try: res = TR.get(URL, dict(id='1'), {}, allowed, entry, 4096, 4096, connection_factory=router.factory)
    finally: TR.threading.Timer = old
    assert res['outcome'] == 'deadline' and res['body'] is None and res['wire_bytes'] > 0
    with SB.ScreenLedger(tmp_path / 'l.jsonl', caps=caps) as L:
        a, _ = L.reserve('x', 'bbox', 'k', {}); L.complete(a, res['accounted_bytes'], dict(state='retryable', **TR.record(res)), result=None)
        assert L.totals()[2] == res['wire_bytes']


def test_unproductive_provider_path_stops_after_its_first_request(tmp_path):
    r, rsha = setup(tmp_path); router = Router(); base = router.respond
    router.respond = lambda host, target, headers: (400, b'bad request', {}) if host == 'www.google.com' else base(host, target, headers)
    run(r, rsha, tmp_path / 'out', tmp_path, router, Clock(), [])
    assert sum(c[0] == 'www.google.com' for c in router.calls) == 1
    caps = CO.load_json(tmp_path / 'out' / PS.STAGE / 'capabilities.json'); assert caps['google']['unproductive_stop']['phase1']['status'] == 400
    assert caps['google']['states'].get('not_attempted_provider_unproductive') == caps['google']['keys'] - 1


def test_tile_to_detail_and_legacy_to_detail_are_reconciled_not_rejected(screened):
    sd = screened['tmp'] / 'out1' / PS.STAGE; C = pd.read_parquet(sd / 'candidates.parquet'); O = pd.read_parquet(sd / 'observations.parquet')
    g = C[(C.provider == 'google') & (C.origin == 'a1_remote_detail')]; assert len(g) >= 10 and (g.observations == 2).all() and (g.observation_conflicts == '').all()
    assert g.origins.str.contains('a1_remote_detail@google:pano_').all() and g.origins.str.contains('a1_remote_metadata@google:tile_').all() and (g.reject_reason == '').all() and g.date.notna().all()
    m = C[(C.provider == 'mapillary') & (C.capture_key == LEGACY_MLY['id'])]; assert len(m) == 1 and int(m.observations.iloc[0]) == 2 and m.observation_conflicts.iloc[0] == ''
    assert 'acquisition_ledger_20260930_candidate' in m.origins.iloc[0] and 'a1_remote_metadata@mapillary:' in m.origins.iloc[0]
    assert len(O) > len(C) and not C.reject_reason.str.contains('ambiguous').any()


def test_conflicting_observations_are_quarantined():
    base = dict(plan_id='p', provider='google', capture_key='G1', provider_id='G1', e=0.0, n=0.0, heading_rad=0.5, pitch_rad=0.0, roll_rad=0.0, request_key='google:tile_1_1', origin='a1_remote_metadata', lat=47.0, lon=7.0)
    for change, word in ((dict(e=5.0), 'position'), (dict(heading_rad=0.6), 'heading'), (dict(pitch_rad=0.05), 'pitch'), (dict(date='2019-05'), None)):
        d = dict(base, request_key='google:pano_G1', origin='a1_remote_detail', **change); O = pd.DataFrame([dict(base, date='2023-06'), d]); C = PS.reconcile(O)
        assert len(C) == 1 and (word is None or word in C.observation_conflicts.iloc[0]) and C.observation_conflicts.iloc[0] != ''
        assert PS.route(C.iloc[0].to_dict())[1].startswith('conflicting_observations')


def _closure():
    CL = pd.DataFrame([dict(capture='a', component='K1', component_roles='train', quarantined=True, positive_protection=True, raw_sequence_group=None, contributor_block=None, e=0.0, n=0.0),
                       dict(capture='b', component='K2', component_roles='val', quarantined=False, positive_protection=True, raw_sequence_group='seq:S9', contributor_block='mapillary_creator:C9', e=50000.0, n=0.0),
                       dict(capture='c', component='K3', component_roles='train', quarantined=False, positive_protection=True, raw_sequence_group=None, contributor_block='flickr_owner_id:O1', e=90000.0, n=0.0)])
    views = pd.DataFrame(dict(provider=['apple'], provider_id=['x'], source_capture_group=['a']))
    from acquisition import exposure as EX
    return CL, views, EX.Closure(CL.capture, CL.component, CL.e, CL.n, 15.0, 'test')


NOEXP = dict(units=set(), by_component={})


def _cand(**k):
    return dict(dict(plan_id='p', provider='panoramax', capture_key='X', provider_id='X', e=1000.0, n=1000.0, block='0:0', block_role='train', reject_reason='', in_corpus=False, collection=None, sequence=None, creator_id=None, owner=None), **k)


def test_admission_is_transitive_over_the_accepted_closure():
    CL, views, cl = _closure()
    C = pd.DataFrame([_cand(capture_key='clean', e=20000.0),                                                     # no link: admitted
                      _cand(capture_key='near_quarantined', e=1.0, n=0.0),                                       # 1 m from a quarantined component
                      _cand(capture_key='far_sequence', provider='mapillary', sequence='S9', creator_id='C7', e=70000.0),   # distant sequence link to a val component
                      _cand(capture_key='far_owner_ok', provider='flickr', owner='O1', e=30000.0),               # distant owner link to a train component, own block train
                      _cand(capture_key='mly_no_creator', provider='mapillary', sequence=None, creator_id=None, e=40000.0)])
    A = PS.admission(C, CL, views, 15.0, NOEXP, cl).set_index('capture_key')
    assert A.loc['clean', 'admission_state'] == 'admitted_for_image_proposal' and A.loc['far_owner_ok', 'admission_state'] == 'admitted_for_image_proposal'
    assert 'linked_accepted_component_quarantined' in A.loc['near_quarantined', 'follow_up_reasons']
    assert 'component_role_conflict' in A.loc['far_sequence', 'follow_up_reasons'] and A.loc['far_sequence', 'linked_components'] == 'K2'
    assert 'contributor_identity_unresolved' in A.loc['mly_no_creator', 'follow_up_reasons']
    C2 = pd.DataFrame([_cand(capture_key='p1', e=20000.0), _cand(capture_key='p2', e=20005.0, block_role='val')])   # two new candidates linked by the radius with different own roles
    A2 = PS.admission(C2, CL, views, 15.0, NOEXP, cl); assert (A2.admission_state == 'metadata_follow_up').all() and A2.new_component.nunique() == 1


def test_legacy_payload_reader_is_bounded_to_admitted_pairs(tmp_path):
    import pyarrow as pa, pyarrow.parquet as pq
    df = pd.DataFrame(dict(source=['apple', 'apple', 'mapillary', 'apple'], source_id=['A1', 'A2', 'A1', 'SEALED'], status=['candidate', 'candidate', 'candidate', 'held'], lv95_e=[1.0] * 4, lv95_n=[1.0] * 4, notes=['ok', 'other', 'cross_provider', 'CANARY_SEALED']))
    for c in PS.LEGACY_PAYLOAD:
        if c not in df: df[c] = None
    p = tmp_path / 'ledger.parquet'; pq.write_table(pa.Table.from_pandas(df[PS.LEGACY_PAYLOAD]), p)
    keep = pd.DataFrame(dict(plan_id=['x'], source=['apple'], source_id=['A1']))
    T = PS.legacy_payload(p, keep); assert list(zip(T.source, T.source_id)) == [('apple', 'A1')] and 'CANARY_SEALED' not in T.notes.tolist()
    leaky = lambda path, cols, flt: pa.Table.from_pandas(df[PS.LEGACY_PAYLOAD])   # a reader that ignores the filter
    with pytest.raises(RuntimeError, match='non-admitted row'): PS.legacy_payload(p, keep, reader=leaky)
    def never(*a): raise AssertionError('payload read for an empty admission')
    assert len(PS.legacy_payload(p, keep.iloc[:0], reader=never)) == 0
    seen = []
    def spy(path, cols, flt): t = PS._read(path, cols, flt); seen.append(t.to_pandas()); return t
    PS.legacy_admitted(p, pd.DataFrame([dict(plan_id='x', e0=0.0, e1=2.0, n0=0.0, n1=2.0)]), {'0:0': 'train'}, 30.0, reader=spy)
    assert set(seen[0].columns) == set(PS.LEGACY_MIN) and 'SEALED' not in set(seen[0].source_id)   # only candidate rows, only identity and position


def test_planning_proxy_is_not_campaign_evidence(screened):
    sd = screened['tmp'] / 'out1' / PS.STAGE; E = pd.read_parquet(sd / 'campaign_evidence.parquet'); prot = CO.load_json(sd / 'protection.json'); tr = CO.load_json(sd / 'proposed_tranche.json')
    assert 'metadata_campaign_criterion' not in E.columns and (E.verified_new_acquisition_events == 0).all() and E.campaign_independence.str.startswith('unknown').all()
    assert 'independence is counted' not in json.dumps(prot) and tr['status'].startswith('UNQUALIFIED')
    C = pd.read_parquet(sd / 'candidates.parquet'); assert (~C.acquisition_event_verified).all() and C.event_evidence.notna().all()


def test_exposure_propagates_through_the_admission_closure():
    CL, views, cl = _closure()   # K3 (train, clean, Flickr owner O1, far away) is camera-test exposed by entry 'test_X'
    exp = dict(units={'component:test:K3'}, by_component={'K3': {'test_X'}})
    C = pd.DataFrame([_cand(capture_key='distant_owner', provider='flickr', owner='O1', e=30000.0),          # distant contributor link to the exposed component
                      _cand(capture_key='transitive', provider='flickr', owner='O2', e=30003.0),            # 3 m from it: one new component, exposed transitively
                      _cand(capture_key='fresh', e=20000.0)])                                               # unlinked: fresh
    A = PS.admission(C, CL, views, 5.0, exp, cl).set_index('capture_key')
    assert A.loc['distant_owner', 'camera_exposure_lineage'] == 'test_X' and not A.loc['distant_owner', 'fresh_camera_validation_eligible']
    assert A.loc['transitive', 'camera_exposure_lineage'] == 'test_X' and not A.loc['transitive', 'fresh_camera_validation_eligible']
    assert A.loc['fresh', 'fresh_camera_validation_eligible'] and A.loc['fresh', 'camera_exposure_lineage'] == ''
    assert (A.admission_state == 'admitted_for_image_proposal').all()   # exposure alone does not bar acquisition or non-camera use


def test_protocol_links_through_the_closure():
    CL, views, cl = _closure(); CL['setting'] = ['set:1', 'set:2', 'set:3']; CL['group'] = ['grp:1', 'grp:2', 'grp:3']; CL['quarantined'] = False; CL['component_roles'] = 'train'
    prot = dict(represented=dict(held_out_target_captures=['c']), excluded_settings=dict(fit_settings=[3], held_out_groups=[2]))
    pm = PS.protocol_memberships(CL, None, prot)
    C = pd.DataFrame([_cand(capture_key='bridge', provider='mapillary', sequence='S9', creator_id='C9', e=50002.0),   # in the excluded held-out group (K2) ...
                      _cand(capture_key='bridge2', provider='flickr', owner='O1', e=50004.0),                          # ... and, 2 m away, linked to the excluded fit setting (K3)
                      _cand(capture_key='target_dep', provider='flickr', owner='O1', e=90001.0),                       # dependence on the represented held-out target capture c
                      _cand(capture_key='clean', e=20000.0)])
    A = PS.admission(C, CL, views, 5.0, NOEXP, cl, pm).set_index('capture_key')
    assert A.loc['bridge', 'protocol_excluded_conflict'] and 'protocol_conflict' in A.loc['bridge', 'follow_up_reasons'] and A.loc['bridge2', 'protocol_excluded_conflict']
    assert A.loc['target_dep', 'represented_target_dependence'] and A.loc['clean', 'admission_state'] == 'admitted_for_image_proposal' and not A.loc['clean', 'represented_target_dependence']


def test_google_tile_pitch_is_never_used_as_orientation_and_angles_wrap():
    tile = dict(plan_id='p', provider='google', capture_key='G1', provider_id='G1', e=0.0, n=0.0, heading_rad=6.2, pitch_rad=1.5708, roll_rad=0.01, request_key='google:tile_1_1', origin='a1_remote_metadata', lat=47.0, lon=7.0, plan_ids='p', block='0:0', block_role='train')
    detail = dict(tile, request_key='google:pano_G1', origin='a1_remote_detail', heading_rad=6.2 - 6.283185307, pitch_rad=0.0, roll_rad=0.01 + 6.283185307, date='2013-09')
    O = PS.observation_rows({('google', 'tile_1_1'): dict(records=[tile]), ('google', 'pano_G1'): dict(records=[detail])}, pd.DataFrame(columns=['plan_id', 'source', 'source_id']), pd.DataFrame(), {'0:0': 'train'})
    assert O[O.origin == 'a1_remote_metadata'].pitch_rad.isna().all() and O.tile_pitch_rad_pinned_parser.notna().any()
    C = PS.reconcile(O); assert len(C) == 1 and C.observation_conflicts.iloc[0] == '' and abs(C.pitch_rad.iloc[0]) < 1e-9
    O2 = PS.observation_rows({('google', 'tile_1_1'): dict(records=[tile])}, pd.DataFrame(columns=['plan_id', 'source', 'source_id']), pd.DataFrame(), {'0:0': 'train'})
    assert PS.route(PS.reconcile(O2).iloc[0].to_dict())[1] == 'missing_provider_orientation'   # tile-only: no established pitch



# ------------------------------------------------------------------------------------------------------------------------ source records (A1-P1)
def _store(screened):
    from acquisition import raw_records as RR
    return RR, RR.Store(screened['tmp'] / 'raw_source_records')


def test_google_detail_source_record_roundtrips_through_the_pinned_parser(screened):
    RR, st = _store(screened); C = pd.read_parquet(screened['tmp'] / 'out1' / PS.STAGE / 'observations.parquet')
    g = C[(C.provider == 'google') & (C.origin == 'a1_remote_detail')].iloc[0]; assert g.source_record_state == 'retained_source_record'
    rec = st.get(g.source_record_sha256); assert rec['kind'] == 'google_photometa_pano' and rec['provider_id'] == g.provider_id and rec['request']['body_sha256'] and rec['parser']['providers_py_sha256']
    pano = MODS['streetview.parse'].parse_panorama_id_response([None, [RR.parse_view(RR.source_of(rec))]])   # reparse the retained source object (omitted secondary records -> None)
    assert pano.id == g.provider_id and abs(pano.lat - g.lat) < 1e-12 and [[s.x, s.y] for s in pano.image_sizes] == json.loads(g.image_sizes) and [pano.tile_size.x, pano.tile_size.y] == json.loads(g.tile_size)
    assert 'SECONDARYCANARYID' not in json.dumps(rec) and any('other panoramas' in r['reason'] for r in rec['redactions'])   # secondary records: path + digest only
    assert 'missing' in rec and isinstance(rec['missing'], list)


def test_mapillary_source_record_keeps_the_admitted_item_and_redacts_signed_urls(screened):
    RR, st = _store(screened); C = pd.read_parquet(screened['tmp'] / 'out1' / PS.STAGE / 'observations.parquet')
    m = C[(C.provider == 'mapillary') & (C.origin == 'a1_remote_metadata')].iloc[0]; rec = st.get(m.source_record_sha256); src = RR.source_of(rec)
    assert src['id'] == m.provider_id and src['creator']['id'].startswith('CREATORFAKE') and src['geometry']['type'] == 'Point'   # the admitted item, not a projection
    assert 'CANARYSIG' not in json.dumps(rec) and any(r['path'] == '$.thumb_2048_url' for r in rec['redactions'])
    stored = {RR.source_of(st.get(d))['id'] for d in C[(C.provider == 'mapillary') & C.source_record_sha256.notna()].source_record_sha256}
    assert 'MLYFAR' not in stored   # a non-admitted record is never stored


def test_missing_or_corrupt_source_record_refuses_the_rebuild(tmp_path, screened):
    from acquisition import raw_records as RR
    work = tmp_path / 'copy'; shutil.copytree(screened['tmp'], work, symlinks=True)
    r = json.loads(json.dumps(screened['r'])); r['provider_screen']['raw_store_root'] = str(work / 'raw_source_records'); rp = work / 'recipe_copy.json'; CO.save_json(rp, r)
    C = pd.read_parquet(work / 'out1' / PS.STAGE / 'observations.parquet'); d = C[C.source_record_sha256.notna()].source_record_sha256.iloc[0]
    f = RR.Store(work / 'raw_source_records').path(d); keep = f.read_bytes(); f.write_bytes(keep[:-5] + b'XXXXX')
    with pytest.raises(RR.SourceRecordRefused, match='corrupt'): run(r, CO.sha(rp), work / 'out_c', screened['tmp'], Router(), Clock(), [])
    f.unlink()
    with pytest.raises(RR.SourceRecordRefused, match='missing'): run(r, CO.sha(rp), work / 'out_m', screened['tmp'], Router(), Clock(), [])
    f.write_bytes(keep); router = Router(); run(r, CO.sha(rp), work / 'out_ok', screened['tmp'], router, Clock(), []); assert router.calls == []   # restored: replay with zero connections


def test_a1_projection_is_never_relabelled_as_a_source_record(tmp_path):
    from acquisition import raw_records as RR
    st = RR.Store(tmp_path / 'raw'); states = {('google', 'pano_X'): ('ok', 1, ['d'], dict(attempt=7, body_sha256='b' * 64, decoded_bytes=10, host='h', path='/p')),
                                              ('apple', 'tile_1_2'): ('ok', 1, ['d'], dict(attempt=3, body_sha256='c' * 64, decoded_bytes=10, host='h', path='/api/tile'))}
    assert PS.source_state('google', 'pano_X', dict(capture_key='X'), states, st, 'df57') == ('unavailable_a1_projection_only', None)
    a = dict(capture_key='1_2', tile='1,2', raw_pano_b64='AAE=', raw_build_b64='AgM=', raw_cameras_b64=['BAU='], e=1.0, n=2.0, block='0:0', block_role='train', plan_ids='p')
    s1, d1 = PS.source_state('apple', 'tile_1_2', a, states, st, 'df57'); s2, d2 = PS.source_state('apple', 'tile_1_2', a, states, st, 'df57')
    rec = st.get(d1); assert s1 == 'retained_ledger_result_slices' and d1 == d2 and rec['request']['attempt'] == 3 and 'not re-requested' in rec['request']['origin']


def test_source_record_report_states_a1_omissions(screened):
    rep = CO.load_json(screened['tmp'] / 'out1' / PS.STAGE / 'source_records.json')
    assert rep['by_provider']['google']['states'].get('retained_source_record', 0) > 0 and 'never reconstructed' in rep['statement'] and all('completion' in k for k in rep['requests'])


def test_receipt_present_screen_reuse_refuses_a_missing_source_record(tmp_path, screened):
    from acquisition import raw_records as RR
    work = tmp_path / 'copy'; shutil.copytree(screened['tmp'], work, symlinks=True)
    r = json.loads(json.dumps(screened['r'])); r['provider_screen']['raw_store_root'] = str(work / 'raw_source_records'); rp = work / 'recipe_copy.json'; CO.save_json(rp, r)
    run(r, CO.sha(rp), work / 'out_r', screened['tmp'], Router(), Clock(), [])   # a completed stage with its receipt
    d = pd.read_parquet(work / 'out_r' / PS.STAGE / 'observations.parquet').source_record_sha256.dropna().iloc[0]; f = RR.Store(work / 'raw_source_records').path(d); keep = f.read_bytes(); f.unlink()
    with pytest.raises(RR.SourceRecordRefused, match='missing'): run(r, CO.sha(rp), work / 'out_r', screened['tmp'], Router(), Clock(), [])
    f.write_bytes(keep); run(r, CO.sha(rp), work / 'out_r', screened['tmp'], Router(), Clock(), [])
