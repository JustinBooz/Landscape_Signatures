"""Tests of the a2 image pilot (graph_pipeline/attention_lane/acquisition/image_pilot.py). CPU; real authenticated scope inputs are read only. Every
ledger, registry, exposure history, raw store, asset and crop root is scratch, and every response comes from a fake connection behind the real
asset-mode transport. Real sockets are refused. Covered:
  * scope: deterministic and equal to the production scope; the reviewed selection and envelope cannot expand; producer / library pins refuse
    drift;
  * driver:
      - exposure registered before the first pixel request; every connection reserved;
      - Apple faces through the pinned authenticator (signed parameters never persisted);
      - corpus-producer rendering into atomic crops + sidecars;
  * resume / refusal: zero-connection replay; missing / corrupt stored asset refusal; render-drift refusal; a dry run registers nothing;
  * stopping: first-asset denial stops a provider; byte caps stop;
  * the Google path from a refreshed exact-id source record (tile grid from image_sizes / tile_size, pinned stitch, fov90 crops)."""
import hashlib, io, json, re, shutil, socket, sys
from pathlib import Path
from urllib.parse import urlsplit, parse_qs
import numpy as np, pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))   # source-relative
from acquisition import common as CO, exposure as EX, image_pilot as IP, raw_records as RR, screen_budget as SB, transport as TR, screen_requests as SR

SCOPE_RECIPE = CO.WORK / 'acquisition_recipe_a2_pilot_scope.json'; PROD_SCOPE = CO.BULK / 'a2_image_pilot/pilot_scope'


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **k): raise AssertionError('real network attempted in an offline test')
    monkeypatch.setattr(socket, 'getaddrinfo', refuse); monkeypatch.setattr(TR, '_REAL_CONNECT', refuse); monkeypatch.setattr(TR, '_REAL_CREATE', refuse)


def heic(color, size=(320, 272)):
    import pillow_heif; from PIL import Image
    pillow_heif.register_heif_opener(); a = np.zeros((size[1], size[0], 3), np.uint8); a[..., 0] = color; a[..., 1] = 170; a[..., 2] = np.linspace(0, 190, size[1])[:, None]   # textured, never magenta (the producer drops magenta sources)
    b = io.BytesIO(); Image.fromarray(a).save(b, format='HEIF', quality=80); return b.getvalue()


def jpeg(color, size=(512, 512)):
    from PIL import Image
    b = io.BytesIO(); Image.new('RGB', size, color).save(b, format='JPEG', quality=90); return b.getvalue()


class Router:
    def __init__(self, hist=None, deny=False):
        self.calls = []; self.live = []; self.hist = hist; self.deny = deny; self.checked = False

    def respond(self, host, target, headers):
        u = urlsplit(target); q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if self.hist is not None and not self.checked:   # exposure must be registered BEFORE the first pixel request
            assert any(json.loads(l)['event'] == 'register' and json.loads(l)['name'].startswith('pilot_a2_') for l in (self.hist / 'chain.jsonl').read_text().splitlines()); self.checked = True
        if self.deny: return 403, b'denied', {}
        if host == 'gspe72-ssl.ls.apple.com':
            assert set(q) == {'sid', 'accessKey'}; self.live += [q['sid'], q['accessKey']]; f = int(re.search(r'/t/(\d)/0$', u.path).group(1)); return 200, heic(40 * (f + 1)), {'content-type': 'image/heic'}
        if host == 'streetviewpixels-pa.googleapis.com': return 200, jpeg((int(q['x']) * 90, int(q['y']) * 90, 50)), {'content-type': 'image/jpeg'}
        raise AssertionError(f'unexpected host {host}')

    def factory(self, host, timeout):
        router = self
        class Resp:
            def __init__(s, status, body, hdrs): s.status = status; s.data = body; s.h = {'content-length': str(len(body)), **hdrs}; s.length = len(body)
            def getheader(s, k): return s.h.get(k.lower())
            def read1(s, n): c = s.data[:n]; s.data = s.data[n:]; s.length = len(s.data); return c
        class Conn:
            sock = None; raw = None; deadline = None
            def request(s, method, target, headers=None): router.calls.append((host, target)); s.r = Resp(*router.respond(host, target, headers or {}))
            def getresponse(s): return s.r
            def close(s): pass
        return Conn()


class Clock:
    def __init__(self): self.t = 1.9e9
    def __call__(self): return self.t
    def sleep(self, s): self.t += s


GKEY = 'nEzPKPFj3q61J9AsxHGB3Q'


def fake_refresh(tmp, st, C, lat_shift=0.0, heading_shift=0.0, admission=None, date=(2024, 8), item=None, network=True):
    """A synthetic EXECUTED exact_refresh stage (record + receipt-bound outputs + report item) and its refreshed source record. By default the record
    parses to exactly the screened candidate values (position, orientation, date) with the candidate's own-block admission; the arguments perturb it."""
    import math
    c = C[C.capture_key == GKEY].iloc[0]; lat, lon = float(c.lat) + lat_shift, float(c.lon); h, p, r = float(c.heading_rad) + heading_shift, float(c.pitch_rad), float(c.roll_rad)
    msg = [[1], [None, GKEY], [None, None, None, [[[[256, 512]], [[512, 1024]]], [512, 512]]], None, None, [[None, [[None, None, lat, lon], [453.4], [math.degrees(h), 90 - math.degrees(p), math.degrees(r)]]]], [None] * 7 + [list(date)]]
    adm = {**dict(e=float(c.e), n=float(c.n), block=c.block, block_role=c.block_role, plan_ids=c.plan_ids), **(admission or {})}
    g = RR.record('google', 'google_photometa_pano', GKEY, dict(provider='google', key='a2refresh_pano_' + GKEY, body_sha256='f' * 64, synthetic=True), dict(interpreter='test'), adm, msg); d = st.put(g)
    sd = tmp / 'refresh' / 'exact_refresh'; sd.mkdir(parents=True, exist_ok=True)
    it = dict(dict(key='a2refresh_pano_' + GKEY, state='ok', attempt=999, body_sha256='f' * 64, source_record_sha256=d, missing_source_fields=['depth']), **(item or {}))
    CO.save_json(sd / 'refresh_report.json', dict(schema='a2-exact-refresh-report-v1', network=network, items=[it])); CO.save_json(sd / 'refresh_plan.json', dict(items=[]))
    CO.save_json(sd / 'exact_refresh.json', dict(receipt=dict(outputs={k: dict(path=f'refresh_{k}.json', sha256=CO.sha(sd / f'refresh_{k}.json')) for k in ('plan', 'report')})))
    return {GKEY: dict(source_record_sha256=d, attempt=999, body_sha256='f' * 64, refresh_record=dict(path=str(sd / 'exact_refresh.json'), sha256=CO.sha(sd / 'exact_refresh.json')))}


PRE_PILOT = CO.WORK / 'generations/a5/records'   # the exposure history frozen in a5: the state before the a6 pilot registered its exposure


def scratch_history(tmp, h, history=None):
    src, anchor = (Path(h['root']), Path(h['anchors'][0])) if history == 'live' else (PRE_PILOT / 'exposure_history', PRE_PILOT / 'exposure_history_external_anchor.json')
    shutil.copytree(src, tmp / 'hist', copy_function=shutil.copyfile); shutil.copyfile(anchor, tmp / 'anchor.json')
    for p in [tmp / 'hist', *(tmp / 'hist').rglob('*')]: p.chmod(0o755 if p.is_dir() else 0o644)   # the frozen copy is read-only; the scratch history is written
    return dict(root=str(tmp / 'hist'), anchors=[str(tmp / 'anchor.json')], expected=h['expected'])


def setup(tmp, google_refresh=False, caps=None, network=True, history=None):
    """Scratch pilot fixture. The exposure history is the frozen pre-pilot state (a5), copied writable: the live history now holds the executed pilot's
    own exposure entry, which (correctly) refuses any fresh re-scoping of the same captures; history='live' copies the live state instead."""
    r = CO.load_json(SCOPE_RECIPE); r['exposure_history'] = scratch_history(tmp, r['exposure_history'], history)
    real = RR.Store(r['image_pilot']['raw_store_root']); st = RR.Store(tmp / 'raw'); C = pd.read_parquet(Path(r['image_pilot']['screen']['record']['path']).parent / 'candidates.parquet')
    for d in C[C.capture_key.isin([x['capture_key'] for x in r['image_pilot']['reviewed_selection'] if x['provider'] == 'apple'])].source_record_sha256.dropna().unique(): st._atomic(st.path(d), real.path(d).read_bytes())
    cfg = r['image_pilot']
    if google_refresh: cfg['google_refresh'] = fake_refresh(tmp, st, C, **(google_refresh if isinstance(google_refresh, dict) else {}))
    cfg.update(raw_store_root=str(tmp / 'raw'), scope_dir=str(tmp / 'out' / 'pilot_scope'), ledger=dict(path=str(tmp / 'ledger.jsonl'), registered_state=dict(events=0, head='0' * 64)), network=network)
    cfg['storage'] = dict(cfg['storage'], raw_root=str(tmp / 'assets'), crop_root=str(tmp / 'crops'), bulk_min_free_gib=1)   # scratch device headroom; the headroom tests drive free space through disk_usage
    if caps: cfg['caps'] = caps
    sp = tmp / 'scope.json'; CO.save_json(sp, r); IP.run_scope(r, CO.sha(sp), tmp / 'out', log=lambda *x: None)
    fr = json.loads(json.dumps(r)); fr['image_pilot']['stage'] = 'pilot_fetch'; fp = tmp / 'fetch.json'; CO.save_json(fp, fr); SB.register(IP._ledger_recipe(fr['image_pilot']), lambda *x: None, tmp / 'reg')
    return fr, CO.sha(fp)


def fetch(fr, fsha, tmp, router, clock=None):
    http = lambda *a, **k: TR.get(*a, **k, connection_factory=router.factory); c = clock or Clock()   # one fake clock drives both sleep and time
    return IP.run_fetch(fr, fsha, tmp / 'out', log=lambda *x: None, http=http, sleep=c.sleep, clock=c, registry=tmp / 'reg')


# ------------------------------------------------------------------------------------------------------------------------ scope
def test_scope_is_deterministic_and_equals_production(tmp_path):
    fr, _ = setup(tmp_path)
    for f in ('assets.parquet', 'crops.parquet', 'allocation.json'): assert CO.sha(tmp_path / 'out/pilot_scope' / f) == CO.sha(PROD_SCOPE / f), f
    s = CO.load_json(tmp_path / 'out/pilot_scope/scope.json'); assert [c['state'] for c in s['captures']].count('scope_frozen') == 4 and s['images'] == 20


def test_reviewed_selection_and_envelope_cannot_expand(tmp_path):
    r = CO.load_json(SCOPE_RECIPE); r['image_pilot']['reviewed_selection'] = r['image_pilot']['reviewed_selection'][:4]
    with pytest.raises(IP.PilotRefused, match='reviewed selection'): IP.run_scope(r, 'x' * 64, tmp_path / 'o1', log=lambda *x: None)
    r = CO.load_json(SCOPE_RECIPE); r['image_pilot']['reviewed_envelope']['images'] = 24; r['exposure_history'] = scratch_history(tmp_path, r['exposure_history'])   # pre-pilot history: the envelope is what refuses
    with pytest.raises(IP.PilotRefused, match='envelope'): IP.run_scope(r, 'y' * 64, tmp_path / 'o2', log=lambda *x: None)


def test_producer_pin_refuses_drift(tmp_path):
    r = CO.load_json(SCOPE_RECIPE); r['image_pilot']['producer']['reproject_fix']['sha256'] = '0' * 64
    with pytest.raises(IP.PilotRefused, match='producer file'): IP.run_scope(r, 'z' * 64, tmp_path / 'o', log=lambda *x: None)


def test_apple_fov_is_the_producer_formula():
    import math
    assert abs(IP.apple_fov(math.radians(123.75), math.radians(105), math.radians(17.5)) - 66.5) < 1e-9 and abs(IP.apple_fov(math.radians(67.5), math.radians(105), math.radians(17.5)) - 64.125) < 1e-9


# ------------------------------------------------------------------------------------------------------------------------ driver
def test_driver_end_to_end_resume_and_credential_safety(tmp_path):
    fr, fsha = setup(tmp_path); router = Router(hist=tmp_path / 'hist'); fetch(fr, fsha, tmp_path, router)
    rep = CO.load_json(tmp_path / 'out/pilot_fetch/pilot_report.json'); assert rep['assets'] == {'ok': 16} and rep['crops'] == 16 and router.checked
    with SB.ledger_for(IP._ledger_recipe(fr['image_pilot']), tmp_path / 'reg') as L: assert len([e for e in L.events if e['event'] == 'reserve' and e['kind'] != 'wait']) == len(router.calls) == 16
    M = pd.read_parquet(tmp_path / 'out/pilot_fetch/crops_manifest.parquet'); assert len(M) == 16
    for r in M.itertuples(index=False):
        b = (tmp_path / 'crops' / f'{r.uid}.jpg').read_bytes(); side = CO.load_json(tmp_path / 'crops' / f'{r.uid}.json'); assert CO.sha(tmp_path / 'crops' / f'{r.uid}.jpg') == r.crop_sha256 == side['rendered']['crop_sha256'] and side['crop']['uid'] == r.uid and side['schema'] == IP.SIDECAR_SCHEMA
        from PIL import Image
        assert Image.open(io.BytesIO(b)).size == (518, 518)
    blobs = b''.join(p.read_bytes() for p in tmp_path.rglob('*') if p.is_file() and p.suffix in ('.json', '.jsonl', '.parquet'))
    assert not any(v.encode() in blobs for v in router.live)   # signed session / access keys never persist
    r2 = Router(); fetch(fr, fsha, tmp_path, r2); assert r2.calls == []   # completed reuse: zero connections


def test_missing_or_corrupt_asset_refuses_resume(tmp_path):
    fr, fsha = setup(tmp_path); fetch(fr, fsha, tmp_path, Router()); (tmp_path / 'out/pilot_fetch/pilot_fetch.json').unlink()   # force the rebuild path
    S = pd.read_parquet(tmp_path / 'out/pilot_fetch/assets_state.parquet'); p = RR.Store(tmp_path / 'assets').bytes_path(S.asset_sha256.iloc[0]); keep = p.read_bytes()
    p.write_bytes(keep[:-3] + b'XYZ')
    with pytest.raises(RR.SourceRecordRefused, match='corrupt'): fetch(fr, fsha, tmp_path, Router())
    p.unlink()
    with pytest.raises(RR.SourceRecordRefused, match='missing'): fetch(fr, fsha, tmp_path, Router())
    p.write_bytes(keep); r = Router(); fetch(fr, fsha, tmp_path, r); assert r.calls == []


def test_render_drift_refuses(tmp_path):
    fr, fsha = setup(tmp_path); fetch(fr, fsha, tmp_path, Router()); (tmp_path / 'out/pilot_fetch/pilot_fetch.json').unlink()
    side = sorted((tmp_path / 'crops').glob('*.json'))[0]; keep = side.read_bytes(); d = json.loads(keep); d['rendered']['crop_sha256'] = '0' * 64; side.write_text(json.dumps(d))
    with pytest.raises(IP.PilotRefused, match='provenance drift'): fetch(fr, fsha, tmp_path, Router())   # the rebuild never rewrites an existing sidecar
    side.write_bytes(keep); crop = side.with_suffix('.jpg'); b = crop.read_bytes(); crop.write_bytes(b[:-1] + bytes([b[-1] ^ 1]))
    with pytest.raises(IP.PilotRefused, match='render drift'): fetch(fr, fsha, tmp_path, Router())


def test_dry_run_registers_nothing(tmp_path):
    fr, fsha = setup(tmp_path, network=False); before = (tmp_path / 'hist/chain.jsonl').read_bytes()
    with pytest.raises(SR.NetworkNotAuthorized, match='before exposure registration'): fetch(fr, fsha, tmp_path, Router())
    assert (tmp_path / 'hist/chain.jsonl').read_bytes() == before and not (tmp_path / 'ledger.jsonl').exists()


def test_first_asset_denial_stops_the_provider(tmp_path):
    fr, fsha = setup(tmp_path); router = Router(deny=True); fetch(fr, fsha, tmp_path, router)
    rep = CO.load_json(tmp_path / 'out/pilot_fetch/pilot_report.json'); assert len(router.calls) == 1 and 'apple' in rep['stopped'] and rep['crops'] == 0


def test_byte_caps_stop(tmp_path):
    caps = CO.load_json(SCOPE_RECIPE)['image_pilot']['caps']; caps['total']['decoded_bytes'] = caps['total']['wire_bytes'] = caps['providers']['apple']['per_attempt']['decoded_bytes'] - 1
    fr, fsha = setup(tmp_path / 'a', caps=caps) if (tmp_path / 'a').mkdir() is None else None; router = Router(); fetch(fr, fsha, tmp_path / 'a', router)
    S = pd.read_parquet(tmp_path / 'a/out/pilot_fetch/assets_state.parquet'); assert (S.state == 'budget_exhausted').all() and router.calls == []   # stop before any connection
    caps = CO.load_json(SCOPE_RECIPE)['image_pilot']['caps']; caps['providers']['apple']['per_attempt'] = dict(decoded_bytes=500, wire_bytes=500)
    fr, fsha = setup(tmp_path / 'b', caps=caps) if (tmp_path / 'b').mkdir() is None else None; router = Router(); fetch(fr, fsha, tmp_path / 'b', router)
    rep = CO.load_json(tmp_path / 'b/out/pilot_fetch/pilot_report.json'); S = pd.read_parquet(tmp_path / 'b/out/pilot_fetch/assets_state.parquet')
    assert len(router.calls) == 1 and 'apple' in rep['stopped'] and S.asset_sha256.isna().all() and not list((tmp_path / 'b/assets').rglob('*'))   # overflow: no body kept


def test_google_path_from_a_refreshed_source_record(tmp_path):
    fr, fsha = setup(tmp_path, google_refresh=True); s = CO.load_json(tmp_path / 'out/pilot_scope/scope.json'); g = next(c for c in s['captures'] if c['provider'] == 'google')
    assert g['state'] == 'scope_frozen' and (g['zoom'], g['width'], g['height'], g['tiles']) == (1, 1024, 512, 2)
    assert all(v['equal'] for v in g['refresh_check'].values()) and g['geometry_source'].startswith('refreshed') and g['captured_at'] == '2024-08' and s['google'].startswith('scope_frozen')
    Cr = pd.read_parquet(tmp_path / 'out/pilot_scope/crops.parquet'); cam = json.loads(Cr[Cr.capture_key == GKEY].camera.iloc[0])
    assert cam['provider_heading_rad'] == g['heading_rad'] and (cam['width'], cam['height'], cam['zoom']) == (1024, 512, 1)
    router = Router(); fetch(fr, fsha, tmp_path, router); M = pd.read_parquet(tmp_path / 'out/pilot_fetch/crops_manifest.parquet')
    assert sum(h == 'streetviewpixels-pa.googleapis.com' for h, _ in router.calls) == 2 and (M.capture_key == 'nEzPKPFj3q61J9AsxHGB3Q').sum() == 4 and len(M) == 20


def test_magenta_source_drops_the_whole_capture(tmp_path, monkeypatch):
    fr, fsha = setup(tmp_path); router = Router(); orig = router.respond
    def magenta(host, target, headers):
        st, body, h = orig(host, target, headers)
        if host == 'gspe72-ssl.ls.apple.com':
            import pillow_heif; from PIL import Image
            pillow_heif.register_heif_opener(); b = io.BytesIO(); Image.new('RGB', (320, 272), (230, 10, 230)).save(b, format='HEIF', quality=80); body = b.getvalue()
        return st, body, h
    router.respond = magenta; fetch(fr, fsha, tmp_path, router)
    rep = CO.load_json(tmp_path / 'out/pilot_fetch/pilot_report.json'); assert set(rep['dropped'].values()) == {'dropped_glitch_magenta'} and not list((tmp_path / 'crops').glob('*.jpg'))


# ------------------------------------------------------------------------------------------------------------------------ A2-P1: receipt-present reuse authenticates payloads and protection
def _completed(tmp_path):
    fr, fsha = setup(tmp_path); fetch(fr, fsha, tmp_path, Router()); assert (tmp_path / 'out/pilot_fetch/pilot_fetch.json').exists(); return fr, fsha


@pytest.mark.parametrize('what', ['asset_missing', 'asset_corrupt', 'crop_missing', 'crop_corrupt', 'sidecar_missing', 'sidecar_changed', 'history_chain_missing', 'history_entry_missing', 'scope_source_record_missing'])
def test_receipt_present_reuse_refuses_damaged_payloads_and_protection(tmp_path, what):
    fr, fsha = _completed(tmp_path); S = pd.read_parquet(tmp_path / 'out/pilot_fetch/assets_state.parquet'); M = pd.read_parquet(tmp_path / 'out/pilot_fetch/crops_manifest.parquet')
    target = dict(asset_missing=RR.Store(tmp_path / 'assets').bytes_path(S.asset_sha256.iloc[3]), asset_corrupt=RR.Store(tmp_path / 'assets').bytes_path(S.asset_sha256.iloc[3]),
                  crop_missing=tmp_path / 'crops' / f'{M.uid.iloc[5]}.jpg', crop_corrupt=tmp_path / 'crops' / f'{M.uid.iloc[5]}.jpg', sidecar_missing=tmp_path / 'crops' / f'{M.uid.iloc[5]}.json', sidecar_changed=tmp_path / 'crops' / f'{M.uid.iloc[5]}.json',
                  history_chain_missing=tmp_path / 'hist' / 'chain.jsonl', history_entry_missing=next((tmp_path / 'hist' / 'entries').glob('pilot_a2_*.json')),
                  scope_source_record_missing=RR.Store(tmp_path / 'raw').path(next(c['source_record_sha256'] for c in CO.load_json(tmp_path / 'out/pilot_scope/scope.json')['captures'] if c.get('source_record_sha256'))))[what]
    keep = target.read_bytes(); target.chmod(0o644)
    if what.endswith('missing'): target.unlink()
    elif what == 'sidecar_changed': d = json.loads(keep); d['crop']['capture_key'] = 'other'; target.write_bytes(RR.canonical(d))
    else: target.write_bytes(keep[:-4] + b'XXXX')
    router = Router()
    with pytest.raises((IP.PilotRefused, RR.SourceRecordRefused, EX.HistoryRefused)): fetch(fr, fsha, tmp_path, router)
    assert router.calls == []   # never repaired by a silent re-fetch under the completed identity
    target.write_bytes(keep); r2 = Router(); fetch(fr, fsha, tmp_path, r2); assert r2.calls == []   # restored: authenticated reuse


def test_scope_reuse_refuses_a_missing_source_record(tmp_path):
    fr, fsha = setup(tmp_path); sr = json.loads(json.dumps(fr)); sr['image_pilot']['stage'] = 'pilot_scope'; sp = tmp_path / 'scope.json'
    d = next(c['source_record_sha256'] for c in CO.load_json(tmp_path / 'out/pilot_scope/scope.json')['captures'] if c.get('source_record_sha256')); f = RR.Store(tmp_path / 'raw').path(d); keep = f.read_bytes(); f.unlink()
    with pytest.raises(RR.SourceRecordRefused, match='missing'): IP.run_scope(CO.load_json(sp), CO.sha(sp), tmp_path / 'out', log=lambda *x: None)
    f.write_bytes(keep); IP.run_scope(CO.load_json(sp), CO.sha(sp), tmp_path / 'out', log=lambda *x: None)


# ------------------------------------------------------------------------------------------------------------------------ A2-P2: storage headroom and caps
class Disk:
    def __init__(self, free): self.free = free; self.calls = 0
    def __call__(self, path):
        import collections; self.calls += 1; f = self.free(self.calls) if callable(self.free) else self.free; return collections.namedtuple('du', 'total used free')(10 ** 13, 0, f)


def test_zero_free_space_refuses_before_any_connection_or_exposure(tmp_path, monkeypatch):
    fr, fsha = setup(tmp_path); before = (tmp_path / 'hist/chain.jsonl').read_bytes(); monkeypatch.setattr(IP.shutil, 'disk_usage', Disk(0)); router = Router()
    with pytest.raises(IP.StorageStop, match='before the first request'): fetch(fr, fsha, tmp_path, router)
    assert router.calls == [] and (tmp_path / 'hist/chain.jsonl').read_bytes() == before


def test_exhaustion_during_progress_stops_and_resume_completes_without_refetch(tmp_path, monkeypatch):
    fr, fsha = setup(tmp_path); big = 10 ** 13
    monkeypatch.setattr(IP.shutil, 'disk_usage', Disk(lambda n: big if n <= 13 else 0)); r1 = Router()
    with pytest.raises(IP.StorageStop, match='before reserving'): fetch(fr, fsha, tmp_path, r1)
    done = len(r1.calls); assert 0 < done < 16
    monkeypatch.setattr(IP.shutil, 'disk_usage', Disk(big)); r2 = Router(); fetch(fr, fsha, tmp_path, r2)
    assert len(r2.calls) == 16 - done and not set(r1.calls) & set(r2.calls) and CO.load_json(tmp_path / 'out/pilot_fetch/pilot_report.json')['crops'] == 16


def test_existing_partial_files_count_toward_the_raw_cap(tmp_path):
    fr, fsha = setup(tmp_path); (tmp_path / 'assets').mkdir(parents=True, exist_ok=True)
    (tmp_path / 'assets' / 'stale.tmp12345').write_bytes(b'\0' * (fr['image_pilot']['storage']['max_raw_bytes'] - 1000)); router = Router()
    with pytest.raises(IP.StorageStop, match='raw'): fetch(fr, fsha, tmp_path, router)
    assert router.calls == []


def test_crop_cap_stops_promotion_and_resume_completes(tmp_path):
    fr, fsha = setup(tmp_path); fr['image_pilot']['storage']['max_crop_bytes'] = 60000; fp = tmp_path / 'fetch_small.json'; CO.save_json(fp, fr); r1 = Router()
    with pytest.raises(IP.StorageStop, match='crops'): fetch(fr, CO.sha(fp), tmp_path, r1)
    assert len(r1.calls) == 16 and 0 < len(list((tmp_path / 'crops').glob('*.jpg'))) < 16   # assets durable; promotion stopped at the cap
    fr['image_pilot']['storage']['max_crop_bytes'] = 20 << 20; fp2 = tmp_path / 'fetch_ok.json'; CO.save_json(fp2, fr); r2 = Router(); fetch(fr, CO.sha(fp2), tmp_path, r2)
    assert r2.calls == [] and len(list((tmp_path / 'crops').glob('*.jpg'))) == 16


# ------------------------------------------------------------------------------------------------------------------------ A3-P1: the complete canonical sidecar
def _set(path, *keys):
    def f(d):
        x = d
        for k in path[:-1]: x = x[k]
        x[path[-1]] = keys[0] if keys else None
        if not keys: del x[path[-1]]
        return d
    return f


SIDECAR_DAMAGE = dict(
    reviewer_face_and_fov=lambda d: (d['crop'].update(face=99, fov_deg=1), d)[1],   # the a3 review reproduction
    face=_set(('crop', 'face'), 99), fov_deg=_set(('crop', 'fov_deg'), 1.0), fov_variant=_set(('crop', 'fov_variant'), 'fov90'), suffix=_set(('crop', 'suffix'), 'face9_face9'), image_type=_set(('crop', 'image_type'), 'img2'),
    camera=lambda d: (d['crop'].update(camera=d['crop']['camera'].replace('"face": 0', '"face": 3').replace('"face":0', '"face":3') + ' '), d)[1],
    face_camera_rotation=lambda d: (d['crop'].update(face_camera_rotation=d['crop']['face_camera_rotation'].replace('0.', '1.', 1)), d)[1],
    forward_azimuth_deg=lambda d: (d['crop'].update(forward_azimuth_deg=d['crop']['forward_azimuth_deg'] + 90.0), d)[1],
    sources=_set(('crop', 'sources'), '[]'), qc_flags=_set(('rendered', 'qc_flags'), 'magenta_glitch'), qc_flags_cleared=_set(('rendered', 'qc_flags'), 'cleared'),
    size=lambda d: (d['rendered'].update(bytes=d['rendered']['bytes'] + 1), d)[1], render_identity=lambda d: (d['render'].update(producer_function_sha256='0' * 64), d)[1],
    scope=_set(('scope',), '0' * 64), schema=_set(('schema',), 'a2'), missing_geometry_field=_set(('crop', 'forward_azimuth_deg')), missing_rendered=_set(('rendered',)),
    extra_field=lambda d: (d.update(note='added'), d)[1], extra_crop_field=lambda d: (d['crop'].update(yaw_override=10.0), d)[1])


@pytest.mark.parametrize('what', sorted(SIDECAR_DAMAGE) + ['reformatted_same_content', 'not_json'])
def test_receipt_present_reuse_authenticates_the_complete_sidecar(tmp_path, what):
    fr, fsha = _completed(tmp_path); M = pd.read_parquet(tmp_path / 'out/pilot_fetch/crops_manifest.parquet'); side = tmp_path / 'crops' / f'{M.uid.iloc[2]}.json'
    keep = side.read_bytes(); side.chmod(0o644); d = json.loads(keep)
    if what == 'reformatted_same_content': side.write_text(json.dumps(d, indent=1))   # same fields and values, not the canonical bytes
    elif what == 'not_json': side.write_bytes(b'\x00')
    else:
        d2 = SIDECAR_DAMAGE[what](json.loads(keep)); assert d2 != d; side.write_bytes(RR.canonical(d2))
    assert (tmp_path / 'out/pilot_fetch/pilot_fetch.json').exists()   # the completion receipt is present
    router = Router()
    with pytest.raises(IP.PilotRefused, match='sidecar'): fetch(fr, fsha, tmp_path, router)
    assert router.calls == [] and side.read_bytes() != keep   # no re-fetch, no silent re-render or rewrite under the completed identity
    side.write_bytes(keep); r2 = Router(); fetch(fr, fsha, tmp_path, r2); assert r2.calls == []


def test_sidecar_carries_the_frozen_scope_geometry(tmp_path):
    _completed(tmp_path); M = pd.read_parquet(tmp_path / 'out/pilot_fetch/crops_manifest.parquet'); C = pd.read_parquet(tmp_path / 'out/pilot_scope/crops.parquet').set_index('uid')
    for r in M.itertuples(index=False):
        b = (tmp_path / 'crops' / f'{r.uid}.json').read_bytes(); d = json.loads(b); s = C.loc[r.uid]
        assert set(d) == {'schema', 'crop', 'rendered', 'render', 'scope'} and set(d['crop']) == set(C.columns) | {'uid'} and set(d['rendered']) == set(IP.RENDERED_FIELDS)
        for k in ('camera', 'face_camera_rotation', 'sources', 'fov_variant', 'suffix'): assert d['crop'][k] == s[k]
        assert d['crop']['fov_deg'] == float(s.fov_deg) and d['crop']['forward_azimuth_deg'] == float(s.forward_azimuth_deg) and d['rendered']['bytes'] == r.bytes and d['rendered']['qc_flags'] == r.qc_flags
        assert hashlib.sha256(b).hexdigest() == r.sidecar_sha256


@pytest.mark.parametrize('what', ['manifest_face', 'manifest_sidecar_digest', 'stray_crop', 'stray_sidecar', 'crop_same_size_other_bytes'])
def test_receipt_present_reuse_refuses_manifest_and_crop_root_damage(tmp_path, what):
    fr, fsha = _completed(tmp_path); mp = tmp_path / 'out/pilot_fetch/crops_manifest.parquet'; M = pd.read_parquet(mp); router = Router()
    if what.startswith('manifest_'):   # the manifest is a receipt-bound output: any change refuses at the receipt
        M2 = M.copy(); M2.loc[0, 'face' if what == 'manifest_face' else 'sidecar_sha256'] = 99 if what == 'manifest_face' else '0' * 64; mp.chmod(0o644); CO.save_parquet(M2, mp); err = RuntimeError
    elif what == 'crop_same_size_other_bytes':
        f = tmp_path / 'crops' / f'{M.uid.iloc[1]}.jpg'; b = f.read_bytes(); f.chmod(0o644); f.write_bytes(b[:-1] + bytes([b[-1] ^ 1])); err = IP.PilotRefused
    else:
        src = tmp_path / 'crops' / f'{M.uid.iloc[0]}.{"jpg" if what == "stray_crop" else "json"}'; (tmp_path / 'crops' / f'{"f" * 40}{src.suffix}').write_bytes(src.read_bytes()); err = IP.PilotRefused
    with pytest.raises(err): fetch(fr, fsha, tmp_path, router)
    assert router.calls == []


def test_interrupted_atomic_write_is_storage_not_provenance(tmp_path):
    fr, fsha = _completed(tmp_path); (tmp_path / 'crops' / 'x.jpg.tmp4242').write_bytes(b'partial'); r = Router(); fetch(fr, fsha, tmp_path, r); assert r.calls == []


# ------------------------------------------------------------------------------------------------------------------------ a5: the refreshed Google capture
def test_refreshed_orientation_replaces_the_candidate_orientation(tmp_path):
    setup(tmp_path, google_refresh=dict(heading_shift=0.25)); s = CO.load_json(tmp_path / 'out/pilot_scope/scope.json'); g = next(c for c in s['captures'] if c['provider'] == 'google')
    chk = g['refresh_check']['heading_rad']; assert not chk['equal'] and abs(g['heading_rad'] - chk['refreshed']) < 1e-12 and abs(g['heading_rad'] - chk['candidate']) > 0.2   # never the stale candidate value
    Cr = pd.read_parquet(tmp_path / 'out/pilot_scope/crops.parquet'); assert all(abs(json.loads(x)['provider_heading_rad'] - chk['refreshed']) < 1e-12 for x in Cr[Cr.capture_key == GKEY].camera)


@pytest.mark.parametrize('what, kw, match', [('position', dict(lat_shift=1e-4), r"\['lat'"), ('own block', dict(admission=dict(block='9999:9999')), "'block'"), ('block role', dict(admission=dict(block_role='train')), 'block_role'),
                                             ('plan membership', dict(admission=dict(plan_ids='excluded_settings:01:26683')), 'plan_member'), ('LV95 position', dict(admission=dict(e=0.0)), "'e'"), ('date', dict(date=(2023, 5)), 'date')])
def test_refreshed_admission_changes_refuse_the_scope(tmp_path, what, kw, match):
    with pytest.raises(IP.PilotRefused, match=match): setup(tmp_path, google_refresh=kw)
    assert not (tmp_path / 'out/pilot_scope/pilot_scope.json').exists()   # nothing frozen on stale or changed admission


@pytest.mark.parametrize('what, kw, match', [('plan, not executed', dict(network=False), 'plan'), ('attempt differs', dict(item=dict(attempt=1)), 'differs from the recipe pin'), ('state not ok', dict(item=dict(state='final_failure')), 'differs from the recipe pin'),
                                             ('another source record', dict(item=dict(source_record_sha256='0' * 64)), 'differs from the recipe pin')])
def test_refresh_record_and_item_are_authenticated(tmp_path, what, kw, match):
    with pytest.raises(IP.PilotRefused, match=match): setup(tmp_path, google_refresh=kw)


def test_tampered_refresh_record_or_output_refuses(tmp_path):
    r = CO.load_json(SCOPE_RECIPE); st = RR.Store(tmp_path / 'raw'); C = pd.read_parquet(Path(r['image_pilot']['screen']['record']['path']).parent / 'candidates.parquet')
    ref = fake_refresh(tmp_path, st, C)[GKEY]; rep = tmp_path / 'refresh/exact_refresh/refresh_report.json'; keep = rep.read_bytes(); rep.write_bytes(keep + b' ')
    with pytest.raises(IP.PilotRefused, match='differs from its receipt'): IP.authenticate_refresh(GKEY, ref)
    rep.write_bytes(keep); IP.authenticate_refresh(GKEY, ref); ref2 = dict(ref, refresh_record=dict(ref['refresh_record'], sha256='0' * 64))
    with pytest.raises(IP.PilotRefused, match='differs from its pin'): IP.authenticate_refresh(GKEY, ref2)


# ------------------------------------------------------------------------------------------------------------------------ a6: after the executed pilot
def test_the_executed_pilot_exposure_refuses_any_fresh_rescoping(tmp_path):
    with pytest.raises(IP.PilotRefused, match='meet the exposed test pilot_a2_1b0c24cd30222a20'): setup(tmp_path, history='live')
    assert not (tmp_path / 'out/pilot_scope/pilot_scope.json').exists()

