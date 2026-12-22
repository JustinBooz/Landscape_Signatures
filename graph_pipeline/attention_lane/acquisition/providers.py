"""Provider request manifests and interpreters of the a1 metadata screen. No transport here: requests are frozen manifest entries (endpoint + every
parameter value), executed only by the stage through acquisition/transport.py and the bound ledger.

Position first: every interpreter reads a record's recorded position, maps it to LV95, and keeps the record only when it lies inside a remote
setting's frozen envelope AND its own 500 m block is positive (exactly one inherited role among accepted m6 views). Every other record leaves only a
counter. Every kept record's SOURCE-NATIVE object is persisted (acquisition/raw_records.py, review A1-P1) with request / body / parser identity,
field-path redactions and explicit missing fields, and the interpretation references it by digest. Secondary records embedded in an admitted object
(Google neighbours / historical panoramas / places) are not materialised: only their path, count and digest remain. URLs that carry query strings
are redacted; no asset URL is requested or followed.

Providers (metadata endpoints only):
  * apple: Look Around coverage tile z17, pinned streetlevel parser files; wire walk reads pano id + tile position only, and decodes kept panoramas
    with the pinned protobuf types (raw bytes kept); orientation via the pinned geo.convert_pano_orientation.
  * google: photometa coverage tile z17 (phase 1), then photometa by id for kept panoramas (phase 2, manifest frozen from the phase-1 results).
  * mapillary: Graph API /images bbox with explicit fields (token in the Authorization header).
  * panoramax: STAC /api/search bbox.
  * flickr: flickr.photos.search bbox (api_key travels as the provider's required parameter; never persisted: manifests hold a placeholder).
  * commons: MediaWiki geosearch generator with imageinfo / coordinates.
  * kartaview: uncertain provider: capability probe only (at most two calls); access denial stops the provider.
Bing: no network (existing metadata only)."""
import base64, hashlib, importlib, json, math, sys, types
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit, parse_qsl
import numpy as np
from pyproj import Transformer
from metadata_intake import apple_tiles as AT
from . import transport as TR

PIN = Path('/home/jubooz/landscape_signatures/v2_data/engineering/streetlevel_0_12_13_20261016/streetlevel')
PIN_FILES = ('__init__.py', 'dataclasses.py', 'geo.py', 'util.py', 'streetview/api.py', 'streetview/parse.py', 'streetview/protobuf.py', 'streetview/util.py', 'streetview/panorama.py', 'streetview/depth.py',
             'lookaround/geo.py', 'lookaround/api.py', 'lookaround/proto/GroundMetadataTile_pb2.py', 'lookaround/proto/GroundMetadataTile.proto')
TO_LV95 = Transformer.from_crs('EPSG:4326', 'EPSG:2056', always_xy=True)
UA = 'landscape-signatures-a1-metadata-screen/1.0 (research; metadata only)'
ENDPOINTS = dict(apple='https://gspe76-ssl.ls.apple.com/api/tile', google_tile='https://www.google.com/maps/photometa/ac/v1', google_pano='https://www.google.com/maps/photometa/v1', mapillary='https://graph.mapillary.com/images',
                 panoramax='https://api.panoramax.xyz/api/search', flickr='https://api.flickr.com/services/rest/', commons='https://commons.wikimedia.org/w/api.php', kartaview='https://api.openstreetcam.org/2.0/photo/')
MAPILLARY_FIELDS = 'id,captured_at,compass_angle,computed_compass_angle,geometry,computed_geometry,sequence,camera_type,camera_parameters,make,model,is_pano,height,width,exif_orientation,creator,computed_rotation,altitude,computed_altitude'
CREDENTIAL_PARAMS = dict(flickr=('api_key',))
PROVIDER_INFO = dict(   # endpoint / version / access mode / licence-attribution record (handoff: record them)
    apple=dict(endpoints=[ENDPOINTS['apple']], version='Look Around coverage tile z17 (GroundMetadataTile protobuf), parsed with pinned streetlevel 0.12.13 files', access='public library route, no user key (library header token, never persisted)', license='no published research licence; terms caveat recorded (2026-09-30 acquisition TERMS_NOTE)'),
    google=dict(endpoints=[ENDPOINTS['google_tile'], ENDPOINTS['google_pano']], version='photometa ac/v1 coverage tile z17 + photometa v1 by id (pinned streetlevel 0.12.13 builders/parsers); not the Maps Platform Street View API', access='public library route, no key, no billing', license='Google Maps terms restrict storage: terms caveat recorded'),
    mapillary=dict(endpoints=[ENDPOINTS['mapillary']], version='Graph API v4 /images bbox search, explicit fields', access='configured MAPILLARY_TOKEN (OAuth header, never persisted)', license='CC-BY-SA 4.0 (Mapillary open imagery); attribution per creator'),
    panoramax=dict(endpoints=[ENDPOINTS['panoramax']], version='STAC API /api/search (federated meta-catalogue)', access='public, unauthenticated', license='per item licence link (recorded per record)'),
    flickr=dict(endpoints=[ENDPOINTS['flickr']], version='REST flickr.photos.search', access='configured api_key from Flickr_secret.md (query parameter required by the provider; never persisted)', license='per photo licence id (recorded per record); owner attribution'),
    commons=dict(endpoints=[ENDPOINTS['commons']], version='MediaWiki Action API geosearch generator + imageinfo/coordinates', access='public, unauthenticated, descriptive User-Agent', license='per file LicenseShortName (recorded per record); uploader attribution'),
    kartaview=dict(endpoints=[ENDPOINTS['kartaview']], version='API 2.0 /photo/ radius query (capability probe only)', access='unauthenticated public read (FAQ: 100 requests/hour; this pilot <= 60/hour)', license='CC-BY-SA 4.0 per KartaView terms (not yet confirmed per record)'),
    bing=dict(endpoints=[], version='no request', access='existing 2026-09-30 metadata only', license='Microsoft terms restrict storage: terms caveat recorded'))


def pinned_digests(): return {rel: hashlib.sha256((PIN / rel).read_bytes()).hexdigest() for rel in PIN_FILES}


def pinned(expected):
    """The pinned streetlevel modules (inert package stubs; the package __init__ files never run), after a digest check of every file; refuses any
    loaded streetlevel module from outside the pinned tree."""
    got = pinned_digests()
    if got != expected: raise RuntimeError('pinned streetlevel files differ from their pins: refused')
    for n, d in (('streetlevel', PIN), ('streetlevel.streetview', PIN / 'streetview'), ('streetlevel.lookaround', PIN / 'lookaround'), ('streetlevel.lookaround.proto', PIN / 'lookaround/proto')):
        m = sys.modules.get(n)
        if m is None: m = types.ModuleType(n); sys.modules[n] = m
        if not getattr(m, '__path__', None): m.__path__ = [str(d)]
    mods = {k: importlib.import_module(f'streetlevel.{k}') for k in ('streetview.parse', 'streetview.api', 'streetview.util', 'lookaround.geo', 'lookaround.api', 'lookaround.proto.GroundMetadataTile_pb2')}
    for n, m in list(sys.modules.items()):
        f = getattr(m, '__file__', None)
        if n.startswith('streetlevel') and f and not str(Path(f).resolve()).startswith(str(PIN.resolve())): raise RuntimeError(f'streetlevel module {n} loaded from outside the pinned tree: refused')
    return mods


# ------------------------------------------------------------------------------------------------------------------------ envelopes
class Envelopes:
    """Frozen remote-setting envelopes (LV95 capture extent + envelope) and the positive-block map."""
    def __init__(self, settings, positive, envelope_m, block_m=500):
        self.S = [dict(plan_id=r.plan_id, setting=int(r.setting), role=r.role, block=r.block, block_role=r.block_role, e=float(r.e), n=float(r.n), box=(float(r.e0) - envelope_m, float(r.n0) - envelope_m, float(r.e1) + envelope_m, float(r.n1) + envelope_m)) for r in settings.itertuples(index=False)]
        self.pos = positive; self.m = block_m

    def admit(self, lat, lon):
        """(plan ids, record dict) or ([], reason)."""
        if lat is None or lon is None or not (np.isfinite(lat) and np.isfinite(lon)): return [], 'no_finite_recorded_position'
        e, n = TO_LV95.transform(float(lon), float(lat)); b = f'{int(math.floor(e / self.m))}:{int(math.floor(n / self.m))}'
        hit = [s['plan_id'] for s in self.S if s['box'][0] <= e <= s['box'][2] and s['box'][1] <= n <= s['box'][3]]
        if not hit: return [], 'outside_envelope'
        if b not in self.pos: return [], 'own_block_not_positive'
        return hit, dict(e=float(e), n=float(n), block=b, block_role=self.pos[b], plan_ids='|'.join(hit))

    def by_id(self): return {s['plan_id']: s for s in self.S}


def tiles_of(box_wgs84, wgs84_to_tile):
    w, s, e, n = box_wgs84; xs, ys = zip(wgs84_to_tile(s, w, 17), wgs84_to_tile(n, e, 17)); return [(x, y) for x in range(min(xs), max(xs) + 1) for y in range(min(ys), max(ys) + 1)]


def bbox_str(b): return ','.join(f'{v:.6f}' for v in b)


# ------------------------------------------------------------------------------------------------------------------------ manifests
def phase1(remote, cfg, mods):
    """{(provider, key): entry} of the frozen phase-1 requests; entries carry url, exact params (credential params as placeholders), header names, kind."""
    G = mods['streetview.util']; geo_tile = lambda lat, lon, z: _tile(lat, lon, z); out = {}
    tiles = sorted({t for b in remote.bbox_wgs84 for t in tiles_of(list(b), geo_tile)})
    for x, y in tiles:
        out[('apple', f'tile_{x}_{y}')] = dict(kind='tile', url=ENDPOINTS['apple'], params={}, header_names=['maps-tile-style', 'maps-tile-x', 'maps-tile-y', 'maps-tile-z', 'maps-auth-token'], tile=[x, y])
        out[('google', f'tile_{x}_{y}')] = dict(kind='tile', url=ENDPOINTS['google_tile'], params=dict(pb=f'!1m1!1smaps_sv.tactile!6m3!1i{x}!2i{y}!3i17!8b1'), header_names=['User-Agent'], tile=[x, y])
    for r in remote.itertuples(index=False):
        b = list(r.bbox_wgs84); pid = r.plan_id
        out[('mapillary', f'bbox_{pid}')] = dict(kind='bbox', url=ENDPOINTS['mapillary'], params=dict(bbox=bbox_str(b), fields=MAPILLARY_FIELDS, limit='500'), header_names=['Authorization'], plan_id=pid)
        out[('panoramax', f'bbox_{pid}')] = dict(kind='bbox', url=ENDPOINTS['panoramax'], params=dict(bbox=bbox_str(b), limit='500'), header_names=['User-Agent'], plan_id=pid)
        out[('flickr', f'bbox_{pid}')] = dict(kind='bbox', url=ENDPOINTS['flickr'], params=dict(method='flickr.photos.search', api_key='<credential:flickr_api_key>', bbox=bbox_str(b), has_geo='1', media='photos', extras='geo,license,date_taken,date_upload,o_dims,media', per_page='250', page='1', format='json', nojsoncallback='1'), header_names=['User-Agent'], plan_id=pid)
        rad = int(min(10000, max(10, math.ceil(math.hypot(r.e1 - r.e0, r.n1 - r.n0) / 2 + cfg['envelope_m']))))
        out[('commons', f'geo_{pid}')] = dict(kind='bbox', url=ENDPOINTS['commons'], params=dict(action='query', format='json', generator='geosearch', ggscoord=f'{r.lat:.6f}|{r.lon:.6f}', ggsradius=str(rad), ggsnamespace='6', ggslimit='50', prop='imageinfo|coordinates', iiprop='timestamp|user|size|mime|extmetadata', iiextmetadatafilter='DateTimeOriginal|LicenseShortName', coprop='type|dim', colimit='max'), header_names=['User-Agent'], plan_id=pid)
    r0 = remote.iloc[0]
    out[('kartaview', 'capability')] = dict(kind='capability', url=ENDPOINTS['kartaview'], params=dict(lat=f'{r0.lat:.6f}', lng=f'{r0.lon:.6f}', radius='50'), header_names=['User-Agent'], plan_id=r0.plan_id)
    return out


def _tile(lat, lon, z):
    n = 2 ** z; x = int((lon + 180.0) / 360.0 * n); y = int((1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n); return x, y


def phase2(google_tile_results, cfg, mods):
    """Google panoramas by id: the nearest `google_per_setting` kept panoramas of every remote setting (from the ledger's interpreted tile results)."""
    api = mods['streetview.api']; best = {}
    for res in google_tile_results:
        for p in (res or {}).get('records', []):
            for pid in p['plan_ids'].split('|'): best.setdefault(pid, {})[p['provider_id']] = p['dist_to_centroid'][pid]
    out = {}
    for pid in sorted(best):
        for gid, _ in sorted(best[pid].items(), key=lambda kv: (kv[1], kv[0]))[:int(cfg['google_per_setting'])]:
            key = f'pano_{gid}'
            if ('google', key) in out: continue
            u = urlsplit(api.build_find_panorama_by_id_request_url(gid, False, 'en')); out[('google', key)] = dict(kind='pano', url=f'{u.scheme}://{u.netloc}{u.path}', params=dict(parse_qsl(u.query, keep_blank_values=True)), header_names=['User-Agent'], plan_id=pid, pano=gid)
    return out


def headers(provider, entry, mods, secrets):
    if provider == 'apple': return mods['lookaround.api']._build_coverage_tile_request_headers(entry['tile'][0], entry['tile'][1])
    if provider == 'mapillary': return {'Authorization': f'OAuth {secrets["mapillary"]}'}
    return {'User-Agent': UA}


def live_params(provider, entry, secrets):
    p = dict(entry['params'])
    for k in CREDENTIAL_PARAMS.get(provider, ()): p[k] = secrets[provider]
    return p


def bound_entry(provider, entry, secrets):
    """The manifest entry with credential placeholders replaced (transport-side identity check only; never persisted)."""
    return dict(entry, params=live_params(provider, entry, secrets))


def allowlist(manifest):
    out = {}
    for (prov, key), e in manifest.items():
        u = urlsplit(e['url']); out.setdefault(('https', u.hostname, u.path), set()).update(e['params'])
    return {k: frozenset(v) for k, v in out.items()}


def request_identity(provider, key, entry, deps):
    """The persisted request identity: endpoint, exact non-credential params, header NAMES and the code / parser / config identity."""
    return dict(provider=provider, key=key, kind=entry['kind'], host=urlsplit(entry['url']).hostname, path=urlsplit(entry['url']).path, params=entry['params'], header_names=entry['header_names'], deps=deps)


# ------------------------------------------------------------------------------------------------------------------------ interpreters
def classify(res):
    o = res['outcome']
    if o == 'ok': return 'ok'
    if res['status'] in (401, 403): return 'auth_failure'
    if o.startswith(('request_failed', 'read_failed', 'deadline')) or res['status'] in (429, 500, 502, 503, 504): return 'retryable'
    return 'final_failure'


def _json(body, strip=0):
    t = body.decode('utf-8', 'strict')[strip:]; return json.loads(t)


def _dist(env, rec):
    S = env.by_id(); return {pid: float(math.hypot(rec['e'] - S[pid]['e'], rec['n'] - S[pid]['n'])) for pid in rec['plan_ids'].split('|')}


def _finish(records, counts, extra=None): return TR.redact(dict(records=records, counts=dict(sorted(counts.items())), **(extra or {})))


# ------------------------------------------------------------------------------------------------------------------------ source records (A1-P1)
PARSERS = dict(apple='metadata_intake.apple_tiles wire walk + pinned GroundMetadataTile_pb2 + pinned lookaround.geo', google_tile='pinned streetview.parse.parse_coverage_tile_response index paths',
               google_pano='pinned streetview.parse.parse_panorama_id_response', mapillary='Graph API JSON item', panoramax='STAC feature JSON', flickr='REST photo JSON', commons='MediaWiki page JSON')


class Sink:
    """Persistence context of one request: the raw store, the request identity and the parser identity. Every admitted record is written to the
    store (atomically, content-addressed) BEFORE the interpreted result that references it is completed in the ledger."""
    def __init__(self, store, provider, key, entry, parser_code_sha256, pins):
        self.store, self.provider, self.key, self.entry, self.code, self.pins = store, provider, key, entry, parser_code_sha256, pins

    def put(self, res, kind, provider_id, source, admission, redactions=(), missing=(), binary=False, parser=None):
        from . import raw_records as RR
        req = dict(provider=self.provider, key=self.key, host=res.get('host'), path=res.get('path'), params=self.entry['params'], body_sha256=res.get('sha256'), decoded_bytes=res.get('decoded_bytes'), status=res.get('status'))
        par = dict(interpreter=parser or PARSERS.get(self.provider), providers_py_sha256=self.code, streetlevel_pins_sha256=hashlib.sha256(json.dumps(self.pins, sort_keys=True).encode()).hexdigest() if self.pins else None)
        return self.store.put(RR.record(self.provider, kind, provider_id, req, par, admission, source, redactions, missing, binary))


def _admission(info): return {k: info[k] for k in ('e', 'n', 'block', 'block_role', 'plan_ids')}


def _need(sink):
    if sink is None: raise RuntimeError('a new request needs a raw source-record sink (A1-P1): refused')
    return sink


def _missing_paths(obj, paths):
    out = []
    for name, steps in paths.items():
        cur = obj
        try:
            for st in steps: cur = cur[st]
            if cur is None: out.append(name)
        except (KeyError, IndexError, TypeError): out.append(name)
    return out


def apple_interpret(tile, env, mods, sink=None):
    pb, G = mods['lookaround.proto.GroundMetadataTile_pb2'], mods['lookaround.geo']
    def interpret(res):
        st = classify(res)
        if st != 'ok': return st, None, res['outcome']
        body = res['body']
        try: panos, builds, cams, coord = AT.index(body)
        except AT.MalformedTile as ex: return 'final_failure', None, f'malformed_response: {ex}'
        if coord is None or (coord['x'], coord['y'], coord['z']) != (tile[0], tile[1], 17): return 'final_failure', None, 'tile_identity_mismatch'
        recs, c = [], Counter(panos=len(panos))
        for k, sl in enumerate(panos):
            tp = None
            for f, wt, v in AT.fields(body, sl[0], sl[1]):
                if f == 10 and wt == 2: tp = v
            if tp is None: c['no_tile_position'] += 1; continue
            xy = {n: AT._int32(x) for n, wt2, x in AT.fields(body, tp[0], tp[1], frozenset({1, 2})) if wt2 == 0}
            lat, lon = G.protobuf_tile_offset_to_wgs84(xy.get(1, 0), xy.get(2, 0), tile[0], tile[1]); hit, info = env.admit(lat, lon)
            if not hit: c[info] += 1; continue
            raw = bytes(body[sl[0]:sl[1]]); p = pb.GroundMetadataTile.PhotoPosition.FromString(raw); bidx = int(p.build_table_idx); idx = list(p.camera_metadata_idx)
            if not 0 <= bidx < len(builds) or not idx or any(i < 0 or i >= len(cams) for i in idx): c['invalid_build_or_camera_reference'] += 1; continue
            b_raw = bytes(body[builds[bidx][0]:builds[bidx][1]]); b = pb.GroundMetadataTile.GroundDataBuild.FromString(b_raw); t = p.tile_position
            h, pi, ro = G.convert_pano_orientation(lat, lon, t.yaw, t.pitch, t.roll); cr = [bytes(body[cams[i][0]:cams[i][1]]) for i in idx]; cm = [pb.CameraMetadata.FromString(r) for r in cr]
            rec = dict(provider='apple', provider_id=str(p.panoid), build_id=str(b.build_id), capture_key=f'{p.panoid}_{b.build_id}', revision=int(p.revision), timestamp_ms=int(p.timestamp), captured_at=datetime.fromtimestamp(p.timestamp / 1000.0, timezone.utc).isoformat(),
                       lat=float(lat), lon=float(lon), raw_yaw=int(t.yaw), raw_pitch=int(t.pitch), raw_roll=int(t.roll), raw_altitude=int(t.altitude), heading_rad=float(h), pitch_rad=float(pi), roll_rad=float(ro), heading_source='apple_tile_own_orientation_pinned_parser',
                       coverage_type=int(b.coverage_type), build_index=int(b.index), data_format_version=int(b.data_format_version), cameras=len(cm), lens_fov_s=[float(x.lens_projection.fov_s) for x in cm], lens_fov_h=[float(x.lens_projection.fov_h) for x in cm],
                       lens_cy=[float(x.lens_projection.cy) for x in cm], camera_numbers=[int(x.camera_number) for x in cm], camera_metadata_idx=idx, tile=f'{tile[0]},{tile[1]}', **info)
            src = dict(tile=list(tile), pano_index=k, build_index=bidx, camera_metadata_idx=idx, raw_pano_b64=base64.b64encode(raw).decode(), raw_build_b64=base64.b64encode(b_raw).decode(), raw_cameras_b64=[base64.b64encode(r).decode() for r in cr])
            rec['source_record_sha256'] = _need(sink).put(res, 'apple_tile_pano_slices', rec['capture_key'], src, _admission(info), missing=[] if t.altitude else ['tile_position.altitude'])
            rec['dist_to_centroid'] = _dist(env, rec); recs.append(rec); c['kept'] += 1
        return 'ok', _finish(recs, c, dict(builds_in_tile=len(builds), cameras_in_tile=len(cams))), 'parsed'
    return interpret


GOOGLE_TILE_FIELDS = dict(id=(0, 0, 1), lat=(0, 2, 0, 2), lon=(0, 2, 0, 3), elevation=(0, 2, 1, 0), heading=(0, 2, 2, 0), raw_pitch=(0, 2, 2, 1), roll=(0, 2, 2, 2), links=(1,))


def google_tile_interpret(tile, env, mods, sink=None):
    U = mods['streetview.util']
    def interpret(res):
        st = classify(res)
        if st != 'ok': return st, None, res['outcome']
        try: T = _json(res['body'], 4)
        except (ValueError, UnicodeDecodeError): return 'final_failure', None, 'malformed_response'
        recs, c = [], Counter()
        raw = (T[1][1] if T and len(T) > 1 and T[1] else []) or []
        c['panos'] = len(raw)
        for k, rp in enumerate(raw):
            try:
                if rp[0][0] == 1: c['skipped_by_pinned_rule'] += 1; continue
                lat, lon = float(rp[0][2][0][2]), float(rp[0][2][0][3])
            except (TypeError, IndexError, ValueError): c['malformed_record'] += 1; continue
            hit, info = env.admit(lat, lon)
            if not hit: c[info] += 1; continue
            gid = rp[0][0][1]; o = rp[0][2][2]
            rec = dict(provider='google', provider_id=str(gid), capture_key=str(gid), third_party=bool(U.is_third_party_panoid(gid)), lat=lat, lon=lon, heading_rad=math.radians(o[0]), pitch_rad=math.radians(90 - o[1]), roll_rad=math.radians(o[2]),
                       heading_source='google_photometa_provider_orientation_unvalidated', elevation=float(rp[0][2][1][0]) if rp[0][2][1] else None, tile=f'{tile[0]},{tile[1]}', tile_index=k, link_indices=list(rp[1] or []) if len(rp) > 1 else [], **info)
            rec['source_record_sha256'] = _need(sink).put(res, 'google_coverage_tile_pano', gid, dict(tile=list(tile), index=k, record=rp), _admission(info), missing=_missing_paths(rp, GOOGLE_TILE_FIELDS))
            rec['dist_to_centroid'] = _dist(env, rec); recs.append(rec); c['kept'] += 1
        return 'ok', _finish(recs, c), 'parsed'
    return interpret


GOOGLE_PANO_FIELDS = dict(id=(1, 1), image_sizes=(2, 3, 0), tile_size=(2, 3, 1), lat=(5, 0, 1, 0, 2), lon=(5, 0, 1, 0, 3), heading=(5, 0, 1, 2, 0), raw_pitch=(5, 0, 1, 2, 1), roll=(5, 0, 1, 2, 2), elevation=(5, 0, 1, 1, 0),
                          date=(6, 7), source=(6, 5, 2), country=(5, 0, 1, 4), copyright=(4, 0, 0, 0, 0), depth=(5, 0, 5, 1, 2), links=(5, 0, 6), upload_date=(6, 8))
GOOGLE_SECONDARY = [((5, 0, 3, 0), '$[5][0][3][0] other panoramas (neighbours / historical): secondary records, not admitted'), ((5, 0, 8), '$[5][0][8] dates of other panoramas: secondary records, not admitted'),
                    ((5, 0, 7), '$[5][0][7] building levels of other panoramas: secondary records, not admitted'), ((5, 0, 9), '$[5][0][9] places / artworks: secondary entities, not admitted')]


def google_pano_interpret(entry, env, mods, sink=None):
    P = mods['streetview.parse']
    def interpret(res):
        st = classify(res)
        if st != 'ok': return st, None, res['outcome']
        try: J = _json(res['body'], 4); pano = P.parse_panorama_id_response(J)
        except (ValueError, UnicodeDecodeError, TypeError, IndexError, KeyError): return 'final_failure', None, 'malformed_response'
        if pano is None: return 'final_failure', None, 'not_found'
        if str(pano.id) != entry['pano']: return 'final_failure', None, 'returned_another_panorama'
        hit, info = env.admit(pano.lat, pano.lon)
        if not hit: return 'ok', _finish([], Counter({info: 1})), 'parsed'   # not admitted: nothing of the source is stored
        msg = json.loads(json.dumps(J[1][0])); red = []; missing = _missing_paths(msg, GOOGLE_PANO_FIELDS)
        others = None
        try: others = msg[5][0][3][0]
        except (IndexError, TypeError, KeyError): others = None
        for steps, why in GOOGLE_SECONDARY:
            from . import raw_records as RR
            msg = RR.omit(msg, list(steps), why, red, why.split(' ')[0])
        from . import raw_records as RR
        msg, red2 = RR.redact_with_paths(msg); red += red2
        d = pano.date; up = pano.upload_date; isz = [[s.x, s.y] for s in (pano.image_sizes or [])]; ts = [pano.tile_size.x, pano.tile_size.y] if getattr(pano, 'tile_size', None) else None
        rec = dict(provider='google', provider_id=str(pano.id), capture_key=str(pano.id), lat=float(pano.lat), lon=float(pano.lon), heading_rad=pano.heading, pitch_rad=pano.pitch, roll_rad=pano.roll, heading_source='google_photometa_provider_orientation_unvalidated',
                   date=(d.isoformat() if hasattr(d, 'isoformat') else (f'{d.year}-{d.month:02d}' + (f'-{d.day:02d}' if getattr(d, 'day', None) else '')) if d else None),
                   upload_date=(f'{up.year}-{up.month:02d}' if up else None), source=pano.source, country=pano.country_code, elevation=pano.elevation, image_sizes=isz, tile_size=ts, links=len(pano.links or []),
                   historical_count=len(pano.historical or []), secondary_records_not_materialised=len(others) if isinstance(others, list) else 0, missing_source_fields=missing, **info)
        rec['source_record_sha256'] = _need(sink).put(res, 'google_photometa_pano', pano.id, msg, _admission(info), red, missing)
        rec['dist_to_centroid'] = _dist(env, rec); return 'ok', _finish([rec], Counter(kept=1)), 'parsed'
    return interpret


def _ms_iso(v):
    try: return datetime.fromtimestamp(int(v) / 1000.0, timezone.utc).isoformat()
    except (TypeError, ValueError, OverflowError): return None


MAPILLARY_EXPECTED = [f for f in MAPILLARY_FIELDS.split(',')]


def mapillary_interpret(entry, env, mods, sink=None):
    from . import raw_records as RR
    def interpret(res):
        st = classify(res)
        if st != 'ok': return st, None, res['outcome']
        try: J = _json(res['body'])
        except (ValueError, UnicodeDecodeError): return 'final_failure', None, 'malformed_response'
        recs, c = [], Counter(items=len(J.get('data', [])))
        for it in J.get('data', []):
            g = (it.get('geometry') or {}).get('coordinates') or [None, None]; hit, info = env.admit(g[1], g[0])
            if not hit: c[info] += 1; continue
            cg = (it.get('computed_geometry') or {}).get('coordinates')
            rec = dict(provider='mapillary', provider_id=str(it['id']), capture_key=str(it['id']), lat=float(g[1]), lon=float(g[0]), captured_at=_ms_iso(it.get('captured_at')), captured_at_ms=it.get('captured_at'), sequence=it.get('sequence'),
                       compass_angle=it.get('compass_angle'), computed_compass_angle=it.get('computed_compass_angle'), computed_rotation=it.get('computed_rotation'), computed_lat=cg[1] if cg else None, computed_lon=cg[0] if cg else None,
                       camera_type=it.get('camera_type'), camera_parameters=it.get('camera_parameters'), make=it.get('make'), model=it.get('model'), is_pano=it.get('is_pano'), height=it.get('height'), width=it.get('width'),
                       exif_orientation=it.get('exif_orientation'), creator_id=(it.get('creator') or {}).get('id'), altitude=it.get('altitude'), computed_altitude=it.get('computed_altitude'),
                       heading_source='mapillary_recorded_compass_unvalidated' if it.get('compass_angle') is not None else 'none_recorded', **info)
            src, red = RR.redact_with_paths(it)
            rec['source_record_sha256'] = _need(sink).put(res, 'mapillary_graph_image', it['id'], src, _admission(info), red, [f for f in MAPILLARY_EXPECTED if it.get(f) is None])
            rec['dist_to_centroid'] = _dist(env, rec); recs.append(rec); c['kept'] += 1
        return 'ok', _finish(recs, c, dict(more_pages=bool((J.get('paging') or {}).get('next')))), 'parsed'
    return interpret


def panoramax_interpret(entry, env, mods, sink=None):
    from . import raw_records as RR
    def interpret(res):
        st = classify(res)
        if st != 'ok': return st, None, res['outcome']
        try: J = _json(res['body'])
        except (ValueError, UnicodeDecodeError): return 'final_failure', None, 'malformed_response'
        feats = J.get('features', []); recs, c = [], Counter(items=len(feats))
        for f in feats:
            g = (f.get('geometry') or {}).get('coordinates') or [None, None]; hit, info = env.admit(g[1], g[0])
            if not hit: c[info] += 1; continue
            p = f.get('properties', {}) or {}; io = p.get('pers:interior_orientation') or {}; lic = next((l.get('title') for l in f.get('links', []) if l.get('rel') == 'license'), p.get('license'))
            rec = dict(provider='panoramax', provider_id=str(f['id']), capture_key=str(f['id']), lat=float(g[1]), lon=float(g[0]), captured_at=p.get('datetime'), collection=f.get('collection'), azimuth_deg=p.get('view:azimuth'),
                       pitch_deg=p.get('pers:pitch'), roll_deg=p.get('pers:roll'), camera_manufacturer=io.get('camera_manufacturer'), camera_model=io.get('camera_model'), focal_length=io.get('focal_length'), field_of_view=io.get('field_of_view'),
                       sensor_array_dimensions=io.get('sensor_array_dimensions'), producer=p.get('geovisio:producer'), status=p.get('geovisio:status'), license=lic, asset_keys=sorted((f.get('assets') or {}).keys()),
                       heading_source='panoramax_recorded_azimuth_unvalidated' if p.get('view:azimuth') is not None else 'none_recorded', **info)
            src, red = RR.redact_with_paths(f)
            rec['source_record_sha256'] = _need(sink).put(res, 'panoramax_stac_feature', f['id'], src, _admission(info), red, [k for k in ('datetime', 'view:azimuth', 'pers:interior_orientation', 'pers:pitch', 'pers:roll') if p.get(k) is None])
            rec['dist_to_centroid'] = _dist(env, rec); recs.append(rec); c['kept'] += 1
        return 'ok', _finish(recs, c, dict(more_pages=any(l.get('rel') == 'next' for l in J.get('links', [])))), 'parsed'
    return interpret


def flickr_interpret(entry, env, mods, sink=None):
    from . import raw_records as RR
    def interpret(res):
        st = classify(res)
        if st != 'ok': return st, None, res['outcome']
        try: J = _json(res['body'])
        except (ValueError, UnicodeDecodeError): return 'final_failure', None, 'malformed_response'
        if J.get('stat') != 'ok': return ('auth_failure' if J.get('code') in (100, 98, 99) else 'final_failure'), None, f'flickr_stat_fail_code_{J.get("code")}'
        ph = (J.get('photos') or {}).get('photo', []); recs, c = [], Counter(items=len(ph))
        for x in ph:
            try: lat, lon = float(x.get('latitude')), float(x.get('longitude'))
            except (TypeError, ValueError): c['no_finite_recorded_position'] += 1; continue
            hit, info = env.admit(lat, lon)
            if not hit: c[info] += 1; continue
            rec = dict(provider='flickr', provider_id=str(x['id']), capture_key=str(x['id']), owner=x.get('owner'), lat=lat, lon=lon, accuracy=x.get('accuracy'), captured_at=x.get('datetaken'), date_granularity=x.get('datetakengranularity'), date_unknown=x.get('datetakenunknown'),
                       uploaded=x.get('dateupload'), license=x.get('license'), o_width=x.get('o_width'), o_height=x.get('o_height'), media=x.get('media'), heading_source='none_recorded', **info)
            src, red = RR.redact_with_paths(x)
            rec['source_record_sha256'] = _need(sink).put(res, 'flickr_photo', x['id'], src, _admission(info), red, [k for k in ('datetaken', 'owner', 'license') if x.get(k) is None])
            rec['dist_to_centroid'] = _dist(env, rec); recs.append(rec); c['kept'] += 1
        return 'ok', _finish(recs, c, dict(more_pages=int((J.get('photos') or {}).get('pages', 1) or 1) > 1)), 'parsed'
    return interpret


def commons_interpret(entry, env, mods, sink=None):
    from . import raw_records as RR
    def interpret(res):
        st = classify(res)
        if st != 'ok': return st, None, res['outcome']
        try: J = _json(res['body'])
        except (ValueError, UnicodeDecodeError): return 'final_failure', None, 'malformed_response'
        pages = list(((J.get('query') or {}).get('pages') or {}).values()); recs, c = [], Counter(items=len(pages))
        for p in pages:
            co = (p.get('coordinates') or [{}])[0]; hit, info = env.admit(co.get('lat'), co.get('lon'))
            if not hit: c[info] += 1; continue
            ii = (p.get('imageinfo') or [{}])[0]; em = ii.get('extmetadata') or {}
            rec = dict(provider='commons', provider_id=str(p['pageid']), capture_key=str(p['pageid']), title=p.get('title'), lat=float(co['lat']), lon=float(co['lon']), coordinate_type=co.get('type'), coordinate_primary=co.get('primary', None) is not None,
                       uploaded=ii.get('timestamp'), user=ii.get('user'), width=ii.get('width'), height=ii.get('height'), mime=ii.get('mime'), captured_at=(em.get('DateTimeOriginal') or {}).get('value'), license=(em.get('LicenseShortName') or {}).get('value'),
                       heading_source='none_recorded', **info)
            src, red = RR.redact_with_paths(p)
            rec['source_record_sha256'] = _need(sink).put(res, 'commons_page', p['pageid'], src, _admission(info), red, [k for k in ('DateTimeOriginal', 'LicenseShortName') if em.get(k) is None])
            rec['dist_to_centroid'] = _dist(env, rec); recs.append(rec); c['kept'] += 1
        return 'ok', _finish(recs, c, dict(more_pages='continue' in J)), 'parsed'
    return interpret


def kartaview_interpret(entry, env, mods, sink=None):
    def interpret(res):
        st = classify(res)
        if st == 'auth_failure': return st, dict(capability='access_denied', status=res['status']), 'access_denied'
        if st != 'ok': return st, (dict(capability='endpoint_not_supported', status=res['status']) if st == 'final_failure' else None), res['outcome']
        try: J = _json(res['body'])
        except (ValueError, UnicodeDecodeError): return 'final_failure', dict(capability='malformed_response'), 'malformed_response'
        txt = json.dumps(J)[:2000].lower()
        if 'restricted' in txt or 'unauthor' in txt or 'forbidden' in txt: return 'auth_failure', dict(capability='access_denied_in_body'), 'access_denied'
        items = J.get('result', {}).get('data') if isinstance(J.get('result'), dict) else J.get('data')
        return 'ok', TR.redact(dict(capability='metadata_reachable', top_level_keys=sorted(J)[:20], items=len(items) if isinstance(items, list) else None, item_keys=sorted(items[0])[:40] if isinstance(items, list) and items and isinstance(items[0], dict) else None)), 'parsed'
    return interpret


INTERPRETERS = dict(apple=lambda e, env, m, sink: apple_interpret(e['tile'], env, m, sink), mapillary=mapillary_interpret, panoramax=panoramax_interpret, flickr=flickr_interpret, commons=commons_interpret, kartaview=kartaview_interpret)


def interpreter(provider, entry, env, mods, sink=None):
    if provider == 'google': return google_tile_interpret(entry['tile'], env, mods, sink) if entry['kind'] == 'tile' else google_pano_interpret(entry, env, mods, sink)
    return INTERPRETERS[provider](entry, env, mods, sink)
