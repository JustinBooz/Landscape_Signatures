"""The a2 image pilot: exact finite scope (`pilot_scope`, offline) and the driver (`pilot_fetch`; network only after review). Dispatch
predictive-acquisition-a2-repair-and-driver-20261028.

SCOPE (reviewed selection only: 5 captures, 20 images, at most 160 MiB, 3 excluded-plan settings, 4 dependence components; nothing expands it):
  * capture identity: provider id, build / revision, capture time, own recorded orientation, own block and role, new dependence component;
  * Apple camera identity: the admitted coverage-tile slices of the capture (raw store); the crop camera of face f is the camera at camera order f
    (m4 association); exact fov_s / fov_h / cy per face;
  * render identity: the corpus producer, executed from its hash-pinned file:
      - HEIC -> JPEG q95 (fetch_async.heic_to_jpeg);
      - _apple_face_to_rect_p -> equi_to_pers 518^2 at the achieved capped FOV (fov_capped, crop_version 2) -> JPEG q90 (_pack_crop);
      - Google: tile grid of image_sizes[min(3, n - 1)] / tile_size, pinned stitch, lossless RGB, equi_to_pers at yaw pairs (0, pi) / (pi/2, 3pi/2),
        fov90, JPEG q90;
  * library identity: Pillow / pillow_heif / equilib / numpy module digests (a drift refuses rendering);
  * rotation identity: rig rotation of the pinned parser and the relative-rotation-v2 face camera, as metadata only (crops are level, face-centred,
    as the producer);
  * crop identity: image_uid = sha1(provider|pano|suffix|image_type|crop_version=2|fov=variant), the corpus key;
  * pre-pixel allocation: every component is `development_render_diagnostic`. The exposure entry is frozen here and registered in the exposure history
    BEFORE the first pixel request. These captures can never be claimed as fresh camera validation, calibration, campaign or cohort support.
    Protocol association stays the excluded-plan planning association; the final allocation is made by the registered allocator after admission.
    The append-only own-block role is kept;
  * caps: per asset (Apple face, Google tile) received / decoded maxima, per key 2 attempts, total attempts, total 160 MiB received and decoded,
    storage, active time;
  * stopping conditions.
The Google capture's tile grid needs the exact-id source record (image_sizes, tile_size) that a1 did not retain (A1-P1). Its scope is frozen with
ceilings and stays `awaiting_exact_id_refresh` until that record exists; no size is guessed.

REFRESHED GOOGLE CAPTURE (a5): the executed exact_refresh stage record is pinned in the recipe and authenticated: record digest, output digests per its
receipt, network executed, and the report item for the key equal to the pin (state ok, attempt, body digest, source record). The capture's geometry then
comes from the refreshed record through the pinned parser, never from the screen candidate:
  * position (lat / lon, LV95 e / n), own block and role, plan membership and capture date must equal the screened values. Screen admission, the
    protection closure and the exposure units were computed on those values, so any difference refuses the scope with the exact fields, and is recorded
    as a failed acquisition outcome (the next bounded action is a reviewed re-screen of the refreshed values, never an expansion);
  * orientation (heading / pitch / roll, provider-stated, unvalidated) is taken from the refreshed record. A difference from the candidate is recorded;
  * the tile grid comes from the refreshed image_sizes / tile_size under the frozen ceilings.
Every compared field is persisted (`refresh_check`: candidate, refreshed, equal).

STORAGE (review A2-P2): before the first request the device must keep its free-space headroom for the whole remaining envelope; before every reservation
and every crop promotion the retained raw / crop / pilot totals (existing, partial and temporary files) plus the next write must fit their caps and
the headroom must hold after it; a stop leaves the ledger and atomic files consistent for a later resume. COMPLETED REUSE (review A2-P1) re-authenticates
every asset, crop, sidecar, scope source record and the exposure history before reporting success.

DRIVER: separate image authorization ledger (screen_budget: one binding, caps, pacing, Retry-After, durable waits). Exposure is registered first. For
each asset:
  * asset-mode transport with exact frozen identity;
  * bytes stored atomically (content-addressed) before the ledger completion that references them;
  * a decode probe.
Rendering then uses the pinned producer functions. Each crop and its canonical sidecar (the complete frozen-scope crop row: identity, face, camera,
rotation, azimuth, achieved FOV, sources; the rendered digest / size / QC flags; render identity and scope digest; its sha256 in the crop manifest) is
written atomically. Resume replays the ledger with zero requests and verifies every stored asset. A missing or corrupt
asset refuses. An existing crop must re-render to its recorded digest (render drift refuses). A magenta-glitch source drops the capture (producer
rule)."""
import ast, base64, hashlib, importlib, io, json, math, os, re, shutil, time
from pathlib import Path
from urllib.parse import urlsplit, parse_qsl
import numpy as np, pandas as pd
from . import common as CO, exposure as EX, providers as P, raw_records as RR, rotation as RO, screen_budget as SB, screen_requests as SR, transport as TR

STAGE_SCOPE, STAGE_FETCH = 'pilot_scope', 'pilot_fetch'
SCOPE_OUTPUTS = dict(scope='scope.json', assets='assets.parquet', crops='crops.parquet', allocation='allocation.json')
FETCH_OUTPUTS = dict(assets_state='assets_state.parquet', crops_manifest='crops_manifest.parquet', report='pilot_report.json')
CODE = {**SR.REQUEST_CODE, **{f'acquisition/{n}': CO.HERE / n for n in ('exposure.py', 'rotation.py', 'image_pilot.py')}}
PACKAGES = ('acquisition', 'metadata_intake')
S_SCOPE, S_FETCH = CO.Stage(STAGE_SCOPE, SCOPE_OUTPUTS, CODE, PACKAGES), CO.Stage(STAGE_FETCH, FETCH_OUTPUTS, CODE, PACKAGES)
APPLE_SUFFIX = {'face0_face2': (0, 2), 'face1_face3': (1, 3)}; GOOGLE_YAWS = {'0_180': (0.0, math.pi), '90_270': (math.pi / 2, 3 * math.pi / 2)}
FACE_ENDPOINT = 'https://gspe72-ssl.ls.apple.com/mnn_us/'
GOOGLE_TILE = 'https://streetviewpixels-pa.googleapis.com/v1/tile'
GOOGLE_HEADERS = {'Origin': 'https://www.google.com', 'Referer': 'https://www.google.com/', 'User-Agent': 'Mozilla/5.0 (Windows NT 11.0; Win64; x64; rv:151.0) Gecko/20100101 Firefox/151.0'}
PRODUCER_FUNCS = dict(reproject_fix=('equi_to_pers', 'bing_side_face', '_apple_face_to_rect_p', 'crop_qc_flags', '_pack_crop', '_rgb_array', '_crops_worker'), fetch_async=('heic_to_jpeg',))
LIBS = ('PIL.Image', 'pillow_heif', 'equilib', 'numpy')


class PilotRefused(RuntimeError): pass
class StorageStop(PilotRefused): pass


GiB = 1 << 30


# ------------------------------------------------------------------------------------------------------------------------ storage (A2-P2)
def _du(root):
    """Retained bytes under a root: complete, partial and temporary files all count."""
    root = Path(root); return sum(f.stat().st_size for f in root.rglob('*') if f.is_file()) if root.exists() else 0


def _device_free(path):
    p = Path(path)
    while not p.exists(): p = p.parent
    return shutil.disk_usage(p).free


def storage_check(st, next_raw=0, next_crop=0, phase='request', envelope=False):
    """StorageStop unless the retained raw / crop / pilot totals (existing + partial + temporary files) plus the next write fit their caps AND every
    device keeps its free-space headroom after the write. envelope=True (before the first request) requires headroom for the whole remaining contracted
    envelope (raw and crop caps minus what is already retained)."""
    raw, crop = _du(st['raw_root']), _du(st['crop_root']); free = min(_device_free(st['raw_root']), _device_free(st['crop_root']))
    if envelope: next_raw, next_crop = max(0, int(st['max_raw_bytes']) - raw), max(0, int(st['max_crop_bytes']) - crop)
    why = []
    if raw + next_raw > int(st['max_raw_bytes']): why.append(f'raw {raw} + {next_raw} > cap {st["max_raw_bytes"]}')
    if crop + next_crop > int(st['max_crop_bytes']): why.append(f'crops {crop} + {next_crop} > cap {st["max_crop_bytes"]}')
    if raw + crop + next_raw + next_crop > int(st['max_raw_bytes']) + int(st['max_crop_bytes']): why.append('pilot (phase) storage cap')
    if free - next_raw - next_crop < float(st['bulk_min_free_gib']) * GiB: why.append(f'device free {free} - {next_raw + next_crop} below the {st["bulk_min_free_gib"]} GiB headroom')
    if why: raise StorageStop(f'{phase}: ' + '; '.join(why) + ': stopped (nothing written or requested; resume after space is restored)')
    return dict(raw=raw, crop=crop, free=free)


# ------------------------------------------------------------------------------------------------------------------------ producer / libraries
def library_identity():
    out = {}
    for m in LIBS:
        mod = importlib.import_module(m); out[m] = dict(version=getattr(mod, '__version__', None) or getattr(importlib.import_module(m.split('.')[0]), '__version__', None), file_sha256=CO.sha(mod.__file__))
    return out


def load_producer(pins):
    """The corpus producer functions, compiled from their exact hash-pinned files (only the named top-level functions and the constants they use)."""
    ns = dict(math=math, io=io, np=np, OUT_SIZE=518, _E2P={}, MAGENTA_FRAC_DROP=0.15)
    from PIL import Image
    from equilib import Equi2Pers
    ns.update(Image=Image, Equi2Pers=Equi2Pers); digests = {}
    for name, funcs in PRODUCER_FUNCS.items():
        pin = pins[name]
        if CO.sha(pin['path']) != pin['sha256']: raise PilotRefused(f'producer file {name} differs from its pin: refused')
        src = Path(pin['path']).read_text(); tree = ast.parse(src)
        for fn in funcs:
            node = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn), None)
            if node is None: raise PilotRefused(f'producer function {fn} not found in {name}: refused')
            seg = ast.get_source_segment(src, node); digests[f'{name}.{fn}'] = hashlib.sha256(seg.encode()).hexdigest()
            exec(compile(ast.Module(body=[node], type_ignores=[]), pin['path'], 'exec'), ns)
    for const, val in (('OUT_SIZE', 518), ('MAGENTA_FRAC_DROP', 0.15)):
        if f'\n{const} = {val}' not in Path(pins['reproject_fix']['path']).read_text(): raise PilotRefused(f'producer constant {const} differs: refused')
    return ns, digests


def apple_fov(fov_s, fov_h, cy):
    """The producer's achieved (capped) FOV of one Apple face: min(2 * below * 0.95, fov_s * 0.95, 72) degrees."""
    below = math.degrees(fov_h / 2 - cy); return min(2 * below * 0.95, math.degrees(fov_s) * 0.95, 72.0)


SIDECAR_SCHEMA = 'a4-crop-sidecar-v1'
RENDERED_FIELDS = ('crop_sha256', 'bytes', 'qc_flags')
MANIFEST_SCOPE_FIELDS = ('capture_key', 'suffix', 'image_type', 'face', 'fov_variant', 'fov_deg')
TMP_NAME = re.compile(r'\.tmp\d+$')   # an interrupted atomic write (raw_records.Store._atomic): counted by storage_check, never provenance


def _plain(v):
    """The JSON-plain value of one parquet / record cell: None / NaN -> None, numpy scalars -> bool / int / float, anything else as a string."""
    if v is None: return None
    if isinstance(v, (bool, np.bool_)): return bool(v)
    if isinstance(v, (int, np.integer)): return int(v)
    if isinstance(v, (float, np.floating)): return None if math.isnan(float(v)) else float(v)
    return v if isinstance(v, str) else str(v)


def scope_crops(Cr):
    """{uid: scope crop row} of the frozen scope; refuses duplicate uids."""
    rows = {r['uid']: r for r in Cr.to_dict('records')}
    if len(rows) != len(Cr): raise PilotRefused('the frozen scope repeats a crop uid: refused')
    return rows


def sidecar_bytes(scope_row, rendered, render, scope_sha):
    """The canonical sidecar of one crop (review A3-P1). It carries:
      * the crop's complete frozen-scope row: identity, geometry (face, fov_variant, fov_deg, camera, face_camera_rotation, forward_azimuth_deg) and sources;
      * the rendered facts (crop sha256, size, QC flags);
      * the render identity (producer function digest, libraries) and the scope digest.
    The writer and every verifier build it with this one function. Its sha256 is recorded in the receipt-authenticated crop manifest, and verification
    compares the file byte-for-byte, so a missing, extra or changed field refuses."""
    return RR.canonical(dict(schema=SIDECAR_SCHEMA, crop={k: _plain(v) for k, v in scope_row.items()}, rendered={k: _plain(rendered[k]) for k in RENDERED_FIELDS}, render=render, scope=scope_sha))


def image_uid(provider, pano, suffix, image_type, variant): return hashlib.sha1(f'{provider}|{pano}|{suffix}|{image_type}|crop_version=2|fov={variant}'.encode()).hexdigest()


def pinned_module(name, rel, sha256):
    """One more pinned streetlevel module (after providers.pinned set the inert package stubs), loaded from its exact file after a digest check."""
    f = P.PIN / rel
    if CO.sha(f) != sha256: raise PilotRefused(f'pinned streetlevel file {rel} differs from its pin: refused')
    m = importlib.import_module(name)
    if Path(m.__file__).resolve() != f.resolve(): raise PilotRefused(f'{name} loaded from outside the pinned tree: refused')
    return m


def google_tiles(rec, mods, max_tiles):
    """(zoom, width, height, tile_w, tile_h, [(x, y)]) from a retained exact-id source record, through the pinned parser; refuses beyond the ceiling."""
    pano = mods['streetview.parse'].parse_panorama_id_response([None, [RR.parse_view(RR.source_of(rec))]])
    if pano is None or not pano.image_sizes or not getattr(pano, 'tile_size', None): raise PilotRefused('the exact-id source record carries no image_sizes / tile_size: refused (never guessed)')
    z = min(3, len(pano.image_sizes) - 1); w, h = pano.image_sizes[z].x, pano.image_sizes[z].y; tw, th = pano.tile_size.x, pano.tile_size.y
    xy = [(x, y) for x in range(math.ceil(w / tw)) for y in range(math.ceil(h / th))]
    if len(xy) > int(max_tiles) or w != 2 * h: raise PilotRefused(f'refreshed grid {len(xy)} tiles / {w}x{h} exceeds the frozen ceiling or is not 2:1: refused')
    return z, w, h, tw, th, xy


# ------------------------------------------------------------------------------------------------------------------------ refreshed Google capture (a5)
REFRESH_PREFIX = 'a2refresh_pano_'
POSITION_TOL_DEG, POSITION_TOL_M, ANGLE_TOL_RAD = 1e-9, 1e-6, 1e-9


def authenticate_refresh(key, ref):
    """The executed refresh of one capture: its stage record (pinned digest), its outputs (digests per the receipt) and its report item, which must equal
    the recipe's pin. Returns the report item."""
    rp = Path(ref['refresh_record']['path'])
    if not rp.exists() or CO.sha(rp) != ref['refresh_record']['sha256']: raise PilotRefused(f'{key}: the exact_refresh stage record is missing or differs from its pin: refused')
    r = CO.load_json(rp)['receipt']
    for k, e in r['outputs'].items():
        f = rp.parent / e['path']
        if not f.exists() or CO.sha(f) != e['sha256']: raise PilotRefused(f'{key}: exact_refresh output {k} differs from its receipt: refused')
    rep = CO.load_json(rp.parent / r['outputs']['report']['path'])
    if rep.get('network') is not True: raise PilotRefused(f'{key}: the pinned refresh is a plan, not an executed refresh: refused')
    items = [it for it in rep['items'] if it['key'] == REFRESH_PREFIX + key]
    if len(items) != 1: raise PilotRefused(f'{key}: the executed refresh reports {len(items)} items for this key: refused')
    it = items[0]; want = dict(state='ok', attempt=ref['attempt'], body_sha256=ref['body_sha256'], source_record_sha256=ref['source_record_sha256'])
    got = {k: it.get(k) for k in want}
    if got != want: raise PilotRefused(f'{key}: the executed refresh item {got} differs from the recipe pin {want}: refused')
    return it


def refresh_check(c, pid, grec, mods):
    """(refreshed values, per-field comparison with the screen candidate). Refuses when position, own block / role, plan membership or date differ."""
    pano = mods['streetview.parse'].parse_panorama_id_response([None, [RR.parse_view(RR.source_of(grec))]])
    if pano is None or str(pano.id) != str(c.provider_id): raise PilotRefused(f'{c.provider_id}: the refreshed record does not parse to this panorama: refused')
    adm = grec.get('admission') or {}; d = pano.date
    new = dict(lat=float(pano.lat), lon=float(pano.lon), e=adm.get('e'), n=adm.get('n'), block=adm.get('block'), block_role=adm.get('block_role'), plan_member=pid in str(adm.get('plan_ids') or '').split('|'),
               date=(f'{d.year}-{d.month:02d}' + (f'-{d.day:02d}' if getattr(d, 'day', None) else '')) if d else None, heading_rad=float(pano.heading), pitch_rad=float(pano.pitch), roll_rad=float(pano.roll))
    old = dict(lat=float(c.lat), lon=float(c.lon), e=float(c.e), n=float(c.n), block=c.block, block_role=c.block_role, plan_member=pid in str(c.plan_ids).split('|'), date=c.date if isinstance(c.date, str) else None,
               heading_rad=float(c.heading_rad), pitch_rad=float(c.pitch_rad), roll_rad=float(c.roll_rad))
    def same(k):
        a, b = old[k], new[k]
        if a is None or b is None: return a is None and b is None
        if k in ('lat', 'lon'): return abs(a - b) <= POSITION_TOL_DEG
        if k in ('e', 'n'): return abs(a - b) <= POSITION_TOL_M
        if k.endswith('_rad'): return abs(math.remainder(a - b, 2 * math.pi)) <= ANGLE_TOL_RAD
        return a == b
    check = {k: dict(candidate=old[k], refreshed=new[k], equal=same(k)) for k in old}
    changed = [k for k in ('lat', 'lon', 'e', 'n', 'block', 'block_role', 'plan_member', 'date') if not check[k]['equal']]
    if changed: raise PilotRefused(f'{c.provider_id}: refreshed {changed} differ from the screened values {[(k, check[k]["candidate"], check[k]["refreshed"]) for k in changed]}: refused (admission, protection closure and exposure units were computed on the screened values; failed acquisition outcome; next bounded action: a reviewed re-screen of the refreshed values)')
    return new, check


# ------------------------------------------------------------------------------------------------------------------------ scope
def authenticate_screen(cfg):
    rp = Path(cfg['screen']['record']['path'])
    if CO.sha(rp) != cfg['screen']['record']['sha256']: raise PilotRefused('provider screen record differs from its pin: refused')
    r = CO.load_json(rp)['receipt']; out = {}
    for k, e in r['outputs'].items():
        f = rp.parent / e['path']
        if CO.sha(f) != e['sha256']: raise PilotRefused(f'provider screen output {k} differs from its receipt: refused')
        out[k] = f
    return out, dict(record=cfg['screen']['record']['sha256'], outputs={k: e['sha256'] for k, e in r['outputs'].items()})


def apple_cameras(rec, pb):
    """Per face 0..3: the camera at camera order f (the admitted tile slices), with its exact lens values."""
    src = RR.source_of(rec); cams = [pb.CameraMetadata.FromString(base64.b64decode(c)) for c in src['raw_cameras_b64']]
    if len(cams) < 4: raise PilotRefused(f'{rec["provider_id"]}: fewer than four side cameras in the admitted record: refused (ambiguous camera association)')
    pano = pb.GroundMetadataTile.PhotoPosition.FromString(base64.b64decode(src['raw_pano_b64'])); build = pb.GroundMetadataTile.GroundDataBuild.FromString(base64.b64decode(src['raw_build_b64']))
    out = []
    for f in range(4):
        lp = cams[f].lens_projection; out.append(dict(face=f, camera_order=f, camera_metadata_idx=list(pano.camera_metadata_idx)[f], camera_number=int(cams[f].camera_number), fov_s=float(lp.fov_s), fov_h=float(lp.fov_h), cy=float(lp.cy),
                                                   achieved_fov_deg=apple_fov(float(lp.fov_s), float(lp.fov_h), float(lp.cy)), position_yaw=float(cams[f].position.yaw), position_pitch=float(cams[f].position.pitch), position_roll=float(cams[f].position.roll)))
    return out, dict(panoid=str(pano.panoid), build_id=str(build.build_id), revision=int(pano.revision), timestamp_ms=int(pano.timestamp), coverage_type=int(build.coverage_type))


def face_path(panoid, build_id, face, zoom):
    p = panoid.zfill(20); return FACE_ENDPOINT + '/'.join(p[i:i + 4] for i in range(0, 20, 4)) + f'/{build_id.zfill(10)}/t/{face}/{zoom}'


def run_scope(recipe, rsha, out, log=print):
    sd = Path(out) / STAGE_SCOPE; sd.mkdir(parents=True, exist_ok=True); CO.import_closure(CODE, PACKAGES); cfg = recipe['image_pilot']
    paths, ident = authenticate_screen(cfg); mods = P.pinned(cfg['streetlevel_pins']); pb = mods['lookaround.proto.GroundMetadataTile_pb2']
    store = RR.Store(cfg['raw_store_root']); ns, fdig = load_producer(cfg['producer']); libs = library_identity()
    inputs = dict(screen=ident, producer=fdig, libraries=libs, exposure_history_expected=recipe['exposure_history']['expected'])
    rec = S_SCOPE.complete(sd, rsha, inputs, log)
    if rec is not None:   # A2-P1: the scope's source records and the exposure history must still authenticate
        for c in CO.load_json(sd / SCOPE_OUTPUTS['scope'])['captures']:
            if c.get('source_record_sha256'): store.get(c['source_record_sha256'])
        H = EX.open_history(recipe['exposure_history']); H.__exit__(); return rec
    T = CO.load_json(paths['tranche']); sel = [(r['plan_id'], r['provider'], r['capture_key']) for r in T['rows']]
    if sorted(sel) != sorted((x['plan_id'], x['provider'], x['capture_key']) for x in cfg['reviewed_selection']): raise PilotRefused('the screen tranche differs from the reviewed selection: refused (nothing expands the pilot)')
    C = pd.read_parquet(paths['candidates']).set_index(['plan_id', 'provider', 'capture_key'])
    H = EX.open_history(recipe['exposure_history'])
    try: prior = H.entries()
    finally: H.__exit__()
    from scipy.spatial import cKDTree
    Cm = pd.read_parquet(CO.M6 / recipe['m6']['consume']['captures'], columns=['capture', 'm6_component', 'e', 'n']); closure = EX.Closure(Cm.capture, Cm.m6_component, Cm.e, Cm.n, float(cfg['exposure_link_m']), CO.M6_MANIFEST[:12])
    caps, assets, crops = [], [], []
    for pid, prov, key in sorted(sel):
        c = C.loc[(pid, prov, key)]; c = c.iloc[0] if isinstance(c, pd.DataFrame) else c
        if c.admission_state != 'admitted_for_image_proposal' or not bool(c.fresh_camera_validation_eligible): raise PilotRefused(f'{key}: not admitted / not fresh at the screen: refused')
        row = dict(plan_id=pid, provider=prov, capture_key=key, provider_id=str(c.provider_id), new_component=c.new_component, block=c.block, block_role=c.block_role, setting_role=c.setting_role, captured_at=c.captured_at if isinstance(c.captured_at, str) else None,
                   heading_rad=float(c.heading_rad), pitch_rad=float(c.pitch_rad), roll_rad=float(c.roll_rad), route=c.route, source_record_states=c.source_record_states, e=float(c.e), n=float(c.n),
                   domain='apple_2021_rig_campaign_window_rendering_path_unverified' if prov == 'apple' and str(c.captured_at)[:4] == '2021' else ('apple_later_camera_unqualified' if prov == 'apple' else 'google_provider_orientation_unvalidated'),
                   units=sorted(closure.units(f'{prov}:{key}', float(c.e), float(c.n))))
        if prov == 'apple':
            srec = store.get(c.source_record_sha256); cams, ids = apple_cameras(srec, pb)
            if ids['panoid'] != row['provider_id'] or f'{ids["panoid"]}_{ids["build_id"]}' != key: raise PilotRefused(f'{key}: the source record identity differs from the selected capture: refused')
            R = RO.rig_rotation(row['heading_rad'], row['pitch_rad'], row['roll_rad'])
            row.update(state='scope_frozen', source_record_sha256=c.source_record_sha256, **ids, cameras=cams, rig_rotation=R.tolist())
            for cam in cams:
                f = cam['face']; url = face_path(ids['panoid'], ids['build_id'], f, cfg['apple']['zoom'])
                assets.append(dict(provider='apple', capture_key=key, asset_key=f'face_{key}_{f}_z{cfg["apple"]["zoom"]}', kind='asset', url=url, params=json.dumps({'sid': '<credential:apple_sid>', 'accessKey': '<credential:apple_access_key>'}),
                                   face=f, zoom=cfg['apple']['zoom'], content='heic', max_bytes=int(cfg['caps']['providers']['apple']['per_attempt']['decoded_bytes'])))
            for suf, (fa, fb) in APPLE_SUFFIX.items():
                for it, f in (('img1', fa), ('img2', fb)):
                    cam = cams[f]; Rf = RO.apple_face_camera(row['heading_rad'], row['pitch_rad'], row['roll_rad'], ['back', 'left', 'front', 'right'][f])
                    crops.append(dict(provider='apple', capture_key=key, pano=ids['panoid'], suffix=suf, image_type=it, face=f, fov_variant='fov_capped', fov_deg=cam['achieved_fov_deg'], uid=image_uid('apple', ids['panoid'], suf, it, 'fov_capped'),
                                      sources=json.dumps([f'face_{key}_{f}_z{cfg["apple"]["zoom"]}']), camera=json.dumps(cam), face_camera_rotation=json.dumps(Rf.tolist()), forward_azimuth_deg=RO.forward_azimuth(Rf)))
        elif cfg.get('google_refresh', {}).get(key):
            ref = cfg['google_refresh'][key]; item = authenticate_refresh(key, ref); grec = store.get(ref['source_record_sha256'])
            if grec['provider_id'] != key or grec['kind'] != 'google_photometa_pano': raise PilotRefused(f'{key}: the refreshed source record is not this panorama: refused')
            new, check = refresh_check(c, pid, grec, mods)
            z, w, h, tw, th, xy = google_tiles(grec, mods, cfg['google']['max_tiles'])
            row.update(heading_rad=new['heading_rad'], pitch_rad=new['pitch_rad'], roll_rad=new['roll_rad'], e=float(new['e']), n=float(new['n']), captured_at=new['date'], geometry_source='refreshed exact-id source record (pinned parser)',
                       refresh_check=check, units=sorted(closure.units(f'{prov}:{key}', float(new['e']), float(new['n']))))
            row.update(state='scope_frozen', source_record_sha256=ref['source_record_sha256'], refresh=dict(ref, item_missing_source_fields=item.get('missing_source_fields')), zoom=z, width=w, height=h, tile_w=tw, tile_h=th, tiles=len(xy),
                       ceilings=dict(zoom_rule='min(3, len(image_sizes) - 1)', max_tiles=int(cfg['google']['max_tiles']), per_tile_bytes=int(cfg['caps']['providers']['google']['per_attempt']['decoded_bytes']), equirect_aspect='width == 2 * height', met=True))
            for x, y in xy:
                assets.append(dict(provider='google', capture_key=key, asset_key=f'tile_{key}_{x}_{y}_z{z}', kind='asset', url=GOOGLE_TILE, params=json.dumps(dict(cb_client='maps_sv.tactile', panoid=key, x=str(x), y=str(y), zoom=str(z), nbt='1', fover='2')),
                                   face=None, zoom=z, content='jpeg', max_bytes=int(cfg['caps']['providers']['google']['per_attempt']['decoded_bytes']), tile_x=x, tile_y=y))
            for suf, (ya, yb) in GOOGLE_YAWS.items():
                for it, yaw in (('img1', ya), ('img2', yb)):
                    crops.append(dict(provider='google', capture_key=key, pano=key, suffix=suf, image_type=it, face=None, fov_variant='fov90', fov_deg=90.0, uid=image_uid('google', key, suf, it, 'fov90'), sources=json.dumps([f'tile_{key}_{x}_{y}_z{z}' for x, y in xy]),
                                      camera=json.dumps(dict(yaw_rad=yaw, width=w, height=h, zoom=z, tile_w=tw, tile_h=th, provider_heading_rad=new['heading_rad'], provider_pitch_rad=new['pitch_rad'], provider_roll_rad=new['roll_rad'], orientation='google_photometa_provider_orientation_unvalidated (refreshed record)')),
                                      face_camera_rotation=None, forward_azimuth_deg=None))
        else:
            row.update(state='awaiting_exact_id_refresh', source_record_sha256=None, reason='a1 retained only a projection of the exact-id record (A1-P1): image_sizes / tile_size unavailable; the tile grid is frozen only after the reviewed exact-id refresh, never guessed',
                       ceilings=dict(zoom_rule='min(3, len(image_sizes) - 1)', max_tiles=int(cfg['google']['max_tiles']), per_tile_bytes=int(cfg['caps']['providers']['google']['per_attempt']['decoded_bytes']), equirect_aspect='width == 2 * height'))
            for suf, (ya, yb) in GOOGLE_YAWS.items():
                for it, yaw in (('img1', ya), ('img2', yb)):
                    crops.append(dict(provider='google', capture_key=key, pano=key, suffix=suf, image_type=it, face=None, fov_variant='fov90', fov_deg=90.0, uid=image_uid('google', key, suf, it, 'fov90'), sources=json.dumps(['tiles: frozen after refresh']), camera=json.dumps(dict(yaw_rad=yaw)), face_camera_rotation=None, forward_azimuth_deg=None))
        caps.append(row)
    units = sorted({u for r in caps for u in r['units']})
    for e in prior:
        ov = set(units) & set(e['units'])
        if ov: raise PilotRefused(f'the pilot units meet the exposed test {e["name"]} ({len(ov)} units): refused (these captures must be fresh at allocation)')
    comps = sorted({r['new_component'] for r in caps}); settings = sorted({r['plan_id'] for r in caps})
    env = cfg['reviewed_envelope']
    if len(caps) != env['captures'] or len(crops) != env['images'] or len(comps) != env['components'] or len(settings) != env['settings']: raise PilotRefused(f'scope {len(caps)} captures / {len(crops)} images / {len(comps)} components / {len(settings)} settings differs from the reviewed envelope: refused')
    allocation = dict(schema='a2-pilot-allocation-v1', components={c: dict(role='development_render_diagnostic', captures=[r['capture_key'] for r in caps if r['new_component'] == c]) for c in comps},
                      exposure_entry=dict(name=f'pilot_a2_{CO.digest(dict(units=units, captures=[r["capture_key"] for r in caps]))[:16]}', mode='fresh', role='development_render_diagnostic', units=units, captures=sorted(r['capture_key'] for r in caps),
                                          registered='at driver start, before the first pixel request'),
                      protocol=dict(association='excluded-plan planning association (planning only)', final_allocation='by the registered allocator after admission; never fit; append-only', own_block_roles={r['capture_key']: r['block_role'] for r in caps}),
                      claims_excluded=['fresh camera validation', 'calibration', 'campaign / event independence', 'cohort support', 'readiness'],
                      prior_tests_unchanged='the native TA / TB / TE results and their failures stand; native-versus-later domains stay separate')
    scope = dict(schema='a2-image-pilot-scope-v1', reviewed_envelope=env, captures=caps, render=dict(producer_function_sha256=fdig, producer_files={k: v['sha256'] for k, v in cfg['producer'].items()}, libraries=libs,
                 apple=dict(zoom=cfg['apple']['zoom'], faces=[0, 1, 2, 3], association='camera order == face (m4)', stage_jpeg_quality=95, crop='equi_to_pers 518^2 at the achieved capped FOV, JPEG q90, crop_version 2, fov_capped'),
                 google=dict(zoom_rule='min(3, len(image_sizes) - 1)', tile_url=GOOGLE_TILE, tile_params='cb_client=maps_sv.tactile, panoid, x, y, zoom, nbt=1, fover=2 (the corpus producer patch)', stitch='pinned streetlevel.util.stitch_equirectangular_tiles', crop='equi_to_pers yaw pairs, fov90, JPEG q90')),
                 caps=cfg['caps'], storage=cfg['storage'], stopping=cfg['stopping'], images=len(crops), raw_assets_frozen=len(assets), google=google_state(caps))
    CO.save_json(sd / SCOPE_OUTPUTS['scope'], scope); CO.save_parquet(pd.DataFrame(assets), sd / SCOPE_OUTPUTS['assets']); CO.save_parquet(pd.DataFrame(crops), sd / SCOPE_OUTPUTS['crops']); CO.save_json(sd / SCOPE_OUTPUTS['allocation'], allocation)
    rec = S_SCOPE.write(sd, rsha, inputs, dict(summary=dict(captures=len(caps), images=len(crops), apple_assets=int(sum(a['provider'] == 'apple' for a in assets)), google_assets=int(sum(a['provider'] == 'google' for a in assets)), components=len(comps), settings=len(settings),
                                                            google_state=google_state(caps))), log); log(json.dumps(rec['summary'])); return rec


def google_state(caps):
    g = [r for r in caps if r['provider'] == 'google']
    if not g: return 'none'
    if all(r['state'] == 'scope_frozen' for r in g): return 'scope_frozen from the executed exact-id refresh (geometry from the refreshed record; refresh_check persisted)'
    return 'awaiting_exact_id_refresh (tile assets frozen only after the refreshed source record exists)'


# ------------------------------------------------------------------------------------------------------------------------ driver
def _ledger_recipe(cfg): return {'provider_screen': dict(authorization=cfg['authorization'], caps=cfg['caps'], ledger=cfg['ledger'])}


def probe(content, data):
    """Decode probe of one asset: (width, height, format) or a refusal reason."""
    from PIL import Image
    try:
        if content == 'heic':
            import pillow_heif; h = pillow_heif.open_heif(data); return (int(h.size[0]), int(h.size[1]), 'heic'), None
        im = Image.open(io.BytesIO(data)); im.verify(); return (int(im.size[0]), int(im.size[1]), im.format.lower()), None
    except Exception as ex: return None, f'decode_probe_failed:{type(ex).__name__}'


def asset_interpret(asset, store):
    def interpret(res):
        st = P.classify(res)
        if st != 'ok': return st, None, res['outcome']
        dims, why = probe(asset['content'], res['body'])
        if why: return 'final_failure', dict(decode=why), why
        d = store.put_bytes(res['body'])   # stored atomically BEFORE the completion that references it
        return 'ok', dict(asset_sha256=d, bytes=len(res['body']), width=dims[0], height=dims[1], format=dims[2], content_type=(res.get('headers') or {}).get('content-type')), 'stored'
    return interpret


def asset_attempt(L, asset, store, ctx):
    """One asset key to a resolved state, through the asset-mode transport (exact frozen identity) and the image ledger."""
    entry = dict(kind='asset', url=asset['url'], params=json.loads(asset['params'])); request = dict(provider=asset['provider'], key=asset['asset_key'], kind='asset', host=urlsplit(asset['url']).hostname, path=urlsplit(asset['url']).path, params=entry['params'], deps=ctx['deps'])
    while True:
        state, comp, H = SR.resolve(L, asset['provider'], 'asset', asset['asset_key'], request)
        if state != 'open': return state, comp
        if not ctx['network']: raise SR.NetworkNotAuthorized(f'{asset["asset_key"]} is unresolved and network use is not authorized by the recipe: refused (no reservation written)')
        SB.wait_turn(L, asset['provider'], ctx['sleep'], ctx['clock'])
        storage_check(ctx['storage'], next_raw=int(L.per_attempt(asset['provider'])['decoded_bytes']), phase=f'before reserving {asset["asset_key"]}')   # no reservation, no request without room for its maximum
        a, per = L.reserve(asset['provider'], 'asset', asset['asset_key'], request, ctx['clock'])
        live, headers = ctx['credentials'](asset, entry)
        res = ctx['http'](asset['url'], live, headers, {('https', request['host'], request['path']): frozenset(live)}, dict(entry, params=live), per['decoded_bytes'], per['wire_bytes'], asset=True, **ctx['timeouts'])
        try: st, result, note = asset_interpret(asset, store)(res)
        except Exception as ex: st, result, note = 'final_failure', None, f'interpreter_failed:{type(ex).__name__}'
        from metadata_intake import provider as PV
        ra = PV.retry_after_s((res.get('headers') or {}).get('retry-after'), ctx['clock']()); rc = ctx['retry']
        delay = float(rc['unparsed_retry_after_s']) if ra == 'unparsed' else (max(ra, float(rc['backoff_s']) if st == 'retryable' else 0.0) if ra is not None else (float(rc['backoff_s']) if st == 'retryable' else None))
        L.complete(a, res['accounted_bytes'], dict(key=asset['asset_key'], state=st, note=note, retry_after=ra, **TR.record(res)), result=result, next_allowed=None if delay is None else ctx['clock']() + delay)
        ctx['log'](f'{asset["asset_key"]}: attempt {a} -> {st} ({res["status"]}, {res["wire_bytes"]} B)')


def credentials(auth_module):
    """Live request parameters / headers of one asset: Apple faces are signed per request by the pinned authenticator (session id + access key, never
    persisted); Google tiles carry their frozen parameters and the pinned library's static headers."""
    auth = auth_module.Authenticator() if auth_module is not None else None
    def cred(asset, entry):
        if asset['provider'] == 'google': return dict(entry['params']), dict(GOOGLE_HEADERS)
        u = urlsplit(auth.authenticate_url(asset['url'])); live = dict(parse_qsl(u.query, keep_blank_values=True))
        if set(live) != set(entry['params']): raise PilotRefused('the authenticated face URL carries other parameters than the frozen entry: refused')
        return live, {}
    return cred


def render_google(cap, assets_ok, store, ns, crops, mods):
    tiles = {(int(a['tile_x']), int(a['tile_y'])): store.get_bytes(a['asset_sha256']) for a in assets_ok}
    U = importlib.import_module('streetlevel.util')   # pinned (providers.pinned refuses any streetlevel module from outside the pinned tree)
    im = U.stitch_equirectangular_tiles(tiles, cap['width'], cap['height'], cap['tile_w'], cap['tile_h'])
    if im.width != 2 * im.height: raise PilotRefused(f'{cap["capture_key"]}: stitched panorama is not 2:1: refused')
    arr = ns['_rgb_array'](im); packed = ns['_crops_worker'](arr, [('pers', json.loads(c['camera'])['yaw_rad'], 90.0) for c in crops])
    return [(c, b, flags) for c, (b, flags) in zip(crops, packed)]


def render_apple(cap, assets_ok, store, ns, crops):
    jpeg = {}
    for a in assets_ok:
        jpeg[a['face']] = ns['heic_to_jpeg'](store.get_bytes(a['asset_sha256']))
    out = []
    from PIL import Image
    for c in crops:
        cam = json.loads(c['camera']); face = Image.open(io.BytesIO(jpeg[c['face']])).convert('RGB')
        im, fov = ns['_apple_face_to_rect_p'](face, cam['fov_s'], cam['fov_h'], cam['cy'])
        if abs(fov - c['fov_deg']) > 1e-9: raise PilotRefused(f'{c["uid"]}: achieved FOV differs from the frozen scope: refused')
        b, flags = ns['_pack_crop'](im); out.append((c, b, flags))
    return out


def run_fetch(recipe, rsha, out, log=print, http=None, sleep=time.sleep, clock=time.time, registry=None):
    sd = Path(out) / STAGE_FETCH; sd.mkdir(parents=True, exist_ok=True); CO.import_closure(CODE, PACKAGES); cfg = recipe['image_pilot']
    scd = Path(cfg['scope_dir']); srec = CO.load_json(scd / f'{STAGE_SCOPE}.json')['receipt']
    if srec['code'] != CO.code_hashes(CODE): raise PilotRefused('the frozen scope was produced by other code: refused')
    for k, e in srec['outputs'].items():
        if CO.sha(scd / e['path']) != e['sha256']: raise PilotRefused(f'scope output {k} differs from its receipt: refused')
    scope = CO.load_json(scd / SCOPE_OUTPUTS['scope']); A = pd.read_parquet(scd / SCOPE_OUTPUTS['assets']); Cr = pd.read_parquet(scd / SCOPE_OUTPUTS['crops']); alloc = CO.load_json(scd / SCOPE_OUTPUTS['allocation'])
    ns, fdig = load_producer(cfg['producer']); libs = library_identity()
    if fdig != scope['render']['producer_function_sha256'] or libs != scope['render']['libraries']: raise PilotRefused('producer / library identity differs from the frozen scope: refused (render drift)')
    store = RR.Store(cfg['storage']['raw_root']); crop_root = Path(cfg['storage']['crop_root']); mods = P.pinned(cfg['streetlevel_pins'])
    deps = CO.digest(dict(code=CO.code_hashes(SR.REQUEST_CODE), scope=srec['outputs'], caps=cfg['caps'])); inputs = dict(scope=srec['outputs'], producer=fdig, libraries=libs, deps=deps)
    L = SB.ledger_for(_ledger_recipe(cfg), registry)
    try:
        rp = sd / f'{STAGE_FETCH}.json'
        if rp.exists():
            SB.verify_receipt_ledger(CO.load_json(rp)['receipt'], L); r0 = S_FETCH.complete(sd, rsha, inputs, log)
            if r0 is not None: verify_fetch(sd, recipe, cfg, srec, scope, Cr, alloc, fdig, libs); return r0   # A2-P1: payloads and protection, not only the receipt
        ex = alloc['exposure_entry']
        if not cfg['network']:   # a dry run never registers exposure: every asset must already be resolved in the ledger
            open_ = [x['asset_key'] for x in A.to_dict('records') if SR.resolve(L, x['provider'], 'asset', x['asset_key'], dict(provider=x['provider'], key=x['asset_key'], kind='asset', host=urlsplit(x['url']).hostname, path=urlsplit(x['url']).path, params=json.loads(x['params']), deps=deps))[0] == 'open']
            if open_: raise SR.NetworkNotAuthorized(f'{len(open_)} pilot assets are unresolved and the recipe does not authorize network use: refused before exposure registration or any reservation')
        if any(SR.resolve(L, x['provider'], 'asset', x['asset_key'], dict(provider=x['provider'], key=x['asset_key'], kind='asset', host=urlsplit(x['url']).hostname, path=urlsplit(x['url']).path, params=json.loads(x['params']), deps=deps))[0] == 'open' for x in A.to_dict('records')):
            storage_check(cfg['storage'], envelope=True, phase='before the first request')   # headroom for the whole remaining envelope, before exposure or any request
        H = EX.open_history(recipe['exposure_history'])
        try: EX.register(H, dict(schema='a1-exposure-entry-v1', name=ex['name'], test_identity=CO.digest(dict(scope=srec['outputs'])), mode='fresh', reanalysis_of=None, new_pixel_reads=True, captures=ex['captures'], views=int(len(Cr)), units=ex['units'], cohorts={'development_render_diagnostic': ex['captures']}, closure=dict(link_radius_m=cfg['exposure_link_m']), role=ex['role']))
        finally: H.__exit__()
        auth = pinned_module('streetlevel.lookaround.auth', 'lookaround/auth.py', cfg['apple']['auth_sha256']) if (A.provider == 'apple').any() else None
        ctx = dict(network=bool(cfg['network']), sleep=sleep, clock=clock, log=log, http=http or TR.get, deps=deps, retry=cfg['retry'], timeouts=cfg['timeouts'], credentials=credentials(auth), storage=cfg['storage'])
        states = {}; stop = {}
        with TR.guard():
            for a in A.to_dict('records'):
                if a['provider'] in stop: states[a['asset_key']] = ('not_attempted_provider_stopped', None); continue
                st, comp = asset_attempt(L, a, store, ctx); states[a['asset_key']] = (st, comp)
                if st == 'auth_failure' or (st == 'final_failure' and not any(s[0] == 'ok' for k, s in states.items() if k != a['asset_key'] and A.set_index('asset_key').provider.get(k) == a['provider'])): stop[a['provider']] = dict(key=a['asset_key'], state=st)   # stop: denial, or a provider's first asset failed
        rows, crow = [], []
        for a in A.to_dict('records'):
            st, comp = states[a['asset_key']]; res = (comp or {}).get('result') or {}
            if st == 'ok': store.get_bytes(res['asset_sha256'])   # authenticated: a missing / corrupt stored asset refuses
            rows.append(dict(a, state=st, asset_sha256=res.get('asset_sha256'), bytes=res.get('bytes'), width=res.get('width'), height=res.get('height')))
        S = pd.DataFrame(rows); crop_root.mkdir(parents=True, exist_ok=True); dropped = {}
        for cap in scope['captures']:
            need = S[S.capture_key == cap['capture_key']]; got = need[need.state == 'ok']
            if cap['state'] != 'scope_frozen' or not len(need) or len(got) != len(need): continue   # incomplete capture: no partial rendering
            render = render_apple(cap, got.to_dict('records'), store, ns, Cr[Cr.capture_key == cap['capture_key']].to_dict('records')) if cap['provider'] == 'apple' else render_google(cap, got.to_dict('records'), store, ns, Cr[Cr.capture_key == cap['capture_key']].to_dict('records'), mods)
            for c, b, flags in render:
                if 'magenta_glitch' in flags: dropped[cap['capture_key']] = 'dropped_glitch_magenta'
                crow.append(dict(uid=c['uid'], capture_key=cap['capture_key'], suffix=c['suffix'], image_type=c['image_type'], face=_plain(c['face']), fov_variant=c['fov_variant'], fov_deg=_plain(c['fov_deg']), crop_sha256=hashlib.sha256(b).hexdigest(), bytes=len(b), qc_flags='|'.join(flags), _b=b))
        render_id = dict(producer_function_sha256=fdig, libraries=libs); scope_sha = srec['outputs']['scope']['sha256']; byuid = scope_crops(Cr)
        for r in crow: r['sidecar_sha256'] = hashlib.sha256(sidecar_bytes(byuid[r['uid']], r, render_id, scope_sha)).hexdigest()
        M = pd.DataFrame(crow)
        for r in crow:
            if r['capture_key'] in dropped: continue
            f = crop_root / f'{r["uid"]}.jpg'; side = crop_root / f'{r["uid"]}.json'
            sdata = sidecar_bytes(byuid[r['uid']], r, render_id, scope_sha)
            if side.exists() and side.read_bytes() != sdata: raise PilotRefused(f'{r["uid"]}: the existing sidecar differs from this render: refused (render / provenance drift)')
            if f.exists() and CO.sha(f) != r['crop_sha256']: raise PilotRefused(f'{r["uid"]}: the existing crop differs from this render: refused (render drift)')
            if not (f.exists() and side.exists()): storage_check(cfg['storage'], next_crop=len(r['_b']) + len(sdata), phase=f'before promoting crop {r["uid"]}')
            store._atomic(f, r['_b']); store._atomic(side, sdata)
        if len(M): M = M.drop(columns=['_b']); M['dropped'] = M.capture_key.map(lambda k: dropped.get(k, ''))
        report = dict(schema='a2-pilot-report-v1', assets=S.state.value_counts().astype(int).to_dict(), crops=int(len(M)), dropped=dropped, stopped=stop, exposure_entry=ex['name'], ledger=L.summary(),
                      captures={c['capture_key']: c['state'] for c in scope['captures']})
        CO.save_parquet(S, sd / FETCH_OUTPUTS['assets_state']); CO.save_parquet(M if len(M) else pd.DataFrame(columns=['uid']), sd / FETCH_OUTPUTS['crops_manifest']); CO.save_json(sd / FETCH_OUTPUTS['report'], report)
        verify_fetch(sd, recipe, cfg, srec, scope, Cr, alloc, fdig, libs)   # the same check a completed reuse makes, before the receipt
        rec = S_FETCH.write(sd, rsha, inputs, dict(report={k: report[k] for k in ('assets', 'crops', 'dropped', 'stopped')}), log); rec['receipt']['ledger'] = dict(path=str(L.path), **L.state()); CO.save_json(rp, rec); return rec
    finally: L.close()


def verify_fetch(sd, recipe, cfg, srec, scope, Cr, alloc, fdig, libs):
    """A2-P1: a fetch result is complete only when every referenced payload and the protection record authenticate:
      * every stored asset of an ok key (digest), and every scope source record;
      * every promoted crop (size + digest), its manifest row equal to the frozen scope's crop row, and its sidecar byte-equal to the canonical sidecar
        (all fields, render identity, scope) whose digest the manifest records (A3-P1); no unexplained file in the crop root;
      * the full expected crop set of every completely fetched, undropped capture;
      * the exposure history (pinned continuity) holding the pilot's exposure entry with its units.
    Fails closed: nothing is re-fetched or re-rendered under a completed identity."""
    store = RR.Store(cfg['storage']['raw_root']); meta = RR.Store(cfg['raw_store_root']); crop_root = Path(cfg['storage']['crop_root'])
    S = pd.read_parquet(Path(sd) / FETCH_OUTPUTS['assets_state']); M = pd.read_parquet(Path(sd) / FETCH_OUTPUTS['crops_manifest'])
    for d in S.asset_sha256[S.state == 'ok']: store.get_bytes(d)
    for c in scope['captures']:
        if c.get('source_record_sha256'): meta.get(c['source_record_sha256'])
    kept = M[M.dropped == ''] if len(M) and 'dropped' in M else M
    render_id = dict(producer_function_sha256=fdig, libraries=libs); scope_sha = srec['outputs']['scope']['sha256']; byuid = scope_crops(Cr)
    if len(M) and M.uid.duplicated().any(): raise PilotRefused('the crop manifest repeats a uid: refused')
    for r in kept.to_dict('records'):
        if r['uid'] not in byuid: raise PilotRefused(f'crop {r["uid"]} is not a crop of the frozen scope: refused')
        sr = byuid[r['uid']]; bad = [k for k in MANIFEST_SCOPE_FIELDS if _plain(r[k]) != _plain(sr[k])]
        if bad: raise PilotRefused(f'crop {r["uid"]}: manifest {bad} differ from the frozen scope: refused')
        f = crop_root / f'{r["uid"]}.jpg'; side = crop_root / f'{r["uid"]}.json'
        if not f.exists() or not side.exists(): raise PilotRefused(f'crop {r["uid"]} or its sidecar is missing: refused (no silent re-render under a completed identity)')
        if f.stat().st_size != int(r['bytes']) or CO.sha(f) != r['crop_sha256']: raise PilotRefused(f'crop {r["uid"]} is corrupt (size / digest mismatch): refused')
        want = sidecar_bytes(sr, r, render_id, scope_sha); got = side.read_bytes()
        if got != want or hashlib.sha256(got).hexdigest() != r['sidecar_sha256']: raise PilotRefused(f'sidecar of crop {r["uid"]} differs from its canonical form (geometry / QC / size / identity, or a missing / extra field): refused')
    expected = {f'{u}.{e}' for u in kept.uid for e in ('jpg', 'json')} if len(kept) else set()
    stray = sorted(x.name for x in crop_root.glob('*') if x.is_file() and not TMP_NAME.search(x.name) and x.name not in expected) if crop_root.exists() else []
    if stray: raise PilotRefused(f'{len(stray)} files in the crop root are not in the authenticated manifest ({stray[:3]}): refused (unexplained provenance)')
    for c in scope['captures']:
        need = S[S.capture_key == c['capture_key']]
        if c['state'] == 'scope_frozen' and len(need) and (need.state == 'ok').all() and not (len(M) and (M[M.capture_key == c['capture_key']].dropped != '').any()):
            want = set(Cr.uid[Cr.capture_key == c['capture_key']])
            if want != set(kept.uid[kept.capture_key == c['capture_key']]): raise PilotRefused(f'{c["capture_key"]}: the manifest lacks crops of a completely fetched capture: refused')
    H = EX.open_history(recipe['exposure_history'])
    try: EX.require_registered(H, CO.digest(dict(scope=srec['outputs'])), alloc['exposure_entry']['units'])
    finally: H.__exit__()


def run(recipe, rsha, out, log=print):
    stage = recipe['image_pilot']['stage']
    return run_scope(recipe, rsha, out, log) if stage == STAGE_SCOPE else run_fetch(recipe, rsha, out, log)
