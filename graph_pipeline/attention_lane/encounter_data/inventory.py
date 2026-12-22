"""Step 1: inventory and protection of the cached later Apple captures BEFORE any teacher work (handoff section 1).

Anchors: the accepted r4 eligible views (train + validation; read from the frozen r4 manifest, never from the partition) of provider apple, one per
source_capture_group at its recorded camera position. Later population: the collection manifest's Apple rows excluded as 'capture outside 2021' (the
cached corrected crops), positioned and dated through lookaround.parquet by panorama id. Sparse proximity: cKDTree nearest eligible anchor within the
20 m search bound and the anchor count within 20 m (never a dense all-pairs matrix). Own-block rule: a later camera is admissible only when its own
500 m block (capture_split.py formula) holds eligible rows; an eligible nearest anchor across a block boundary does not admit it. Archive verification:
tar header offset / size against the manifest, canonical decode (scripts/cloud/biel/pixels.decode) to 518 x 518 in BOTH the orchestration runtime and
the pinned teacher runtime (the pixel identity the frozen teacher verifies is the teacher runtime's; both are recorded), jpeg and pixel digests, sidecar
agreement (panorama id, suffix, image_uid rule of reproject_fix, resolve, achieved FOV, pano_orientation, capture date, position). Duplicates: byte,
pixel and panorama identity closed transitively; a component crossing roles is omitted whole. Sealed protection: block atomicity plus absence of the
panorama id / digests from the eligible rows and the 2021 acquisition; a direct deny-membership test against the sealed test is NOT performed and NOT
asserted (recorded as the limitation). Selection (tranches by nearest-anchor distance), the camera calibration cohort and the grouping hints are frozen
here, before any teacher or prediction outcome exists.

Recipe d2 (Codex d1 final review F5): every later record inherits the frozen train / validation role of its own allowlisted block (a block holding
both is ambiguous -> quarantined); the role is carried through the metadata closure (a metadata component spanning both roles is never decoded) and
through the duplicate closure after decoding (a component spanning both roles is excluded whole), next to the eligibility-status rule. Decoded
identities of records the d1g inventory already decoded under the same metadata identity are ADOPTED from its receipt-bound table (no payload
re-read); only newly admitted records would be decoded. Integrity hashing of the whole corrected tars (verify_inputs) is opaque byte I/O over every
member, protected ones included; it is reported separately from decoding, feature extraction and inspection."""
import json, math, os, sys, tarfile, time
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq
from scipy.spatial import cKDTree
from .common import REPO, ACQ, CROPS_ROOT, R4, DATASET, CROP, sha_bytes, sha_file, digest, now, save_json, save_parquet, load_json, observation_id, block_of, stage_receipt, stage_complete, verify_inputs, CODE
SPLITS = ('train', 'val')

INPUT_KEYS = ['r4_views', 'r4_manifest_json', 'lookaround', 'collection_manifest', 'footprint', 'apple_non2021_excluded'] + [f'corrected_apple_tar_{i:06d}' for i in range(6)]
VIEW_COLS = ['observation_id', 'provider', 'provider_id', 'source_capture_group', 'capture_component', 'capture_point', 'split', 'block', 'camera_e', 'camera_n', 'captured_at', 'campaign_key', 'pixel_sha256', 'provider_view', 'hfov_deg', 'heading_rad', 'heading_source']
FACE_OF = {('face0_face2', 'img1'): 0, ('face0_face2', 'img2'): 2, ('face1_face3', 'img1'): 1, ('face1_face3', 'img2'): 3}


def image_uid(provider, pano_id, suffix, image_type, fov_variant='fov_capped', crop_version=2):
    """The archive's content-independent crop identity (scripts/archive_ingestion/reproject_fix.image_uid, reproduced verbatim)."""
    import hashlib
    return hashlib.sha1(f'{provider}|{pano_id}|{suffix}|{image_type}|crop_version={crop_version}|fov={fov_variant}'.encode()).hexdigest()


# ------------------------------------------------------------------------------------------------------------------------ anchors
def anchors_table(log=print):
    V = pq.read_table(R4 / 'views.parquet', columns=VIEW_COLS).to_pandas()
    if not set(V.split) <= {'train', 'val'}: raise RuntimeError('r4 views hold a row outside train / validation: refused')
    A = V[V.provider == 'apple']; g = A.groupby('source_capture_group')
    anchors = pd.DataFrame(dict(capture=g.size().index, pano_id=g.provider_id.first().values, camera_e=g.camera_e.first().values, camera_n=g.camera_n.first().values, block=g.block.first().values, split=g.split.first().values, capture_component=g.capture_component.first().values,
                                captured_at=g.captured_at.first().values, campaign_key=g.campaign_key.first().values, n_views=g.size().values, position_spread_m=(g.camera_e.max() - g.camera_e.min()).values + (g.camera_n.max() - g.camera_n.min()).values)).reset_index(drop=True)
    if anchors.pano_id.duplicated().any(): raise RuntimeError('an Apple panorama id maps to more than one r4 capture')
    ident = dict(views_rows=int(len(V)), apple_views=int(len(A)), anchors=int(len(anchors)), eligible_blocks_all_providers=int(V.block.nunique()), eligible_blocks_apple=int(anchors.block.nunique()), splits=V.split.value_counts().to_dict())
    block_split = V.groupby('block').split.agg(lambda s: s.iloc[0] if s.nunique() == 1 else 'mixed').to_dict(); ident['blocks_by_inherited_split'] = pd.Series(block_split).value_counts().astype(int).to_dict()
    log(f'anchors: {len(anchors)} Apple captures of {len(A)} eligible views; {ident["eligible_blocks_all_providers"]} eligible blocks {ident["blocks_by_inherited_split"]}')
    return anchors, set(V.block), set(V.pixel_sha256.dropna()), ident, block_split


# ------------------------------------------------------------------------------------------------------------------------ later records
def later_records(log=print):
    m = pd.read_parquet(ACQ / 'collection_manifest.parquet'); ap = m[(m.source == 'apple') & (~m.eligible)].copy(); ap['pano_id'] = ap.source_id.astype(str)
    listed = set(open(ACQ / 'apple_non2021_panoramas_excluded.txt').read().split())
    if set(ap.pano_id) != listed: raise RuntimeError(f'excluded Apple panoramas differ from the user list: {len(set(ap.pano_id) ^ listed)} differences')
    la = pd.read_parquet(ACQ / 'lookaround.parquet', columns=['source_id', 'captured_at', 'lv95_e', 'lv95_n', 'lat', 'lon', 'compass', 'status']); la['pano_id'] = la.source_id.str.split('_').str[0]; la['build_id'] = la.source_id.str.split('_').str[1]
    if not la.pano_id.is_unique: raise RuntimeError('lookaround panorama ids are not unique')
    la['t'] = pd.to_datetime(la.captured_at, utc=True, format='ISO8601'); la['year'] = la.t.dt.year; la['day'] = la.t.dt.strftime('%Y-%m-%d')
    ids_2021 = set(la.pano_id[la.year == 2021]); L = la.set_index('pano_id')
    ap['suffix'] = ap.view.str.split('.').str[0]; ap['image_type'] = ap.view.str.split('.').str[1]; ap['face'] = [FACE_OF.get((s, t), -1) for s, t in zip(ap.suffix, ap.image_type)]
    ap['sample_key'] = ap.member.str.replace(r'\.img[12]\.jpg$', '', regex=True); ap['archive_path'] = [str(CROPS_ROOT / t) for t in ap.tar]
    for k in ('captured_at', 'lv95_e', 'lv95_n', 'lat', 'lon', 'compass', 'build_id', 'year', 'day'): ap[k] = L[k].reindex(ap.pano_id.values).values
    ap['in_lookaround'] = ap.pano_id.isin(L.index); ap['in_2021_acquisition'] = ap.pano_id.isin(ids_2021)
    ap['archive_image_uid_expected'] = [image_uid('apple', p, s, t) for p, s, t in zip(ap.pano_id, ap.suffix, ap.image_type)]
    log(f'later: {len(ap)} cached crops of {ap.pano_id.nunique()} panoramas; days {ap.groupby("day").pano_id.nunique().to_dict()}')
    return ap.reset_index(drop=True), ids_2021


# ------------------------------------------------------------------------------------------------------------------------ archive verification
def _decode_worker(item):
    name, data = item
    try:
        sys.path.insert(0, str(REPO / 'scripts/cloud/biel')); from pixels import decode
        from PIL import Image; import io
        im = Image.open(io.BytesIO(data)); w, h = im.size; chw, w2, h2 = decode(data)
        return dict(member=name, jpeg_sha256=sha_bytes(data), pixel_sha256=sha_bytes(chw.tobytes()), width=int(w), height=int(h), decode_ok=True, decode_error='')
    except Exception as ex: return dict(member=name, jpeg_sha256=sha_bytes(data), pixel_sha256='', width=-1, height=-1, decode_ok=False, decode_error=f'{type(ex).__name__}: {ex}')


def scan_archives(rec, log=print):
    """METADATA pass per tar (repair review d1-repair-20261026T0803Z R1): the header offset / size of every wanted member and the sidecar JSON members.
    No image payload is read here."""
    hdrs = {}; metas = {}; t0 = time.time()
    for tar, sub in rec.groupby('tar'):
        path = CROPS_ROOT / tar; wanted = set(sub.member); meta_names = set(sub.sample_key + '.meta.json'); n_side = 0
        with tarfile.open(path, 'r:') as tf:
            for mem in tf:
                if mem.name in wanted: hdrs[mem.name] = (int(mem.offset_data), int(mem.size))
                elif mem.name in meta_names:
                    n_side += 1
                    if mem.size > (4 << 20): metas[mem.name] = None; continue
                    try: metas[mem.name] = json.loads(tf.extractfile(mem).read())
                    except Exception: metas[mem.name] = None
        log(f'archive {Path(tar).name}: {len(sub)} member headers, {n_side} sidecars (no payload read), {time.time() - t0:.0f} s')
    return hdrs, metas


def sidecar_table(R, hdrs, metas):
    """Header agreement and sidecar fields per record (metadata only)."""
    from pyproj import Transformer
    tr = Transformer.from_crs('EPSG:4326', 'EPSG:2056', always_xy=True); rows = []
    for r in R.itertuples(index=False):
        h = hdrs.get(r.member); s = dict(tar_header_ok=bool(h is not None and h == (int(r.offset_data), int(r.size))), header_offset=h[0] if h else None, header_size=h[1] if h else None)
        m = metas.get(r.sample_key + '.meta.json'); s['sidecar_present'] = m is not None
        if m is None: s.update(sidecar_ok=False, sidecar_reason='sidecar missing or unreadable', resolve='', fov_deg=np.nan, heading=np.nan, pitch=np.nan, roll=np.nan, raw_yaw=np.nan, raw_pitch=np.nan, raw_roll=np.nan, meta_capture_date='', archive_image_uid='', meta_position_err_m=np.nan)
        else:
            po = m.get('pano_orientation') or {}; raw = po.get('raw_orientation') or [np.nan] * 3; fov = (m.get('fov_deg') or {}).get(r.image_type); uid = m.get(f'image_uid_{r.image_type}')
            e, n = tr.transform(float(m['lon']), float(m['lat'])) if isinstance(m.get('lon'), (int, float)) and isinstance(m.get('lat'), (int, float)) else (np.nan, np.nan)
            why = []
            if str(m.get('pano_id')) != r.pano_id: why.append('panorama id differs')
            if m.get('suffix') != r.suffix: why.append('suffix differs')
            if uid != r.archive_image_uid_expected: why.append('image_uid differs from the reproject_fix rule')
            if not isinstance(fov, (int, float)) or not np.isfinite(fov): why.append('achieved fov missing')
            if m.get('crop_version') != 2 or m.get('fov_variant') != 'fov_capped': why.append('crop version / variant differ')
            if not np.isfinite(e) or not np.isfinite(r.lv95_e) or math.hypot(e - r.lv95_e, n - r.lv95_n) > 1.0: why.append('position differs from lookaround by more than 1 m')
            if str(m.get('capture_date', ''))[:10] != str(r.captured_at)[:10]: why.append('capture date differs from lookaround')
            s.update(sidecar_ok=not why, sidecar_reason='; '.join(why), resolve=str(m.get('resolve', '')), fov_deg=float(fov) if isinstance(fov, (int, float)) else np.nan, heading=float(po['heading']) if isinstance(po.get('heading'), (int, float)) else np.nan, pitch=float(po['pitch']) if isinstance(po.get('pitch'), (int, float)) else np.nan,
                     roll=float(po['roll']) if isinstance(po.get('roll'), (int, float)) else np.nan, raw_yaw=float(raw[0]), raw_pitch=float(raw[1]), raw_roll=float(raw[2]), meta_capture_date=str(m.get('capture_date', '')), archive_image_uid=str(uid or ''), meta_position_err_m=float(math.hypot(e - r.lv95_e, n - r.lv95_n)) if np.isfinite(e) and np.isfinite(r.lv95_e) else np.nan)
        rows.append(s)
    return pd.concat([R.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def payload_gate(R, roles):
    """The POSITIVE payload-decode gate, from metadata and existing protection evidence only: a record is decoded when its own block is allowlisted, its
    panorama's metadata role is admissible or no_candidate, its tar header agrees with the manifest and its sidecar is consistent, no member of its
    metadata component (same panorama id, or identical sidecar image_uid, or identical recorded position and capture time) is protected, and (recipe d2)
    the component does not span both inherited train / validation roles (column inherited_split; such a component is never read). Everything else is
    never read (uncertain protection stays quarantined). Returns (gate, linked to a protected record, linked across inherited roles)."""
    role = R.pano_id.map(roles).fillna('excluded'); protected_pano = ~R.own_block_allowlisted | ~role.isin(['admissible', 'no_candidate'])
    comp = metadata_closure(R); bad_comp = set(comp[protected_pano.values]); linked = np.isin(comp, list(bad_comp)); cross = np.zeros(len(R), bool)
    if 'inherited_split' in R.columns:
        sp = pd.Series(R.inherited_split.values, index=comp); known = sp[sp.isin(SPLITS)]; ns = known.groupby(level=0).nunique(); cross = np.isin(comp, list(ns[ns > 1].index))
    gate = (~protected_pano.values) & (~linked) & (~cross) & R.tar_header_ok.values & R.sidecar_ok.values & R.in_lookaround.values
    return pd.Series(gate, index=R.index), pd.Series(linked & ~protected_pano.values, index=R.index), pd.Series(cross & ~protected_pano.values, index=R.index)


def metadata_closure(R):
    """Union-find over later records by panorama id, sidecar image_uid and (recorded position, capture time) -- all metadata; the pixel / byte closure of the
    admitted records is added after their decode (closure)."""
    uf = _UF(len(R)); pos = [f'{e:.3f}|{n:.3f}|{t}' if np.isfinite(e) and np.isfinite(n) else '' for e, n, t in zip(R.lv95_e, R.lv95_n, R.captured_at)]
    for vals in (R.pano_id.values, R.archive_image_uid.values, pos):
        first = {}
        for i, v in enumerate(vals):
            if v is None or v == '' or (isinstance(v, float) and v != v): continue
            if v in first: uf.union(i, first[v])
            else: first[v] = i
    return np.array([uf.find(i) for i in range(len(R))])


def _decode_worker(item):
    name, data = item
    try:
        sys.path.insert(0, str(REPO / 'scripts/cloud/biel')); from pixels import decode
        from PIL import Image; import io
        im = Image.open(io.BytesIO(data)); w, h = im.size; chw, w2, h2 = decode(data)
        return dict(member=name, jpeg_sha256=sha_bytes(data), pixel_sha256=sha_bytes(chw.tobytes()), width=int(w), height=int(h), decode_ok=True, decode_error='')
    except Exception as ex: return dict(member=name, jpeg_sha256=sha_bytes(data), pixel_sha256='', width=-1, height=-1, decode_ok=False, decode_error=f'{type(ex).__name__}: {ex}')


ADOPT_KEY = ['observation_id', 'member', 'archive_path', 'offset_data', 'size']
ADOPT_COLS = ['jpeg_sha256', 'pixel_sha256_orchestration', 'decode_ok_orchestration', 'decode_error_orchestration', 'width_orchestration', 'height_orchestration', 'jpeg_sha256_rt', 'pixel_sha256', 'decode_ok', 'decode_error', 'width', 'height', 'decoder']


def adoptable(R, gate, spec, log=print):
    """Decoded identities a predecessor inventory already recorded (recipe d2, inventory.decode_adoption): its records table must carry the pinned digest
    AND be the later_records output of its pinned, receipt-bound inventory record; a gated record is adopted only when the predecessor decoded it under
    the identical metadata identity (observation id, member, archive, offset, size). Returns the adopted identities indexed by member (or None)."""
    if not spec: return None
    path, rp = Path(spec['records_path']), Path(spec['inventory_record_path'])
    if sha_file(path) != spec['records_sha256'] or sha_file(rp) != spec['inventory_record_sha256']: raise RuntimeError('decode adoption: predecessor records or record differ from the recipe pins: refused')
    rec = load_json(rp)
    if rec['receipt']['outputs']['later_records']['sha256'] != spec['records_sha256']: raise RuntimeError('decode adoption: predecessor records are not its receipt-bound output: refused')
    O = pd.read_parquet(path, columns=ADOPT_KEY + ['payload_read'] + ADOPT_COLS); O = O[O.payload_read.astype(bool)].drop(columns=['payload_read'])
    m = R.loc[gate.values, ADOPT_KEY].merge(O, on=ADOPT_KEY, how='inner')
    if m.member.duplicated().any(): raise RuntimeError('decode adoption: predecessor identities are not unique per member: refused')
    log(f'decode adoption: {len(m)} of {int(gate.sum())} gated records adopted from {path.parent.parent.name}/inventory ({spec["records_sha256"][:12]}); no payload re-read'); return m.set_index('member')


def decode_admitted(R, gate, workers=4, log=print, adopted=None):
    """Payload read + canonical decode in BOTH runtimes for the gated records ONLY (the gate is re-asserted here: a non-allowlisted record raises before any
    byte is read). Non-gated records receive empty identities and decode_ok = False with the reason 'payload not read'. Recipe d2: gated records with
    adopted identities (adoptable) are not read again; payload_decoded_in_run marks what this run decoded, pixel_identity_source where identities came from."""
    import multiprocessing as mp
    if (~R.own_block_allowlisted.values & gate.values).any(): raise RuntimeError('payload decode requested for a record whose own block is not allowlisted: refused')
    if adopted is not None and not set(adopted.index) <= set(R.member[gate.values]): raise RuntimeError('decode adoption names a record outside the gate: refused')
    todo = gate.values & ~(R.member.isin(adopted.index).values if adopted is not None else np.zeros(len(R), bool))
    G = R[todo]; out = []; t0 = time.time()
    for path, sub in G.groupby('archive_path'):
        items = []
        with open(path, 'rb') as f:
            for r in sub.sort_values('offset_data').itertuples(index=False): f.seek(int(r.offset_data)); items.append((r.member, f.read(int(r.size))))
        with mp.get_context('fork').Pool(workers) as pool:
            for d in pool.imap(_decode_worker, items, chunksize=32): out.append(d)
        log(f'decode {Path(path).name}: {len(sub)} admitted members, {time.time() - t0:.0f} s')
    D = pd.DataFrame(out).set_index('member') if out else pd.DataFrame(columns=['jpeg_sha256', 'pixel_sha256', 'width', 'height', 'decode_ok', 'decode_error']).set_index(pd.Index([], name='member'))
    R = R.join(D, on='member'); R['jpeg_sha256'] = R.jpeg_sha256.fillna(''); R['pixel_sha256'] = R.pixel_sha256.fillna(''); R['decode_ok'] = R.decode_ok.fillna(False).astype(bool); R['decode_error'] = R.decode_error.fillna('payload not read'); R['width'] = R.width.fillna(-1).astype(int); R['height'] = R.height.fillna(-1).astype(int)
    R = R.rename(columns=dict(pixel_sha256='pixel_sha256_orchestration', decode_ok='decode_ok_orchestration', decode_error='decode_error_orchestration', width='width_orchestration', height='height_orchestration'))
    if len(G):
        RT, dec = runtime_pixel_identity(R[todo], workers, log); R = R.join(RT, on='member')
    else: dec = None
    for c, v in (('jpeg_sha256_rt', ''), ('pixel_sha256', ''), ('decode_ok', False), ('decode_error', 'payload not read'), ('width', -1), ('height', -1)):
        if c not in R.columns: R[c] = v
        R[c] = R[c].fillna(v)
    R['decode_ok'] = R.decode_ok.astype(bool); R['width'] = R.width.astype(int); R['height'] = R.height.astype(int)
    for c, v in (('sidecar_reason', ''), ('decode_error', 'payload not read')):
        if c not in R.columns: R[c] = v
    R['decoder'] = json.dumps(dec); R['pixel_identity_source'] = np.where(todo, 'decoded_in_run', '')
    if adopted is not None and len(adopted):
        ai = R.member.isin(adopted.index).values; A = adopted.reindex(R.member[ai].values)
        for c in ADOPT_COLS: R.loc[ai, c] = A[c].values
        R.loc[ai, 'pixel_identity_source'] = 'adopted_from_predecessor_inventory'
    R['decode_identity_agrees'] = (R.pixel_sha256 == R.pixel_sha256_orchestration) & R.decode_ok; R['payload_read'] = gate.values; R['payload_decoded_in_run'] = todo
    R['size_ok'] = (R.width == CROP) & (R.height == CROP); R['verified'] = R.payload_read & R.tar_header_ok & R.decode_ok & R.decode_ok_orchestration & R.size_ok & R.sidecar_ok & R.in_lookaround & (R.jpeg_sha256 == R.jpeg_sha256_rt)
    R['verification_reason'] = ['' if v else '; '.join([w for w, c in (('payload not read (protected or linked to a protected record)', not pr), ('tar header', not a), ('decode: ' + str(de), pr and not b), ('size not 518', pr and not c), ('sidecar: ' + str(sr), not d), ('not in lookaround', not e)) if c]) for v, pr, a, b, c, d, e, de, sr in zip(R.verified, R.payload_read, R.tar_header_ok, R.decode_ok, R.size_ok, R.sidecar_ok, R.in_lookaround, R.decode_error, R.sidecar_reason)]
    return R


# ------------------------------------------------------------------------------------------------------------------------ proximity, roles, closure, selection
def runtime_pixel_identity(R, workers=4, log=print, python='/media/jubooz/DISK_2/conda_envs/attention_pass/bin/python'):
    """Decode every member in the pinned teacher runtime (scripts/encounter_data/pixel_identity.py) and return its jpeg / pixel digests and dimensions; the decoder identity is recorded."""
    import subprocess, tempfile
    with tempfile.TemporaryDirectory(prefix='pixel_identity_', dir='/home/jubooz/.claude/jobs/5822eb67/tmp' if Path('/home/jubooz/.claude/jobs/5822eb67/tmp').exists() else None) as td:
        items = Path(td) / 'items.parquet'; outp = Path(td) / 'identity.parquet'; R[['member', 'archive_path', 'offset_data', 'size']].to_parquet(items, index=False)
        p = subprocess.run([python, str(REPO / 'scripts/encounter_data/pixel_identity.py'), '--items', str(items), '--out', str(outp), '--workers', str(workers)], capture_output=True, text=True)
        if p.returncode: raise RuntimeError(f'teacher-runtime pixel identity failed: {p.stderr[-800:]}')
        dec = json.loads([l for l in p.stdout.splitlines() if l.startswith('{')][-1]); T = pd.read_parquet(outp).set_index('member')
    T = T.rename(columns=dict(jpeg_sha256='jpeg_sha256_rt', decode_ok='decode_ok', decode_error='decode_error', width='width', height='height')); log(f'teacher-runtime pixel identity: {int(T.decode_ok.sum())}/{len(T)} decoded with Pillow {dec["decoder"]["pillow"]}'); return T, dec['decoder']


def predecessor_check(R, pred, log=print):
    """Repair review d1-repair-20261026T0803Z R1: the independently admitted teacher extraction consumed an earlier records table; the ADMITTED records of
    this table must carry exactly the identities that table declared (observation id, archive location, jpeg and pixel digests, admission), so the
    extraction's bindings stay valid without re-reading any protected payload. Fails closed on a difference."""
    if not pred: return dict(declared=False)
    path = Path(pred['path']); sha = sha_file(path)
    if sha != pred['sha256']: raise RuntimeError(f'predecessor records table {path} differs from its declared digest: refused')
    cols = ['observation_id', 'archive_path', 'offset_data', 'size', 'jpeg_sha256', 'pixel_sha256', 'record_admitted']
    O = pd.read_parquet(path, columns=cols).set_index('observation_id'); A = R[R.record_admitted].set_index('observation_id')[cols[1:]]
    missing = [o for o in A.index if o not in O.index]
    if missing: raise RuntimeError(f'{len(missing)} admitted records are absent from the predecessor table: refused')
    diff = (A != O.loc[A.index, cols[1:]]).any(axis=1)
    if diff.any(): raise RuntimeError(f'{int(diff.sum())} admitted records differ from the predecessor table in location, digest or admission: refused')
    extra = int((O.record_admitted & ~O.index.isin(A.index)).sum())
    if extra: raise RuntimeError(f'the predecessor table admitted {extra} records this table does not: refused')
    log(f'predecessor records: {len(A)} admitted identities equal to {path.name} ({sha[:12]})'); return dict(declared=True, path=str(path), sha256=sha, admitted_identities_equal=True, admitted=int(len(A)))


def proximity(P, anchors, bound, count_radius):
    tree = cKDTree(anchors[['camera_e', 'camera_n']].to_numpy(float)); xy = P[['lv95_e', 'lv95_n']].to_numpy(float); ok = np.isfinite(xy).all(1)
    d = np.full(len(P), np.inf); j = np.full(len(P), -1); cnt = np.zeros(len(P), np.int64)
    if ok.any():
        dd, jj = tree.query(xy[ok], k=1, distance_upper_bound=bound, workers=1); d[ok] = dd; j[ok] = np.where(np.isfinite(dd), jj, -1)
        cnt[ok] = [len(x) for x in tree.query_ball_point(xy[ok], count_radius, workers=1)]
    P = P.copy(); P['nearest_anchor_m'] = d; P['nearest_anchor_capture'] = np.where(j >= 0, anchors.capture.values[np.maximum(j, 0)], ''); P['nearest_anchor_pano'] = np.where(j >= 0, anchors.pano_id.values[np.maximum(j, 0)], '')
    P['nearest_anchor_block'] = np.where(j >= 0, anchors.block.values[np.maximum(j, 0)], ''); P['nearest_anchor_component'] = np.where(j >= 0, anchors.capture_component.values[np.maximum(j, 0)], ''); P['anchors_within_bound'] = cnt; return P


class _UF:
    def __init__(self, n): self.p = list(range(n))
    def find(self, i):
        while self.p[i] != i: self.p[i] = self.p[self.p[i]]; i = self.p[i]
        return i
    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b: self.p[max(a, b)] = min(a, b)


def close_roles(P, R):
    """Duplicate closure with inherited roles (Codex d1 final review F5): components over panorama id, image_uid, position + time and jpeg / pixel digest
    (closure) whose members carry different eligibility roles (admissible / quarantined / excluded; no_candidate neutral) or different inherited
    train / validation roles are excluded WHOLE with the reason. P needs role, reasons, inherited_split. Returns (P, R, record)."""
    comp = closure(R); R = R.copy(); P = P.copy(); R['component'] = [f'later:{R.pano_id.values[c]}' for c in comp]; pc = R.groupby('pano_id').component.first(); P['component'] = pc.reindex(P.pano_id.values).values
    roles_by_comp = P.groupby('component').role.agg(lambda s: set(s)); mixed_status = {c for c, st in roles_by_comp.items() if len(st - {'no_candidate'}) > 1}
    sp = P[P.inherited_split.isin(SPLITS)].groupby('component').inherited_split.nunique(); mixed_split = set(sp[sp > 1].index)
    P.loc[P.component.isin(mixed_status), 'reasons'] = P.loc[P.component.isin(mixed_status), 'reasons'] + '; duplicate component crosses roles'
    P.loc[P.component.isin(mixed_split), 'reasons'] = P.loc[P.component.isin(mixed_split), 'reasons'] + '; duplicate component crosses inherited train / validation roles'
    P.loc[P.component.isin(mixed_status | mixed_split), 'role'] = 'excluded'
    return P, R, dict(components_crossing_roles=len(mixed_status), components_crossing_inherited_splits=len(mixed_split), panoramas_excluded=int(P.component.isin(mixed_status | mixed_split).sum()))


def closure(R):
    """Union-find over later records by panorama id, sidecar image_uid, recorded position + time (metadata) and, for decoded records, jpeg and pixel digest; returns component labels (first member index)."""
    uf = _UF(len(R)); pos = [f'{e:.3f}|{n:.3f}|{t}' if np.isfinite(e) and np.isfinite(n) else '' for e, n, t in zip(R.lv95_e, R.lv95_n, R.captured_at)] if 'lv95_e' in R.columns else [''] * len(R)
    for key in ('jpeg_sha256', 'pixel_sha256', 'pano_id', 'archive_image_uid', 'position_time'):
        if key != 'position_time' and key not in R.columns: continue
        first = {}
        for i, v in enumerate(pos if key == 'position_time' else R[key].values):
            if v is None or v == '' or (isinstance(v, float) and v != v): continue
            if v in first: uf.union(i, first[v])
            else: first[v] = i
    return np.array([uf.find(i) for i in range(len(R))])


def camera_cohorts(P, cfg):
    """Camera calibration / validation cohorts frozen by WHOLE components (recipe amendment d1a, correction 2): union-find over the extraction
    panoramas and the eligible anchor captures with edges later-later within r_set, later-anchor nearest within r_set (through the anchor's capture
    component) and duplicate components; calibration = components in seeded-hash order until the panorama budget (a component that would exceed it is
    skipped), validation = every other component; disjointness of components, panoramas and anchor components is asserted. Returns (P, record)."""
    import hashlib
    E = P[P.extraction_population].reset_index(drop=True); r = float(cfg['r_set_m']); labels = {}; uf = _UF(len(E)); names = list(E.pano_id)
    xy = E[['lv95_e', 'lv95_n']].to_numpy(float)
    for i, j in cKDTree(xy).query_pairs(r): uf.union(int(i), int(j))
    first = {}
    for i, (d, ac, comp) in enumerate(zip(E.nearest_anchor_m, E.nearest_anchor_component, E.component)):
        keys = [f'dup:{comp}'] + ([f'anchor:{ac}'] if np.isfinite(d) and d <= r and ac else [])
        for k in keys:
            if k in first: uf.union(i, first[k])
            else: first[k] = i
    root = np.array([uf.find(i) for i in range(len(E))]); comp_id = np.array([f'cam:{names[c]}' for c in root]); sizes = pd.Series(comp_id).value_counts()
    order = sorted(sizes.index, key=lambda c: int(hashlib.sha256(f'{cfg["seed"]}|{c}'.encode()).hexdigest()[:12], 16)); budget = int(cfg['calibration_panoramas']); chosen = []; used = 0
    for c in order:
        if used + int(sizes[c]) <= budget: chosen.append(c); used += int(sizes[c])
        if used >= budget: break
    cohort = np.where(np.isin(comp_id, chosen), 'calibration', 'validation'); E['camera_component'] = comp_id; E['camera_cohort'] = cohort
    cal, val = E[E.camera_cohort == 'calibration'], E[E.camera_cohort == 'validation']; anch = lambda d: set(d.loc[np.isfinite(d.nearest_anchor_m) & (d.nearest_anchor_m <= r), 'nearest_anchor_component'])
    shared = dict(components=len(set(cal.camera_component) & set(val.camera_component)), panoramas=len(set(cal.pano_id) & set(val.pano_id)), anchor_components=len(anch(cal) & anch(val)), duplicate_components=len(set(cal.component) & set(val.component)))
    near = cKDTree(cal[['lv95_e', 'lv95_n']].to_numpy(float)).query(val[['lv95_e', 'lv95_n']].to_numpy(float), k=1)[0] if len(cal) and len(val) else np.array([np.inf])
    if any(shared.values()) or (np.isfinite(near).any() and near.min() <= r): raise RuntimeError(f'camera cohorts are not disjoint: {shared}, nearest validation panorama to calibration {float(near.min()):.2f} m')
    P = P.merge(E[['pano_id', 'camera_component', 'camera_cohort']], on='pano_id', how='left'); P['camera_component'] = P.camera_component.fillna(''); P['camera_cohort'] = P.camera_cohort.fillna(''); P['camera_calibration_cohort'] = P.camera_cohort == 'calibration'
    rec = dict(components=int(len(sizes)), largest_component=int(sizes.max()) if len(sizes) else 0, calibration_components=len(chosen), calibration_panoramas=int(len(cal)), validation_panoramas=int(len(val)), shared=shared, min_cross_cohort_distance_m=float(near.min()) if np.isfinite(near).any() else None,
               calibration_by_day=cal.groupby('day').size().astype(int).to_dict(), validation_by_day=val.groupby('day').size().astype(int).to_dict(), components_spanning_days=int((E.groupby('camera_component').day.nunique() > 1).sum()))
    return P, rec


def run(recipe, rsha, out, log=print, workers=4):
    out = Path(out) / 'inventory'; out.mkdir(parents=True, exist_ok=True); inv = recipe['inventory']; t0 = time.time()
    done = out / 'inventory.json'; consumed = {k: recipe['inputs'][k]['sha256'] for k in INPUT_KEYS}
    rec = stage_complete(out, 'inventory', rsha, consumed, log)   # authenticated reuse only (recipe, inputs, code, outputs); otherwise fail closed
    if rec is not None: return rec
    verify_inputs(recipe, INPUT_KEYS, log); anchors, allow_blocks, eligible_pixels, aid, block_split = anchors_table(log); rec_, ids_2021 = later_records(log)   # verify_inputs = whole-archive integrity hashing (opaque byte I/O over every member, protected ones included; no decode)
    # 1. METADATA: block and own-block allowlist from the recorded position; tar headers and sidecars (no payload read); roles per panorama
    R = rec_.copy(); R['block'] = block_of(R.lv95_e, R.lv95_n, inv['block_m']); R['own_block_allowlisted'] = R.block.isin(allow_blocks); R['inherited_split'] = [block_split.get(b, '') if a else '' for b, a in zip(R.block, R.own_block_allowlisted)]; hdrs, metas = scan_archives(R, log); R = sidecar_table(R, hdrs, metas)
    R['observation_id'] = [observation_id(u) for u in R.archive_image_uid_expected]; R['dataset'] = DATASET; R['generation'] = DATASET
    P = R.groupby('pano_id').agg(lv95_e=('lv95_e', 'first'), lv95_n=('lv95_n', 'first'), captured_at=('captured_at', 'first'), day=('day', 'first'), year=('year', 'first'), build_id=('build_id', 'first'), compass=('compass', 'first'), block=('block', 'first'), own_block_allowlisted=('own_block_allowlisted', 'first'), inherited_split=('inherited_split', 'first'),
                                 in_lookaround=('in_lookaround', 'first'), in_2021_acquisition=('in_2021_acquisition', 'first'), crops=('member', 'size'), crops_metadata_ok=('sidecar_ok', 'sum'), resolve=('resolve', 'first'), orientation_finite=('heading', lambda h: bool(np.isfinite(h).all())), tar=('tar', 'first')).reset_index()
    P = proximity(P, anchors, inv['search_bound_m'], inv['neighbour_count_radius_m']); P['pano_in_eligible_rows'] = P.pano_id.isin(set(anchors.pano_id))
    why = []
    for r in P.itertuples(index=False):
        w = []
        if not r.in_lookaround: w.append('not in lookaround metadata')
        if r.in_2021_acquisition: w.append('panorama id present in the 2021 acquisition ids')
        if r.pano_in_eligible_rows: w.append('panorama id present in the eligible rows')
        if r.crops_metadata_ok == 0: w.append('no crop with a consistent sidecar')
        if not r.own_block_allowlisted: w.append('own block not in the eligible allowlist (possibly sealed, possibly empty): quarantined')
        elif r.inherited_split not in SPLITS: w.append('own block holds more than one inherited role (train and validation): ambiguous: quarantined')
        if not np.isfinite(r.nearest_anchor_m): w.append('no eligible anchor within the search bound')
        why.append(w)
    P['role'] = ['admissible' if not w else ('quarantined' if any('quarantined' in x for x in w) else ('no_candidate' if w == ['no eligible anchor within the search bound'] else 'excluded')) for w in why]; roles = dict(zip(P.pano_id, P.role))
    # 2. PAYLOAD for the positively gated records only (own block allowlisted, role admissible / no_candidate, header + sidecar consistent, no protected member in the metadata component)
    gate, linked, cross = payload_gate(R, roles); log(f'payload gate: {int(gate.sum())} of {len(R)} crops admitted to decode; {int((~R.own_block_allowlisted).sum())} protected crops, {int(linked.sum())} crops linked to a protected record and {int(cross.sum())} crops in metadata components spanning inherited train / validation roles are never read')
    adopted = adoptable(R, gate, inv.get('decode_adoption'), log); R = decode_admitted(R, gate, workers, log, adopted); R['pixel_duplicate_of_eligible_row'] = R.pixel_sha256.isin(eligible_pixels) & (R.pixel_sha256 != '')
    V = R.groupby('pano_id').agg(crops_verified=('verified', 'sum'), pixel_dup_eligible=('pixel_duplicate_of_eligible_row', 'sum'), payload_read=('payload_read', 'sum')); P = P.join(V, on='pano_id'); P['crops_verified'] = P.crops_verified.fillna(0).astype(int); P['pixel_dup_eligible'] = P.pixel_dup_eligible.fillna(0).astype(int); P['payload_read'] = P.payload_read.fillna(0).astype(int)
    for i, r in enumerate(P.itertuples(index=False)):
        if r.pixel_dup_eligible: why[i].append('pixel duplicate of an eligible row')
        if r.payload_read and r.crops_verified == 0: why[i].append('no verified crop')
    P['reasons'] = ['; '.join(w) for w in why]
    P['role'] = ['admissible' if not w else ('quarantined' if any('quarantined' in x for x in w) else ('no_candidate' if w == ['no eligible anchor within the search bound'] else 'excluded')) for w in why]
    P, R, closure_rec = close_roles(P, R)
    P['role_reason'] = P.reasons; P = P.drop(columns=['reasons'])
    # selection (prespecified) and grouping hints
    adm = P[P.role == 'admissible'].sort_values(['nearest_anchor_m', 'pano_id']); P['tranche'] = 0
    for k, (lo, hi) in enumerate(((0.0, inv['selection']['tranche_1_m']), (inv['selection']['tranche_1_m'], inv['selection']['tranche_2_m']), (inv['selection']['tranche_2_m'], inv['selection']['tranche_3_m'])), 1):
        sel = adm[(adm.nearest_anchor_m > lo if k > 1 else adm.nearest_anchor_m >= lo) & (adm.nearest_anchor_m <= hi)]; P.loc[P.pano_id.isin(sel.pano_id), 'tranche'] = k
    P['extraction_population'] = P.tranche > 0; P['group_hint'] = np.where(P.extraction_population & (P.nearest_anchor_m <= inv['grouping']['r_set_m']), P.nearest_anchor_component, '')
    P, coh = camera_cohorts(P, recipe['camera']['cohorts'])
    R = R.merge(P[['pano_id', 'role', 'role_reason', 'tranche', 'extraction_population', 'group_hint', 'camera_component', 'camera_cohort', 'camera_calibration_cohort', 'nearest_anchor_m', 'nearest_anchor_capture', 'nearest_anchor_pano', 'anchors_within_bound']], on='pano_id', how='left')
    R['record_admitted'] = R.verified & (R.role == 'admissible') & R.extraction_population
    pred = predecessor_check(R, inv.get('predecessor_records'), log)
    rs = save_parquet(R.sort_values(['tar', 'offset_data']).reset_index(drop=True), out / 'later_records.parquet'); ps = save_parquet(P.sort_values('pano_id').reset_index(drop=True), out / 'later_panoramas.parquet'); as_ = save_parquet(anchors, out / 'anchors.parquet')
    radii = {str(r): dict(panoramas=int((P.nearest_anchor_m <= r).sum()), panoramas_own_block=int(((P.nearest_anchor_m <= r) & P.own_block_allowlisted).sum()), admissible=int(((P.nearest_anchor_m <= r) & (P.role == 'admissible')).sum()), distinct_anchors=int(P.loc[(P.nearest_anchor_m <= r) & P.own_block_allowlisted, 'nearest_anchor_pano'].nunique()),
                           distinct_anchors_any_block=int(P.loc[P.nearest_anchor_m <= r, 'nearest_anchor_pano'].nunique())) for r in inv['sensitivity_radii_m']}
    rec = dict(stage='inventory', written=now(), recipe_sha256=rsha, dataset=DATASET, anchors=aid, later=dict(crops=int(len(R)), panoramas=int(len(P)), by_day=P.groupby('day').size().astype(int).to_dict(), by_year=P.groupby('year').size().astype(int).to_dict(), builds=P.build_id.value_counts().to_dict()),
               payload=dict(gate='own block allowlisted AND role in (admissible, no_candidate) AND tar header AND sidecar consistent AND no protected member in the metadata component (panorama id / image_uid / position + time) AND the metadata component spans one inherited train / validation role', admitted=int(R.payload_read.sum()), decoded_in_run=int(R.payload_decoded_in_run.sum()), adopted_from_predecessor=int((R.pixel_identity_source == 'adopted_from_predecessor_inventory').sum()), adoption=inv.get('decode_adoption'), not_read_cross_role=int(cross.sum()),
                            integrity_io='verify_inputs hashed the six corrected tars in full (opaque byte I/O over every member, protected members included); no protected member was decoded, featurised or inspected', decoded=int(R.payload_read.sum()), not_read_protected=int((~R.own_block_allowlisted).sum()), not_read_linked_or_inconsistent=int((~R.payload_read & R.own_block_allowlisted).sum()), decoded_by_role=R[R.payload_read].role.value_counts().to_dict()), predecessor=pred,
               verification=dict(crops_verified=int(R.verified.sum()), tar_header_ok=int(R.tar_header_ok.sum()), decode_ok=int(R.decode_ok.sum()), size_518=int(R.size_ok.sum()), sidecar_ok=int(R.sidecar_ok.sum()), sidecar_present=int(R.sidecar_present.sum()), reasons=R.verification_reason[~R.verified].value_counts().to_dict(), resolve=R.resolve.value_counts().to_dict(),
                                 pixel_identity='teacher runtime (attention_pass) canonical decode; the orchestration-runtime decode is recorded beside it', decoder_teacher_runtime=json.loads(R.decoder[R.payload_read].iloc[0]) if R.payload_read.any() else None, pixel_identity_sources=R.pixel_identity_source.replace('', 'not_read').value_counts().astype(int).to_dict(), decode_identity_agrees_between_runtimes=int(R.decode_identity_agrees.sum()),
                                 achieved_fov_deg=dict(min=float(np.nanmin(R.fov_deg)), median=float(np.nanmedian(R.fov_deg)), max=float(np.nanmax(R.fov_deg))), orientation_finite_crops=int(np.isfinite(R.heading).sum()), position_err_m_max=float(np.nanmax(R.meta_position_err_m))),
               duplicates=dict(byte_duplicate_crops=int(R.jpeg_sha256[R.jpeg_sha256 != ''].duplicated(keep=False).sum()), crops_without_digest_never_read=int((R.jpeg_sha256 == '').sum()), pixel_duplicate_crops=int((R.pixel_sha256 != '').values.sum() - R.pixel_sha256[R.pixel_sha256 != ''].nunique()), pixel_duplicates_of_eligible_rows=int(R.pixel_duplicate_of_eligible_row.sum()), components=int(P.component.nunique()), components_crossing_roles=closure_rec['components_crossing_roles'], components_crossing_inherited_splits=closure_rec['components_crossing_inherited_splits'], inherited_split_panoramas=P.inherited_split.replace('', 'none').value_counts().astype(int).to_dict(), panorama_ids_in_eligible_rows=int(P.pano_in_eligible_rows.sum()), panorama_ids_in_2021_acquisition=int(P.in_2021_acquisition.sum())),
               protection=dict(own_block_allowlisted=int(P.own_block_allowlisted.sum()), quarantined=int((P.role == 'quarantined').sum()), excluded=int((P.role == 'excluded').sum()), no_candidate=int((P.role == 'no_candidate').sum()), admissible=int((P.role == 'admissible').sum()), roles_reasons=P.role_reason.value_counts().head(20).to_dict(),
                               sealed=recipe['inventory']['sealed_protection']),
               by_radius=radii, planning_counts=inv['selection']['planning_counts_to_reproduce'], selection=dict(tranche_1=int((P.tranche == 1).sum()), tranche_2=int((P.tranche == 2).sum()), tranche_3=int((P.tranche == 3).sum()), extraction_panoramas=int(P.extraction_population.sum()), extraction_crops=int(R.record_admitted.sum()), distinct_anchor_captures=int(P.loc[P.extraction_population, 'nearest_anchor_capture'].nunique()), by_day=P[P.extraction_population].groupby('day').size().astype(int).to_dict(), calibration_cohort_panoramas=int(P.camera_calibration_cohort.sum()), calibration_by_day=P[P.camera_calibration_cohort].groupby('day').size().astype(int).to_dict(), grouped_to_anchor_component=int((P.group_hint != '').sum()), camera_cohorts=coh),
               campaign_note='the later population spans four recorded capture days (three in 2025-09/10, one in 2026-06): a day proxy gives at most four later campaigns; trip identities are not recorded (lookaround sequence_id null)',
               outputs=dict(later_records_parquet=rs, later_panoramas_parquet=ps, anchors_parquet=as_), seconds=round(time.time() - t0, 1))
    rec['receipt'] = stage_receipt('inventory', rsha, consumed, dict(later_records=out / 'later_records.parquet', later_panoramas=out / 'later_panoramas.parquet', anchors=out / 'anchors.parquet'), CODE['inventory'], root=out)
    save_json(done, rec); log(json.dumps(dict(by_radius=radii, selection=rec['selection'], protection={k: v for k, v in rec['protection'].items() if k != 'sealed'}, verification={k: v for k, v in rec['verification'].items() if k in ('crops_verified', 'reasons', 'resolve')}), default=str)); return rec
