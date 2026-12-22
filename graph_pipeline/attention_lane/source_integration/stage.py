"""Stage `source_integration` (m5 handoff: reviews/sidecar_recheck_20261027/m5_handoff.md; preliminary reviews reviews/m5/preliminary_review.md).

Inputs, all authenticated BEFORE completed reuse (changed input refuses): the reviewer's eligible-only evidence snapshots (m5_evidence_manifest.json
digests); the accepted d3 cohort tables, recipe and frozen camera-code snapshot (d3 generation manifest -> data receipt chain); the d2 camera record,
query states and admitted camera population (bound through the d3 receipt pins); the original image ledger (whole-file sha256; exact admitted
observation IDs only, membership predicate); the accepted m3 / m4 generation files; the pinned streetlevel parser files; and the selected native-Apple
archive sidecars through an authenticated member index (archive, member, tar header offset, data offset, size, sha256): exactly the admitted native
samples, each selected meta.json member re-read by bounded seek and re-hashed on every run (no image payloads, no whole-archive hashing; missing /
duplicate / changed members refuse; M5-I1). The accepted reading constants are parsed literally from the d3-attested camera.py snapshot, never imported
(M5-I2). No pixels, network or sealed rows.

Outputs (registered, content-bound): per-record source evidence; per-record x capability states (available / derived / consumed by an accepted
consumer / consumed by m5 / independently validated / validation failed, with the evidence class); frame conventions and their checks; the
relative-query-v1 states of every ordered d3 pair; dependence blocks and the closures (m3 reproduction, Mapillary-only, primary, provider-day
sensitivity); per-protocol metadata support, role compatibility and query availability (never experiment admission, M5-P1); classified remaining
items; preflight. Every qualification, threshold, holdout status and accepted artifact stays unchanged."""
import ast, json, math, os, tarfile, time
from pathlib import Path
import numpy as np, pandas as pd
import pyarrow.dataset as ds
import sys
from metadata_intake import common as MC, authenticate as AU, closure as CL, intake as IN
from . import frames as FR, dependence as DP, links as JN   # M5-I3: narrow pure helper instead of the provider-importing accepted join module

STAGE = 'source_integration'; HERE = Path(__file__).resolve().parent
CODE = {f'source_integration/{n}': HERE / n for n in ('__init__.py', 'frames.py', 'dependence.py', 'links.py', 'stage.py')}
CODE.update({f'metadata_intake/{n}': HERE.parent / 'metadata_intake' / n for n in ('__init__.py', 'common.py', 'authenticate.py', 'closure.py', 'intake.py', 'mapillary_meta.py')})   # mapillary_meta: links.refresh_links -> MM._ident
PACKAGES = ('metadata_intake', 'source_integration')   # local packages whose every loaded module must be in CODE (M5-I3)
SOURCE_ROOT = HERE.parents[2]   # M6-I1: the tree this module was loaded from (live repository or a staged / frozen source/ copy); data roots stay separate
CODE['scripts/source_integration/run_source_integration.py'] = SOURCE_ROOT / 'scripts/source_integration/run_source_integration.py'
OUTPUTS = dict(records='record_evidence.parquet', capabilities='capability_states.parquet', conventions='frame_conventions.json', queries='relative_queries.parquet',
               dependence='dependence_blocks.parquet', closure='closure_captures.parquet', support='support.json', remaining='remaining_items.json', preflight='preflight.json')
VIEW_COLS = ['observation_id', 'provider', 'source', 'provider_id', 'source_capture_group', 'split', 'image_type', 'face_deg', 'heading_rad', 'heading_source', 'query_state', 'hfov_deg', 'sample_key', 'captured_at', 'campaign_key']
LEDGER_COLS = ['observation_id', 'source', 'provider', 'provider_id', 'sample_key', 'image_type', 'member', 'canonical_archive_path', 'metadata_json', 'reference_camera_json', 'metadata_provenance', 'fov_source',
               'stored_hfov_deg', 'captured_at', 'sequence_id', 'camera_make', 'camera_model', 'metadata_status', 'metadata_admissible']
MLY_FIELDS = ('lens_status', 'lens_model', 'lens_focal', 'lens_k1', 'lens_k2', 'lens_corrected', 'reprojection', 'fov_h_deg', 'fov_v_deg', 'width', 'height', 'camera_type', 'camera_type_source', 'compass_angle',
              'creator_id', 'organization_id', 'sequence_id', 'captured_at', 'resolve', 'fov_variant')
present = DP.present


def sha(p): return MC.sha_file(p)
def code_hashes(): return {k: sha(p) for k, p in CODE.items()}


def import_closure(modules=None):
    """{package/file: sha256} of every loaded module of the local packages; refuses one that is not in the registered code identity or not loaded from the
    same tree as this stage (M5-I3: an executed local source outside the receipt's code identity must never pass unbound)."""
    mods = sys.modules if modules is None else modules; out = {}; root = HERE.parent.resolve()
    for name, m in list(mods.items()):
        if name.split('.')[0] not in PACKAGES or getattr(m, '__file__', None) is None: continue
        f = Path(m.__file__).resolve(); key = f'{name.split(".")[0]}/{f.name}'
        if f.parent.parent != root or key not in CODE or Path(CODE[key]).resolve() != f: raise RuntimeError(f'loaded local module {name} ({f}) is not in the registered code identity of this tree: refused')
        out[key] = sha(f)
    return dict(sorted(out.items()))
def _j(s):
    if not isinstance(s, str) or not s.strip(): return None
    try: return json.loads(s)
    except ValueError: return None
def _fin(x): return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool) and bool(np.isfinite(x))


# ------------------------------------------------------------------------------------------------------------------------ accepted constants
def accepted_reading_constants(path):
    """SIGNS and OFFSETS parsed literally (ast, never imported or executed) from the d3-attested encounter_data/camera.py snapshot."""
    out = {}
    for node in ast.parse(Path(path).read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id in ('SIGNS', 'OFFSETS'):
            v = node.value
            out[node.targets[0].id] = {kw.arg: ast.literal_eval(kw.value) for kw in v.keywords} if isinstance(v, ast.Call) and getattr(v.func, 'id', None) == 'dict' and not v.args else ast.literal_eval(v)
    if set(out) != {'SIGNS', 'OFFSETS'}: raise RuntimeError('accepted SIGNS / OFFSETS not found as literals in the d3 camera snapshot: refused')
    return out


# ------------------------------------------------------------------------------------------------------------------------ native sidecars (M5-I1)
def admitted_native(T):
    """(sample_key, archive) of every admitted native Apple sample; one archive per sample."""
    nat = T[(T.provider == 'apple') & (T.fov_source == 'native_manifest')][['sample_key', 'canonical_archive_path']].drop_duplicates()
    if nat.sample_key.duplicated().any(): raise RuntimeError('an admitted native sample maps to several archives: refused')
    return nat.sort_values(['canonical_archive_path', 'sample_key']).reset_index(drop=True)


def build_native_index(nat):
    """Header scan of every selected archive (every header, no early stop): one row per selected `<sample_key>.meta.json` member with its header
    offset, data offset, size and sha256 of the member bytes (bounded seek). Missing or duplicate selected members refuse."""
    rows = []
    for tar, keys in nat.groupby('canonical_archive_path').sample_key:
        want = {f'{k}.meta.json': k for k in keys}; seen = {}
        with tarfile.open(tar, 'r:') as tf:
            for m in tf:
                if m.name in want: seen.setdefault(m.name, []).append((m.offset, m.offset_data, m.size))
            miss = sorted(set(want) - set(seen)); dup = sorted(n for n, v in seen.items() if len(v) > 1)
            if miss or dup: raise RuntimeError(f'{tar}: selected sidecar members missing {miss[:3]} ({len(miss)}) / duplicated {dup[:3]} ({len(dup)}): refused')
            f = tf.fileobj
            for n in sorted(seen):
                (ho, od, sz), = seen[n]; f.seek(od); b = f.read(sz)
                if len(b) != sz: raise RuntimeError(f'{tar}:{n}: short read: refused')
                rows.append(dict(sample_key=want[n], archive=tar, member=n, header_offset=int(ho), offset_data=int(od), size=int(sz), sha256=MC.sha_bytes(b)))
    return pd.DataFrame(rows, columns=['sample_key', 'archive', 'member', 'header_offset', 'offset_data', 'size', 'sha256'])


def read_native_index(I, nat):
    """{sample_key: dict(archive, member, offset_data, size, sha256, meta)}: exact coverage of the admitted native samples, then per member the tar header
    at its recorded offset (name, size, data offset) and the re-hashed member bytes must equal the index; anything else refuses."""
    if I.member.duplicated().any() or I.sample_key.duplicated().any(): raise RuntimeError('native sidecar index holds duplicate members / samples: refused')
    if sorted(zip(I.sample_key, I.archive)) != sorted(zip(nat.sample_key, nat.canonical_archive_path)): raise RuntimeError('native sidecar index differs from the admitted native samples: refused')
    out = {}
    for tar, g in I.groupby('archive'):
        with tarfile.open(tar, 'r:') as tf:
            for r in g.itertuples(index=False):
                tf.fileobj.seek(int(r.header_offset)); tf.offset = int(r.header_offset); ti = tarfile.TarInfo.fromtarfile(tf)
                if ti.name != r.member or ti.size != r.size or ti.offset_data != r.offset_data: raise RuntimeError(f'{tar}:{r.member}: tar header differs from the index: refused')
                tf.fileobj.seek(int(r.offset_data)); b = tf.fileobj.read(int(r.size))
                if len(b) != r.size or MC.sha_bytes(b) != r.sha256: raise RuntimeError(f'{tar}:{r.member}: member bytes differ from the index: refused')
                out[r.sample_key] = dict(archive=tar, member=r.member, offset_data=int(r.offset_data), size=int(r.size), sha256=r.sha256, meta=json.loads(b))
    return out


# ------------------------------------------------------------------------------------------------------------------------ authentication
def authenticate(recipe, with_index=True, log=print):
    """(paths, identities, context) with every consumed input authenticated; refuses any digest / stat / coverage difference. Runs before reuse."""
    ident, paths = {}, {}
    ev = recipe['evidence']; mp = Path(ev['manifest'])
    if sha(mp) != ev['manifest_sha256']: raise RuntimeError('evidence manifest differs from the pinned digest: refused')
    man = MC.load_json(mp); bad = [k for k, h in man['files'].items() if sha(mp.parent / k) != h]
    if bad: raise RuntimeError(f'evidence snapshots differ from their manifest: {bad}: refused')
    for k, rel in ev['consume'].items():
        if rel not in man['files']: raise RuntimeError(f'evidence {rel} is not in the evidence manifest: refused')
        paths[k] = mp.parent / rel
    ident['evidence'] = dict(manifest_sha256=ev['manifest_sha256'], consumed={k: man['files'][rel] for k, rel in ev['consume'].items()})
    d3paths, d3 = AU.d3(dict(inputs=dict(d3=recipe['d3']))); paths.update({f'd3_{k}': v for k, v in d3paths.items()}); ident['d3'] = d3
    G3 = Path(recipe['d3']['generation']); g3 = MC.load_json(G3 / 'source_manifest.json')
    for k in ('recipe', 'camera_code'):
        rel = recipe['d3'][k]
        if g3['files'].get(rel) is None or sha(G3 / rel) != g3['files'][rel]: raise RuntimeError(f'd3 {k} {rel} differs from the d3 generation manifest: refused')
        paths[f'd3_{k}'] = G3 / rel; ident[f'd3_{k}'] = g3['files'][rel]
    drec = MC.load_json(G3 / 'data_receipt.json')
    if sha(G3 / 'data_receipt.json') != d3['data_receipt_sha256']: raise RuntimeError('d3 data receipt differs: refused')
    qp = Path(recipe['d3']['qualify_record'])   # m6 (M6-C1): the d3 anchor convention test on 2021 r4 anchors, pinned by the d3 receipt
    if sha(qp) != drec['stages']['qualify']['_sha256']: raise RuntimeError('d3 qualify record differs from the d3 receipt pin: refused')
    paths['d3_qualify'] = qp; ident['d3_qualify'] = drec['stages']['qualify']['_sha256']
    qo = MC.load_json(qp)['receipt']['outputs']['anchor_azimuth_observations']; ap = qp.parent / qo['path']
    if sha(ap) != qo['sha256']: raise RuntimeError('d3 anchor azimuth observations differ from the qualify receipt: refused')
    paths['d3_anchor_observations'] = ap; ident['d3_anchor_observations'] = qo['sha256']
    pins = dict(d2_camera_json=d3['pins']['camera_receipt'], d2_query_states=d3['pins']['camera_query_states'], d2_admitted_population=drec['stages']['camera']['outputs']['admitted_population_parquet'])
    for k, h in pins.items():   # bound through the accepted d3 receipt
        p = Path(recipe['d2'][k])
        if sha(p) != h: raise RuntimeError(f'{k} differs from the accepted d3 receipt pin: refused')
        paths[k] = p; ident[k] = h
    co = MC.load_json(paths['d2_camera_json'])['receipt']['outputs']   # d2 development / holdout azimuth observations, bound by the pinned camera record
    for k in ('azimuth_observations', 'holdout_azimuth_observations'):
        q = Path(paths['d2_camera_json']).parent / co[k]['path']
        if sha(q) != co[k]['sha256']: raise RuntimeError(f'd2 {k} differs from the camera receipt: refused')
        paths[f'd2_{k}'] = q; ident[f'd2_{k}'] = co[k]['sha256']
    for gen in ('m3', 'm4'):
        spec = recipe[gen]; G = Path(spec['generation']); gm = MC.load_json(G / 'source_manifest.json')
        if sha(G / 'source_manifest.json') != spec['source_manifest_sha256']: raise RuntimeError(f'{gen} source manifest differs: refused')
        for k, rel in spec['consume'].items():
            if gm['files'].get(rel) is None or sha(G / rel) != gm['files'][rel]: raise RuntimeError(f'{gen} file {rel} not attested: refused')
            paths[f'{gen}_{k}'] = G / rel
        ident[gen] = dict(source_manifest_sha256=spec['source_manifest_sha256'], consumed={k: gm['files'][rel] for k, rel in spec['consume'].items()})
    for k, ent in recipe['files'].items():
        if sha(ent['path']) != ent['sha256']: raise RuntimeError(f'{k} differs from its pinned digest: refused')
        paths[k] = Path(ent['path']); ident[k] = ent['sha256']
    for p, pin in recipe['native_sidecar_tars'].items():
        s = os.stat(p)
        if [s.st_size, s.st_mtime_ns] != pin: raise RuntimeError(f'native sidecar archive {p} changed (size / mtime): refused')
    ident['native_sidecar_tars'] = MC.digest(recipe['native_sidecar_tars'])
    V = pd.read_parquet(paths['d3_views'], columns=VIEW_COLS)
    ids = V.observation_id[~V.source_capture_group.astype(str).str.startswith('later:')].tolist()
    T = ds.dataset(str(paths['image_ledger'])).to_table(columns=LEDGER_COLS, filter=ds.field('observation_id').isin(ids)).to_pandas()   # exact admitted ids only
    if len(T) != len(ids) or T.observation_id.duplicated().any() or set(T.observation_id) != set(ids): raise RuntimeError('image ledger rows differ from the admitted r4 views: refused')
    nat = admitted_native(T)
    if set(nat.canonical_archive_path) != set(recipe['native_sidecar_tars']): raise RuntimeError('native sidecar archives differ from the pinned set: refused')
    native = None
    if with_index:
        ix = recipe['native_sidecar_index']
        if sha(ix['path']) != ix['sha256']: raise RuntimeError('native sidecar index differs from its pinned digest: refused')
        I = pd.read_parquet(ix['path']); native = read_native_index(I, nat)
        ident['native_sidecar_index'] = dict(sha256=ix['sha256'], members=int(len(I)), member_content=MC.digest(sorted(zip(I.member, I.sha256))))
        log(f'native sidecars: {len(native)} selected members re-hashed and equal to the index ({len(nat)} admitted native samples)')
    return paths, ident, dict(V=V, T=T, nat=nat, native=native)


# ------------------------------------------------------------------------------------------------------------------------ records
def _apple_fields(meta, tag):
    o = (meta or {}).get('pano_orientation') or {}; raw = o.get('raw_orientation') or [None, None, None]
    return dict(resolve=(meta or {}).get('resolve'), donor_id=None if (meta or {}).get('metadata_donor_id') is None else str((meta or {}).get('metadata_donor_id')), heading_rad=o.get('heading'), pitch_rad=o.get('pitch'), roll_rad=o.get('roll'),
                raw_yaw=raw[0], raw_pitch=raw[1], raw_roll=raw[2], sidecar_lat=(meta or {}).get('lat'), sidecar_lon=(meta or {}).get('lon'), fov_deg_recorded=((meta or {}).get('fov_deg') or {}).get(tag) if isinstance((meta or {}).get('fov_deg'), dict) else None,
                crop_version=(meta or {}).get('crop_version'), suffix=(meta or {}).get('suffix'))


def later_index(S, M, A, Q, P, admitted):
    """Later Apple camera population: sidecar snapshot (per sample) x tag; original staging manifest rows (per member); original discovery rows (per
    panorama: the producer's creator 'apple' is provider attribution, sequence absent); observation IDs from the authenticated d2 query states for all
    13,628 camera-population crops, consistent with the 9,956-row extraction intake (M5-P6; extraction membership kept as its own flag)."""
    disc = {}
    for r in P.itertuples(index=False):
        disc[str(r.source_id).split('_')[0]] = dict(discovery_compass_rad=float(r.compass) if pd.notna(r.compass) else None, discovery_creator_field=r.creator, discovery_sequence_id=r.sequence_id if present(r.sequence_id) else None, discovery_captured_at=r.captured_at, discovery_source_id=r.source_id)
    side = {r.sample_key: dict(meta=json.loads(r.metadata_json), archive=r.archive, member=r.member, sha256=r.sha256, pano_id=str(r.pano_id)) for r in S.itertuples(index=False)}
    Mu = M.drop_duplicates(['member']); dup = M.member.value_counts(); man = {}
    for r in Mu.itertuples(index=False):
        man[(r.sample_key, r.tag)] = dict(source_capture_heading_rad=float(r.heading), manifest_path=r.source_manifest_path, manifest_sha256=r.source_manifest_sha256, manifest_row=int(r.source_manifest_row_index), source_face=int(r.face), source_face_sha256=r.sha256,
                                          source_face_bytes=int(r.bytes), source_zoom=int(r.zoom), source_id=r.source_id, manifest_entries=int(dup[r.member]), manifest_captured_at=r.captured_at)
    Q = Q.astype({'pano_id': str}); key = list(zip(Q.pano_id, Q.suffix, Q.image_type))
    if len(set(key)) != len(key) or Q.observation_id.duplicated().any(): raise RuntimeError('d2 query states are not one row per (panorama, suffix, tag): refused')
    qobs = dict(zip(key, Q.observation_id)); qs = dict(zip(key, Q.query_state))
    ext = {(r.sample_key, r.image_type): r.observation_id for r in A.itertuples(index=False)}
    by_key, by_obs = {}, {}
    for sk, s in side.items():
        for tag in ('img1', 'img2'):
            kq = (s['pano_id'], s['meta'].get('suffix'), tag); o = qobs.get(kq)
            if o is None: raise RuntimeError(f'camera-population crop {sk}.{tag} has no d2 observation id: refused')
            if (sk, tag) in ext and ext[(sk, tag)] != o: raise RuntimeError(f'{sk}.{tag}: extraction intake id differs from the d2 id: refused')
            e = dict(s, tag=tag, sample_key=sk, observation_id=o, in_extraction_population=(sk, tag) in ext, manifest=dict(man.get((sk, tag), {}), **disc.get(s['pano_id'], {})), d2_query_state=qs[kq])
            by_key[f'{sk}.{tag}'] = e
            if o in by_obs: raise RuntimeError(f'observation id {o} maps to two camera-population crops: refused')
            by_obs[o] = e
    if set(by_obs) != set(admitted): raise RuntimeError(f'camera-population ids differ from the d2 admitted population ({len(by_obs)} vs {len(admitted)}): refused')
    if set(ext.values()) - set(by_obs): raise RuntimeError('extraction intake ids outside the camera population: refused')
    return dict(by_key=by_key, by_obs=by_obs)


def _later_fields(L):
    d = dict(in_camera_population=True, in_extraction_population=L['in_extraction_population'], d2_query_state=L['d2_query_state']); d.update(L['manifest']); return d


def build_records(V, T, native, later, census):
    """One row per d3 view (r4 + later) and per later camera-population crop outside the d3 views (never added to any extraction population)."""
    rows = []; Tm = T.set_index('observation_id')
    for v in V.itertuples(index=False):
        d = dict(record_key=v.observation_id, observation_id=v.observation_id, in_d3_views=True, in_camera_population=False, in_extraction_population=False, provider=v.provider, source=v.source, provider_id=str(v.provider_id), capture=v.source_capture_group,
                 split=v.split, image_type=v.image_type, sample_key=v.sample_key, d3_heading_source=v.heading_source, d3_heading_rad=v.heading_rad, d3_query_state=v.query_state, d3_hfov_deg=v.hfov_deg, captured_at=str(v.captured_at), campaign_key=v.campaign_key)
        meta = cam = None
        if v.observation_id in Tm.index:
            t = Tm.loc[v.observation_id]; meta, cam = _j(t.metadata_json), _j(t.reference_camera_json)
            d.update(ledger_fov_source=t.fov_source, ledger_stored_hfov_deg=t.stored_hfov_deg, ledger_metadata_provenance=t.metadata_provenance, ledger_member=t.member, ledger_archive=t.canonical_archive_path,
                     metadata_json_sha256=MC.sha_bytes(t.metadata_json.encode()) if present(t.metadata_json) else None, refcam_sha256=MC.sha_bytes(t.reference_camera_json.encode()) if present(t.reference_camera_json) else None)
        if v.provider == 'apple':
            src = None
            if meta and meta.get('pano_orientation') is not None: src = dict(kind='archive_metadata_json', path=d.get('ledger_archive'), member=d.get('ledger_member'), sha256=d.get('metadata_json_sha256'))
            elif v.sample_key in native: n = native[v.sample_key]; meta = n['meta']; src = dict(kind='native_archive_sidecar', path=n['archive'], member=n['member'], sha256=n['sha256'])
            elif v.observation_id in later['by_obs']: L = later['by_obs'][v.observation_id]; meta = L['meta']; src = dict(kind='later_sidecar_snapshot', path=L['archive'], member=L['member'], sha256=L['sha256'])
            d.update(_apple_fields(meta, v.image_type)); d['apple_sidecar_source'] = (src or {}).get('kind', 'none'); d.update({f'apple_sidecar_{k}': (src or {}).get(k) for k in ('path', 'member', 'sha256')})
            d['face'] = FR.APPLE_FACE.get((d.get('suffix'), v.image_type))
            if v.observation_id in later['by_obs']: d.update(_later_fields(later['by_obs'][v.observation_id]))
        if cam:
            d.update(refcam_present=True, fov_src=cam.get('fov_src'), f_crop_px=cam.get('f_crop_px'), cx_crop=cam.get('cx_crop'), cy_crop=cam.get('cy_crop'), crop_hfov_deg=cam.get('crop_hfov_deg'), level_by_construction=cam.get('level_by_construction'),
                     gravity_source_code=cam.get('gravity_source_code'), recorded_gravity_face=cam.get('recorded_gravity_face'), moge_present=cam.get('moge_horizon') is not None)
        if v.provider == 'flickr' and meta: d.update(flickr_owner_id=meta.get('flickr_owner'), flickr_owner_display_name=meta.get('flickr_ownername'), flickr_datetaken=meta.get('flickr_datetaken'))   # M5-P3: the stable account id links; the display name is kept, never linked
        if v.provider == 'commons' and meta: d.update(commons_attribution_label=meta.get('commons_artist'))   # attribution label, not an account identity
        if v.provider == 'google' and meta: d.update(google_face_fov_deg=(meta.get('fov_deg') or {}).get(v.image_type) if isinstance(meta.get('fov_deg'), dict) else meta.get('fov_deg'))
        if v.provider == 'mapillary':
            if meta: d.update({f'mly_{k}': (json.dumps(meta[k]) if isinstance(meta.get(k), (list, dict)) else meta.get(k)) for k in MLY_FIELDS})   # M5-P5: archive lens / FOV estimate fields kept verbatim
            c = census.get(str(v.provider_id))
            if meta and c and meta.get('creator_id') is not None:
                dis = [f for f, ok in (('creator_id', str(meta.get('creator_id')) == str(c['creator_id'])), ('sequence_id', str(meta.get('sequence_id')) == str(c['sequence_id'])), ('captured_at', meta.get('captured_at') == c['captured_at']),
                                       ('compass_angle', _fin(meta.get('compass_angle')) and _fin(c['compass_angle']) and abs(float(FR.wrap(meta['compass_angle'] - c['compass_angle']))) < 1e-3)) if not ok]
                d['mly_metadata_vs_census_disagreements'] = ','.join(dis)
        rows.append(d)
    seen = {r['observation_id'] for r in rows}
    for key, L in later['by_key'].items():
        if L['observation_id'] in seen: continue
        d = dict(record_key=L['observation_id'], observation_id=L['observation_id'], in_d3_views=False, provider='apple', source='apple_later', provider_id=L['pano_id'], capture=f'later:{L["pano_id"]}', image_type=L['tag'], sample_key=L['sample_key'])
        d.update(_apple_fields(L['meta'], L['tag'])); d.update(apple_sidecar_source='later_sidecar_snapshot', apple_sidecar_path=L['archive'], apple_sidecar_member=L['member'], apple_sidecar_sha256=L['sha256']); d['face'] = FR.APPLE_FACE.get((d['suffix'], L['tag'])); d.update(_later_fields(L))
        rows.append(d)
    R = pd.DataFrame(rows)
    if R.record_key.duplicated().any(): raise RuntimeError('duplicate record keys: refused')
    later_rec = R.capture.astype(str).str.startswith('later:'); q = R.get('d2_query_state')
    aq = R.get('d3_query_state'); r4_rec = ~later_rec & R.in_d3_views.astype(bool) & (R.provider == 'apple')
    R['yaw_convention_validated'] = ((later_rec & (q == 'qualified_yaw')) | (r4_rec & (aq == 'qualified_yaw'))).astype(bool)   # d2 holdout (later) / d3 anchor test (r4 anchors): relative yaw only (M5-P4, M6-C1)
    return R


# ------------------------------------------------------------------------------------------------------------------------ capabilities
def sfm_guard(sm, source):
    """(ok, reason) of a provider SfM endpoint (M5-P2): perspective camera, centre-crop source, default EXIF orientation."""
    if sm is None: return False, 'no provider rotation returned'
    if sm.get('camera_type') != 'perspective': return False, FR.UNSUPPORTED['mapillary_pano_rotation'] if sm.get('camera_type') == 'spherical' else f'camera type {sm.get("camera_type")!r} unknown: refused'
    if source not in ('mapillary_sequence', 'mapillary_expansion'): return False, f'crop of source {source!r} is not a documented centre crop'
    eo = sm.get('exif_orientation')
    if not _fin(eo) or int(eo) != 1: return False, f'EXIF orientation {eo!r} is not the default (1): the provider-axis to crop transform is not derived; refused'
    return True, ''


def capabilities(R, cam_holdout, census, sfm, anchor_faces=None):
    """Long table: one row per (record, capability). anchor_faces: per-face support of the accepted reading on the d3 anchor test (2021 r4 anchors)."""
    hold = cam_holdout.get('per_face_supported') or {}; ahold = anchor_faces or {}; face_name = {0: 'back', 1: 'left', 2: 'front', 3: 'right'}; rows = []
    def add(rk, cap, cls, available, derived, consumed_accepted, consumed_m5, validated, failed, reason, scope='none', direct='none'):
        rows.append(dict(record_key=rk, capability=cap, evidence_class=cls, available=bool(available), derived=bool(derived), consumed_accepted=bool(consumed_accepted), consumed_m5=bool(consumed_m5), independently_validated=bool(validated), validation_failed=bool(failed), reason=reason,
                         validation_scope=scope, direct_validation_evidence=direct))
    def g(r, k): v = getattr(r, k, None); return None if v is None or (isinstance(v, float) and not np.isfinite(v)) else v
    for r in R.itertuples(index=False):
        rk, pv = r.record_key, r.provider; later = isinstance(r.capture, str) and r.capture.startswith('later:')
        hf = _fin(g(r, 'd3_hfov_deg')); face = g(r, 'face')
        # crop intrinsics
        if pv == 'apple' and _fin(g(r, 'fov_deg_recorded')): add(rk, 'crop_intrinsics', 'source_construction_recorded_fov', 1, 1, hf, 0, 0, 0, 'producer crop recipe (m4 reference model) with the recorded achieved FOV; not independently calibrated')
        elif g(r, 'refcam_present') is True and g(r, 'fov_src') in (1, 2, 3): add(rk, 'crop_intrinsics', {1: 'source_construction_manifest_fov', 2: 'provider_sfm_lens_estimate', 3: 'imputed_fov'}[int(r.fov_src)], 1, 1, hf, 0, 0, 0, 'reference-camera JSON (corpus_pass.frame_geometry centre crop) with the stored frame FOV')
        elif pv == 'mapillary' and _fin(g(r, 'mly_fov_h_deg')) and present(g(r, 'mly_lens_status')):
            add(rk, 'crop_intrinsics', 'provider_sfm_lens_estimate', 1, _fin(g(r, 'ledger_stored_hfov_deg')), hf, 0, 0, 0, f'archive metadata_json lens_status {r.mly_lens_status} ({r.mly_lens_model}, {r.mly_reprojection}), fov_h_deg {float(r.mly_fov_h_deg):.3f}, stored FOV from the ledger: a provider SfM lens estimate, not verified calibration')
        elif pv == 'google' and _fin(g(r, 'google_face_fov_deg')): add(rk, 'crop_intrinsics', 'source_construction_manifest_fov', 1, 1, hf, 0, 0, 0, 'rendered face with its manifest FOV')
        else: add(rk, 'crop_intrinsics', 'unavailable', 0, 0, 0, 0, 0, 0, 'no recorded / constructed / provider-estimated FOV (an image-derived MoGe FOV is never a recorded intrinsic)')
        # absolute bearing / relative yaw (M5-P4: the d2 support is relative; absolute bearing is never independently validated here)
        own = pv == 'apple' and g(r, 'resolve') == 'metadata' and _fin(g(r, 'heading_rad')) and face in (0, 1, 2, 3)
        donor_own = pv == 'apple' and g(r, 'resolve') == 'metadata_nearest' and _fin(g(r, 'source_capture_heading_rad')) and face in (0, 1, 2, 3)
        if own:
            val = bool(r.yaw_convention_validated); fn = face_name[int(face)]; failed = (hold.get(fn) is False) if later else (ahold.get(fn) is False); cons = r.in_d3_views and present(g(r, 'd3_heading_source')) and r.d3_heading_source != 'none'
            if later: why = 'later capture: accepted yaw-only state (face convention supported on the INSPECTED d2 holdout)' if val else ('later capture: face convention NOT supported on the d2 holdout' if failed else 'later capture outside the qualified states')
            else: why = ('r4 / 2021 anchor view: accepted yaw-only state of the INSPECTED d3 anchor cohort (face rule)' if val else ('r4 / 2021 capture: face convention NOT supported on the d3 anchor test' if failed else 'r4 / 2021 capture outside the inspected anchors: the accepted reading is supported for this face on the d3 anchor test, the view itself was not inspected')) + '; the accepted r4 consumer applied H2, contradicted on back / front by that test'
            direct = str(g(r, 'direct_azimuth_evidence') or 'none'); test = 'd2 inspected holdout' if later else 'd3 inspected anchor test'
            scope = ('accepted_face_cohort_rule' if (val or failed) else 'face_rule_only_view_not_in_tested_cohort' if not later else 'none')   # M6-C1 precision: a face / cohort rule, never per-view verification unless a direct observation exists
            why += f'; scope: accepted {test} face / cohort rule; direct retained azimuth observation of this capture-face: {direct}'
            add(rk, 'absolute_bearing', 'apple_recorded_heading', 1, 1, cons, 0, 0, failed, why + '; no independent absolute-bearing reference: a relative check cannot fix a common absolute offset', scope, direct)
            add(rk, 'relative_yaw', 'apple_recorded_heading', 1, 1, cons, 1, val, failed, why + '; relative-query-v1 relative_yaw', scope, direct)
        elif donor_own:
            cons = r.in_d3_views and present(g(r, 'd3_heading_source')) and r.d3_heading_source != 'none'; note = '; the accepted d3 view consumed the DONOR heading instead (reported; accepted artifacts unchanged)' if cons else ''
            add(rk, 'absolute_bearing', 'apple_source_capture_heading', 1, 1, 0, 0, 0, 0, 'donor crop: own heading from the original staging manifest (source_capture_heading, kept separate from the donor pose)' + note)
            add(rk, 'relative_yaw', 'apple_source_capture_heading', 1, 1, 0, 1, 0, 0, 'derived from the own source-capture heading; never validated' + note)
        elif pv == 'apple':
            why = 'donor metadata and no own heading recorded' if g(r, 'resolve') == 'metadata_nearest' else ('fallback constants' if g(r, 'resolve') == 'fallback_fov' else 'no sidecar orientation joined')
            cons = r.in_d3_views and present(g(r, 'd3_heading_source')) and r.d3_heading_source != 'none'; cls = 'unavailable'
            if cons and g(r, 'resolve') == 'metadata_nearest': cls = 'apple_donor_heading_consumed_by_accepted_d3'; why += '; the accepted d3 view heading is the DONOR capture heading, not this capture pose (reported; accepted artifacts unchanged)'
            add(rk, 'absolute_bearing', cls, 0, 0, cons, 0, 0, 0, why); add(rk, 'relative_yaw', cls, 0, 0, cons, 0, 0, 0, why)
        elif pv == 'mapillary':
            c = census.get(str(r.provider_id)) or {}; ok = _fin(c.get('compass_angle')); cons = r.d3_heading_source == 'mapillary_compass_angle'
            add(rk, 'absolute_bearing', 'mapillary_recorded_compass' if ok else 'unavailable', ok, ok, cons, 0, 0, 0, 'original census compass_angle (provider-recorded device compass; not independently validated)' if ok else 'no compass')
            add(rk, 'relative_yaw', 'mapillary_recorded_compass' if ok else 'unavailable', ok, ok, cons, ok, 0, 0, 'centre crop: the optical axis (yaw) of the crop is the frame optical axis; in-plane EXIF rotation leaves it unchanged' if ok else 'no compass')
        elif pv == 'google':
            add(rk, 'absolute_bearing', 'unavailable', 0, 0, 0, 0, 0, 0, FR.UNSUPPORTED['google_absolute_bearing']); add(rk, 'relative_yaw', 'google_relative_face_only', 1, 0, r.d3_heading_source == 'relative_face_only', 0, 0, 0, 'face index within one panorama only; no cross-capture relative yaw')
        else:
            add(rk, 'absolute_bearing', 'unavailable', 0, 0, 0, 0, 0, 0, 'no recorded bearing'); add(rk, 'relative_yaw', 'unavailable', 0, 0, 0, 0, 0, 0, 'no recorded bearing')
        # full rotation
        if pv == 'mapillary':
            sm = sfm.get(str(r.provider_id)); ok, why = sfm_guard(sm, r.source)
            if sm is None: add(rk, 'relative_rotation_full', 'unavailable', 0, 0, 0, 0, 0, 0, 'no provider rotation returned')
            elif ok: add(rk, 'relative_rotation_full', 'provider_sfm_estimate_diagnostic', 1, 1, 0, 1, 0, 0, 'm3 computed_rotation (world-to-camera angle-axis), perspective, default EXIF orientation, centre crop: diagnostic provider estimate, never a recorded admitted query')
            else: add(rk, 'relative_rotation_full', 'provider_sfm_estimate_diagnostic', 1, 0, 0, 0, 0, 0, why)
        elif own: add(rk, 'relative_rotation_full', 'apple_recorded_orientation', 1, 0, 0, 0, 0, 0, FR.UNSUPPORTED['apple_full_rotation'])
        else: add(rk, 'relative_rotation_full', 'unavailable', 0, 0, 0, 0, 0, 0, 'no recorded rotation')
        # gravity
        if own and _fin(g(r, 'pitch_rad')): add(rk, 'gravity', 'apple_recorded_pitch_roll_empirical_face_map', 1, 1, 0, 0, 0, later, 'recorded rig pitch / roll through the empirical signed face map; later-capture tilt validation FAILED (d2)' if later else 'recorded rig pitch / roll through the empirical signed face map; no tilt validation of r4 / 2021 captures (native candidates audited separately by the reviewer)')
        elif g(r, 'gravity_source_code') == 2: add(rk, 'gravity', 'apple_recorded_pitch_roll_empirical_face_map', 1, 1, 0, 0, 0, 0, 'reference-camera JSON recorded gravity (source code 2), already transformed by the empirical signed map; not validated here')
        elif pv == 'mapillary' and sfm.get(str(r.provider_id)) is not None: ok, why = sfm_guard(sfm.get(str(r.provider_id)), r.source); add(rk, 'gravity', 'provider_sfm_estimate_diagnostic', 1, ok, 0, 0, 0, 0, 'world up in camera axes from the provider SfM rotation: diagnostic, not validated' if ok else why)
        elif g(r, 'gravity_source_code') == 1: add(rk, 'gravity', 'target_image_derived', 1, 0, 0, 0, 0, 0, 'MoGe-3 up estimated from the target image: diagnostic only, never a recorded query')
        else: add(rk, 'gravity', 'unavailable', 0, 0, 0, 0, 0, 0, 'no recorded gravity')
        # event / sequence
        if pv == 'mapillary': ok = present((census.get(str(r.provider_id)) or {}).get('sequence_id')); add(rk, 'source_event_sequence', 'provider_sequence_and_ms_time' if ok else 'unavailable', ok, ok, ok, ok, 0, 0, 'provider sequence (upload grouping, not a trip) + millisecond capture time' if ok else 'no census sequence')
        elif pv == 'apple': add(rk, 'source_event_sequence', 'capture_time_only', 1, 1, 0, 0, 0, 0, 'capture time and build recorded; no sequence or trip key in any source')
        else: add(rk, 'source_event_sequence', 'capture_date_only', 1, 1, 0, 0, 0, 0, 'capture date recorded; no sequence')
        # contributor grouping (M5-P7: one non-empty-string / positive-id rule for availability and links)
        if pv == 'mapillary': c = (census.get(str(r.provider_id)) or {}).get('creator_id'); ok = c is not None and c > 0; add(rk, 'creator_grouping', 'recorded_contributor' if ok else 'unavailable', ok, ok, 0, ok, 0, 0, 'census creator_id -> whole-contributor dependence block (not a verified campaign)' if ok else 'no positive census creator')
        elif pv == 'flickr': ok = present(g(r, 'flickr_owner_id')); add(rk, 'creator_grouping', 'recorded_contributor_account_id' if ok else 'unavailable', ok, ok, 0, ok, 0, 0, 'stable Flickr owner account id -> whole-contributor dependence block (display name never linked)' if ok else 'no Flickr owner id')
        elif pv == 'commons': ok = present(g(r, 'commons_attribution_label')); add(rk, 'creator_grouping', 'attribution_label_grouping' if ok else 'unavailable', ok, ok, 0, ok, 0, 0, 'Commons artist attribution label -> conservative attribution grouping (not a verified account or trip identity)' if ok else 'no Commons artist label')
        else: add(rk, 'creator_grouping', 'provider_level_only', 0, 0, 0, 0, 0, 0, 'no contributor recorded (provider name only): whole-provider block for support, no contributor link')
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------------------------------ relative queries
def query_records(R, census, sfm):
    """record_key -> endpoint per kind (built through frames.endpoint; refusals recorded with their reason)."""
    yaw, rot, why = {}, {}, {}
    for r in R.itertuples(index=False):
        rk = r.record_key
        try:
            if r.provider == 'apple':
                face = r.face if _fin(r.face) else None
                if r.resolve == 'metadata' and _fin(r.heading_rad): rec = dict(record_key=rk, evidence_class='apple_own_heading', heading_rad=float(r.heading_rad), face=face, yaw_convention_validated=bool(r.yaw_convention_validated), heading_source=r.apple_sidecar_source)
                elif r.resolve == 'metadata_nearest' and _fin(getattr(r, 'source_capture_heading_rad', None)): rec = dict(record_key=rk, evidence_class='apple_own_heading', heading_rad=float(r.source_capture_heading_rad), face=face, yaw_convention_validated=False, heading_source='original staging manifest (own capture)')
                elif r.resolve == 'metadata_nearest': rec = dict(record_key=rk, evidence_class='apple_donor_metadata_only')
                else: raise FR.Unsupported('no own recorded orientation joined')
                yaw[rk] = FR.endpoint(rec)
            elif r.provider == 'mapillary':
                sm = sfm.get(str(r.provider_id))
                if sm is not None:
                    try: rot[rk] = FR.endpoint(dict(record_key=rk, evidence_class='mapillary_provider_sfm', computed_rotation=sm['rotation'], camera_type=sm.get('camera_type'), exif_orientation=sm.get('exif_orientation'), source=r.source))
                    except FR.Unsupported: pass   # recorded in the capability table; the compass endpoint is independent of it
                c = census.get(str(r.provider_id)) or {}; yaw[rk] = FR.endpoint(dict(record_key=rk, evidence_class='mapillary_recorded_compass', compass_deg=c.get('compass_angle'), heading_source='census'))
            elif r.provider == 'google': raise FR.Unsupported(FR.UNSUPPORTED['google_absolute_bearing'])
            else: raise FR.Unsupported('no recorded bearing')
        except FR.Unsupported as ex: why[rk] = str(ex)
    return yaw, rot, why


def pair_queries(O, yaw, rot, why, sign, offsets, principal):
    rows = []
    for o in O.itertuples(index=False):
        a, b = o.corr_view_context, o.corr_view_target; d = dict(pair_id=o.pair_id, context=o.context, target=o.target, context_view=a, target_view=b, principal=o.pair_id in principal, qualification=o.qualification, setting=o.setting)
        if not present(a) or not present(b): d.update(state='no_correspondence_views'); rows.append(d); continue
        if a not in yaw or b not in yaw: d.update(state='unsupported', reason=why.get(a if a not in yaw else b, 'no endpoint')); rows.append(d); continue
        try:
            q = FR.relative_query(yaw[a], yaw[b], 'relative_yaw', sign, offsets); d.update(state='relative_yaw_validated' if q['validated'] else 'relative_yaw_derived_unvalidated', relative_yaw_cw_deg=q['value'], evidence_class=q['classes'], version=q['version'])
            if q['classes'] == 'apple_own_heading': fa, fb = yaw[a]['face'], yaw[b]['face']; d.update(apple_faces=f'{fa},{fb}', h1_h2_offset_invariant=bool(fa % 2 == fb % 2))   # H1 and H2 differ by 180 deg on faces 0 / 2 only
        except FR.Unsupported as ex: d.update(state='unsupported', reason=str(ex))
        if a in rot and b in rot: q = FR.relative_query(rot[a], rot[b], 'relative_rotation'); d.update(sfm_relative_rotation_angle_deg=q['angle_deg'], sfm_relative_rotation=json.dumps(q['value']), sfm_diagnostic_only=True)
        rows.append(d)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------------------------------ conventions
def pinned_geo(path):
    """The pinned streetlevel look-around geo module (reference parser), loaded from its authenticated files."""
    import importlib.util, sys, types
    P = Path(path).parents[1]
    for n, d in (('streetlevel', P), ('streetlevel.lookaround', P / 'lookaround')):
        if n not in sys.modules: m = types.ModuleType(n); m.__path__ = [str(d)]; sys.modules[n] = m
    if 'streetlevel.geo' not in sys.modules:
        sp = importlib.util.spec_from_file_location('streetlevel.geo', P / 'geo.py'); g0 = importlib.util.module_from_spec(sp); sys.modules['streetlevel.geo'] = g0; sp.loader.exec_module(g0)
    sp = importlib.util.spec_from_file_location('pinned_lookaround_geo', str(path)); G = importlib.util.module_from_spec(sp); sp.loader.exec_module(G); return G


def orientation_checks(R, G):
    """Re-implementation vs stored heading / pitch / roll on every record with raw codes, and vs the pinned function on the first 200."""
    S = R[(R.provider == 'apple') & R[['raw_yaw', 'raw_pitch', 'raw_roll', 'sidecar_lat', 'sidecar_lon', 'heading_rad', 'pitch_rad', 'roll_rad']].notna().all(axis=1)]
    errs, perr = [], []
    for i, r in enumerate(S.itertuples(index=False)):
        _, h, p, rl = FR.photosphere_rotation(r.raw_yaw, r.raw_pitch, r.raw_roll, r.sidecar_lat, r.sidecar_lon); errs.append(max(abs(h - r.heading_rad), abs(p - r.pitch_rad), abs(rl - r.roll_rad)))
        if i < 200: h0, p0, r0 = G.convert_pano_orientation(r.sidecar_lat, r.sidecar_lon, r.raw_yaw, r.raw_pitch, r.raw_roll); perr.append(max(abs(h - h0), abs(p - p0), abs(rl - r0)))
    errs = np.array(errs)
    return dict(records=int(len(errs)), by_source=S.apple_sidecar_source.value_counts().astype(int).to_dict(), max_abs_rad=float(errs.max()) if len(errs) else None, within_1e5_rad=int((errs <= 1e-5).sum()), reimplementation_vs_pinned_max_abs_rad=float(max(perr)) if perr else None)


# ------------------------------------------------------------------------------------------------------------------------ receipt / reuse
def _receipt(rsha, inputs, outs, root):
    if set(outs) != set(OUTPUTS) or any(Path(p).resolve() != (Path(root) / OUTPUTS[k]).resolve() for k, p in outs.items()): raise RuntimeError('outputs differ from the registered outputs: refused')
    return dict(stage=STAGE, written=MC.now(), recipe_sha256=rsha, code=code_hashes(), inputs=inputs, outputs={k: dict(path=OUTPUTS[k], sha256=sha(p), bytes=Path(p).stat().st_size) for k, p in outs.items()})


def complete(sd, rsha, inputs, log=print):
    p = Path(sd) / f'{STAGE}.json'
    if not p.exists(): return None
    r = MC.load_json(p).get('receipt') or {}
    if r.get('recipe_sha256') != rsha: raise RuntimeError('completed under another recipe: refused')
    if r.get('inputs') != inputs: raise RuntimeError('completed from other input identities: refused')
    if r.get('code') != code_hashes(): raise RuntimeError('completed under another code identity: refused')
    if set(r.get('outputs', {})) != set(OUTPUTS) or any(e.get('path') != OUTPUTS[k] for k, e in r['outputs'].items()): raise RuntimeError('receipt outputs differ from the registered outputs: refused')
    for k, e in r['outputs'].items():
        q = Path(sd) / e['path']
        if not q.exists() or sha(q) != e['sha256']: raise RuntimeError(f'output {k} is missing or differs from its receipt: refused')
    log(f'{STAGE}: complete (authenticated reuse)'); return MC.load_json(p)


# ------------------------------------------------------------------------------------------------------------------------ stage
def run(recipe, rsha, out, log=print):
    out = Path(out); sd = out / STAGE; sd.mkdir(parents=True, exist_ok=True); t0 = time.time()
    import_closure(); paths, ident, ctx = authenticate(recipe, log=log); inputs = dict(identities=ident)
    rec = complete(sd, rsha, inputs, log)
    if rec is not None: return rec
    V, T, native = ctx['V'], ctx['T'], ctx['native']
    C = pd.read_parquet(paths['d3_captures']); O = pd.read_parquet(paths['d3_ordered_pairs']); prot = MC.load_json(paths['d3_protocols']); d3r = MC.load_json(paths['d3_recipe'])
    K = accepted_reading_constants(paths['d3_camera_code'])
    log(f'ledger: {len(T)} admitted r4 rows (membership predicate)')
    S = pd.read_parquet(paths['sidecars']); M = pd.read_parquet(paths['manifest_rows']); A = pd.read_parquet(paths['m3_intake_apple']); Qd2 = pd.read_parquet(paths['d2_query_states'])
    adm = pd.read_parquet(paths['d2_admitted_population'], columns=['observation_id']).observation_id
    later = later_index(S, M, A, Qd2, pd.read_parquet(paths['discovery']), set(adm))
    cen = pd.read_parquet(paths['census'])
    if cen.id.duplicated().any(): raise RuntimeError('census holds duplicate ids: refused')
    census = {str(r.id): dict(creator_id=int(r.creator_id) if pd.notna(r.creator_id) else None, organization_id=int(r.organization_id) if pd.notna(r.organization_id) else None, sequence_id=r.sequence_id if present(r.sequence_id) else None, captured_at=int(r.captured_at),
                              compass_angle=float(r.compass_angle) if pd.notna(r.compass_angle) else None) for r in cen.itertuples(index=False)}
    R = build_records(V, T, native, later, census)
    AO = pd.read_parquet(paths['d3_anchor_observations']); akeys = set(zip(AO.pano.astype(str), AO.face.astype(int)))
    dkeys = {k: set(zip(X.pano.astype(str), X.face.astype(int))) for k, X in (('d2_development', pd.read_parquet(paths['d2_azimuth_observations'])), ('d2_holdout', pd.read_parquet(paths['d2_holdout_azimuth_observations'])))}
    def _direct(r):
        if r.provider != 'apple' or not _fin(r.face): return None
        if str(r.capture).startswith('later:'): src = [k for k, ks in dkeys.items() if (str(r.provider_id), int(r.face)) in ks]; return '+'.join(src) if src else 'none'
        return 'd3_anchor_test' if (str(r.capture), int(r.face)) in akeys else 'none'
    R['direct_azimuth_evidence'] = [_direct(r) for r in R.itertuples(index=False)]   # M6-C1 precision: retained direct azimuth observation of this capture-face
    log(f'records: {len(R)} ({int(R.in_d3_views.sum())} d3 views + {int((~R.in_d3_views).sum())} camera-population crops outside them; camera population {int(R.in_camera_population.sum())}, extraction {int(R.in_extraction_population.sum())})')
    RT = pd.read_parquet(paths['m3_returned']); sfm = {}
    for i, v in zip(RT.provider_id.astype(str), RT['values']):
        x = json.loads(v)
        if x.get('computed_rotation') is not None: sfm[i] = dict(rotation=x['computed_rotation'], camera_type=x.get('camera_type'), exif_orientation=x.get('exif_orientation'))
    cam = MC.load_json(paths['d2_camera_json']); reading = cam['convention']['resolved_reading']; sname, oname = reading.split(' | '); sign = K['SIGNS'][sname]
    side = MC.load_json(paths['m4_side']); tmpl = {int(o): math.degrees(e['nominal_yaw']) for o, e in side['per_camera_order'].items() if 'nominal_yaw' in e}
    offsets = FR.heading_offsets(tmpl)
    if offsets != K['OFFSETS'][oname]: raise RuntimeError('face offsets derived from the recovered template differ from the accepted reading: refused')
    qrec = MC.load_json(paths['d3_qualify']); anc = qrec['anchor_convention']; anchor_faces = anc['readings'][reading]['per_face_supported']
    if not anc.get('same_reading_as_later'): raise RuntimeError('the d3 anchor test resolved another reading than the later captures: refused')
    CAP = capabilities(R, cam['convention']['holdout'], census, sfm, anchor_faces)
    yaw, rot, why = query_records(R, census, sfm)
    principal = set().union(*[set(prot[p][k]) for p in ('represented', 'excluded_settings') for k in ('principal_fit', 'principal_eval')])
    PQ = pair_queries(O, yaw, rot, why, sign, offsets, principal)
    # conventions and checks
    G = pinned_geo(paths['pinned_geo'])
    def _cmp(col):
        if col not in R: return dict(rows=0)
        m = R[R[col].notna() & R.heading_rad.notna() & (R.resolve == 'metadata')]; d = np.abs(FR.wrap(np.degrees(m[col].astype(float) - m.heading_rad.astype(float))))
        return dict(rows=int(len(m)), max_abs_deg=float(d.max()) if len(m) else None, within_1e_4_deg=int((d <= 1e-4).sum()))
    la = A[A.query_state == 'qualified_yaw'][['observation_id', 'azimuth_cw_deg']].merge(R[['observation_id', 'heading_rad', 'face']], on='observation_id')
    az_diff = float(np.abs(FR.wrap([FR.apple_azimuth(h, f, sign, offsets) - z for h, f, z in zip(la.heading_rad, la.face, la.azimuth_cw_deg)])).max()) if len(la) else None
    H2 = K['OFFSETS']['H2_r4_face_times_90']; d3a = R[(R.provider == 'apple') & R.in_d3_views & R.d3_heading_rad.notna() & R.heading_rad.notna() & R.face.notna()]
    r4h = d3a[d3a.d3_heading_source == 'apple_pano_orientation_plus_face']; r4d = np.abs(FR.wrap(np.degrees(r4h.d3_heading_rad.astype(float)) - np.degrees(r4h.heading_rad.astype(float)) - r4h.face.astype(int).map(H2).astype(float)))
    lvh = d3a[d3a.d3_heading_source.astype(str).str.contains('verified_yaw')]; lvd = np.abs(FR.wrap([math.degrees(x) - FR.apple_azimuth(h, f, sign, offsets) for x, h, f in zip(lvh.d3_heading_rad, lvh.heading_rad, lvh.face)]))
    donor_cons = R[(R.provider == 'apple') & R.in_d3_views & (R.resolve == 'metadata_nearest') & (R.d3_heading_source != 'none')]
    mly = R[R.provider == 'mapillary'].get('mly_metadata_vs_census_disagreements', pd.Series(dtype=object)).dropna()
    conv = dict(schema='m5-frame-conventions-v1', adapter=FR.VERSION, conventions=FR.__doc__, accepted_reading=reading, sign=sign, offsets_from_template=offsets, offsets_accepted=K['OFFSETS'][oname], accepted_constants_source=dict(path=str(paths['d3_camera_code']), sha256=ident['d3_camera_code'], parsed='ast literal, never imported'),
                template_yaw_deg=tmpl,
                checks=dict(orientation_reproduction=orientation_checks(R, G), azimuth_parity_with_accepted_d2=dict(rows=int(len(la)), max_abs_deg=az_diff), d3_consumed_heading_vs_source=dict(
                                r4_views_h2=dict(rows=int(len(r4h)), max_abs_deg=float(r4d.max()) if len(r4h) else None, statement='accepted r4 view heading = sidecar heading + H2 (face x 90) offset in the heading frame; the d2-resolved H1 differs by 180 deg on faces 0 / 2, and the d3 anchor test on 2021 r4 anchors contradicts H2 there',
                                                 anchor_test=dict(endpoint_observations=anc['readings'][reading]['pairs'], matches=int(len(AO) // 2), captures=int(AO.pano.nunique()), capture_face_keys=len(akeys),
                                                                  note='the record field `pairs` counts endpoint azimuth observations (two per same-face match), not independent pairs',
                                                                  qualified_yaw_anchor_views=int(((R.d3_query_state == 'qualified_yaw') & ~R.capture.astype(str).str.startswith('later:')).sum()), qualified_yaw_anchor_views_with_direct_observation=int(((R.d3_query_state == 'qualified_yaw') & (R.direct_azimuth_evidence == 'd3_anchor_test')).sum()),
                                                                  qualified_yaw_anchor_views_by_cohort_rule_only=int(((R.d3_query_state == 'qualified_yaw') & ~R.capture.astype(str).str.startswith('later:') & (R.direct_azimuth_evidence != 'd3_anchor_test')).sum()),
                                                                  per_face_supported=anchor_faces, h2_per_face_supported=anc['readings'].get(reading.split(' | ')[0] + ' | H2_r4_face_times_90', {}).get('per_face_supported'), h2_median_abs_deg=anc['readings'].get(reading.split(' | ')[0] + ' | H2_r4_face_times_90', {}).get('median_abs_deg'))),
                                later_verified_yaw_views=dict(rows=int(len(lvh)), max_abs_deg=float(lvd.max()) if len(lvh) else None, statement='accepted later view heading = radians of the clockwise azimuth under the d2 reading'),
                                donor_heading_consumed=dict(views=int(len(donor_cons)), by_source=donor_cons.apple_sidecar_source.value_counts().astype(int).to_dict(), statement='accepted d3 view heading taken from the donor capture (resolve metadata_nearest): not this capture pose')),
                            discovery_compass_vs_sidecar_heading=_cmp('discovery_compass_rad'), manifest_heading_vs_sidecar_heading=_cmp('source_capture_heading_rad'),
                            mapillary_archive_metadata_vs_census=dict(rows=int(len(mly)), disagreeing=int((mly != '').sum()), fields=pd.Series([f for s in mly for f in s.split(',') if f], dtype=object).value_counts().astype(int).to_dict()),
                            principal_point=dict(reference_crop_index=259, continuous=259.5, accepted_d2_assumed_continuous=259.0, difference_px=0.5, statement='reported, not changed')),
                unsupported=FR.UNSUPPORTED, units=dict(heading_pitch_roll='radians', raw_orientation='Apple integer codes (x 2 pi / 16383)', fov='degrees', azimuth='degrees clockwise from north', compass_angle='degrees clockwise from north', computed_rotation='angle-axis radians, world-to-camera', captured_at_ms='Unix milliseconds UTC'))
    # dependence
    T3 = pd.read_parquet(paths['m3_intake_sequences']); L3 = pd.read_parquet(paths['m3_intake_lens'])
    seq = IN.sequence_links(T3, L3); rl = JN.refresh_links(T3, RT); seq = pd.concat([seq, rl], ignore_index=True).drop_duplicates(['capture', 'key'])
    fo = {r.observation_id: r.flickr_owner_id for r in R[R.provider == 'flickr'].itertuples(index=False) if present(r.flickr_owner_id)}
    ca = {r.observation_id: r.commons_attribution_label for r in R[R.provider == 'commons'].itertuples(index=False) if present(r.commons_attribution_label)}
    contrib = DP.contributor_links(V, cen, fo, ca); contrib_m = contrib[contrib.key.str.startswith('mapillary_')]
    B3 = pd.read_parquet(paths['m3_closure']); base = B3.set_index('capture').quarantined
    Q0, _, _ = CL.protect(IN.closure_table(C, seq), JN.LINK_COLS)   # reproduction of the accepted m3 closure from the same links (no contributor links)
    m0 = Q0[['capture', 'component', 'quarantined']].merge(B3[['capture', 'component', 'quarantined']], on='capture', suffixes=('', '_m3'))
    m0['p'] = m0.groupby('component').capture.transform('min'); m0['p3'] = m0.groupby('component_m3').capture.transform('min')   # partitions compared by each component's minimum capture
    Qm, Km, mrec = DP.closure(C, seq, contrib_m)   # the reviewer's oracle scope: Mapillary creator / organization links only
    Qc, Kc, crec = DP.closure(C, seq, contrib); Qc = Qc.rename(columns=dict(quarantined_by_sequence_links='quarantined_by_contributor_links', quarantined_without_sequence_links='quarantined_without_contributor_links'))
    day = pd.DataFrame(dict(capture=C.capture, key='provider_day:' + C.campaign_key.astype(str)))[C.provider.isin(['apple', 'google']).values]
    Qs, Ks, srec = DP.closure(C, seq, contrib, extra_links=day)
    Bk = DP.support_blocks(C, contrib)
    D = Bk.merge(Qc[['capture', 'component', 'quarantined', 'quarantined_by_contributor_links', 'contributor_block']], on='capture').merge(Qs[['capture', 'quarantined']].rename(columns=dict(quarantined='quarantined_sensitivity_provider_day')), on='capture')
    D['baseline_m3_quarantined'] = D.capture.map(base).astype(bool); D['quarantined_mapillary_links_only'] = D.capture.map(dict(zip(Qm.capture, Qm.quarantined))).astype(bool)
    D['component_mapillary_links_only'] = D.capture.map(dict(zip(Qm.capture, Qm.component)))
    compc = dict(zip(Qc.capture, Qc.component)); split0 = dict(zip(C.capture, C.split))
    INV = dict(m3_closure_reproduced=bool(len(m0) == len(C) == len(B3) and (m0.quarantined == m0.quarantined_m3).all() and (m0.p == m0.p3).all()),
               all_captures_retained=bool(set(D.capture) == set(C.capture) and len(D) == len(C)), roles_unchanged=bool(all(split0[c] == s for c, s in zip(D.capture, D.split))),
               m3_components_contained=bool(pd.Series([compc[c] for c in B3.capture]).groupby(B3.component.values).nunique().le(1).all()),
               monotone_m3_le_mapillary_le_primary_le_sensitivity=bool((~D.baseline_m3_quarantined | D.quarantined_mapillary_links_only).all() and (~D.quarantined_mapillary_links_only | D.quarantined).all() and (~D.quarantined | D.quarantined_sensitivity_provider_day).all()))
    if not all(INV.values()): raise RuntimeError(f'closure invariants failed: {INV}: refused')
    add = D[D.quarantined & ~D.quarantined_mapillary_links_only]
    cg = pd.read_parquet(paths['candidate_grouping']).astype({'provider_id': str}); vm = V[V.provider == 'mapillary'].astype({'provider_id': str})
    agree = vm.merge(cg[['provider_id', 'recorded_contributor_block']], on='provider_id', how='left'); agree['m5_block'] = agree.source_capture_group.map(dict(zip(D.capture, D.contributor_block)))
    agree_blocks = int(agree.dropna(subset=['recorded_contributor_block']).groupby('recorded_contributor_block').m5_block.nunique().le(1).sum()); n_blocks = int(agree.recorded_contributor_block.nunique())
    mly_unlinked = int(sum(1 for r in R[R.provider == 'mapillary'].itertuples(index=False) if str(r.provider_id) not in census and _fin(getattr(r, 'mly_creator_id', None))))
    mins = d3r['cohorts']['minimums']; unc = d3r['cohorts']['uncertainty_rule']; qstate = dict(zip(PQ.pair_id, PQ.state))
    SUP = dict(primary=DP.protocol_support(Qc, Bk, O, prot, mins, unc, qstate), mapillary_links_only=DP.protocol_support(Qm, Bk, O, prot, mins, unc, qstate), sensitivity_provider_day_links=DP.protocol_support(Qs, Bk, O, prot, mins, unc, qstate),
               closure=dict(m3_baseline=dict(components=int(B3.component.nunique()), quarantined_captures=int(B3.quarantined.sum())),
                            mapillary_links_only=dict(components=mrec['components'], quarantined_components=mrec['quarantined_components'], quarantined_captures=mrec['quarantined_captures'], largest_component=mrec['largest_component'], scope='reviewer oracle scope (Mapillary creator / organization links)'),
                            primary=dict(components=crec['components'], quarantined_components=crec['quarantined_components'], quarantined_captures=crec['quarantined_captures'], largest_component=crec['largest_component'], newly_by_contributor_links=crec['quarantined_by_sequence_links'],
                                         changed_vs_m3=int((D.quarantined != D.baseline_m3_quarantined).sum()),
                                         additional_vs_mapillary_only=dict(captures=int(len(add)), by_provider=add.provider.value_counts().astype(int).to_dict(), components=int(add.component.nunique()),
                                                                           link_sources_in_those_components=sorted({k.split(':')[0] for k in contrib.key[contrib.capture.isin(set(Qc.capture[Qc.component.isin(set(add.component))]))] if not k.startswith('mapillary_')})),
                                         links=contrib.key.str.split(':').str[0].value_counts().astype(int).to_dict(), distinct_keys=contrib.drop_duplicates('key').key.str.split(':').str[0].value_counts().astype(int).to_dict(),
                                         scope='all recorded links: Mapillary creator / organization, Flickr owner account id, Commons attribution label (attribution grouping, not account identity)'),
                            sensitivity_provider_day_links=dict(quarantined_components=srec['quarantined_components'], quarantined_captures=srec['quarantined_captures'])),
               contributor_blocks=dict(captures_with_recorded_contributor=int(Bk.contributor_recorded.sum()), blocks=int(D[D.contributor_recorded].contributor_block.nunique()), by_provider=D[D.contributor_recorded].groupby('provider').contributor_block.nunique().astype(int).to_dict(),
                                       mapillary_reviewer_blocks=n_blocks, mapillary_reviewer_blocks_in_one_m5_block=agree_blocks, cross_role_blocks=int(D[D.contributor_recorded].groupby('contributor_block').split.nunique().gt(1).sum()),
                                       mapillary_views_with_archive_creator_but_no_census_row=mly_unlinked),
               invariants=INV, minimums=mins, uncertainty_rule=unc, statement='conservative dependence blocks; none is a verified or independent campaign; metadata support, role compatibility and query availability are not experiment admission')
    # remaining items, preflight
    gb = CAP.groupby(['capability', 'evidence_class']); capn = gb[['available', 'derived', 'consumed_accepted', 'consumed_m5', 'independently_validated', 'validation_failed']].sum().astype(int); capn.insert(0, 'records', gb.size().astype(int)); capn = capn.reset_index()
    pqn = PQ.state.value_counts().astype(int).to_dict(); ppq = PQ[PQ.principal].state.value_counts().astype(int).to_dict()
    nat_rec = R.apple_sidecar_source == 'native_archive_sidecar'
    native_unconsumed = int((nat_rec & (R.resolve == 'metadata') & (R.d3_heading_source == 'none')).sum())
    donor_own = int(((R.resolve == 'metadata_nearest') & R.get('source_capture_heading_rad', pd.Series(np.nan, index=R.index)).notna()).sum())
    REM = dict(schema='m5-remaining-items-v1', items=[
        dict(id='recorded_source_integration', category='local_integration', state='closed', detail=f'{len(R)} records joined to their sidecar / reference-camera / staging-manifest / discovery / census sources with paths, members and digests; {len(native)} native Apple sidecar members re-hashed against the authenticated index (exact coverage of {len(ctx["nat"])} admitted native samples); {int(R.in_camera_population.sum())} camera-population crops with their d2 observation ids ({int(R.in_extraction_population.sum())} in the extraction population, unchanged)'),
        dict(id='recovered_headings_not_yet_consumed', category='local_integration', state='open (needs a new accepted consumer recipe)', detail=f'{native_unconsumed} native r4 Apple crops carry an own recorded heading the accepted r4 views do not consume; {donor_own} donor crops carry an own source-capture heading the accepted d3 qualification (resolve == metadata) does not admit'),
        dict(id='relative_yaw_adapter', category='local_integration', state='closed', detail=f'{FR.VERSION}: {pqn}; principal pairs {ppq}'),
        dict(id='accepted_consumer_donor_headings', category='local_integration', state='open (accepted artifacts unchanged; needs a new accepted consumer recipe)', detail=f'{len(donor_cons)} d3 Apple views carry the DONOR capture heading as their view heading; relative-query-v1 refuses donor-only endpoints, so the {ppq.get("unsupported", 0)} unsupported principal pairs include these'),
        dict(id='apple_2021_face_template', category='empirical_validation', state='partly validated (relative yaw)', detail='the face template (H1 offsets) was recovered from 1,080 later panoramas; on 2021 r4 anchors the d3 anchor test (INSPECTED cohort: 572 endpoint azimuth observations from 286 same-face matches, 215 captures, 298 capture-face keys) supports the same west-positive H1 reading for back / front and rejects H2 there (the accepted r4 consumer applied H2); left / right unsupported; the 228 accepted qualified_yaw anchor views keep their accepted yaw-only state (186 with a direct retained match observation, 42 by the accepted cohort / face rule); r4 views outside the inspected cohort carry face-rule support only and are not individually inspected (M6-C1 corrects the m5 statement that r4 captures were untested)'),
        dict(id='apple_full_rotation', category='source_semantics_uncertainty', state='open', detail=FR.UNSUPPORTED['apple_full_rotation']),
        dict(id='mapillary_pano_rotation', category='source_semantics_uncertainty', state='open', detail=FR.UNSUPPORTED['mapillary_pano_rotation']),
        dict(id='mapillary_nondefault_exif_rotation', category='source_semantics_uncertainty', state='open', detail='provider SfM endpoints with EXIF orientation other than 1 (or unknown) are refused: the provider-axis to stored / cropped frame transform is not derived'),
        dict(id='absolute_bearing', category='empirical_validation', state='open', detail='no independent absolute-bearing reference: the d2 face-convention support is a relative statement and does not validate absolute bearing (M5-P4)'),
        dict(id='heading_sign_and_face_offsets', category='empirical_validation', state='partly validated (relative yaw)', detail='west-positive reading and H1 offsets (equal to the recovered template) supported on the INSPECTED d2 holdout (later) and the INSPECTED d3 anchor test (2021 r4 anchors) for back / front only; left / right failed in both'),
        dict(id='tilt_gravity', category='empirical_validation', state='failed (binding)', detail='later-capture tilt map failed (development 78.927 % within 3 deg vs 80 %; holdout 40 usable faces vs 100); thresholds unchanged'),
        dict(id='fresh_camera_validation', category='empirical_validation', state='open', detail='the later-capture selector is exhausted (its holdout is INSPECTED and cannot be reused as fresh); native 2021 source-convention validation candidates are being audited separately by the reviewer (reviews/m5/validation_scope): m5 claims no global exhaustion of cached validation, does no pixel work and certifies no later-camera transfer'),
        dict(id='provider_sfm_rotations', category='empirical_validation', state='open (diagnostic only)', detail='Mapillary SfM rotations derived only for perspective, default-EXIF-orientation centre crops; diagnostic provider estimates, never admitted recorded queries'),
        dict(id='provider_lens_estimates', category='empirical_validation', state='open', detail='Mapillary lens / FOV parameters are provider SfM estimates (reference-camera fov_src 2 or archive lens_status estimated); retained and classified, never verified calibration'),
        dict(id='protocol_support', category='support_shortfall', state='open', detail={p: dict(gates=SUP['primary'][p]['gates'], role_compatible=SUP['primary'][p]['role_compatible'], queries_supported=SUP['primary'][p]['queries_supported']) for p in SUP['primary']}),
        dict(id='google_absolute_bearing', category='actual_missing_source_data', state='open', detail=FR.UNSUPPORTED['google_absolute_bearing']),
        dict(id='apple_trip_and_contributor_identity', category='actual_missing_source_data', state='open', detail="no Apple / Google trip, sequence or contributor key exists in any local source (Apple discovery 'creator' is the hardcoded provider name); provider-level grouping only"),
        dict(id='genuine_campaign_independence', category='actual_missing_source_data', state='open', detail='recorded contributor / sequence / date blocks are dependence groupings, not verified independent campaigns'),
        dict(id='sequence_membership_outside_population', category='actual_missing_source_data', state='open', detail='membership of recorded sequences outside the admitted population stays unknown (no sealed reads)')])
    PF = dict(recipe_sha256=rsha, records=int(len(R)), d3_views=int(R.in_d3_views.sum()), camera_population=int(R.in_camera_population.sum()), extraction_population=int(R.in_extraction_population.sum()), camera_population_outside_views=int((~R.in_d3_views).sum()),
              capability_counts=capn.to_dict('records'), relative_query_states=pqn, principal_relative_query_states=ppq, closure=SUP['closure'], closure_invariants=INV, support_gates={p: SUP['primary'][p]['gates'] for p in SUP['primary']},
              protocol_status={p: dict(metadata_support_sufficient=SUP['primary'][p]['metadata_support_sufficient'], role_compatible=SUP['primary'][p]['role_compatible'], queries_supported=SUP['primary'][p]['queries_supported'], experiment_admission=SUP['primary'][p]['experiment_admission']) for p in SUP['primary']},
              qualifications=dict(full_query_capability=d3r['camera']['capabilities']['full_query'], unchanged=True, tilt_map_supported=False, holdout='INSPECTED', absolute_bearing_independently_validated=False),
              camera_ready=False, verified_campaigns=0, protected_cohort_ready=False, experiment_ready=False, experiment_authorized=False)
    outs = {k: sd / v for k, v in OUTPUTS.items()}
    MC.save_parquet(R, outs['records']); MC.save_parquet(CAP, outs['capabilities']); MC.save_json(outs['conventions'], conv); MC.save_parquet(PQ, outs['queries']); MC.save_parquet(D, outs['dependence']); MC.save_parquet(Qc, outs['closure'])
    MC.save_json(outs['support'], SUP); MC.save_json(outs['remaining'], REM); MC.save_json(outs['preflight'], PF)
    rec = dict(stage=STAGE, written=MC.now(), recipe_sha256=rsha, records=PF['records'], camera_population=PF['camera_population'], relative_query_states=pqn, principal_relative_query_states=ppq, closure=SUP['closure'], closure_invariants=INV, support_gates=PF['support_gates'],
               protocol_status=PF['protocol_status'], conventions_checks=conv['checks'], native_sidecars_verified=len(native), seconds=round(time.time() - t0, 1))
    rec['import_closure'] = import_closure(); rec['receipt'] = _receipt(rsha, inputs, outs, sd); MC.save_json(sd / f'{STAGE}.json', rec)
    log(json.dumps({k: rec[k] for k in ('records', 'camera_population', 'relative_query_states', 'principal_relative_query_states', 'closure_invariants')}, default=str)); return rec
