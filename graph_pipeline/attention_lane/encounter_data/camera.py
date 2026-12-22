"""Step 2: verify the recorded Apple camera queries and the corrected-crop geometry (handoff section 2; recipe amendment d1a). CPU only; reads the
cached later crops and the frozen inventory; writes under <out>/camera/.

Readings under test (recipe `camera.hypotheses`): heading in radians, north zero, WEST positive (counter-clockwise from north; pinned streetlevel
panorama.heading docstring), face azimuths back / front / left / right for face0_face2.img1 / .img2 / face1_face3.img1 / .img2 (the gravity pilot's
APPLE_FACE) against the r4 label 'heading + face_index * 90' (a 180 degree swap of faces 0 and 2) and against the opposite handedness.

  TA absolute azimuth (ORDER-FREE, the decisive test): for two matched crops of panoramas A and B at recorded positions, the essential matrix with
     the crop intrinsics gives the direction of camera B in camera A axes c = -R^T t (x right, y down, z forward); the world bearing of that
     direction is the position difference phi_AB (clockwise from north), so the absolute clockwise azimuth of crop A is az_A = phi_AB - atan2(c_x, c_z)
     (and az_B from -R c with phi_BA). No heading, time order, build id or track enters; the recorded heading readings are then compared with az.
  TB handedness: same-face pairs whose recorded headings differ by >= 5 deg: the essential-matrix yaw vs -dheading and +dheading (order-free).
  TC ordered motion (SUPPLEMENTARY, conditional): along spatially continuous tracks in recorded capture-time order the face looking along the motion
     sees c_z > 0 (c is the DISPLACEMENT -R^T t; recoverPose's returned t_z is negative for forward motion with R = I). Build id is a publication
     revision and no sequence ids are recorded, so the capture-time order is an assumption stated with the result; it corroborates TA only.
  TD track bearing (SUPPLEMENTARY, conditional on the same assumption): the capture-time displacement bearing vs the heading readings.
  TE tilt: vertical-line vanishing direction (gravity_inventory.vvp_up settings) on later faces vs the recorded rig pitch / roll through
     corpus_pass.APPLE_RIG_MAP (the signed map validated on 2021 faces); zero reprojection tilt is relative to the RIG.
  TF geometry: 518 x 518 crops (inventory), achieved fov per image from the sidecar, principal point at the pixel centre (continuous coordinates,
     pixel i spans [i, i+1), centre W/2 = 259.0), pinhole f = (W/2) / tan(fov/2); a synthetic pinhole known-answer check of the pipeline's sign
     conventions (forward / backward / sideways / rotated / reversed order) runs first.
Cohorts: the inventory's component-frozen calibration / validation cohorts (whole setting / capture / duplicate components, both endpoints of a pair on
one side; pairs crossing cohorts are dropped). Readings are resolved on calibration and reported on validation per capture day. Per-record query
states are written for every later crop; `metadata_unverified` stays unverified when validation does not support the reading; tilt is reported,
never replaced by zero; resolve = metadata_nearest (donor metadata) is never a measured pose."""
import hashlib, json, math, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from .common import REPO, CROPS_ROOT, CROP, sha_file, save_json, save_parquet, save_npz, load_json, now, stage_receipt, stage_complete, upstream, authenticate_upstream, CODE

FACE_NAME = {0: 'back', 2: 'front', 1: 'left', 3: 'right'}
OFFSETS = dict(H1_back_front_left_right={0: 180.0, 2: 0.0, 1: 90.0, 3: -90.0}, H2_r4_face_times_90={0: 0.0, 1: 90.0, 2: 180.0, 3: 270.0})   # offsets in the HEADING (counter-clockwise) frame: clockwise azimuth = s * (heading_deg + offset)
SIGNS = {'west_positive (cw azimuth = -heading)': -1.0, 'east_positive (cw azimuth = +heading)': 1.0}
RIG_MAP = {'front': np.array(((1, 0), (0, -1))), 'back': np.array(((-1, 0), (0, 1))), 'left': np.array(((0, -1), (-1, 0))), 'right': np.array(((0, 1), (1, 0)))}   # corpus_pass.APPLE_RIG_MAP (copied; identity-checked by the test battery)
SIFT_N = 1000; RATIO = 0.75; RANSAC_PX = 1.5; CONF = 0.999


def query_source(cfg, state):
    """Capability-specific provenance label of a query state (recipe camera.query_sources): qualified_level / qualified_tilted / qualified_yaw carry DISTINCT labels; everything else the unverified label."""
    m = cfg.get('query_sources') or {}; return m.get(state, m.get('other', 'apple_pano_orientation_plus_face'))


def wrap_deg(a): return (np.asarray(a, float) + 180.0) % 360.0 - 180.0
def intrinsics(fov_deg, w=CROP): f = (w / 2.0) / math.tan(math.radians(fov_deg) / 2.0); return np.array([[f, 0, w / 2.0], [0, f, w / 2.0], [0, 0, 1.0]])
def yaw_of(R): return -math.degrees(math.atan2(R[0, 2], R[2, 2]))   # CLOCKWISE turn of camera b relative to camera a (x_b = R x_a): R = rot_y(+theta) turns the camera counter-clockwise (a point ahead moves to +x), so the clockwise yaw is -atan2(R02, R22); positive = bearing increase
def rot_y(deg): c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg)); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])   # coordinate rotation about the down axis; as x_b = R x_a it is a COUNTER-clockwise camera turn by deg
def rot_cw(deg): return rot_y(-deg)   # x_b = rot_cw(theta) x_a: camera b turned CLOCKWISE by theta (bearing + theta)
def az_of(c): return math.degrees(math.atan2(c[0], c[2]))   # clockwise angle of a camera-axes direction from the optical axis


# ------------------------------------------------------------------------------------------------------------------------ features and matching
def read_crop(path, offset, size):
    with open(path, 'rb') as f: f.seek(int(offset)); return f.read(int(size))


PRODUCER = REPO / 'scripts/encounter_data/feature_produce.py'; PINNED_PYTHON = '/media/jubooz/DISK_2/conda_envs/attention_pass/bin/python'; SHARD = 800
FEATURE_CODE = {'scripts/encounter_data/feature_produce.py': PRODUCER, 'scripts/cloud/biel/pixels.py': REPO / 'scripts/cloud/biel/pixels.py', 'gravity_inventory.py': REPO / 'graph_pipeline/outputs_v2_vitl/attention_lane/pilots/gravity/gravity_inventory.py'}   # the producer AND every processing module it imports (canonical decoder, tilt estimator)


IDENTITY_FIELDS = ('archive_path', 'offset_data', 'size', 'expected_pixel_sha256', 'fov_deg', 'face_name', 'pitch', 'roll')


def item_identity(it):
    """Digest of the exact admitted input of one feature record: member location and bytes identity (archive, offset, size, expected pixel digest) and the
    camera / rig metadata the estimates depend on (FOV, face, pitch, roll)."""
    return hashlib.sha256(json.dumps({k: (float(it[k]) if isinstance(it[k], (int, float, np.floating, np.integer)) and k not in ('offset_data', 'size') else (int(it[k]) if k in ('offset_data', 'size') else str(it[k]))) for k in IDENTITY_FIELDS}, sort_keys=True).encode()).hexdigest()


def producer_runtime():
    """Identity of the bound decoder / feature runtime (queried, never assumed)."""
    import subprocess
    try: out = subprocess.run([PINNED_PYTHON, '-c', 'import json, sys, PIL, cv2, numpy; print(json.dumps(dict(python=sys.executable, python_version=sys.version.split()[0], pillow=PIL.__version__, opencv=cv2.__version__, numpy=numpy.__version__)))'], capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired: raise RuntimeError('bound runtime did not answer the identity query within 120 s (liveness failure): refused')
    if out.returncode: raise RuntimeError(f'bound runtime unavailable: {out.stderr[-400:]}')
    return json.loads(out.stdout.strip().splitlines()[-1])


def feature_binding(runtime=None):
    """The FULL feature binding (Codex d1 final review F3): digests of the producer entry script and of every imported processing dependency
    (FEATURE_CODE) plus the queried bound runtime. Producer resume (audit_shards) and every reader (Features) compare this whole record; a change of any
    member makes a cached shard stale (retired on resume, refused on read)."""
    b = dict(schema='encounter-feature-binding-v2', code={k: sha_file(v) for k, v in FEATURE_CODE.items()}, runtime=runtime or producer_runtime()); b['sha256'] = hashlib.sha256(json.dumps(b, sort_keys=True).encode()).hexdigest(); return b


def sidecar_path(npz): return Path(npz).with_suffix('.json')


def read_sidecar(npz):
    sp = sidecar_path(npz)
    if not sp.exists(): return None
    try: return json.loads(sp.read_text())
    except Exception: return None


def _move(f, folder, kind):
    dst = Path(folder) / f'features_{kind}' / time.strftime('%Y%m%dT%H%M%S'); dst.mkdir(parents=True, exist_ok=True); os.replace(f, dst / f.name)
    if sidecar_path(f).exists(): os.replace(sidecar_path(f), dst / sidecar_path(f).name)
    return str(dst / f.name)


def audit_shards(folder, admitted, want, binding, log=print):
    """Classify every cached shard BEFORE any descriptor array is read (repair review d1-repair-20261026T0803Z R2): no binding sidecar -> incomplete
    (quarantined); a key outside the admitted population -> foreign (retired whole); producer or runtime identity differs -> stale (retired: a new
    generation, never silent reuse; recipe d2: the whole feature_binding, i.e. producer, imported decoder / tilt code and runtime); npz digest differs from the sidecar -> corrupt (quarantined); a key whose recorded input identity differs from the
    requested one -> REFUSED (fail closed: the caller must use a new folder). Only shards passing every check contribute reusable keys. Returns
    ({key: shard}, record)."""
    folder = Path(folder); admitted = set(admitted); have = {}; rec = dict(incomplete=[], foreign=[], stale=[], corrupt=[], reusable=[], refused=[])
    for f in sorted(folder.glob('features_*.npz')):
        sc = read_sidecar(f)
        if sc is None or 'keys' not in sc or 'items' not in sc: rec['incomplete'].append(_move(f, folder, 'quarantined')); continue
        ks = list(sc['keys']); changed = [k for k in ks if k in want and sc['items'].get(k) != want[k]]
        if changed: rec['refused'].append(dict(shard=f.name, changed=changed[:5], n=len(changed))); continue   # checked FIRST: a requested key whose recorded input identity differs is never reused, retired or silently reproduced
        foreign = [k for k in ks if k not in admitted]
        if foreign: rec['foreign'].append(dict(shard=_move(f, folder, 'retired'), keys=len(ks), foreign=len(foreign))); continue
        if sc.get('binding') != binding: rec['stale'].append(dict(shard=_move(f, folder, 'retired'), binding_sha256=(sc.get('binding') or {}).get('sha256'), producer_sha256=sc.get('producer_sha256'))); continue
        if sha_file(f) != sc.get('sha256'): rec['corrupt'].append(_move(f, folder, 'quarantined')); continue
        for k in ks: have[k] = f.name
        rec['reusable'].append(f.name)
    if rec['refused']: raise RuntimeError(f'feature cache {folder}: {sum(r["n"] for r in rec["refused"])} records whose recorded input identity differs from the requested one ({rec["refused"][0]["changed"][0][:12]}...): refused; produce into a new folder')
    if rec['incomplete'] or rec['foreign'] or rec['stale'] or rec['corrupt']: log(f'features: audit quarantined {len(rec["incomplete"])} incomplete + {len(rec["corrupt"])} corrupt shards, retired {len(rec["foreign"])} foreign + {len(rec["stale"])} stale shards (no descriptor read); {len(rec["reusable"])} reusable')
    return have, rec


def produce_features(items, folder, workers=4, log=print):
    """Produce SIFT + tilt for the POSITIVELY admitted item list only (dicts: key, archive_path, offset_data, size, expected_pixel_sha256, fov_deg, face_name, pitch, roll) in the bound decoder runtime
    (scripts/encounter_data/feature_produce.py). Every shard is bound by a sidecar (npz digest, producer digest, runtime identity, per-key input identity); cached shards are reused only
    when every binding matches and every key is admitted (audit_shards). Returns ({key: shard name}, production record)."""
    import subprocess, tempfile
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True); admitted = {it['key'] for it in items}; want = {it['key']: item_identity(it) for it in items}
    binding = feature_binding(); runtime = binding['runtime']; producer_sha = binding['code']['scripts/encounter_data/feature_produce.py']; have, audit = audit_shards(folder, admitted, want, binding, log)
    todo = [it for it in items if it['key'] not in have]; t0 = time.time(); existing = sorted(int(f.stem.split('_')[1]) for f in folder.glob('features_*.npz')); n0 = (existing[-1] + 1) if existing else 0
    for c0 in range(0, len(todo), SHARD):
        chunk = todo[c0:c0 + SHARD]
        with tempfile.TemporaryDirectory(prefix='feat_', dir=str(folder)) as td:
            pd.DataFrame([dict(it, item_sha=want[it['key']]) for it in chunk]).to_parquet(Path(td) / 'items.parquet', index=False); out = Path(td) / 'shard.npz'
            budget = 120.0 + 3.0 * len(chunk)   # liveness bound (operational note d1-tilt-20261026T0701Z): a producer that does not answer within the budget is killed and the stage refuses, never hangs
            try: pr = subprocess.run([PINNED_PYTHON, str(PRODUCER), '--items', str(Path(td) / 'items.parquet'), '--out', str(out), '--workers', str(workers)], capture_output=True, text=True, timeout=budget)
            except subprocess.TimeoutExpired: raise RuntimeError(f'feature producer exceeded {budget:.0f} s on {len(chunk)} items without answering (liveness failure): refused')
            if pr.returncode: raise RuntimeError(f'feature producer failed: {pr.stderr[-800:]}')
            rt = json.loads([l for l in pr.stdout.splitlines() if l.startswith('{')][-1])['runtime']
            if rt != runtime: raise RuntimeError(f'producer runtime {rt} differs from the queried runtime {runtime}: refused')
            name = f'features_{n0 + c0 // SHARD:03d}.npz'; os.replace(out, folder / name)
            sc = dict(schema='encounter-feature-shard-binding-v2', shard=name, sha256=sha_file(folder / name), binding=binding, producer_sha256=producer_sha, runtime=runtime, keys=[it['key'] for it in chunk], items={it['key']: want[it['key']] for it in chunk}, written=now())
            tmp = sidecar_path(folder / name).with_suffix('.json.tmp'); tmp.write_text(json.dumps(sc)); os.replace(tmp, sidecar_path(folder / name))
        for it in chunk: have[it['key']] = name
        log(f'features: {min(c0 + SHARD, len(todo))}/{len(todo)} admitted crops produced in the bound runtime, {time.time() - t0:.0f} s')
    if feature_binding(runtime) != binding: raise RuntimeError('feature binding changed while producing (code or runtime edited mid-run): refused')
    return have, dict(audit={k: (v if k in ('refused',) else (len(v) if isinstance(v, list) else v)) for k, v in audit.items()}, produced=len(todo), reused=len(items) - len(todo), runtime=runtime, producer_sha256=producer_sha, binding=binding)


class Features:
    """Reader over BOUND feature shards for a POSITIVELY admitted key set only: entries outside `keys` are never loaded; a shard without a binding sidecar, with a
    digest differing from its sidecar, or holding a key outside the admitted set refuses; with `identities` ({key: item_identity}) a loaded key whose recorded
    input identity differs refuses. Entry = (keypoints, descriptors, sizes, verified). Recipe d2 (Codex d1 final review F3): `binding` (feature_binding)
    and `identities` are REQUIRED; a shard whose recorded binding differs (stale producer, decoder / tilt dependency or runtime) refuses, so a direct
    reader can never certify mixed provenance as pixel-verified."""
    def __init__(self, folder, keys, admitted=None, identities=None, binding=None, store=None):
        if keys is None: raise ValueError('Features requires the admitted key set')
        if binding is None or identities is None: raise ValueError('Features requires the expected feature binding and the per-key input identities')
        if store is not None and store.get('binding') != binding: raise RuntimeError('the certified feature store names another feature binding: refused')   # store = the producing stage's receipt-bound features_manifest.json
        keys = set(keys); admitted = keys if admitted is None else set(admitted); self.F = {}; self.tilt = {}; self.shards = {}
        if not keys <= admitted: raise ValueError(f'{len(keys - admitted)} requested records are outside the admitted population: refused')
        for f in sorted(Path(folder).glob('features_*.npz')):
            sc = read_sidecar(f)
            if sc is None: raise RuntimeError(f'feature shard {f.name} has no binding sidecar: refused (incomplete production)')
            ent = (store or {}).get('shards', {}).get(f.name) if store is not None else None
            if store is not None and (ent is None or sha_file(sidecar_path(f)) != ent['sidecar']): raise RuntimeError(f'feature shard {f.name} is not the one the producing stage certified (absent from its store manifest or sidecar differs): refused')
            ks = [str(k) for k in sc['keys']]; foreign = [k for k in ks if k not in admitted]
            if foreign: raise RuntimeError(f'feature shard {f.name} holds {len(foreign)} records outside the admitted population: refused (retire it)')
            if not any(k in keys for k in ks): continue
            if sc.get('binding') != binding: raise RuntimeError(f'feature shard {f.name} was produced under another feature binding (producer / decoder / tilt code / runtime): refused (stale)')
            h = sha_file(f)
            if h != sc.get('sha256') or (store is not None and h != ent['npz']): raise RuntimeError(f'feature shard {f.name} differs from its binding digest: refused (corrupt output)')
            bad = [k for k in ks if k in keys and sc['items'].get(k) != identities.get(k)]
            if bad: raise RuntimeError(f'feature shard {f.name}: {len(bad)} records whose recorded input identity differs from the requested one: refused')
            with np.load(f, allow_pickle=False) as z:
                zk = [str(k) for k in z['keys']]
                if zk != ks: raise RuntimeError(f'feature shard {f.name}: key array differs from its sidecar: refused')
                off, kp, d, sz, ok = z['offsets'], z['kp'], z['desc'], z['size'], z['ok']; has_tilt = 'tilt_ok' in z.files
                for j, k in enumerate(ks):
                    if k not in keys: continue
                    self.F[k] = (kp[off[j]:off[j + 1]], d[off[j]:off[j + 1]], sz[off[j]:off[j + 1]], bool(ok[j])); self.shards[k] = f.name
                    if has_tilt: self.tilt[k] = dict(est_ok=bool(z['tilt_ok'][j]), est_pitch=float(z['est_pitch'][j]), est_roll=float(z['est_roll'][j]), n_inl=int(z['n_inl'][j]), sd_pitch=float(z['sd_pitch'][j]), sd_roll=float(z['sd_roll'][j]), rec_pitch=float(z['rec_pitch'][j]), rec_roll=float(z['rec_roll'][j]), why=str(z['tilt_why'][j]))
    def __contains__(self, k): return k in self.F
    def __getitem__(self, k): return self.F[k]


def admitted_population(R, P, cfg):
    """The POSITIVELY admitted camera population (Codex d1-boundary F1), computed from metadata only: the extraction population's calibration + validation
    panoramas and the gated holdout (holdout_cohort: every component member own-block allowlisted with role admissible / no_candidate). Returns
    (V = admitted verified finite-FOV crops with camera_cohort, HOLD, hrec, denied = verified crops outside the admitted panoramas)."""
    E = P[P.extraction_population & P.camera_cohort.isin(['calibration', 'validation'])]
    HOLD, hrec = holdout_cohort(P, cfg['cohorts']['r_set_m']) if 'holdout' in cfg else (pd.DataFrame(columns=['pano_id']), dict(available=False)); admitted_panos = set(E.pano_id) | set(HOLD.pano_id)
    V = R[R.verified & np.isfinite(R.fov_deg) & R.pano_id.isin(admitted_panos)].copy(); V['camera_cohort'] = np.where(V.pano_id.isin(set(HOLD.pano_id)), 'holdout', V.camera_cohort)
    bad = V[~V.own_block_allowlisted | ~V.role.isin(['admissible', 'no_candidate'])]
    if len(bad): raise RuntimeError(f'{len(bad)} admitted crops are not own-block allowlisted with an admissible / no_candidate role: refused')
    denied = R[R.verified & ~R.pano_id.isin(admitted_panos)]; return V, HOLD, hrec, denied


def feature_items(records, expected_col='pixel_sha256', path_col='archive_path', offset_col='offset_data', size_col='size'):
    """Producer items from an admitted record frame (later records or anchor views)."""
    return [dict(key=r.observation_id, archive_path=str(getattr(r, path_col)), offset_data=int(getattr(r, offset_col)), size=int(getattr(r, size_col)), expected_pixel_sha256=str(getattr(r, expected_col)), fov_deg=float(r.fov_deg) if np.isfinite(r.fov_deg) else np.nan, face_name=FACE_NAME.get(int(r.face), ''), pitch=float(r.pitch) if np.isfinite(r.pitch) else np.nan, roll=float(r.roll) if np.isfinite(r.roll) else np.nan) for r in records.itertuples(index=False)]


def _pose(matches, ka, kb, Ka, Kb, seed):
    """Essential matrix (RANSAC, crop intrinsics) + recoverPose over the given (source, target, distance) matches -> (p1, p2, R, t, inlier mask) or None."""
    import cv2
    p1 = ka[[g[0] for g in matches]].astype(np.float64); p2 = kb[[g[1] for g in matches]].astype(np.float64)
    n1 = np.c_[(p1[:, 0] - Ka[0, 2]) / Ka[0, 0], (p1[:, 1] - Ka[1, 2]) / Ka[1, 1]]; n2 = np.c_[(p2[:, 0] - Kb[0, 2]) / Kb[0, 0], (p2[:, 1] - Kb[1, 2]) / Kb[1, 1]]
    cv2.setRNGSeed(seed)
    try: E, mE = cv2.findEssentialMat(n1, n2, focal=1.0, pp=(0.0, 0.0), method=cv2.RANSAC, prob=CONF, threshold=RANSAC_PX / (0.5 * (Ka[0, 0] + Kb[0, 0])))
    except cv2.error: E = None
    if E is None or E.shape != (3, 3): return None
    n_ok, R, t, mP = cv2.recoverPose(E, n1, n2, focal=1.0, pp=(0.0, 0.0), mask=mE.copy()); return p1, p2, R, t, (mP.ravel() > 0)


def match_pose(fa, fb, fov_a, fov_b, seed=20261026, eff=None):
    """Effective-support-v1 matches (encounter_data/effective.py: r4 ratio test, mutual nearest neighbours, spatial de-duplication), RANSAC essential
    matrix with the crop intrinsics, recoverPose (x_b = R x_a + t), and 2-D support of the pose inliers on BOTH images (Codex d1 final review F1: the
    shared camera matcher had the same many-to-one exposure) -> dict(n_ratio, n_inl (effective pose inliers), yaw_deg (of R, a -> b), returned t,
    c = -R^T t (camera b's centre direction in camera a axes), c_ba = -R c (camera a seen from b), ok, reason). The d1 outcome (one-direction ratio
    matches, every vote counted) is recorded beside it as raw_* for the matcher audit; it never sets ok."""
    from . import effective as EF
    eff = eff or EF.DEFAULTS; ka, da, sa, va = fa; kb, db, sb, vb = fb
    r = dict(n_ratio=0, n_inl=0, yaw_deg=np.nan, pitch_deg=np.nan, roll_deg=np.nan, t_ret_x=np.nan, t_ret_y=np.nan, t_ret_z=np.nan, cx=np.nan, cy=np.nan, cz=np.nan, cbx=np.nan, cby=np.nan, cbz=np.nan, scale_ratio=np.nan, ok=False, reason='',
             raw_n_inl=0, raw_ok=False, raw_unique_target=0, raw_max_target_reuse=0, eff_version=eff['version'], eff_tentative=0, cells_a=0, cells_b=0, extent_a_px=0.0, extent_b_px=0.0)
    if not (va and vb): r['reason'] = 'pixel_identity_unverified'; return r   # a crop whose bound decode did not reproduce its expected digest never enters a geometric estimate
    if len(ka) < 8 or len(kb) < 8: r['reason'] = 'too_few_keypoints'; return r
    good = EF.ratio_matches(da, db, RATIO); r['n_ratio'] = len(good)
    if len(good) < 8: r['reason'] = 'too_few_ratio_matches'; return r
    Ka, Kb = intrinsics(fov_a), intrinsics(fov_b); raw = _pose(good, ka, kb, Ka, Kb, seed)
    if raw is not None:
        sel0 = raw[4]; r['raw_n_inl'] = int(sel0.sum()); r['raw_ok'] = r['raw_n_inl'] >= 15; r['raw_unique_target'], r['raw_max_target_reuse'] = EF.reuse([g[1] for g, s in zip(good, sel0) if s])
    em = EF.dedup(EF.mutual_filter(good, da, db), ka, kb, eff['dedup_px']); r['eff_tentative'] = len(em)
    if len(em) < 8: r['reason'] = 'too_few_effective_matches'; return r
    pz = _pose(em, ka, kb, Ka, Kb, seed)
    if pz is None: r['reason'] = 'no_essential_matrix'; return r
    p1, p2, R, t, sel = pz; r['n_inl'] = int(sel.sum())
    if r['n_inl'] < 15: r['reason'] = 'too_few_pose_inliers'; return r
    s1, s2 = EF.support(p1[sel], eff['support_grid'], eff['extent_quantiles']), EF.support(p2[sel], eff['support_grid'], eff['extent_quantiles']); r.update(cells_a=s1['cells'], cells_b=s2['cells'], extent_a_px=s1['minor_extent_px'], extent_b_px=s2['minor_extent_px'])
    if not (EF.support_ok(s1, eff) and EF.support_ok(s2, eff)): r['reason'] = 'effective support: ' + EF.support_reason(s1, s2, eff); return r
    t = t.ravel() / max(np.linalg.norm(t), 1e-12); c = -R.T @ t; cb = -R @ c
    sr = float(np.median(sb[[g[1] for g in em]][sel] / np.maximum(sa[[g[0] for g in em]][sel], 1e-6))) if sel.any() else np.nan
    r.update(yaw_deg=yaw_of(R), pitch_deg=math.degrees(math.atan2(-R[1, 2], R[1, 1])), roll_deg=math.degrees(math.atan2(R[1, 0], R[0, 0])), t_ret_x=float(t[0]), t_ret_y=float(t[1]), t_ret_z=float(t[2]), cx=float(c[0]), cy=float(c[1]), cz=float(c[2]), cbx=float(cb[0]), cby=float(cb[1]), cbz=float(cb[2]), scale_ratio=sr, ok=True); return r


# ------------------------------------------------------------------------------------------------------------------------ synthetic known answers
def _render(X, K, R, C):
    P = (X - C) @ R.T; z = P[:, 2]; u = K[0, 0] * P[:, 0] / z + K[0, 2]; v = K[1, 1] * P[:, 1] / z + K[1, 2]; return np.c_[u, v], (z > 1) & (u > 1) & (u < CROP - 1) & (v > 1) & (v < CROP - 1)


def selftest(seed=0):
    """Random 3-D scenes rendered into two 518 x 518 pinhole cameras with known yaw and displacement: the pipeline must recover the yaw sign, the
    DISPLACEMENT direction c = -R^T t (forward / backward / sideways / rotated), the sign of recoverPose's returned t (t_z < 0 for forward with R = I),
    the reversed observation order, the pixel-centre convention (0.2 deg tolerance) and the order-free absolute azimuth formula."""
    rng = np.random.default_rng(seed); out = {}; K = intrinsics(64.0)
    cases = (('forward_R_identity', 0.0, (0.0, 0.0, 1.0)), ('backward_R_identity', 0.0, (0.0, 0.0, -1.0)), ('right_R_identity', 0.0, (1.0, 0.0, 0.0)), ('forward_yaw_plus_25', 25.0, (0.0, 0.0, 1.0)), ('forward_yaw_minus_25', -25.0, (0.0, 0.0, 1.0)), ('left_yaw_plus_15', 15.0, (-1.0, 0.0, 0.0)))
    for name, yaw, c_b in cases:   # yaw = CLOCKWISE turn of camera b (bearing increase); c_b = camera b's centre direction in camera a axes
        X = np.c_[rng.uniform(-30, 30, 700), rng.uniform(-8, 4, 700), rng.uniform(8, 60, 700)]; R = rot_cw(yaw); cb = np.array(c_b) * 2.0
        pa, oa = _render(X, K, np.eye(3), np.zeros(3)); pb, ob = _render(X, K, R, cb); ok = oa & ob; d = rng.integers(0, 256, (int(ok.sum()), 128)).astype(np.uint8)
        fa = (pa[ok].astype(np.float32), d, np.ones(ok.sum(), np.float32), True); fb = (pb[ok].astype(np.float32), d, np.ones(ok.sum(), np.float32), True); r = match_pose(fa, fb, 64.0, 64.0); rr = match_pose(fb, fa, 64.0, 64.0)
        c = np.array([r['cx'], r['cy'], r['cz']]); cba = np.array([rr['cx'], rr['cy'], rr['cz']]); exp_ba = -R @ np.array(c_b)   # camera a seen from camera b
        tol = 0.5   # degrees: exact synthetic points; the residual is the five-point solver's numerics (pure forward motion is its least constrained case)
        checks = dict(yaw=abs(wrap_deg(r['yaw_deg'] - yaw)) < tol, displacement=float(np.dot(c, c_b)) > 0.98, returned_t_sign=(yaw != 0.0) or (float(np.dot([r['t_ret_x'], r['t_ret_y'], r['t_ret_z']], c_b)) < -0.98), reversed_order_yaw=abs(wrap_deg(rr['yaw_deg'] + yaw)) < tol, reversed_order_displacement=float(np.dot(cba, exp_ba)) > 0.98,
                      c_ba_consistent=float(np.dot([r['cbx'], r['cby'], r['cbz']], exp_ba)) > 0.98)
        # order-free absolute azimuth: camera a's forward axis is north (az 0); camera b sits at the world bearing of c_b expressed in a's axes (x = east, z = north); camera b's forward axis has bearing +yaw (clockwise)
        phi_ab = math.degrees(math.atan2(c_b[0], c_b[2])); az_a = wrap_deg(phi_ab - az_of(c)); phi_ba = wrap_deg(phi_ab + 180.0); az_b = wrap_deg(phi_ba - az_of(cba))
        checks['absolute_azimuth_a'] = abs(az_a) < tol; checks['absolute_azimuth_b'] = abs(wrap_deg(az_b - yaw)) < tol
        out[name] = dict(expected_yaw=yaw, recovered_yaw=r['yaw_deg'], expected_displacement=list(c_b), recovered_displacement=c.tolist(), returned_t=[r['t_ret_x'], r['t_ret_y'], r['t_ret_z']], az_a=float(az_a), az_b=float(az_b), n=int(ok.sum()), n_inl=r['n_inl'], checks={k: bool(v) for k, v in checks.items()}, pass_=bool(all(checks.values())))
    out['pass_'] = all(v['pass_'] for k, v in out.items() if k != 'pass_'); return out


# ------------------------------------------------------------------------------------------------------------------------ tilt (vertical lines)
def recorded_tilt(face_name, pitch_rad, roll_rad):
    """(pitch_down_deg, roll_deg) of this face from the recorded rig pitch / roll through the signed face map (corpus_pass.apple_recorded_gravity)."""
    pr = np.degrees([float(pitch_rad), float(roll_rad)]); p, r = RIG_MAP[face_name] @ pr; return float(p), float(r)


# ------------------------------------------------------------------------------------------------------------------------ pairs and scoring
def distance_pairs(P, lo=2.0, hi=15.0):
    """Unordered pairs of panoramas within lo..hi metres (distance only; same camera cohort required, cross-cohort pairs dropped and counted)."""
    xy = P[['lv95_e', 'lv95_n']].to_numpy(float); pr = np.array(sorted(cKDTree(xy).query_pairs(hi)), dtype=np.int64).reshape(-1, 2); rows = []; dropped = 0
    for i, j in pr:
        a, b = P.iloc[i], P.iloc[j]; d = math.hypot(b.lv95_e - a.lv95_e, b.lv95_n - a.lv95_n)
        if d < lo: continue
        if a.camera_cohort != b.camera_cohort: dropped += 1; continue
        rows.append(dict(pano_a=a.pano_id, pano_b=b.pano_id, dist_m=d, phi_ab_deg=math.degrees(math.atan2(b.lv95_e - a.lv95_e, b.lv95_n - a.lv95_n)) % 360.0, day_a=a.day, day_b=b.day, cohort=a.camera_cohort, heading_a=a.heading, heading_b=b.heading, dheading_deg=float(wrap_deg(math.degrees(b.heading - a.heading))) if np.isfinite(a.heading) and np.isfinite(b.heading) else np.nan,
                         same_component=a.camera_component == b.camera_component))
    return pd.DataFrame(rows), dropped


def tracks(P, dt_max=1.0, lo=2.0, hi=15.0, turn_max=30.0):
    """SUPPLEMENTARY: consecutive captures in recorded capture-time order forming spatially continuous chains (>= 3 captures, bounded displacement and turning); selection never uses the heading."""
    P = P.sort_values('t').reset_index(drop=True); rows = []
    for i in range(1, len(P) - 1):
        a, b, c = P.iloc[i - 1], P.iloc[i], P.iloc[i + 1]
        if not (a.day == b.day == c.day): continue
        d1, d2 = np.array([b.lv95_e - a.lv95_e, b.lv95_n - a.lv95_n]), np.array([c.lv95_e - b.lv95_e, c.lv95_n - b.lv95_n]); n1, n2 = np.linalg.norm(d1), np.linalg.norm(d2)
        if not (lo <= n1 <= hi and lo <= n2 <= hi and (b.t - a.t).total_seconds() <= dt_max and (c.t - b.t).total_seconds() <= dt_max): continue
        turn = math.degrees(math.acos(np.clip(np.dot(d1, d2) / (n1 * n2), -1, 1)))
        if turn > turn_max or a.camera_cohort != b.camera_cohort: continue
        rows.append(dict(pano_a=a.pano_id, pano_b=b.pano_id, day=a.day, dist_m=float(n1), bearing_cw_deg=math.degrees(math.atan2(d1[0], d1[1])) % 360.0, heading_a=a.heading, turn_deg=turn, cohort=a.camera_cohort))
    return pd.DataFrame(rows)


def azimuth_scores(df, cfg):
    """Residuals of the observed absolute azimuth against every (sign, offset) reading; df rows: az_obs_deg, heading_rad, face."""
    out = {}
    for sname, s in SIGNS.items():
        for oname, off in OFFSETS.items():
            pred = s * (np.degrees(df.heading_rad.values) + np.array([off[int(f)] for f in df.face.values])); res = wrap_deg(df.az_obs_deg.values - pred); key = f'{sname} | {oname}'   # offset applied in the heading frame, then the handedness sign
            per_face = {FACE_NAME[int(f)]: dict(pairs=int((df.face.values == f).sum()), median_abs_deg=float(np.median(np.abs(res[df.face.values == f]))) if (df.face.values == f).any() else None, share_within_10deg=float((np.abs(res[df.face.values == f]) <= 10).mean()) if (df.face.values == f).any() else None) for f in sorted(set(df.face.values))}
            out[key] = dict(pairs=int(len(res)), median_abs_deg=float(np.median(np.abs(res))) if len(res) else None, share_within_10deg=float((np.abs(res) <= 10).mean()) if len(res) else None, p90_abs_deg=float(np.percentile(np.abs(res), 90)) if len(res) else None, per_face=per_face)
    for k, v in out.items(): v['per_face_supported'] = {f: bool(x['pairs'] >= cfg['min_pairs_per_face'] and (x['median_abs_deg'] if x['median_abs_deg'] is not None else 1e9) <= cfg['support_median_abs_deg'] and (x['share_within_10deg'] or 0) >= cfg['support_share_within_10deg']) for f, x in v['per_face'].items()}
    best = min(out, key=lambda k: out[k]['median_abs_deg'] if out[k]['median_abs_deg'] is not None else 1e9) if out else None; b = out.get(best, {})
    supported = bool(best and b['pairs'] >= cfg['min_pairs'] and b['median_abs_deg'] <= cfg['support_median_abs_deg'] and b['share_within_10deg'] >= cfg['support_share_within_10deg'] and all(b['per_face_supported'].values()) and len(b['per_face_supported']) == 4)
    return dict(readings=out, best=best, supported=supported, pairs=int(len(df)))


def yaw_scores(df, cfg):
    out = {}   # yaw_deg is the clockwise turn; a west-positive (counter-clockwise) heading change dh is a clockwise turn of -dh
    for name, sgn in (('yaw = -dheading (west positive)', -1.0), ('yaw = +dheading (east positive)', 1.0)):
        res = wrap_deg(df.yaw_deg.values - sgn * df.dheading_deg.values); out[name] = dict(pairs=int(len(res)), median_abs_deg=float(np.median(np.abs(res))) if len(res) else None, share_within_10deg=float((np.abs(res) <= 10).mean()) if len(res) else None)
    best = min(out, key=lambda k: out[k]['median_abs_deg'] if out[k]['median_abs_deg'] is not None else 1e9); b = out[best]
    return dict(readings=out, best=best, supported=bool(b['pairs'] >= cfg['min_pairs'] and (b['median_abs_deg'] if b['median_abs_deg'] is not None else 1e9) <= cfg['support_median_abs_deg'] and (b['share_within_10deg'] or 0) >= cfg['support_share_within_10deg']), pairs=int(len(df)))


def motion_scores(df, offsets_best):
    """SUPPLEMENTARY ordered motion: under the capture-time order, the face whose azimuth offset is 0 in the resolved reading looks along the motion (c_z > 0), offset 180 against it, +90 / -90 to the sides."""
    exp = {}
    for f, off in offsets_best.items():
        o = off % 360.0; exp[f] = (0, 0, 1) if o == 0 else ((0, 0, -1) if o == 180 else ((1, 0, 0) if o == 90 else (-1, 0, 0)))
    per_face = {}; agree = []
    for f, g in df.groupby('face'):
        e = np.array(exp[int(f)], float); dots = (g[['cx', 'cy', 'cz']].to_numpy(float) * e).sum(1); per_face[FACE_NAME[int(f)]] = dict(pairs=int(len(g)), share_agree=float((dots > 0.5).mean()) if len(g) else None, median_dot=float(np.median(dots)) if len(g) else None); agree.append(dots > 0.5)
    a = np.concatenate(agree) if agree else np.zeros(0, bool); return dict(pairs=int(len(a)), share_agree=float(a.mean()) if len(a) else None, per_face=per_face, expected=dict((FACE_NAME[f], list(v)) for f, v in exp.items()))


def bearing_scores(S, cfg):
    S = S[np.isfinite(S.heading_a)]; out = {}
    for name, fn in (('cw_bearing = -heading (west positive)', lambda h: -h), ('cw_bearing = +heading (east positive)', lambda h: h), ('cw_bearing = -heading + 180', lambda h: -h + 180), ('cw_bearing = +heading + 180', lambda h: h + 180)):
        res = wrap_deg(S.bearing_cw_deg.values - np.degrees(fn(S.heading_a.values))); out[name] = dict(pairs=int(len(res)), median_abs_deg=float(np.median(np.abs(res))) if len(res) else None, share_within_10deg=float((np.abs(res) <= 10).mean()) if len(res) else None)
    best = min(out, key=lambda k: out[k]['median_abs_deg'] if out[k]['median_abs_deg'] is not None else 1e9) if len(S) else None; b = out.get(best, {})
    return dict(readings=out, best=best, supported=bool(best and b['pairs'] >= cfg['min_pairs'] and b['median_abs_deg'] <= cfg['support_median_abs_deg'] and b['share_within_10deg'] >= cfg['support_share_within_10deg']), pairs=int(len(S)))


def match_binding(inv, cam, items):
    """Identity of a completed matching phase: the inventory records digest, every feature shard digest, the ordered item keys and (recipe d2) the
    matcher code with its effective-support version."""
    from . import effective as EF
    return dict(matcher=dict(version=EF.VERSION, effective_py=sha_file(Path(__file__).with_name('effective.py')), camera_py=sha_file(Path(__file__))), inventory_records=inv['outputs']['later_records_parquet'], features={f.name: sha_file(f) for f in sorted((Path(cam) / 'features').glob('features_*.npz'))}, sidecars={f.name: sha_file(f) for f in sorted((Path(cam) / 'features').glob('features_*.json'))}, producer=sha_file(PRODUCER), items=hashlib.sha256('\n'.join(f'{a}|{b}' for a, b, _, _ in items).encode()).hexdigest(), n=len(items))


def matcher_audit(M, min_inl):
    """Codex d1 final review F1 (shared camera matcher): the pairs the d1 matcher (one-direction ratio votes, every vote counted) made usable for the
    azimuth test (raw_ok and raw_n_inl >= min_inl), how many of them the effective-support guard keeps or drops (with reasons), how many d1-usable
    pairs rested on fewer distinct target keypoints than the inlier threshold, and their maximum target reuse."""
    if not len(M) or 'raw_ok' not in M.columns: return dict(pairs=int(len(M)))
    d1 = M.raw_ok & (M.raw_n_inl >= min_inl); d2 = M.ok & (M.n_inl >= min_inl); few = d1 & (M.raw_unique_target < min_inl)
    return dict(pairs=int(len(M)), min_inliers=int(min_inl), d1_usable=int(d1.sum()), d2_usable=int(d2.sum()), d1_usable_kept=int((d1 & d2).sum()), d1_usable_dropped=int((d1 & ~d2).sum()), d2_usable_not_d1=int((d2 & ~d1).sum()),
                d1_usable_with_fewer_distinct_targets_than_threshold=int(few.sum()), d1_usable_max_target_reuse_p50=float(M.raw_max_target_reuse[d1].median()) if d1.any() else None, d1_usable_max_target_reuse_p99=float(M.raw_max_target_reuse[d1].quantile(0.99)) if d1.any() else None,
                dropped_reasons=M[d1 & ~d2].reason.str.split(':').str[0].value_counts().head(8).astype(int).to_dict())


def holdout_cohort(P, r_set=5.0):
    """The HOLDOUT cohort (recipe d1d camera.holdout; d1e positive gate): components over ALL later panoramas with cached crops and a recorded position --
    protected panoramas INCLUDED although their payload is never decoded (recipe d1g: a protected panorama has no verified crop by construction and must
    still drag its 5 m / shared-anchor / duplicate component out) -- with edges within r_set, shared nearest-anchor capture component within r_set and
    duplicate component; a component is holdout only when no member is an inspected (extraction-population) panorama, no member shares an anchor component
    with one and every member is own-block allowlisted with role admissible / no_candidate. Returns (holdout panoramas with camera_cohort = 'holdout', record)."""
    import pandas as pd
    L = P[P.in_lookaround & (P.crops > 0) & np.isfinite(P.lv95_e) & np.isfinite(P.lv95_n)].reset_index(drop=True); xy = L[['lv95_e', 'lv95_n']].to_numpy(float); n = len(L); parent = list(range(n))
    def find(i):
        while parent[i] != i: parent[i] = parent[parent[i]]; i = parent[i]
        return i
    def union(a, b):
        a, b = find(a), find(b)
        if a != b: parent[max(a, b)] = min(a, b)
    for i, j in cKDTree(xy).query_pairs(r_set): union(int(i), int(j))
    first = {}
    for i, (d, ac, comp) in enumerate(zip(L.nearest_anchor_m, L.nearest_anchor_component, L.component)):
        for k in [f'dup:{comp}'] + ([f'anchor:{ac}'] if np.isfinite(d) and d <= r_set and ac else []):
            if k in first: union(i, first[k])
            else: first[k] = i
    root = np.array([find(i) for i in range(n)]); L['holdout_component'] = [f'ho:{L.pano_id.values[r]}' for r in root]; insp = L.extraction_population.values.astype(bool)
    insp_anchor = set(L.loc[insp & np.isfinite(L.nearest_anchor_m) & (L.nearest_anchor_m <= r_set), 'nearest_anchor_component']); comp_insp = set(L.loc[insp, 'holdout_component'])
    comp_anchor_touch = set(L.loc[np.isfinite(L.nearest_anchor_m) & (L.nearest_anchor_m <= r_set) & L.nearest_anchor_component.isin(insp_anchor), 'holdout_component'])
    # POSITIVE protection gate (recipe d1e, Codex d1-holdout-20261026T0729Z): a component enters only when EVERY member is own_block_allowlisted with role admissible / no_candidate; any quarantined / excluded / non-allowlisted member excludes the whole component (closure kept, no node dropped before it)
    protected = ~L.own_block_allowlisted.astype(bool) | ~L.role.isin(['admissible', 'no_candidate']); comp_protected = set(L.loc[protected, 'holdout_component'])
    H = L[~L.holdout_component.isin(comp_insp | comp_anchor_touch | comp_protected) & ~insp & (L.crops_verified > 0)].copy(); H['camera_cohort'] = 'holdout'; H['camera_component'] = H.holdout_component
    if len(H) and ((~H.own_block_allowlisted.astype(bool)).any() or (~H.role.isin(['admissible', 'no_candidate'])).any()): raise RuntimeError('holdout cohort holds a protected panorama: refused')
    near = cKDTree(L.loc[insp, ['lv95_e', 'lv95_n']].to_numpy(float)).query(H[['lv95_e', 'lv95_n']].to_numpy(float), k=1)[0] if len(H) and insp.any() else np.array([np.inf])
    rec = dict(later_in_closure=int(n), later_with_verified_crops=int((L.crops_verified > 0).sum()), protected_in_closure=int(protected.sum()), inspected=int(insp.sum()), holdout_panoramas=int(len(H)), holdout_components=int(H.holdout_component.nunique()) if len(H) else 0, excluded_components_touching_inspected=int(len(comp_insp | comp_anchor_touch)), excluded_components_with_protected_member=int(len(comp_protected)), panoramas_in_protected_components=int(L.holdout_component.isin(comp_protected).sum()),
               quarantined_in_protected_components=int((L.holdout_component.isin(comp_protected) & (L.role == 'quarantined')).sum()), min_distance_to_inspected_m=float(near.min()) if np.isfinite(near).any() else None, by_day=H.groupby('day').size().astype(int).to_dict() if len(H) else {}, by_role=H.role.value_counts().to_dict() if len(H) else {}, protection_gate='every member own_block_allowlisted and role in {admissible, no_candidate}')
    if len(H) and np.isfinite(near).any() and near.min() <= r_set: raise RuntimeError('holdout cohort touches an inspected panorama: refused')
    return H, rec


def stage_items(out, inv, R, P, which='development', F=None):
    """The (later crop, later crop) same-face match items of the stage, in its deterministic order (shared by run() and the match-cache adoption); which = 'development' (calibration + validation) or 'holdout'."""
    if 'heading' not in P.columns:   # run() passes P with the measured orientation already joined; the match-cache adoption passes the raw inventory table
        H = R[R.verified & (R.resolve == 'metadata')].groupby('pano_id').agg(heading=('heading', 'first'), pitch=('pitch', 'first'), roll=('roll', 'first')); P = P.merge(H, left_on='pano_id', right_index=True, how='left')
    if which == 'holdout': E, _ = holdout_cohort(P); E = E.reset_index(drop=True)
    else: E = P[P.extraction_population & P.camera_cohort.isin(['calibration', 'validation'])].reset_index(drop=True)
    V = R[R.verified & np.isfinite(R.fov_deg) & R.pano_id.isin(E.pano_id)]
    if F is None: raise ValueError('stage_items requires the bound feature reader of the stage (no unbound fallback)')
    byp = {p: g.set_index('face') for p, g in V[V.resolve == 'metadata'].groupby('pano_id')}; pairs, dropped = distance_pairs(E); items, meta = [], []
    for pr in pairs.itertuples(index=False):
        if pr.pano_a not in byp or pr.pano_b not in byp: continue
        A, B = byp[pr.pano_a], byp[pr.pano_b]
        for face in (0, 1, 2, 3):
            if face not in A.index or face not in B.index: continue
            a, b = A.loc[face], B.loc[face]
            if a.observation_id not in F or b.observation_id not in F: continue
            items.append((a.observation_id, b.observation_id, float(a.fov_deg), float(b.fov_deg))); meta.append(dict(pano_a=pr.pano_a, pano_b=pr.pano_b, face=face, face_name=FACE_NAME[face], dist_m=pr.dist_m, phi_ab_deg=pr.phi_ab_deg, heading_a=pr.heading_a, heading_b=pr.heading_b, dheading_deg=pr.dheading_deg, cohort=pr.cohort, day_a=pr.day_a, day_b=pr.day_b, same_component=pr.same_component))
    return items, meta, dropped, E, P, V, F


def match_phase(cam, inv, items, meta, workers, log, name, F):
    """Same-face matching of the given items with a bound on-disk cache (<name>.parquet + <name>_binding.json): reused only when the binding matches."""
    import multiprocessing as mp
    mb = match_binding(inv, cam, items); M = None
    if (cam / f'{name}.parquet').exists() and (cam / f'{name}_binding.json').exists() and load_json(cam / f'{name}_binding.json') == mb: M = pd.read_parquet(cam / f'{name}.parquet'); log(f'{name}: {len(M)} matches reused (binding matches)')
    if M is None:
        sub = {k: F[k] for it in items for k in it[:2]}; t1 = time.time(); res = []
        with mp.get_context('fork').Pool(workers, initializer=_init_feats, initargs=(sub,)) as pool:
            for k, r in enumerate(pool.imap(_match_pooled, items, chunksize=8)):
                res.append(r)
                if (k + 1) % 2000 == 0: log(f'{name}: {k + 1}/{len(items)} matches, {time.time() - t1:.0f} s')
        M = pd.concat([pd.DataFrame(meta), pd.DataFrame(res)], axis=1) if items else pd.DataFrame(); save_parquet(M, cam / f'{name}.parquet'); save_json(cam / f'{name}_binding.json', mb)
    return M, mb


def azimuth_observations(Mok):
    obs = []
    for r in Mok.itertuples(index=False):
        obs.append(dict(pano=r.pano_a, face=r.face, cohort=r.cohort, day=r.day_a, heading_rad=r.heading_a, az_obs_deg=float(wrap_deg(r.phi_ab_deg - az_of((r.cx, r.cy, r.cz)))), dist_m=r.dist_m, n_inl=r.n_inl))
        obs.append(dict(pano=r.pano_b, face=r.face, cohort=r.cohort, day=r.day_b, heading_rad=r.heading_b, az_obs_deg=float(wrap_deg(r.phi_ab_deg + 180.0 - az_of((r.cbx, r.cby, r.cbz)))), dist_m=r.dist_m, n_inl=r.n_inl))
    O = pd.DataFrame(obs); return O[np.isfinite(O.heading_rad)] if len(O) else O


def tilt_table(F, records):
    """Tilt estimates of admitted records from the feature shards (produced in the bound runtime on verified pixels)."""
    rows = []
    for r in records.itertuples(index=False):
        t = F.tilt.get(r.observation_id)
        if t is None or not np.isfinite(r.pitch) or not np.isfinite(r.roll) or r.resolve != 'metadata': continue
        rows.append(dict(observation_id=r.observation_id, day=r.day, face=int(r.face), camera_cohort=r.camera_cohort, **t))
    return pd.DataFrame(rows)


def tilt_scores(df):
    if not len(df): return dict(faces=0)
    rp, rr = df.est_pitch.values - df.rec_pitch.values, df.est_roll.values - df.rec_roll.values; alt = np.hypot(df.est_pitch.values + df.rec_pitch.values, df.est_roll.values + df.rec_roll.values)
    return dict(faces=int(len(df)), median_abs_pitch_residual_deg=float(np.median(np.abs(rp))), median_abs_roll_residual_deg=float(np.median(np.abs(rr))), share_within_3deg=float((np.hypot(rp, rr) <= 3.0).mean()), median_abs_residual_sign_flipped_deg=float(np.median(alt)), recorded_tilt_median_deg=float(np.median(np.hypot(df.rec_pitch, df.rec_roll))), estimated_tilt_median_deg=float(np.median(np.hypot(df.est_pitch, df.est_roll))))


def tilt_supported(t, cfg): return bool(t.get('faces', 0) >= cfg['tilt']['min_faces'] and math.hypot(t.get('median_abs_pitch_residual_deg', 99), t.get('median_abs_roll_residual_deg', 99)) <= cfg['tilt']['support_median_abs_deg'] and t.get('share_within_3deg', 0) >= cfg['tilt']['support_share_within_3deg'])


def holdout_run(out, cam, inv, R, P, cfg, reading, workers, log, F):
    """The frozen procedure on the holdout cohort: TA per face, TB within the estimator domain, TE tilt; nothing is tuned here. The holdout is
    INSPECTED: its outcomes were first read under d1e and re-evaluated under d1f / d1g; recipe d2 re-evaluates it with the effective-support matcher
    (a validity guard required by review, predeclared, not chosen from holdout outcomes)."""
    import hashlib as _h
    H, hrec = holdout_cohort(P, cfg['cohorts']['r_set_m']); log(f'holdout: {hrec}')
    if not len(H): return dict(cohort=hrec, available=False)
    items, meta, dropped, E, _, V, _ = stage_items(out, inv, R, P, which='holdout', F=F); M, mb = match_phase(cam, inv, items, meta, workers, log, 'holdout_pairs', F)
    Mok = M[M.ok & (M.n_inl >= cfg['absolute_azimuth']['min_inliers']) & (np.abs(M.cy) <= 0.5)] if len(M) else M; O = azimuth_observations(Mok) if len(Mok) else pd.DataFrame(); save_parquet(O, cam / 'holdout_azimuth_observations.parquet')
    TA = azimuth_scores(O, cfg['absolute_azimuth']) if len(O) else dict(readings={}, best=None, supported=False, pairs=0); TA['by_day'] = {d: azimuth_scores(O[O.day == d], cfg['absolute_azimuth']) for d in sorted(O.day.unique())} if len(O) else {}
    lo_t, hi_t = float(cfg['relative_yaw'].get('min_abs_dheading_deg', 5.0)), float(cfg['relative_yaw'].get('max_abs_dheading_deg', 180.0)); turns = Mok[(np.abs(Mok.dheading_deg) >= lo_t) & (np.abs(Mok.dheading_deg) <= hi_t)] if len(Mok) else Mok
    TB = yaw_scores(turns, cfg['relative_yaw']) if len(turns) else dict(readings={}, best=None, supported=False, pairs=0); TB['pairs_beyond_window_excluded'] = int((np.abs(Mok.dheading_deg) > hi_t).sum()) if len(Mok) else 0
    tv = V[V.pano_id.isin(H.pano_id)].drop_duplicates('observation_id').copy(); tv['camera_cohort'] = 'holdout'; tilt = tilt_table(F, tv); save_parquet(tilt, cam / 'holdout_tilt.parquet'); tok = tilt[tilt.est_ok] if len(tilt) else tilt
    TE = dict(all=tilt_scores(tok), by_face={FACE_NAME[int(f)]: tilt_scores(tok[tok.face == f]) for f in sorted(tok.face.unique())} if len(tok) else {}, faces_tried=int(len(tilt)), estimator_ok_share=float(tilt.est_ok.mean()) if len(tilt) else None); TE['supported'] = tilt_supported(TE['all'], cfg)
    pf = TA.get('readings', {}).get(reading, {}).get('per_face_supported', {}) if reading else {}; counts = {f: TA['readings'][reading]['per_face'][f]['pairs'] for f in pf} if reading and reading in TA.get('readings', {}) else {}
    sign_ok = bool(TB.get('best') and reading and (('west' in reading) == ('west' in TB['best'])) and TB['supported']); best_same = bool(reading and TA.get('best') == reading)
    faces_ok = sorted(f for f, ok in pf.items() if ok and best_same and sign_ok); no_evidence = sorted(f for f in ('back', 'front', 'left', 'right') if counts.get(f, 0) < cfg['absolute_azimuth']['min_pairs_per_face'])
    return dict(cohort=hrec, available=True, pairs=int(len(M)), matcher_audit=matcher_audit(M, cfg['absolute_azimuth']['min_inliers']), cross_cohort_pairs_dropped=dropped, TA=TA, TB=TB, TE=TE, resolved_reading_from_calibration=reading, holdout_best=TA.get('best'), best_equals_resolved=best_same, handedness_supported=sign_ok, per_face_supported=pf, per_face_observations=counts, faces_qualified=faces_ok, faces_without_evidence=no_evidence, tilt_map_supported=TE['supported'], match_binding=mb)


def _match_worker(item):
    key_a, key_b, fov_a, fov_b, feats = item; return match_pose(feats[key_a], feats[key_b], fov_a, fov_b)


# ------------------------------------------------------------------------------------------------------------------------ stage
def run(recipe, rsha, out, log=print, workers=4):
    out = Path(out); cam = out / 'camera'; cam.mkdir(parents=True, exist_ok=True); cfg = recipe['camera']; t0 = time.time()
    inv, inv_auth = authenticate_upstream(out, 'inventory', recipe, rsha, log); lineage_pos = inv_auth['lineage_position']
    consumed = dict(inventory_outputs=inv['outputs'], inventory_recipe_sha256=inv['recipe_sha256']); rec = stage_complete(cam, 'camera', rsha, consumed, log)
    if rec is not None: return rec
    R = pd.read_parquet(out / 'inventory' / 'later_records.parquet'); P = pd.read_parquet(out / 'inventory' / 'later_panoramas.parquet')
    if sha_file(out / 'inventory' / 'later_records.parquet') != inv['outputs']['later_records_parquet'] or sha_file(out / 'inventory' / 'later_panoramas.parquet') != inv['outputs']['later_panoramas_parquet']: raise RuntimeError('inventory tables differ from their receipt')
    from . import effective as EF
    EF.settings(cfg['effective_support'])   # recipe d2: the predeclared effective-support block must equal effective-support-v1 (match_pose uses exactly these settings)
    st = selftest(); log(f'selftest: {st["pass_"]}')
    if not st['pass_']: raise RuntimeError(f'camera pipeline selftest failed: {json.dumps(st, default=str)[:800]}')
    # measured orientation only (resolve == metadata); cohorts from the inventory (whole components)
    H = R[R.verified & (R.resolve == 'metadata')].groupby('pano_id').agg(heading=('heading', 'first'), pitch=('pitch', 'first'), roll=('roll', 'first'))
    P = P.merge(H, left_on='pano_id', right_index=True, how='left'); P['t'] = pd.to_datetime(P.captured_at, utc=True, format='ISO8601'); E = P[P.extraction_population & P.camera_cohort.isin(['calibration', 'validation'])].reset_index(drop=True)
    cal, val = E[E.camera_cohort == 'calibration'], E[E.camera_cohort == 'validation']
    if set(cal.camera_component) & set(val.camera_component) or set(cal.pano_id) & set(val.pano_id): raise RuntimeError('camera cohorts share a component: refused')
    # POSITIVE admission before any pixel access (Codex d1-boundary F1): development (extraction population, both cohorts) + the gated holdout; nothing else is decoded, produced or loaded
    V, HOLD, hrec, denied = admitted_population(R, P, cfg); admitted_panos = set(V.pano_id); log(f'admitted population: {len(admitted_panos)} panoramas / {len(V)} crops (development {len(E)} + holdout {len(HOLD)}); {len(denied)} verified crops outside it are never read')
    adm = save_parquet(V[['observation_id', 'pano_id', 'face', 'camera_cohort', 'role', 'own_block_allowlisted']].reset_index(drop=True), cam / 'admitted_population.parquet')
    fitems = feature_items(V); have, prod = produce_features(fitems, cam / 'features', workers, log); F = Features(cam / 'features', set(V.observation_id), identities={it['key']: item_identity(it) for it in fitems}, binding=prod['binding']); unverified = [k for k in V.observation_id if k in F and not F[k][3]]
    log(f'features: {len(have)} admitted crops; bound runtime {prod["runtime"]}; pixel identity refused for {len(unverified)}'); byp = {p: g.set_index('face') for p, g in V[V.resolve == 'metadata'].groupby('pano_id')}
    # TA / TB: distance pairs (any time gap), same face
    items, meta, dropped, _, _, _, _ = stage_items(out, inv, R, P, which='development', F=F); log(f'distance pairs: {len(meta)} same-face items within 2..15 m in one cohort ({dropped} cross-cohort pairs dropped)')
    M, mb = match_phase(cam, inv, items, meta, workers, log, 'pairs', F)
    Mok = M[M.ok & (M.n_inl >= cfg['absolute_azimuth']['min_inliers']) & (np.abs(M.cy) <= 0.5)] if len(M) else M; vertical = int((M.ok & (M.n_inl >= cfg['absolute_azimuth']['min_inliers']) & (np.abs(M.cy) > 0.5)).sum()) if len(M) else 0
    # order-free absolute azimuth observations: one row for A (from c) and one for B (from -R c)
    O = azimuth_observations(Mok) if len(Mok) else pd.DataFrame(); save_parquet(O, cam / 'azimuth_observations.parquet')
    TA = dict(calibration=azimuth_scores(O[O.cohort == 'calibration'], cfg['absolute_azimuth']), validation=azimuth_scores(O[O.cohort == 'validation'], cfg['absolute_azimuth']), validation_by_day={d: azimuth_scores(O[(O.cohort == 'validation') & (O.day == d)], cfg['absolute_azimuth']) for d in sorted(O.day.unique())}, vertical_baseline_excluded=vertical, observations=int(len(O)))
    reading = TA['calibration']['best']; TA['resolved_on_calibration'] = reading; TA['validation_supports_resolved'] = bool(reading and TA['validation']['readings'].get(reading) and TA['validation']['best'] == reading and TA['validation']['supported'])
    log(f'TA azimuth: calibration best {reading}; validation best {TA["validation"]["best"]} median {TA["validation"]["readings"].get(TA["validation"]["best"], {}).get("median_abs_deg")} on {TA["validation"]["pairs"]} observations')
    lo_t, hi_t = float(cfg['relative_yaw'].get('min_abs_dheading_deg', 5.0)), float(cfg['relative_yaw'].get('max_abs_dheading_deg', 180.0)); turns = Mok[(np.abs(Mok.dheading_deg) >= lo_t) & (np.abs(Mok.dheading_deg) <= hi_t)] if len(Mok) else Mok; turns_excluded = int((np.abs(Mok.dheading_deg) > hi_t).sum()) if len(Mok) else 0
    TB = dict(window_deg=[lo_t, hi_t], pairs_beyond_window_excluded=turns_excluded, calibration=yaw_scores(turns[turns.cohort == 'calibration'], cfg['relative_yaw']), validation=yaw_scores(turns[turns.cohort == 'validation'], cfg['relative_yaw']), validation_by_day={d: yaw_scores(turns[(turns.cohort == 'validation') & (turns.day_a == d)], cfg['relative_yaw']) for d in sorted(turns.day_a.unique())})
    log(f'TB yaw: validation best {TB["validation"]["best"]} on {TB["validation"]["pairs"]} turning pairs')
    # TC / TD supplementary, conditional on the capture-time order
    T = tracks(E); save_parquet(T, cam / 'tracks.parquet'); sname, oname = (reading.split(' | ') if reading else (None, None)); off_best = OFFSETS.get(oname, OFFSETS['H1_back_front_left_right'])
    Mt = M.merge(T[['pano_a', 'pano_b']].assign(ordered=True), on=['pano_a', 'pano_b'], how='inner') if len(M) and len(T) else pd.DataFrame(columns=M.columns)   # pairs whose (a, b) is an earlier -> later track step
    Mt = Mt[Mt.ok & (Mt.n_inl >= cfg['absolute_azimuth']['min_inliers'])] if len(Mt) else Mt
    TC = dict(assumption='recorded capture-time order = drive order (NOT independently demonstrated: build id is a publication revision; no sequence ids)', calibration=motion_scores(Mt[Mt.cohort == 'calibration'], off_best) if len(Mt) else dict(pairs=0), validation=motion_scores(Mt[Mt.cohort == 'validation'], off_best) if len(Mt) else dict(pairs=0), track_steps=int(len(T)))
    TD = dict(assumption=TC['assumption'], calibration=bearing_scores(T[T.cohort == 'calibration'], cfg['bearing_reference']) if len(T) else dict(pairs=0), validation=bearing_scores(T[T.cohort == 'validation'], cfg['bearing_reference']) if len(T) else dict(pairs=0))
    # TE tilt: estimates come from the feature shards (bound runtime, verified pixels) for every development face with measured orientation
    tilt = tilt_table(F, V[V.camera_cohort.isin(['calibration', 'validation'])]); live = dict(source='feature shards (bound runtime)', faces=int(len(tilt))); save_parquet(tilt, cam / 'tilt.parquet'); tok = tilt[tilt.est_ok] if len(tilt) else tilt
    TE = dict(calibration=tilt_scores(tok[tok.camera_cohort == 'calibration']), validation=tilt_scores(tok[tok.camera_cohort == 'validation']), validation_by_day={d: tilt_scores(tok[(tok.camera_cohort == 'validation') & (tok.day == d)]) for d in sorted(tok.day.unique())} if len(tok) else {}, validation_by_face={FACE_NAME[int(f)]: tilt_scores(tok[(tok.camera_cohort == 'validation') & (tok.face == f)]) for f in sorted(tok.face.unique())} if len(tok) else {}, estimator_ok_share=float(tilt.est_ok.mean()) if len(tilt) else None, faces_tried=int(len(tilt)))
    te = TE['validation']; TE['supported'] = tilt_supported(te, cfg)
    log(f'TE tilt: {te}')
    TF = dict(crops_518=int(inv['verification']['size_518']), crops=inv['later']['crops'], achieved_fov=inv['verification']['achieved_fov_deg'], principal_point='W/2 = 259.0 in continuous coordinates (pixel i spans [i, i+1)); SIFT keypoints shifted by +0.5', focal_rule='f = (W/2) / tan(fov/2)', selftest=st, resolve=inv['verification']['resolve'])
    # verdict: the order-free tests decide; the ordered tests only corroborate
    s_name = sname; sign_tb = TB['validation']['best']; consistent = bool(reading and ((('west' in s_name) and ('west' in sign_tb)) or (('east' in s_name) and ('east' in sign_tb))))
    supported = bool(TA['validation_supports_resolved'] and TB['validation']['supported'] and consistent)
    pf = TA['validation']['readings'].get(reading, {}).get('per_face_supported', {}) if reading else {}; faces_dev = {f for f, ok in pf.items() if ok and TA['validation']['best'] == reading and TB['validation']['supported'] and consistent} if cfg['qualification'].get('per_face') else ({'back', 'front', 'left', 'right'} if supported else set())
    # recipe d1d: the development cohorts informed the amended procedure; qualification follows the frozen procedure on the holdout (INSPECTED since d1e; re-evaluated, recipe d2)
    HO = holdout_run(out, cam, inv, R, P, cfg, reading, workers, log, F) if 'holdout' in cfg else dict(available=False); faces_ok = set(HO.get('faces_qualified', [])) if HO.get('available') else set(); tilt_ok = bool(HO.get('tilt_map_supported')) if HO.get('available') else False
    conv = dict(resolved_reading=reading, development=dict(absolute_azimuth_supported_on_validation=TA['validation_supports_resolved'], per_face_supported=pf, faces_supported=sorted(faces_dev), handedness_supported=bool(TB['validation']['supported']), tilt_map_supported=bool(TE['supported']), role='DEVELOPMENT diagnostics (these cohorts informed the d1b / d1c amendments)'),
                holdout=dict(available=HO.get('available'), faces_qualified=sorted(faces_ok), per_face_supported=HO.get('per_face_supported'), per_face_observations=HO.get('per_face_observations'), faces_without_evidence=HO.get('faces_without_evidence'), handedness_supported=HO.get('handedness_supported'), best_equals_resolved=HO.get('best_equals_resolved'), tilt_map_supported=tilt_ok, cohort=HO.get('cohort')),
                qualified_faces=sorted(faces_ok), handedness_consistent_with_azimuth_sign=consistent, tilt_map_supported=tilt_ok, yaw_convention_supported=bool(faces_ok) and len(faces_ok) == 4, ordered_motion_corroborates=TC['validation'].get('share_agree'), track_bearing_corroborates=TD['validation'].get('best'),
                statement=(f'recorded heading reading "{reading}" (resolved on calibration) supported on the holdout cohort (INSPECTED: first read under d1e, re-evaluated with the effective-support matcher) for faces {sorted(faces_ok)}; handedness supported there' if faces_ok else 'NOT supported on the holdout cohort (INSPECTED since d1e; re-evaluated with the effective-support matcher): recorded queries remain metadata_unverified') + ('; rig-tilt map supported on the holdout' if tilt_ok else '; rig-tilt map NOT supported on the holdout at the registered threshold: qualified faces carry qualified_yaw (tilt reported, not applied; not a full query)'))
    lim = cfg['qualification']['level_limit_deg']; s_val = SIGNS.get(s_name, np.nan); states = []; az = []; TE['supported_holdout'] = tilt_ok
    for r in R.itertuples(index=False):
        if not r.verified: states.append('protected_not_read' if ('payload_read' in R.columns and not r.payload_read) else 'mismatched_member'); az.append(np.nan); continue   # a protected record is never decoded (recipe d1g): no query state can be derived
        if r.resolve != 'metadata': states.append('fallback_fov' if r.resolve == 'fallback_fov' else 'missing_orientation'); az.append(np.nan); continue
        if not (np.isfinite(r.heading) and np.isfinite(r.pitch) and np.isfinite(r.roll)) or not np.isfinite(r.fov_deg) or r.fov_deg < 30: states.append('missing_orientation'); az.append(np.nan); continue
        if FACE_NAME[int(r.face)] not in faces_ok: states.append('metadata_unverified'); az.append(np.nan); continue
        p, rl = recorded_tilt(FACE_NAME[int(r.face)], r.pitch, r.roll); states.append(('qualified_level' if (abs(p) <= lim and abs(rl) <= lim) else 'qualified_tilted') if tilt_ok else 'qualified_yaw'); az.append((s_val * (math.degrees(r.heading) + off_best[int(r.face)])) % 360.0)
    Q = R[['observation_id', 'pano_id', 'face', 'image_type', 'suffix', 'fov_deg', 'heading', 'pitch', 'roll', 'resolve', 'verified', 'day', 'camera_cohort', 'camera_component']].copy(); Q['query_state'] = states; Q['azimuth_cw_deg'] = az
    tl = [recorded_tilt(FACE_NAME[int(f)], p, rl) if np.isfinite(p) and np.isfinite(rl) else (np.nan, np.nan) for f, p, rl in zip(Q.face, Q.pitch, Q.roll)]; Q['rig_pitch_down_deg'] = [x[0] for x in tl]; Q['rig_roll_deg'] = [x[1] for x in tl]
    Q['query_source'] = [query_source(cfg, st) for st in Q.query_state]   # capability-specific provenance (recipe d1d): level / tilted / yaw labels are distinct; only the level label is a full query
    qs = save_parquet(Q, cam / 'query_states.parquet')
    rec = dict(stage='camera', written=now(), recipe_sha256=rsha, selftest=st, TA_absolute_azimuth=TA, TB_handedness=TB, TC_ordered_motion=TC, TD_track_bearing=TD, TE_tilt=TE, TF_geometry=TF, convention=conv, cohorts=inv['selection'].get('camera_cohorts'), cross_cohort_pairs_dropped=dropped, tilt_liveness=live, match_binding=mb, upstream_recipe_lineage_position=dict(inventory=lineage_pos),
               matcher_audit=dict(development=matcher_audit(M, cfg['absolute_azimuth']['min_inliers']), holdout=HO.get('matcher_audit'), effective_support=cfg['effective_support']), holdout_inspection='INSPECTED: outcomes first read under d1e (2026-10-26), re-evaluated under d1f / d1g and here; reported as an inspected cohort, never as uninspected',
               query_states=Q.query_state.value_counts().to_dict(), query_states_extraction_population=Q[Q.pano_id.isin(P[P.extraction_population].pano_id)].query_state.value_counts().to_dict(), query_sources=Q.query_source.value_counts().to_dict(), holdout=HO, features=dict(admitted_crops=len(have), admitted_panoramas=len(admitted_panos), denied_crops_never_read=int(len(denied)), pixel_identity_refused=len(unverified), production=prod, folder=str(cam / 'features')), outputs=dict(query_states_parquet=qs, admitted_population_parquet=adm), seconds=round(time.time() - t0, 1),
               limits=['the absolute convention rests on the order-free azimuth test (capture positions + image geometry); the ordered-motion and track-bearing tests assume the recorded capture-time order and only corroborate', 'the level-camera assumption is tested through the recorded rig tilt map; tilt is reported, never replaced by zero', 'raw Apple staging tars were deleted by the acquisition pipeline: replay of the reprojection is unavailable; the corrected crops and their sidecars are the evidence', 'resolve = metadata_nearest is donor metadata and never a measured pose'])
    outs = dict(query_states=cam / 'query_states.parquet', admitted_population=cam / 'admitted_population.parquet', pairs=cam / 'pairs.parquet', azimuth_observations=cam / 'azimuth_observations.parquet', tracks=cam / 'tracks.parquet', tilt=cam / 'tilt.parquet'); outs.update({k: cam / f'{k}.parquet' for k in ('holdout_pairs', 'holdout_azimuth_observations', 'holdout_tilt') if (cam / f'{k}.parquet').exists()})
    fm = {f.name: dict(npz=sha_file(f), sidecar=sha_file(sidecar_path(f))) for f in sorted((cam / 'features').glob('features_*.npz'))}; save_json(cam / 'features_manifest.json', dict(schema='encounter-feature-store-v2', binding=prod['binding'], shards=fm, keys=len(have))); outs['features_manifest'] = cam / 'features_manifest.json'   # the shard store this stage certified: downstream direct readers pin these digests (Codex d1 final review F3)
    rec['receipt'] = stage_receipt('camera', rsha, consumed, outs, CODE['camera'], root=cam); save_json(cam / 'camera.json', rec)
    log(json.dumps(dict(convention=conv, states=rec['query_states']), default=str)); return rec


_POOL_FEATS = None
def _init_feats(f):
    global _POOL_FEATS; _POOL_FEATS = f
def _match_pooled(item):
    a, b, fa, fb = item; return match_pose(_POOL_FEATS[a], _POOL_FEATS[b], fa, fb)
