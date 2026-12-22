"""Step 4a: qualify exact repeat views between the later captures and the eligible anchors (handoff section 4) with the existing CPU correspondence
implementation (place_model/eval2/correspondence.py: SIFT 1,000, ratio 0.75, RANSAC fundamental / homography 1.5 px 0.999, geometric when the better
model has >= 40 inliers and share >= 0.3, depth consistency through the essential matrix with the crop intrinsics and the 33 x 33 MoGe depth: median
relative depth error <= 0.15 over >= 15 points -> established). Candidates are prespecified: every (later panorama, anchor capture) pair within the
20 m search bound of the frozen inventory, every later crop against every anchor view. Added diagnostics per view pair: inlier spatial support
(occupied 8 x 8 cells, bounding-box area share on both sides), the F-vs-H model and a planar / repetitive-facade degeneracy flag, the inlier share as
change / occlusion evidence. Qualification of one view pair never qualifies siblings; both directions keep their own target view and query state.

Anchor side: the anchors' crops are read from the images ledger payloads and decoded in the BOUND teacher runtime (pixel digests verified before any
feature; a mismatch refuses the view), their SIFT features produced by scripts/encounter_data/feature_produce.py, their
33 x 33 depth from the r4 bundle; the anchors' recorded heading convention is tested with the same ORDER-FREE azimuth method (camera.py) on anchor-
anchor pairs of one day, as a separate cohort; the later side's reading must be reproduced for the anchor queries to be called qualified.

Recipe d2 (Codex d1 final review F1): the r4 pair task still runs and its outcome is kept as the RAW evidence (r4_* columns), but the qualification is
decided by the effective-support-v1 wrapper (encounter_data/effective.py): mutual, spatially de-duplicated one-to-one correspondences with
two-dimensional support on both images for BOTH F and H, before any geometry or depth support is counted; the depth check (frozen) receives the
effective inliers collapsed to unique depth-cell pairs. A pair's corresponding later view must also hold teacher cells (measured) for its geometry to
count as consumable support. Upstream stages are authenticated before any read (common.authenticate_upstream); the later store is opened against the
authenticated manifest identity; both feature readers require the full feature binding (the later one also the camera stage's certified store)."""
import hashlib, io, json, math, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq
from scipy.spatial import cKDTree
from .common import REPO, LANE, IMAGES, R4, CROP, N, sha_file, sha_bytes, save_json, save_parquet, save_npz, load_json, now, stage_receipt, stage_complete, upstream, authenticate_upstream, CODE
from . import camera as CM, effective as EF
from .later_features import LaterBundle, expected_identity

GRID = 33


def corr():
    p = str(LANE / 'place_model/eval2')
    if p not in sys.path: sys.path.insert(0, p)
    import correspondence as CR; return CR


def later_capture_id(pano): return f'later:{pano}'


# ------------------------------------------------------------------------------------------------------------------------ anchors: crops, features, depth
def anchor_views(P, log=print):
    """Eligible anchor views whose capture lies within the search bound of any extraction panorama (r4 views + ledger payload / camera metadata)."""
    V = pd.read_parquet(R4 / 'views.parquet'); A = V[V.provider == 'apple'].copy(); C = A.groupby('source_capture_group').agg(e=('camera_e', 'first'), n=('camera_n', 'first')).reset_index()
    E = P[P.extraction_population]; near = cKDTree(E[['lv95_e', 'lv95_n']].to_numpy(float)).query(C[['e', 'n']].to_numpy(float), k=1, distance_upper_bound=20.0)[0]; caps = set(C.source_capture_group[np.isfinite(near)])
    A = A[A.source_capture_group.isin(caps)].copy(); led = pq.read_table(IMAGES, columns=['observation_id', 'jpeg_sha256', 'pixel_sha256', 'payload_archive', 'payload_offset', 'payload_size', 'stored_width', 'stored_height', 'metadata_json', 'stored_hfov_deg'], filters=[('observation_id', 'in', A.observation_id.tolist())]).to_pandas()
    if set(led.observation_id) != set(A.observation_id): raise RuntimeError('ledger rows for the anchor views are incomplete')
    A = A.merge(led, on='observation_id', how='left', suffixes=('', '_ledger'))
    if not np.array_equal(A.pixel_sha256.values, A.pixel_sha256_ledger.values): raise RuntimeError('anchor pixel digests differ between the r4 views and the ledger')
    po = [json.loads(m).get('pano_orientation') or {} for m in A.metadata_json]; rs = [json.loads(m).get('resolve', '') for m in A.metadata_json]
    A['resolve'] = rs; A['heading'] = [float(p['heading']) if isinstance(p.get('heading'), (int, float)) else np.nan for p in po]; A['pitch'] = [float(p['pitch']) if isinstance(p.get('pitch'), (int, float)) else np.nan for p in po]; A['roll'] = [float(p['roll']) if isinstance(p.get('roll'), (int, float)) else np.nan for p in po]
    A['face'] = [CM_face(v) for v in A.provider_view]; A['fov_deg'] = A.stored_hfov_deg.astype(float); A['day'] = A.captured_at.str[:10]; log(f'anchors within the bound: {A.source_capture_group.nunique()} captures, {len(A)} views'); return A


def CM_face(provider_view):
    a, b = provider_view.split('.')[0].split('_')[:2]; which = provider_view.split('.')[1]; f = a if which == 'img1' else b; return int(f[4:])


def anchor_items(A):
    """Producer items for the eligible anchor views: the EXPECTED pixel identity is the images ledger's digest (equal to the r4 views' digest, asserted in anchor_views)."""
    return [dict(key=r.observation_id, archive_path=str(IMAGES.parent / r.payload_archive), offset_data=int(r.payload_offset), size=int(r.payload_size), expected_pixel_sha256=str(r.pixel_sha256), fov_deg=float(r.fov_deg) if np.isfinite(r.fov_deg) else np.nan, face_name=CM.FACE_NAME.get(int(r.face), ''), pitch=float(r.pitch) if np.isfinite(r.pitch) else np.nan, roll=float(r.roll) if np.isfinite(r.roll) else np.nan) for r in A.itertuples(index=False)]


def anchor_features(A, folder, workers=4, log=print):
    """Anchor SIFT through the bound-runtime producer (camera.produce_features, Codex d1-boundary F2): decode in the pinned attention_pass runtime, verify the
    ledger digest, refuse on mismatch (no features, never the alternate decode); shards holding keys outside A are retired unread."""
    return CM.produce_features(anchor_items(A), folder, workers, log)


def corr_features(*readers):
    """Adapter at the frozen correspondence boundary (Codex d1-boundary F3): place_model/eval2/correspondence._match_views consumes (keypoints, descriptors,
    pixel_ok) three-tuples; the new readers hold (keypoints, descriptors, sizes, verified) four-tuples. Only VERIFIED records cross; the rest are refused
    and counted. Returns (F3, refused)."""
    F = {}; refused = 0
    for rd in readers:
        for k, (kp, d, sz, ok) in rd.F.items():
            if ok: F[k] = (kp, d, True)
            else: refused += 1
    return F, refused


# ------------------------------------------------------------------------------------------------------------------------ pair tasks (raw r4 + effective)
_POOL = {}
R4_RAW = ('ratio_matches', 'inl_F', 'inl_H', 'model', 'inliers', 'share', 'geometric', 'reason')


def _pair_worker(item):
    """One candidate pano pair: the frozen r4 pair task (RAW outcome) and the effective-support-v1 task over the same view pairs (CR._G set before the fork)."""
    k, vps = item; CR = corr(); g = _POOL
    raw_summ, raw_res = CR._pair_task((k, vps, g['seed'])); eff_summ, eff_res = EF.pair_task(k, vps, CR._G['F'], g['rules'], g['eff'], g['seed'], CR._depth_check)
    return k, raw_summ, raw_res, eff_summ, eff_res


def check_rules(rules, CR):
    """The recipe rules must equal the frozen r4 RULES on every shared key (the raw outcome is the r4 matcher's, the effective one reuses its numbers)."""
    diff = {k: (rules[k], CR.RULES[k]) for k in ('ratio', 'ransac_px', 'confidence', 'min_inliers', 'min_inlier_share', 'depth_valid', 'max_median_rel_depth_err', 'min_depth_points', 'crop', 'grid') if rules.get(k) != CR.RULES[k]}
    if diff: raise RuntimeError(f'qualification rules differ from the frozen r4 matcher: {diff}')


# ------------------------------------------------------------------------------------------------------------------------ stage
def run(recipe, rsha, out, log=print, workers=4):
    import multiprocessing as mp
    out = Path(out); qd = out / 'qualify'; qd.mkdir(parents=True, exist_ok=True); cfg = recipe['qualification']; rules = cfg['rules']; eff = EF.settings(cfg['effective_support']); t0 = time.time()
    (inv, a_inv), (cam, a_cam), (tea, a_tea) = [authenticate_upstream(out, n, recipe, rsha, log) for n in ('inventory', 'camera', 'teacher')]   # Codex d1 final review F3: authenticate before any read
    pos = {n: a['lineage_position'] for n, a in (('inventory', a_inv), ('camera', a_cam), ('teacher', a_tea))}
    consumed = dict(upstream={n: dict(record_sha256=a['record_sha256'], outputs=a['outputs'], compatibility=a.get('compatibility')) for n, a in (('inventory', a_inv), ('camera', a_cam), ('teacher', a_tea))}, teacher=dict(manifest_sha256=tea['manifest_sha256'], teacher_index_sha256=tea['teacher_index_sha256']), effective_support=eff); rec = stage_complete(qd, 'qualify', rsha, consumed, log)
    if rec is not None: return rec
    P = pd.read_parquet(out / 'inventory' / 'later_panoramas.parquet'); R = pd.read_parquet(out / 'inventory' / 'later_records.parquet'); Q = pd.read_parquet(out / 'camera' / 'query_states.parquet').set_index('observation_id')
    store = LaterBundle(out / 'teacher', expected_identity(tea, a_tea)); A = anchor_views(P, log); aitems = anchor_items(A); have_a, prod_a = CM.produce_features(aitems, qd / 'anchor_features', workers, log); FA = CM.Features(qd / 'anchor_features', set(A.observation_id), identities={it['key']: CM.item_identity(it) for it in aitems}, binding=prod_a['binding'])
    anchors_unverified = [k for k in A.observation_id if k in FA and not FA[k][3]]; log(f'anchor features: {len(have_a)} views in the bound runtime {prod_a["runtime"]}; pixel identity refused for {len(anchors_unverified)}')
    E = P[P.extraction_population].reset_index(drop=True); L = R[R.record_admitted & R.pano_id.isin(E.pano_id)].copy(); L['status'] = [store.status(o) if o in store.by_obs else 'absent' for o in L.observation_id]
    ADM = pd.read_parquet(out / 'camera' / 'admitted_population.parquet'); fm = load_json(out / 'camera' / 'features_manifest.json')   # both receipt-bound (authenticated above)
    if fm['binding'] != prod_a['binding']: raise RuntimeError('anchor and later features were produced under different feature bindings: refused')
    litems = CM.feature_items(L[L.observation_id.isin(set(ADM.observation_id))]); FL = CM.Features(out / 'camera' / 'features', {it['key'] for it in litems}, admitted=set(ADM.observation_id), identities={it['key']: CM.item_identity(it) for it in litems}, binding=fm['binding'], store=fm)
    # candidate pano pairs within the bound (prespecified by the inventory's anchors; all anchors within 20 m of the later panorama)
    AC = A.groupby('source_capture_group').agg(e=('camera_e', 'first'), n=('camera_n', 'first'), pano=('provider_id', 'first'), day=('day', 'first'), campaign=('campaign_key', 'first'), component=('capture_component', 'first')).reset_index(); tree = cKDTree(AC[['e', 'n']].to_numpy(float))
    cand = []
    for r in E.itertuples(index=False):
        for j in tree.query_ball_point([r.lv95_e, r.lv95_n], 20.0): a = AC.iloc[j]; cand.append(dict(later_pano=r.pano_id, later_capture=later_capture_id(r.pano_id), anchor_capture=a.source_capture_group, anchor_pano=a.pano, dist_m=math.hypot(r.lv95_e - a.e, r.lv95_n - a.n), later_day=r.day, anchor_day=a.day, later_cohort=r.camera_cohort, anchor_component=a.component))
    Cand = pd.DataFrame(cand); log(f'candidate later-anchor pairs within 20 m: {len(Cand)} ({Cand.later_pano.nunique()} later panoramas, {Cand.anchor_capture.nunique()} anchors)')
    # correspondence state: features keyed by observation id, cameras from the crop FOV (pinhole, centre), depth from both stores
    CR = corr(); check_rules(rules, CR); F, refused = corr_features(FL, FA); log(f'correspondence boundary: {len(F)} verified records cross, {refused} unverified refused'); cam_of = {}; depth = {}
    for r in L.itertuples(index=False): cam_of[r.observation_id] = ((CROP / 2.0) / math.tan(math.radians(float(r.fov_deg)) / 2.0), CROP / 2.0, CROP / 2.0) if np.isfinite(r.fov_deg) else (None, None, None)
    for r in A.itertuples(index=False): cam_of[r.observation_id] = ((CROP / 2.0) / math.tan(math.radians(float(r.fov_deg)) / 2.0), CROP / 2.0, CROP / 2.0) if np.isfinite(r.fov_deg) else (None, None, None)
    for o in L.observation_id:
        if o in store.by_obs and store.status(o) == 'measured': z = store.npz_row(store.row_of(o), ['cell_depth', 'cell_valid']); depth[o] = (np.asarray(z['cell_depth'], np.float32), np.asarray(z['cell_valid'], np.float32))
        else: depth[o] = None
    sys.path.insert(0, str(LANE)); from biel_visual_graph import archive as AR; from encounter_field.common import BUNDLE_INDEX
    bundle = AR.Bundle(index_npz=BUNDLE_INDEX if Path(BUNDLE_INDEX).exists() else None)
    for o, br in zip(A.observation_id, A.bundle_row):
        try: z = bundle.npz_row(int(br), ['cell_depth', 'cell_valid']); depth[o] = (np.asarray(z['cell_depth'], np.float32), np.asarray(z['cell_valid'], np.float32))
        except Exception: depth[o] = None
    CR._G['F'] = F; CR._G['cam'] = cam_of; CR._G['depth'] = depth; seed = int(rules['seed']); _POOL.update(seed=seed, rules=rules, eff=eff)
    lv = {p: g for p, g in L.groupby('pano_id')}; av = {c: g for c, g in A.groupby('source_capture_group')}; jobs = []
    for k, c in enumerate(Cand.itertuples(index=False)):
        lviews = lv.get(c.later_pano); aviews = av.get(c.anchor_capture)
        if lviews is None or aviews is None: continue
        vps = [(lo, ao) for lo in lviews.observation_id for ao in aviews.observation_id if lo in F and ao in F]
        if vps: jobs.append((k, vps))
    VP, PR = [], []; t1 = time.time(); mismatch = 0; face_l = L.set_index('observation_id').face; face_a = A.set_index('observation_id').face
    with mp.get_context('fork').Pool(workers) as pool:
        for n, (k, raw_summ, raw_res, eff_summ, eff_res) in enumerate(pool.imap(_pair_worker, jobs, chunksize=4)):
            c = Cand.iloc[k]; em = {(r['gi_a'], r['gi_b']): r for r in eff_res}
            for r in raw_res:
                e = em[(r['gi_a'], r['gi_b'])]; mismatch += int(any(r[x] != e[f'raw_{x}'] for x in ('ratio_matches', 'inl_F', 'inl_H', 'inliers', 'geometric')))   # the wrapper's raw replica must equal the frozen matcher exactly
                VP.append(dict(pair_id=k, later_obs=r['gi_a'], anchor_obs=r['gi_b'], later_pano=c.later_pano, anchor_capture=c.anchor_capture, later_face=int(face_l[r['gi_a']]), anchor_face=int(face_a[r['gi_b']]), kp_a=r['kp_a'], kp_b=r['kp_b'], pixel_ok=r['pixel_ok'], **{f'r4_{x}': r[x] for x in R4_RAW},
                               **{x: e[x] for x in ('raw_unique_target', 'raw_max_target_reuse', 'raw_unique_source', 'eff_version', 'eff_tentative', 'eff_inl_F', 'eff_inl_H', 'eff_model', 'eff_inliers', 'eff_geometric', 'eff_reason', 'eff_cells_a', 'eff_cells_b', 'eff_extent_a_px', 'eff_extent_b_px', 'eff_bbox_a', 'eff_bbox_b')},
                               degenerate=bool(e['eff_inl_H'] >= e['eff_inl_F'] and min(e['eff_cells_a'], e['eff_cells_b']) < eff['min_cells']), later_query_state=str(Q.query_state.get(r['gi_a'], 'unknown'))))
            ca, cb = raw_summ.get('corresponding_gi_a'), raw_summ.get('corresponding_gi_b')   # the frozen consumer's integer sentinel -1 (no corresponding view) becomes '' in the string columns
            q = eff_summ['eff_status']; lo, ao = eff_summ['eff_corresponding_a'], eff_summ['eff_corresponding_b']
            PR.append(dict(pair_id=k, view_pairs=raw_summ['view_pairs'], later_pano=c.later_pano, later_capture=c.later_capture, anchor_capture=c.anchor_capture, anchor_pano=c.anchor_pano, dist_m=c.dist_m, later_day=c.later_day, anchor_day=c.anchor_day, later_cohort=c.later_cohort,
                           r4_status=raw_summ['status'], r4_reason=raw_summ.get('reason', ''), r4_inliers=raw_summ['inliers'], r4_depth_points=raw_summ.get('depth_points', 0), r4_median_rel_err=raw_summ.get('median_rel_err', np.nan), r4_corresponding_later_obs=str(ca) if isinstance(ca, str) else '', r4_corresponding_anchor_obs=str(cb) if isinstance(cb, str) else '',
                           qualification=q, qualification_reason=eff_summ['eff_reason'] or ('' if q in ('established',) else q), corresponding_later_obs=lo, corresponding_anchor_obs=ao, inliers=eff_summ['eff_inliers'], depth_points=eff_summ['eff_depth_points'], unique_depth_cells=eff_summ.get('eff_unique_depth_cells', 0), median_rel_err=eff_summ['eff_median_rel_err'], pose_inliers=eff_summ.get('eff_pose_inliers', 0), eff_version=eff['version']))
            if (n + 1) % 500 == 0: log(f'qualify: {n + 1}/{len(jobs)} pano pairs, {time.time() - t1:.0f} s')
    if mismatch: raise RuntimeError(f'{mismatch} view pairs: the raw replica of the effective wrapper differs from the frozen r4 matcher: refused')
    V = pd.DataFrame(VP); S = pd.DataFrame(PR)
    if len(S):
        meas = {o for o in L.observation_id if o in store.by_obs and store.status(o) == 'measured'}
        S['corresponding_later_measured'] = [bool(o) and o in meas for o in S.corresponding_later_obs]; S['consumable_support'] = S.qualification.isin(['established', 'geometric_only']) & S.corresponding_later_measured   # Codex d1 final review: geometry on a mask-excluded (feature-less) view is evidence, not consumable support
        S['demoted_by_effective_support'] = S.r4_status.isin(['established', 'geometric_only']) & ~S.qualification.isin(['established', 'geometric_only'])
    save_parquet(V, qd / 'view_pairs.parquet'); save_parquet(S, qd / 'pairs.parquet')
    # anchor convention cohort: order-free azimuth on anchor-anchor pairs of one day within 2..15 m (measured orientation only)
    Aok = A[(A.resolve == 'metadata') & np.isfinite(A.heading)]; AP = Aok.groupby('source_capture_group').agg(lv95_e=('camera_e', 'first'), lv95_n=('camera_n', 'first'), heading=('heading', 'first'), day=('day', 'first')).reset_index().rename(columns={'source_capture_group': 'pano_id'}); AP['camera_cohort'] = 'anchors'; AP['camera_component'] = AP.pano_id
    ap, _ = CM.distance_pairs(AP) if len(AP) > 1 else (pd.DataFrame(), 0); ap = ap[ap.day_a == ap.day_b] if len(ap) else ap; byf = {c: g.set_index('face') for c, g in Aok.groupby('source_capture_group')}; obs = []
    for pr in ap.itertuples(index=False):
        Aa, Ab = byf.get(pr.pano_a), byf.get(pr.pano_b)
        if Aa is None or Ab is None: continue
        for face in (0, 1, 2, 3):
            if face not in Aa.index or face not in Ab.index: continue
            a, b = Aa.loc[face], Ab.loc[face]
            if a.observation_id not in FA or b.observation_id not in FA: continue
            m = CM.match_pose(FA[a.observation_id], FA[b.observation_id], float(a.fov_deg), float(b.fov_deg))
            if not m['ok'] or m['n_inl'] < recipe['camera']['absolute_azimuth']['min_inliers'] or abs(m['cy']) > 0.5: continue
            obs.append(dict(pano=pr.pano_a, face=face, cohort='anchors', day=pr.day_a, heading_rad=pr.heading_a, az_obs_deg=float(CM.wrap_deg(pr.phi_ab_deg - CM.az_of((m['cx'], m['cy'], m['cz'])))), dist_m=pr.dist_m, n_inl=m['n_inl']))
            obs.append(dict(pano=pr.pano_b, face=face, cohort='anchors', day=pr.day_b, heading_rad=pr.heading_b, az_obs_deg=float(CM.wrap_deg(pr.phi_ab_deg + 180.0 - CM.az_of((m['cbx'], m['cby'], m['cbz'])))), dist_m=pr.dist_m, n_inl=m['n_inl']))
    AO = pd.DataFrame(obs); save_parquet(AO, qd / 'anchor_azimuth_observations.parquet'); anc = CM.azimuth_scores(AO, recipe['camera']['absolute_azimuth']) if len(AO) else dict(readings={}, best=None, supported=False, pairs=0)
    later_reading = cam['convention']['resolved_reading']; pf = anc.get('readings', {}).get(later_reading, {}).get('per_face_supported', {}) if later_reading else {}
    anc['faces_supported'] = sorted(f for f, ok in pf.items() if ok and anc.get('best') == later_reading); anc['faces_qualified'] = sorted(set(anc['faces_supported']) & set(cam['convention'].get('qualified_faces', []))); anc['same_reading_as_later'] = bool(anc.get('best') == later_reading and anc['faces_qualified']); anc['later_reading'] = later_reading
    log(f'anchor convention: best {anc.get("best")} supported {anc["supported"]} on {anc["pairs"]} observations; same reading as later: {anc["same_reading_as_later"]}')
    # anchor query states (per view) under the anchors' own test
    s_name, o_name = (later_reading.split(' | ') if later_reading else (None, None)); sgn = CM.SIGNS.get(s_name, np.nan); off = CM.OFFSETS.get(o_name, CM.OFFSETS['H1_back_front_left_right']); lim = recipe['camera']['qualification']['level_limit_deg']; st, az = [], []
    for r in A.itertuples(index=False):
        if r.resolve != 'metadata' or not np.isfinite(r.heading) or not np.isfinite(r.pitch) or not np.isfinite(r.roll) or not np.isfinite(r.fov_deg) or r.fov_deg < 30: st.append('missing_orientation' if r.resolve == 'metadata' else ('fallback_fov' if r.resolve == 'fallback_fov' else 'missing_orientation')); az.append(np.nan); continue
        if CM.FACE_NAME[int(r.face)] not in anc['faces_qualified']: st.append('metadata_unverified'); az.append(np.nan); continue
        p, rl = CM.recorded_tilt(CM.FACE_NAME[int(r.face)], r.pitch, r.roll); st.append(('qualified_level' if (abs(p) <= lim and abs(rl) <= lim) else 'qualified_tilted') if cam['convention']['tilt_map_supported'] else 'qualified_yaw'); az.append((sgn * (math.degrees(r.heading) + off[int(r.face)])) % 360.0)
    AQ = A[['observation_id', 'source_capture_group', 'provider_id', 'bundle_row', 'face', 'image_type', 'provider_view', 'fov_deg', 'heading', 'pitch', 'roll', 'resolve', 'day', 'split', 'block', 'camera_e', 'camera_n', 'captured_at', 'campaign_key', 'capture_component', 'pixel_sha256', 'sample_key']].copy(); AQ['query_state'] = st; AQ['azimuth_cw_deg'] = az
    AQ['query_source'] = [CM.query_source(recipe['camera'], x) for x in AQ.query_state]; save_parquet(AQ, qd / 'anchor_query_states.parquet')   # capability-specific labels (recipe d1d)
    examples(V, S, L, A, F, qd / 'examples', rules, eff, log)
    rec = dict(stage='qualify', written=now(), recipe_sha256=rsha, rules=rules, effective_support=eff, diagnostics=cfg['diagnostics'], candidates=dict(pano_pairs=int(len(Cand)), later_panoramas=int(Cand.later_pano.nunique()) if len(Cand) else 0, anchors=int(Cand.anchor_capture.nunique()) if len(Cand) else 0, view_pairs=int(len(V))),
               r4_raw_status=S.r4_status.value_counts().to_dict() if len(S) else {}, qualification=S.qualification.value_counts().to_dict() if len(S) else {}, reasons=S.qualification_reason.str.split(';').str[0].value_counts().head(12).to_dict() if len(S) else {}, degenerate_view_pairs=int(V.degenerate.sum()) if len(V) else 0,
               demoted_by_effective_support=int(S.demoted_by_effective_support.sum()) if len(S) else 0, r4_established_demoted=S[(S.r4_status == 'established') & (S.qualification != 'established')][['pair_id', 'later_pano', 'anchor_capture', 'qualification', 'qualification_reason']].to_dict('records') if len(S) else [], consumable_support=int(S.consumable_support.sum()) if len(S) else 0, qualified_not_consumable=S[S.qualification.isin(['established', 'geometric_only']) & ~S.consumable_support][['pair_id', 'later_capture', 'corresponding_later_obs', 'qualification']].to_dict('records') if len(S) else [], raw_replica_mismatches=mismatch,
               view_pairs_r4_geometric=int(V.r4_geometric.sum()) if len(V) else 0, view_pairs_effective_geometric=int(V.eff_geometric.sum()) if len(V) else 0, view_pairs_r4_geometric_fewer_distinct_targets_than_40=int((V.r4_geometric & (V.raw_unique_target < rules['min_inliers'])).sum()) if len(V) else 0,
               established=int((S.qualification == 'established').sum()) if len(S) else 0, established_later_panoramas=int(S.loc[S.qualification == 'established', 'later_pano'].nunique()) if len(S) else 0, established_anchors=int(S.loc[S.qualification == 'established', 'anchor_capture'].nunique()) if len(S) else 0,
               established_by_later_day=S[S.qualification == 'established'].groupby('later_day').size().astype(int).to_dict() if len(S) else {}, established_by_later_query_state=V[V.eff_geometric].later_query_state.value_counts().to_dict() if len(V) else {}, anchor_convention=anc, anchor_query_states=AQ.query_state.value_counts().to_dict(),
               later_rows_measured=int((L.status == 'measured').sum()), later_rows_mask_excluded=int((L.status == 'mask_excluded').sum()), anchor_features=dict(views=int(len(A)), pixel_identity_refused=len(anchors_unverified), production=prod_a), correspondence_boundary=dict(verified_records=len(F), unverified_refused=refused, later_loaded=len(FL.F), anchors_loaded=len(FA.F)), seconds=round(time.time() - t0, 1), statement=cfg['statement'], upstream_recipe_lineage_position=pos)
    rec['receipt'] = stage_receipt('qualify', rsha, consumed, dict(view_pairs=qd / 'view_pairs.parquet', pairs=qd / 'pairs.parquet', anchor_query_states=qd / 'anchor_query_states.parquet', anchor_azimuth_observations=qd / 'anchor_azimuth_observations.parquet'), CODE['qualify'], root=qd); save_json(qd / 'qualify.json', rec)
    log(json.dumps({k: rec[k] for k in ('r4_raw_status', 'qualification', 'established', 'established_later_panoramas', 'established_anchors', 'demoted_by_effective_support', 'consumable_support', 'anchor_query_states')}, default=str)); return rec


def example_groups(S, n_each=4):
    """Contact-sheet groups selected by the FINAL qualification (never the raw r4 status): established, geometric_only, depth_failed, and the pairs the
    effective-support guard demoted from a raw established / geometric_only verdict."""
    return {label: sub.head(n_each) for label, sub in (('established', S[S.qualification == 'established']), ('geometric_only', S[S.qualification == 'geometric_only']), ('depth_failed', S[S.qualification == 'depth_failed']), ('demoted_by_effective_support', S[S.demoted_by_effective_support]))}


def examples(V, S, L, A, F3, folder, rules, eff, log=print, n_each=4):
    """Photographic examples (inspection evidence, not a statistic) selected by the FINAL qualification (Codex d1 final review: d1 selected the raw
    status, so two demoted pairs were labelled established): established, geometric_only, depth_failed, and pairs DEMOTED by the effective-support
    guard; every sheet names the final and the raw r4 verdict. Green = effective (one-to-one) inliers, red = raw r4 inliers of the same view pair."""
    try:
        from PIL import Image, ImageDraw
    except ImportError: return
    folder.mkdir(parents=True, exist_ok=True); lv = L.set_index('observation_id'); av = A.set_index('observation_id'); done = 0; CR = corr()
    if not len(S): return
    for label, sub in example_groups(S, n_each).items():
        for i, r in enumerate(sub.itertuples(index=False)):
            lo, ao = (r.corresponding_later_obs, r.corresponding_anchor_obs) if r.corresponding_later_obs else (r.r4_corresponding_later_obs, r.r4_corresponding_anchor_obs)
            if not lo or not ao or lo not in lv.index or ao not in av.index: continue
            a = lv.loc[lo]; b = av.loc[ao]
            try:
                ia = Image.open(io.BytesIO(CM.read_crop(a.archive_path, a.offset_data, a['size']))).convert('RGB'); ib = Image.open(io.BytesIO(CM.read_crop(str(IMAGES.parent / b.payload_archive), b.payload_offset, b.payload_size))).convert('RGB')
            except Exception: continue
            im = Image.new('RGB', (CROP * 2 + 10, CROP + 36), (255, 255, 255)); im.paste(ia, (0, 36)); im.paste(ib, (CROP + 10, 36)); d = ImageDraw.Draw(im)
            d.text((4, 2), f'FINAL {r.qualification} | raw r4 {r.r4_status} | effective inliers {int(r.inliers)} (raw {int(r.r4_inliers)}) | dist {r.dist_m:.1f} m', fill=(0, 0, 0)); d.text((4, 16), f'later {a.pano_id} face {int(a.face)} | anchor {b.provider_id} face {int(b.face)} | {str(r.qualification_reason)[:110]}', fill=(0, 0, 0))
            if lo in F3 and ao in F3:
                CR._G['F'] = {lo: F3[lo], ao: F3[ao]}; _, raw_pts = CR._match_views(lo, ao, int(rules['seed'])); _, eff_pts, _ = EF.match(F3[lo][0], F3[lo][1], F3[ao][0], F3[ao][1], rules, eff, int(rules['seed']))
                for pts, col in ((raw_pts, (255, 0, 0)), (eff_pts, (0, 200, 0))):
                    if pts is None: continue
                    for (x1, y1), (x2, y2) in zip(pts[0], pts[1]): d.ellipse((x1 - 2, y1 + 34, x1 + 2, y1 + 38), outline=col); d.ellipse((CROP + 10 + x2 - 2, y2 + 34, CROP + 10 + x2 + 2, y2 + 38), outline=col)
            im.save(folder / f'{label}_{i:02d}.jpg', quality=85); done += 1
    log(f'examples: {done} contact sheets (selected by final qualification)')
