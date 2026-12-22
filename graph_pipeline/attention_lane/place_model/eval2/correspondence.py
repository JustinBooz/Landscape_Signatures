"""Cross-capture correspondence check: retrieval contract §8 (v2/biel_retrieval_evaluation_contract_20260930.md, registered 2026-10-02
14:40), run under registration Addendum 10 (user 2026-10-12 12:57). CPU only; every stage resumes from its own output.

  candidates  capture points (one panorama, one Mapillary image, one photograph) among the 30,000 matched rows; pairs within 5 m from
              different providers, or one provider in different months; every view of one point against every view of the other
              (headings are not used: user 2026-08-27, heading metadata unreliable)
  features    SIFT (1,000) on the exact 518 x 518 crops the extractor saw (the stream's own decode; pixel sha256 checked against the
              native store row)
  match       per capture-point pair: ratio test 0.75; RANSAC fundamental matrix and homography (1.5 px, 0.999); geometric when the
              better model has >= 40 inliers and inlier share >= 0.3 of the ratio-test matches; the view pair with most inliers is
              the pair's corresponding view pair. Depth consistency on that view pair where both crops have a known field of view and
              MoGe 33 x 33 depth: relative pose from the essential matrix of the inliers (normalised coordinates), depths at the
              inliers' cells (validity >= 0.5) read as depth along the optical axis, the translation scale fitted by least squares,
              established when the median relative depth error <= 0.15 over >= 15 points. Status: established / depth_failed /
              geometric_only / geometric_failed, with reasons.
  stats       (separate stage) persistence and retrieval without judges over established pairs, same-year and across-year apart.
"""
import argparse, glob, hashlib, json, math, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path('/home/jubooz/landscape_signatures')
ROOT = REPO / 'graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929'
NATIVE = Path('/media/jubooz/DISK_3/biel_native33')
PROVIDER = {'apple': 'apple', 'google': 'google', 'flickr': 'flickr', 'commons': 'commons', 'mapillary_sequence': 'mapillary',
            'mapillary_pano': 'mapillary', 'mapillary_pano_ch': 'mapillary', 'mapillary_expansion': 'mapillary'}
PANORAMA = {'apple', 'google', 'mapillary_pano', 'mapillary_pano_ch'}   # sample_key = <panorama id>_<a>_<b>: the panorama is the capture point
RULES = dict(radius_m=5.0, sift_features=1000, ratio=0.75, ransac_px=1.5, confidence=0.999, min_inliers=40, min_inlier_share=0.3,
             depth_valid=0.5, max_median_rel_depth_err=0.15, min_depth_points=15, min_established=200, block_m=500, crop=518, grid=33)
def log(m): print(f'[corr {time.strftime("%m-%d %H:%M:%S")}] {m}', flush=True)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def month_of(v):
    s = str(v)
    if s.isdigit(): return pd.Timestamp(int(s), unit='ms' if len(s) >= 12 else 's').strftime('%Y-%m')
    return s[:7]


def capture_point(source, key):
    return PROVIDER[source] + ':' + ('_'.join(key.split('_')[:-2]) if source in PANORAMA else key)


def views_table(rows_file):
    c = pd.read_parquet(ROOT / 'candidates.parquet', columns=['global_index', 'source', 'sample_key', 'image_type', 'lv95_easting', 'lv95_northing', 'capture_date'])
    rows = np.loadtxt(rows_file, dtype=np.int64); v = c[c.global_index.isin(rows)].copy()
    assert len(v) == len(rows), (len(v), len(rows))
    v['provider'] = v.source.map(PROVIDER); assert v.provider.notna().all(), set(v.source[v.provider.isna()])
    v['cp'] = [capture_point(s, k) for s, k in zip(v.source, v.sample_key)]; v['month'] = v.capture_date.map(month_of)
    return v.sort_values('global_index').reset_index(drop=True)


def stage_candidates(a):
    from scipy.spatial import cKDTree
    v = views_table(a.rows_file)
    cp = v.groupby('cp').agg(provider=('provider', 'first'), month=('month', 'first'), n_months=('month', 'nunique'), e=('lv95_easting', 'mean'),
                             n=('lv95_northing', 'mean'), spread=('lv95_easting', lambda x: float(x.max() - x.min())), views=('global_index', 'size')).reset_index()
    tree = cKDTree(cp[['e', 'n']].to_numpy()); pairs = np.array(sorted(tree.query_pairs(RULES['radius_m'])), dtype=np.int64).reshape(-1, 2)
    A, B = cp.iloc[pairs[:, 0]].reset_index(drop=True), cp.iloc[pairs[:, 1]].reset_index(drop=True)
    keep = (A.provider.to_numpy() != B.provider.to_numpy()) | (A.month.to_numpy() != B.month.to_numpy())
    P = pd.DataFrame(dict(cp_a=A.cp, cp_b=B.cp, provider_a=A.provider, provider_b=B.provider, month_a=A.month, month_b=B.month,
                          dist_m=np.hypot(A.e - B.e, A.n - B.n)))[keep].reset_index(drop=True)
    P['pair_id'] = np.arange(len(P)); P['providers'] = ['-'.join(sorted(x)) for x in zip(P.provider_a, P.provider_b)]; P['same_year'] = P.month_a.str[:4] == P.month_b.str[:4]
    P['block'] = [f'{int(e // RULES["block_m"])}_{int(n // RULES["block_m"])}' for e, n in zip(*(cp.set_index('cp').loc[P.cp_a, k].to_numpy() for k in ('e', 'n')))]
    members = v.groupby('cp').global_index.apply(list).to_dict()
    VP = pd.DataFrame([(p, ga, gb) for p, x, y in zip(P.pair_id, P.cp_a, P.cp_b) for ga in members[x] for gb in members[y]], columns=['pair_id', 'gi_a', 'gi_b'])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); v.to_parquet(out / 'views.parquet', index=False); cp.to_parquet(out / 'capture_points.parquet', index=False)
    P.to_parquet(out / 'pairs.parquet', index=False); VP.to_parquet(out / 'view_pairs.parquet', index=False)
    s = dict(stage='candidates', rows=len(v), capture_points=len(cp), capture_points_multi_month=int((cp.n_months > 1).sum()), max_point_spread_m=float(cp.spread.max()),
             pairs=len(P), view_pairs=len(VP), views_in_pairs=int(len(set(VP.gi_a) | set(VP.gi_b))), pairs_by_providers=P.providers.value_counts().to_dict(),
             same_year_pairs=int(P.same_year.sum()), registered_sizing=dict(pairs=1640, apple_google=1359, view_pairs=11867), rules=RULES,
             rows_file=a.rows_file, rows_sha256=sha(a.rows_file), code_sha256=sha(__file__))
    (out / 'candidates.json').write_text(json.dumps(s, indent=1)); log(json.dumps({k: s[k] for k in ('capture_points', 'pairs', 'view_pairs', 'views_in_pairs', 'pairs_by_providers', 'same_year_pairs')}))


def native_rows():
    """global_index -> (tokens npz, row, pixel_sha256, done) of the native store."""
    out = {}
    for f in sorted((NATIVE / 'tokens').glob('*.npz')):
        z = np.load(f); gi, ps, dn = z['global_index'], z['pixel_sha256'], z['done']
        for r, (g, p, d) in enumerate(zip(gi, ps, dn)): out[int(g)] = (str(f), r, str(p), bool(d))
    return out


def _sift(img_chw):
    import cv2
    g = cv2.cvtColor(np.ascontiguousarray(img_chw.transpose(1, 2, 0)), cv2.COLOR_RGB2GRAY)
    kp, d = cv2.SIFT_create(nfeatures=RULES['sift_features']).detectAndCompute(g, None)
    if d is None: return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.uint8)
    return np.array([k.pt for k in kp], np.float32) + 0.5, np.clip(np.rint(d), 0, 255).astype(np.uint8)   # +0.5: OpenCV pixel centres -> continuous crop coordinates (cx_crop = 259 = centre)


CROPS_DIR = Path('/media/jubooz/DISK_4/biel_correspondence_crops_20261012')   # decoded crops (scratch for the features stage; ~7 GB)


def stage_decode(a):
    """Run in the dinotxt environment, the one the native extraction decoded in (its pixel sha256 are the identity)."""
    sys.path[:0] = [str(REPO / 'scripts/archive_ingestion'), str(REPO / 'graph_pipeline/attention_lane/native33')]
    import extract_vitl_patch_stream as X
    from crop_cache import cached_index
    import PIL
    out = Path(a.out); CROPS_DIR.mkdir(parents=True, exist_ok=True); done = CROPS_DIR / 'decode.json'
    if done.exists(): log('decode: done'); return
    VP = pd.read_parquet(out / 'view_pairs.parquet'); need = np.array(sorted(set(VP.gi_a) | set(VP.gi_b)), np.int64); pos = {int(g): i for i, g in enumerate(need)}
    idx = cached_index(); idx = idx[idx.global_index.isin(set(need.tolist()))]; nat = native_rows()
    M = np.lib.format.open_memmap(CROPS_DIR / 'crops_u8.npy', mode='w+', dtype=np.uint8, shape=(len(need), 3, 518, 518)); ok = np.zeros(len(need), bool); have = np.zeros(len(need), bool)
    for shard, sub in idx.groupby('cache_shard'):
        sub = sub.reset_index(drop=True); wanted = {m: i for i, m in enumerate(sub.member)}
        for rows, x in X.decoded_batches(str(NATIVE / 'crops' / shard), wanted, 64, a.workers):
            if rows == 'failed': continue
            x = x.numpy()
            for j, i in enumerate(rows):
                gi = int(sub.global_index[i]); k = pos[gi]; M[k] = x[j]; have[k] = True
                ok[k] = gi in nat and nat[gi][2] == hashlib.sha256(np.ascontiguousarray(x[j]).tobytes()).hexdigest()
        log(f'decode {shard}: {len(sub)} views')
    M.flush(); np.save(CROPS_DIR / 'global_index.npy', need); np.save(CROPS_DIR / 'pixel_ok.npy', ok); np.save(CROPS_DIR / 'decoded.npy', have)
    s = dict(stage='decode', views=len(need), decoded=int(have.sum()), pixel_identity=int(ok.sum()), pillow=PIL.__version__, python=sys.executable, code_sha256=sha(__file__))
    done.write_text(json.dumps(s, indent=1)); log(json.dumps(s))


def stage_features(a):
    out = Path(a.out); fd = out / 'features'; fd.mkdir(exist_ok=True)
    VP = pd.read_parquet(out / 'view_pairs.parquet'); need = set(VP.gi_a) | set(VP.gi_b); dec = json.loads((CROPS_DIR / 'decode.json').read_text())
    G = np.load(CROPS_DIR / 'global_index.npy'); OK = np.load(CROPS_DIR / 'pixel_ok.npy'); HV = np.load(CROPS_DIR / 'decoded.npy'); M = np.load(CROPS_DIR / 'crops_u8.npy', mmap_mode='r')
    assert set(G.tolist()) == need, 'decoded crops do not cover the view pairs'; mism = int((HV & ~OK).sum()); missing = int((~HV).sum())
    for c0 in range(0, len(G), 1000):
        dst = fd / f'features_{c0 // 1000:03d}.npz'
        if dst.exists(): continue
        kps, ds, ok = {}, {}, {}
        for k in range(c0, min(c0 + 1000, len(G))):
            if HV[k]: gi = int(G[k]); kps[gi], ds[gi] = _sift(np.asarray(M[k])); ok[gi] = bool(OK[k])
        g = np.array(sorted(kps), np.int64); off = np.cumsum([0] + [len(kps[i]) for i in g]); psha = {i: '' for i in g}
        np.savez(str(dst) + '.tmp.npz', global_index=g, offsets=off, kp=np.concatenate([kps[i] for i in g]) if len(g) else np.zeros((0, 2), np.float32),
                 desc=np.concatenate([ds[i] for i in g]) if len(g) else np.zeros((0, 128), np.uint8), pixel_ok=np.array([ok[i] for i in g]), pixel_sha256=np.array([psha[i] for i in g], 'U64'))
        os.replace(str(dst) + '.tmp.npz', dst); log(f'features {dst.name}: {len(g)} views, {int(off[-1])} keypoints')
    have = sum(len(np.load(f)['global_index']) for f in fd.glob('*.npz'))
    s = dict(stage='features', views_needed=len(need), views_with_features=have, not_decoded=missing, pixel_identity_failures=mism, decode=dec, code_sha256=sha(__file__))
    (out / 'features.json').write_text(json.dumps(s, indent=1)); log(json.dumps(s))


_G = {}
def _load_view_data(out):
    F = {}
    for f in sorted((Path(out) / 'features').glob('*.npz')):
        z = np.load(f); g, off, kp, d, ok = z['global_index'], z['offsets'], z['kp'], z['desc'], z['pixel_ok']
        for j, gi in enumerate(g): F[int(gi)] = (kp[off[j]:off[j + 1]], d[off[j]:off[j + 1]], bool(ok[j]))
    cam = {}
    for f in sorted((ROOT / 'store').glob('*.sidecar.parquet')):
        s = pd.read_parquet(f, columns=['global_index', 'camera_json'])
        for gi, cj in zip(s.global_index, s.camera_json):
            if gi in F and isinstance(cj, str): c = json.loads(cj); cam[int(gi)] = (c.get('f_crop_px'), c.get('cx_crop'), c.get('cy_crop'))
    nat = native_rows(); depth = {}
    for f, sub in pd.DataFrame([(g, *nat[g][:2]) for g in F if g in nat], columns=['gi', 'f', 'r']).groupby('f'):
        z = np.load(f); cd, cv, dn = z['cell_depth'], z['cell_valid'], z['done']
        for gi, r in zip(sub.gi, sub.r): depth[int(gi)] = (cd[r], cv[r]) if dn[r] else None
    return F, cam, depth


def _init(out):
    _G['F'], _G['cam'], _G['depth'] = _load_view_data(out)


def _match_views(ga, gb, seed):
    import cv2
    F = _G['F']; ka, da, oka = F[ga]; kb, db, okb = F[gb]
    r = dict(gi_a=ga, gi_b=gb, kp_a=len(ka), kp_b=len(kb), pixel_ok=oka and okb, ratio_matches=0, inl_F=0, inl_H=0, model='', inliers=0, share=0.0, geometric=False, reason='')
    if len(ka) < 8 or len(kb) < 8: r['reason'] = 'too_few_keypoints'; return r, None
    m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da.astype(np.float32), db.astype(np.float32), k=2)
    good = [x[0] for x in m if len(x) == 2 and x[0].distance < RULES['ratio'] * x[1].distance]; r['ratio_matches'] = len(good)
    if len(good) < 8: r['reason'] = 'too_few_ratio_matches'; return r, None
    p1 = ka[[g.queryIdx for g in good]].astype(np.float64); p2 = kb[[g.trainIdx for g in good]].astype(np.float64)
    def robust(fn):   # OpenCV raises on some degenerate point sets (seen 2026-10-12 in the control): a failed fit
        try: return fn()
        except cv2.error: return None, None
    cv2.setRNGSeed(seed); Fm, mF = robust(lambda: cv2.findFundamentalMat(p1, p2, cv2.FM_RANSAC, RULES['ransac_px'], RULES['confidence']))
    cv2.setRNGSeed(seed); Hm, mH = robust(lambda: cv2.findHomography(p1, p2, cv2.RANSAC, RULES['ransac_px'], confidence=RULES['confidence']))
    if Fm is None or Fm.shape != (3, 3): mF = None   # a failed fit returns an undefined mask (seen 2026-10-12: 10,234 'inliers' of 96 matches)
    if Hm is None: mH = None
    r['inl_F'] = int((mF.ravel() == 1).sum()) if mF is not None else 0; r['inl_H'] = int((mH.ravel() == 1).sum()) if mH is not None else 0
    use_F = r['inl_F'] >= r['inl_H']; mask = (mF if use_F else mH); r['model'] = 'F' if use_F else 'H'; r['inliers'] = max(r['inl_F'], r['inl_H'])
    r['share'] = r['inliers'] / len(good); r['geometric'] = r['inliers'] >= RULES['min_inliers'] and r['share'] >= RULES['min_inlier_share']
    if not r['geometric']: r['reason'] = 'below_inliers' if r['inliers'] < RULES['min_inliers'] else 'below_inlier_share'
    sel = (mask.ravel() == 1) if mask is not None else np.zeros(len(good), bool)
    return r, (p1[sel], p2[sel])


def _depth_check(ga, gb, pts, seed):
    import cv2
    ca, cb = _G['cam'].get(ga), _G['cam'].get(gb); da, db = _G['depth'].get(ga), _G['depth'].get(gb)
    d = dict(depth_status='', depth_reason='', depth_points=0, median_rel_err=np.nan, scale=np.nan, pose_inliers=0)
    if ca is None or cb is None or ca[0] is None or cb[0] is None: d['depth_reason'] = 'field_of_view_unknown'; return d
    if da is None or db is None: d['depth_reason'] = 'no_depth'; return d
    p1, p2 = pts; n1 = np.c_[(p1[:, 0] - ca[1]) / ca[0], (p1[:, 1] - ca[2]) / ca[0]]; n2 = np.c_[(p2[:, 0] - cb[1]) / cb[0], (p2[:, 1] - cb[2]) / cb[0]]
    cv2.setRNGSeed(seed)
    try: E, mE = cv2.findEssentialMat(n1, n2, focal=1.0, pp=(0.0, 0.0), method=cv2.RANSAC, prob=RULES['confidence'], threshold=RULES['ransac_px'] / (0.5 * (ca[0] + cb[0])))
    except cv2.error: E = None
    if E is None or E.shape != (3, 3): d['depth_reason'] = 'no_essential_matrix'; return d
    n_ok, R, t, mP = cv2.recoverPose(E, n1, n2, focal=1.0, pp=(0.0, 0.0), mask=mE.copy()); sel = mP.ravel() == 255 if mP.max() > 1 else mP.ravel() == 1; d['pose_inliers'] = int(sel.sum())
    g, c = RULES['grid'], RULES['crop']; cell = lambda p: (np.clip((p[:, 1] * g / c).astype(int), 0, g - 1), np.clip((p[:, 0] * g / c).astype(int), 0, g - 1))
    ra, ka = cell(p1); rb, kb = cell(p2); za, va = da[0][ra, ka], da[1][ra, ka]; zb, vb = db[0][rb, kb], db[1][rb, kb]
    ok = sel & (va >= RULES['depth_valid']) & (vb >= RULES['depth_valid']) & np.isfinite(za) & np.isfinite(zb) & (za > 0) & (zb > 0); d['depth_points'] = int(ok.sum())
    if ok.sum() < RULES['min_depth_points']: d['depth_status'] = 'geometric_only'; d['depth_reason'] = 'fewer_than_15_valid_points'; return d
    XA = za[ok, None] * np.c_[n1[ok], np.ones(ok.sum())]; rz = XA @ R[2]; tz = float(t[2, 0])
    s = float(np.mean(zb[ok] - rz) / tz) if abs(tz) > 1e-9 else 0.0; pred = rz + s * tz; err = np.abs(pred - zb[ok]) / zb[ok]
    d['scale'] = s; d['median_rel_err'] = float(np.median(err))
    d['depth_status'] = 'established' if d['median_rel_err'] <= RULES['max_median_rel_depth_err'] else 'depth_failed'
    if d['depth_status'] == 'depth_failed': d['depth_reason'] = 'median_relative_depth_error_above_0.15'
    return d


def _pair_task(args):
    pid, vps, seed = args; res = []; best = None
    for ga, gb in vps:
        r, pts = _match_views(ga, gb, seed); r['pair_id'] = pid; res.append(r)
        if pts is not None and (best is None or r['inliers'] > best[0]['inliers']): best = (r, pts)
    summ = dict(pair_id=pid, view_pairs=len(vps), corresponding_gi_a=-1, corresponding_gi_b=-1, inliers=0, share=0.0, geometric=False, status='geometric_failed', reason='')
    if best is not None:
        r, pts = best; summ.update(corresponding_gi_a=r['gi_a'], corresponding_gi_b=r['gi_b'], inliers=r['inliers'], share=r['share'], geometric=r['geometric'], pixel_ok=r['pixel_ok'])
    geo = [r for r in res if r['geometric']]
    if geo:
        r = max(geo, key=lambda x: x['inliers']); summ.update(corresponding_gi_a=r['gi_a'], corresponding_gi_b=r['gi_b'], inliers=r['inliers'], share=r['share'], geometric=True, pixel_ok=r['pixel_ok'])
        _, pts = _match_views(r['gi_a'], r['gi_b'], seed); d = _depth_check(r['gi_a'], r['gi_b'], pts, seed); summ.update(d)
        summ['status'] = d['depth_status'] or 'geometric_only'; summ['reason'] = d['depth_reason']
    else:
        reasons = pd.Series([r['reason'] for r in res]).value_counts(); summ['reason'] = reasons.index[0] if len(reasons) else 'no_view_pairs'
    return summ, res


def stage_match(a):
    import multiprocessing as mp
    out = Path(a.out); dst = out / 'pairs_verified.parquet'
    if dst.exists(): log('match: done'); return
    VP = pd.read_parquet(out / 'view_pairs.parquet'); tasks = [(int(p), list(zip(g.gi_a.astype(int), g.gi_b.astype(int))), a.seed) for p, g in VP.groupby('pair_id')]
    S, V = [], []; t0 = time.time()
    _init(str(out)); log(f'match: view data loaded ({len(_G["F"])} views, {len(_G["cam"])} cameras, {sum(v is not None for v in _G["depth"].values())} depth maps)')
    with mp.get_context('fork').Pool(a.workers) as pool:   # forked after loading: the workers share the view data
        for k, (s, r) in enumerate(pool.imap_unordered(_pair_task, tasks, chunksize=4)):
            S.append(s); V.extend(r)
            if (k + 1) % 200 == 0: log(f'match: {k + 1}/{len(tasks)} pairs, {time.time() - t0:.0f} s')
    S = pd.DataFrame(S).sort_values('pair_id'); V = pd.DataFrame(V).sort_values(['pair_id', 'gi_a', 'gi_b'])
    P = pd.read_parquet(out / 'pairs.parquet'); S = P.merge(S, on='pair_id', how='left')
    V.to_parquet(out / 'view_pairs_verified.parquet', index=False); S.to_parquet(str(dst) + '.tmp', index=False); os.replace(str(dst) + '.tmp', dst)
    s = dict(stage='match', pairs=len(S), status=S.status.value_counts().to_dict(), reasons=S.reason.value_counts().to_dict(),
             established=int((S.status == 'established').sum()), established_same_year=int(((S.status == 'established') & S.same_year).sum()),
             established_years_apart=int(((S.status == 'established') & ~S.same_year).sum()), enough_for_statistics=bool((S.status == 'established').sum() >= RULES['min_established']),
             established_by_providers=S[S.status == 'established'].providers.value_counts().to_dict(),
             view_pairs=len(V), view_pairs_geometric=int(V.geometric.sum()), pixel_identity_failures=int((~V.pixel_ok).sum()),
             median_depth_error_established=float(S.loc[S.status == 'established', 'median_rel_err'].median()) if (S.status == 'established').any() else None,
             seconds=round(time.time() - t0), rules=RULES, seed=a.seed, code_sha256=sha(__file__))
    (out / 'match.json').write_text(json.dumps(s, indent=1, default=float)); log(json.dumps({k: s[k] for k in ('status', 'established', 'established_same_year', 'established_years_apart', 'enough_for_statistics')}))


def stage_control(a):
    """Positive control of the matcher (engineering, not a §8 statistic): capture points of ONE trip (same provider, same month) within
    5 m, which the candidate rule excludes; up to 300 pairs in deterministic hash order, decoded here (pixel parity not required for a
    control), matched under the same rules. A matcher that works finds geometry often here; if it does, the rarity of cross-capture
    matches is a property of the imagery, not of the instrument."""
    from scipy.spatial import cKDTree
    import multiprocessing as mp
    sys.path[:0] = [str(REPO / 'scripts/archive_ingestion'), str(REPO / 'graph_pipeline/attention_lane/native33')]
    import extract_vitl_patch_stream as X
    from crop_cache import cached_index
    out = Path(a.out); v = pd.read_parquet(out / 'views.parquet'); cp = pd.read_parquet(out / 'capture_points.parquet')
    tree = cKDTree(cp[['e', 'n']].to_numpy()); pr = np.array(sorted(tree.query_pairs(RULES['radius_m'])), dtype=np.int64).reshape(-1, 2)
    A, B = cp.iloc[pr[:, 0]].reset_index(drop=True), cp.iloc[pr[:, 1]].reset_index(drop=True)
    keep = (A.provider.to_numpy() == B.provider.to_numpy()) & (A.month.to_numpy() == B.month.to_numpy())
    C = pd.DataFrame(dict(cp_a=A.cp, cp_b=B.cp, provider=A.provider, dist_m=np.hypot(A.e - B.e, A.n - B.n)))[keep].reset_index(drop=True)
    C['h'] = [int(hashlib.sha1(f'{x}|{y}'.encode()).hexdigest()[:12], 16) for x, y in zip(C.cp_a, C.cp_b)]; C = C.sort_values('h').head(300).reset_index(drop=True); C['pair_id'] = np.arange(len(C))
    members = v.groupby('cp').global_index.apply(list).to_dict(); need = set(g for x in pd.concat([C.cp_a, C.cp_b]) for g in members[x])
    idx = cached_index(); idx = idx[idx.global_index.isin(need)]; F = {}
    for shard, sub in idx.groupby('cache_shard'):
        sub = sub.reset_index(drop=True); wanted = {m: i for i, m in enumerate(sub.member)}
        for rows, x in X.decoded_batches(str(NATIVE / 'crops' / shard), wanted, 64, a.workers):
            if rows == 'failed': continue
            for j, i in enumerate(rows): kp, d = _sift(x[j].numpy()); F[int(sub.global_index[i])] = (kp, d, True)
    _G['F'] = F; _G['cam'], _G['depth'] = {}, {}
    res = []
    for pid, x, y in zip(C.pair_id, C.cp_a, C.cp_b):
        best = max((_match_views(ga, gb, a.seed)[0] for ga in members[x] for gb in members[y] if ga in F and gb in F), key=lambda r: r['inliers'], default=None)
        if best is not None: res.append(dict(pair_id=pid, geometric=any(_match_views(ga, gb, a.seed)[0]['geometric'] for ga in members[x] for gb in members[y] if ga in F and gb in F), best_inliers=best['inliers'], best_ratio=best['ratio_matches']))
    R = C.merge(pd.DataFrame(res), on='pair_id'); R.to_parquet(out / 'control_pairs.parquet', index=False)
    s = dict(stage='control', pairs=len(R), by_provider=R.groupby('provider').geometric.agg(['size', 'sum', 'mean']).round(3).to_dict('index'), geometric_rate=float(R.geometric.mean()),
             median_best_inliers=float(R.best_inliers.median()), decode_env=sys.executable, code_sha256=sha(__file__))
    (out / 'control.json').write_text(json.dumps(s, indent=1, default=float)); log(json.dumps(s))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('stage', choices=['candidates', 'decode', 'features', 'match', 'control', 'all'])
    ap.add_argument('--rows-file', default=str(NATIVE / 'matched_rows_30000.txt')); ap.add_argument('--out', default=str(NATIVE / 'correspondence_20261012'))
    ap.add_argument('--workers', type=int, default=6); ap.add_argument('--seed', type=int, default=20261012); a = ap.parse_args()
    for st in (['candidates', 'features', 'match'] if a.stage == 'all' else [a.stage]):   # 'decode' runs separately, in the dinotxt environment
        if st == 'candidates' and (Path(a.out) / 'candidates.json').exists(): log('candidates: done'); continue
        {'candidates': stage_candidates, 'decode': stage_decode, 'features': stage_features, 'match': stage_match, 'control': stage_control}[st](a)
