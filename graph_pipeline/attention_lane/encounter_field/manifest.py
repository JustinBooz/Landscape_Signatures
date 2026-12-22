"""Independent-encounter manifest, revision r2 (review r1 findings F1 to F4 closed here).

Read boundary (F4): every protected table is read with a predicate at the parquet layer (`pyarrow.parquet.read_table(filters=...)`): the
partition with `split in {train, val}`, the images ledger with `observation_id in <eligible ids>`. The returned rows are checked against the
predicate before use and the read record carries the row counts; no row outside the eligible population enters the working process.

Candidates and qualification (F1) are separate machine-readable states. A candidate pair is two usable captures within r_max metres, of distinct
transitive-duplicate components, whose dated campaign PROXIES (provider x recorded day / month: a proxy, not a verified visit) differ; same-campaign,
undated and same-component neighbours are listed with the reason. Qualification is the correspondence check's verdict on a particular view pair
(place_model/eval2/correspondence.py: SIFT, RANSAC, relative pose and depth consistency): `established`, `geometric_only`, `geometric_failed`,
or `not_checked`. The corresponding VIEW identities are preserved (observation ids through native_global_index) so a verdict never widens to
sibling views. The principal protocol admits only pairs whose qualification is in the recipe's principal set; the metadata-candidate population
is a DIAGNOSTIC cohort, labelled as such everywhere and incapable of a scientific verdict.

Protected grouping (F2): settings are connected components of independent pairs at r_set (for aggregation); protected groups are the transitive
closure of settings AND duplicate components (a component can span settings). excluded_settings holds out whole groups; represented withholds
target captures and removes every fitting pair that touches a capture of a withheld target's duplicate component. Disjointness is asserted at the
component / group level after every selection step (protocol, cohort caps, fit-internal validation)."""
import json, math
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq
from scipy.spatial import cKDTree
from .common import BUNDLE, SC_INPUTS, IMAGES, CORRESPONDENCE, ACQ, BUNDLE_INDEX, sha_file, sha_array, digest, now, save_json

LEDGER_COLS = ['observation_id', 'source', 'provider', 'provider_id', 'provider_view', 'sample_key', 'stored_hfov_deg', 'pixel_sha256', 'metadata_json']
PART_COLS = ['observation_id', 'native_global_index', 'source_capture_group', 'source_view_group', 'capture_component', 'split', 'global_index', 'pixel_sha256', 'block']
ELIGIBLE_SPLITS = ('train', 'val')
PANORAMA_SOURCES = {'apple', 'google', 'mapillary_pano', 'mapillary_pano_ch'}
PROVIDER_OF = {'apple': 'apple', 'google': 'google', 'flickr': 'flickr', 'commons': 'commons', 'mapillary_sequence': 'mapillary', 'mapillary_pano': 'mapillary', 'mapillary_pano_ch': 'mapillary', 'mapillary_expansion': 'mapillary'}
QUALIFICATIONS = ('established', 'geometric_only', 'geometric_failed', 'not_checked')
HEADING_CONVENTION = dict(apple='absolute heading = pano_orientation.heading (radians) + face_index * pi / 2, face_index from the recorded view label (faceA_faceB.img1 -> A, .img2 -> B); UNVERIFIED against imagery: metadata tier only',
                          google='relative faces only (0 / 90 / 180 / 270 degrees of the panorama; absolute heading not recorded): within-capture relations known, cross-capture direction unknown',
                          mapillary='absolute heading = compass_angle (degrees) when recorded', other='none')
EXCLUSION = dict(same_capture='the two views belong to one recorded capture', same_component='transitive pixel-duplicate component shared (partition capture_component)', same_campaign='same provider and recorded day / month proxy: one drive, not an independent visit',
                 undated='a campaign proxy without a recorded date cannot be asserted independent', split_inconsistent='a capture whose views lie in different partition splits')


# ------------------------------------------------------------------------------------------------------------------------ read boundary
def read_eligible_partition(columns=PART_COLS):
    """The partition rows of the eligible splits only, filtered at the parquet layer; the returned rows are re-checked. Returns (df, record)."""
    t = pq.read_table(BUNDLE / 'metadata/partition.parquet', columns=columns, filters=[('split', 'in', list(ELIGIBLE_SPLITS))]); df = t.to_pandas()
    bad = int((~df.split.isin(ELIGIBLE_SPLITS)).sum())
    if bad: raise RuntimeError(f'read boundary violated: {bad} partition rows outside {ELIGIBLE_SPLITS} were returned')
    return df, dict(table='partition', predicate=f'split in {list(ELIGIBLE_SPLITS)}', rows_returned=int(len(df)), rows_outside_predicate=0, columns=list(columns))


def read_ledger_rows(observation_ids, columns=LEDGER_COLS):
    """Images-ledger rows of the given observation ids only (parquet-layer membership filter), re-checked. Returns (df, record)."""
    ids = sorted(set(map(str, observation_ids))); t = pq.read_table(IMAGES, columns=columns, filters=[('observation_id', 'in', ids)]); df = t.to_pandas()
    extra = int((~df.observation_id.isin(set(ids))).sum())
    if extra: raise RuntimeError(f'read boundary violated: {extra} ledger rows outside the requested ids were returned')
    return df, dict(table='images_ledger', predicate='observation_id in <eligible ids>', ids_requested=len(ids), rows_returned=int(len(df)), rows_outside_predicate=0, columns=list(columns))


def inputs_identity():
    files = dict(capture_time_sidecar=SC_INPUTS / 'capture_time_sidecar.parquet', view_sidecar=SC_INPUTS / 'view_sidecar.parquet', partition=BUNDLE / 'metadata/partition.parquet', bundle_manifest=BUNDLE / 'manifest.json',
                 images_ledger=IMAGES, pairs_verified=CORRESPONDENCE / 'pairs_verified.parquet', bundle_index=BUNDLE_INDEX)
    out = {}
    for k, p in files.items():
        p = Path(p); out[k] = dict(path=str(p), exists=p.exists(), bytes=p.stat().st_size if p.exists() else None, sha256=sha_file(p) if p.exists() else None)
    return out


# ------------------------------------------------------------------------------------------------------------------------ views
def _face_and_heading(source, provider_view, meta):
    try: m = json.loads(meta) if isinstance(meta, str) and meta else {}
    except ValueError: m = {}
    face = None
    if provider_view and '.' in provider_view and '_' in provider_view.split('.')[0]:
        a, b = provider_view.split('.')[0].split('_')[:2]; which = provider_view.split('.')[1]; f = a if which == 'img1' else b
        face = float(f[4:]) * 90.0 if f.startswith('face') else float(f)
    if source == 'apple':
        po = m.get('pano_orientation') or {}
        if face is not None and isinstance(po.get('heading'), (int, float)): return face, float(po['heading']) + math.radians(face), 'apple_pano_orientation_plus_face'
        return face, None, 'none'
    if source == 'google': return face, None, 'relative_face_only'
    if source.startswith('mapillary') and isinstance(m.get('compass_angle'), (int, float)): return face, math.radians(float(m['compass_angle'])), 'mapillary_compass_angle'
    return face, None, 'none'


def _date_precision(s):
    s = '' if s is None or (isinstance(s, float) and math.isnan(s)) else str(s)
    if len(s) >= 10 and s[4] == '-' and s[7] == '-': return 'day'
    if len(s) == 7 and s[4] == '-': return 'month'
    return 'unknown'


def _date_num(s, prec):
    if prec == 'day': return pd.Timestamp(s[:10]).toordinal()
    if prec == 'month': return pd.Timestamp(s + '-15').toordinal()
    return None


def capture_point(source, sample_key):
    """The correspondence check's capture-point id (correspondence.capture_point), reproduced verbatim."""
    return PROVIDER_OF[source] + ':' + ('_'.join(sample_key.split('_')[:-2]) if source in PANORAMA_SOURCES else sample_key)


def views_table(log=print):
    """One row per eligible view; the protected tables are read through the predicate reads above."""
    sc = pd.read_parquet(SC_INPUTS / 'capture_time_sidecar.parquet'); sm = json.loads((SC_INPUTS / 'capture_time_sidecar.json').read_text())
    if sha_file(SC_INPUTS / 'capture_time_sidecar.parquet') != sm['sidecar_sha256']: raise ValueError('capture-time sidecar differs from its record')
    vs = pd.read_parquet(SC_INPUTS / 'view_sidecar.parquet'); part, rec_p = read_eligible_partition()
    if not set(sc.observation_id).issubset(set(part.observation_id)): raise ValueError('sidecar rows outside the eligible partition')
    led, rec_l = read_ledger_rows(sc.observation_id.values)
    if not led.observation_id.is_unique: raise ValueError('images ledger: observation ids are not unique')
    T = sc.merge(vs[['observation_id', 'provider_view', 'image_type', 'orientation_source']], on='observation_id', how='left', validate='one_to_one')
    T = T.merge(part, on='observation_id', how='left', validate='one_to_one', suffixes=('', '_part')).merge(led, on='observation_id', how='left', validate='one_to_one', suffixes=('', '_ledger'))
    if T.provider_view.isna().any() or T.source.isna().any() or T.source_capture_group.isna().any(): raise ValueError('an eligible view lacks its view sidecar, ledger or partition record')
    if not np.array_equal(T.pixel_sha256.values, T.pixel_sha256_ledger.values): raise ValueError('ledger pixel digests differ from the partition')
    if (T.provider_ledger.values != T.provider.values).any(): raise ValueError('ledger provider differs from the sidecar provider')
    z = np.load(BUNDLE_INDEX, allow_pickle=False); brow = pd.Series(np.arange(len(z['observation_id'])), index=z['observation_id']); T['bundle_row'] = brow.reindex(T.observation_id.values).values
    if T.bundle_row.isna().any(): raise ValueError('an eligible view has no teacher bundle row')
    fh = [_face_and_heading(s, v, m) for s, v, m in zip(T.source, T.provider_view, T.metadata_json)]
    T['face_deg'] = [f for f, _, _ in fh]; T['heading_rad'] = [h for _, h, _ in fh]; T['heading_source'] = [o for _, _, o in fh]
    T['date_precision'] = [_date_precision(s) for s in T.captured_at]; T['date_num'] = [_date_num(s, p) for s, p in zip(T.captured_at, T.date_precision)]
    T['hfov_deg'] = T.stored_hfov_deg.astype(float); T['capture_point'] = [capture_point(s, k) for s, k in zip(T.source, T.sample_key)]; T['native_global_index'] = T.native_global_index.astype('Int64')
    cols = ['row', 'observation_id', 'bundle_row', 'global_index', 'native_global_index', 'provider', 'source', 'provider_id', 'source_capture_group', 'source_view_group', 'capture_component', 'capture_point', 'split', 'block', 'camera_e', 'camera_n',
            'captured_at', 'date_precision', 'date_num', 'campaign_key', 'campaign_date_known', 'provider_view', 'image_type', 'face_deg', 'heading_rad', 'heading_source', 'orientation_source', 'hfov_deg', 'pixel_sha256', 'sample_key']
    V = T[cols].copy(); V['bundle_row'] = V.bundle_row.astype(np.int64)
    ident = dict(rows=int(len(V)), rows_sha256=sha_array(V.row.values.astype(np.int64)), sidecar_sha256=sm['sidecar_sha256'], read_boundary=[rec_p, rec_l], protected_rows_returned=0, campaign_key_meaning='provider x recorded day / month: a PROXY for an acquisition visit, not a verified sequence identity',
                 heading_known=V.heading_rad.notna().groupby(V.provider).sum().astype(int).to_dict(), heading_convention=HEADING_CONVENTION)
    log(f'views: {len(V)} eligible rows; partition rows returned {rec_p["rows_returned"]}, ledger rows returned {rec_l["rows_returned"]}'); return V, ident


# ------------------------------------------------------------------------------------------------------------------------ captures, pairs, qualification
def captures_table(V):
    g = V.groupby('source_capture_group', sort=True)
    C = pd.DataFrame(dict(capture=g.size().index, n_views=g.size().values, provider=g.provider.first().values, source=g.source.first().values, capture_point=g.capture_point.first().values, campaign_key=g.campaign_key.first().values,
                          campaign_date_known=g.campaign_date_known.all().values, captured_at=g.captured_at.min().values, date_precision=g.date_precision.first().values, date_num=g.date_num.first().values,
                          e=g.camera_e.mean().values, n=g.camera_n.mean().values, spread_m=np.sqrt(g.camera_e.var(ddof=0).fillna(0).values + g.camera_n.var(ddof=0).fillna(0).values),
                          n_splits=g.split.nunique().values, split=g.split.first().values, n_components=g.capture_component.nunique().values, capture_component=g.capture_component.first().values,
                          heading_known=g.heading_rad.apply(lambda s: bool(s.notna().all())).values, fov_known=g.hfov_deg.apply(lambda s: bool(s.notna().all())).values, faces=g.face_deg.apply(lambda s: sorted({float(x) for x in s.dropna()})).values, n_campaign_keys=g.campaign_key.nunique().values))
    C['usable'] = (C.n_splits == 1) & (C.n_components == 1) & (C.n_campaign_keys == 1) & (C.spread_m <= 0.5)
    C['unusable_reason'] = np.where(C.n_splits > 1, 'split_inconsistent', np.where(C.n_components > 1, 'component_inconsistent', np.where(C.n_campaign_keys > 1, 'campaign_inconsistent', np.where(C.spread_m > 0.5, 'position_spread', ''))))
    return C.reset_index(drop=True)


def candidate_pairs(C, r_max=20.0):
    U = C[C.usable].reset_index(drop=True); xy = U[['e', 'n']].to_numpy(float); pairs = cKDTree(xy).query_pairs(r_max, output_type='ndarray')
    if len(pairs) == 0: pairs = np.zeros((0, 2), np.int64)
    a, b = pairs[:, 0], pairs[:, 1]; d = np.sqrt(((xy[a] - xy[b]) ** 2).sum(1))
    P = pd.DataFrame(dict(capture_a=U.capture.values[a], capture_b=U.capture.values[b], dist_m=d, provider_a=U.provider.values[a], provider_b=U.provider.values[b], campaign_a=U.campaign_key.values[a], campaign_b=U.campaign_key.values[b],
                          component_a=U.capture_component.values[a], component_b=U.capture_component.values[b], split_a=U.split.values[a], split_b=U.split.values[b], date_a=U.date_num.values[a], date_b=U.date_num.values[b],
                          prec_a=U.date_precision.values[a], prec_b=U.date_precision.values[b], heading_a=U.heading_known.values[a], heading_b=U.heading_known.values[b], dated_a=U.campaign_date_known.values[a], dated_b=U.campaign_date_known.values[b]))
    reason = np.where(P.component_a == P.component_b, 'same_component', np.where(~(P.dated_a & P.dated_b), 'undated', np.where(P.campaign_a == P.campaign_b, 'same_campaign', '')))
    P['exclusion'] = reason; P['independent'] = reason == ''; P['same_provider'] = P.provider_a == P.provider_b; P['providers'] = ['-'.join(sorted([x, y])) for x, y in zip(P.provider_a, P.provider_b)]
    both = P.date_a.notna() & P.date_b.notna(); P['date_gap_days'] = np.where(both, np.abs(P.date_a.fillna(0) - P.date_b.fillna(0)), np.nan); P['date_gap_precision'] = np.where(both, np.where((P.prec_a == 'day') & (P.prec_b == 'day'), 'day', 'month'), 'unknown')
    P['direction'] = np.where(P.heading_a & P.heading_b, 'metadata', 'unknown'); return P


def qualify(P, C, V, pairs_verified=None):
    """Join the correspondence check: qualification per pair and the corresponding VIEW observation ids (through native_global_index), kept in the
    pair's own capture order. A verdict belongs to that view pair only; a verdict whose views are outside the eligible population is unusable."""
    pv = pd.read_parquet(CORRESPONDENCE / 'pairs_verified.parquet', columns=['cp_a', 'cp_b', 'status', 'inliers', 'median_rel_err', 'corresponding_gi_a', 'corresponding_gi_b', 'pose_inliers', 'depth_points']) if pairs_verified is None else pairs_verified
    key = {tuple(sorted((a, b))): r for a, b, r in zip(pv.cp_a, pv.cp_b, pv.itertuples(index=False))}
    cp = pd.Series(C.capture_point.values, index=C.capture.values); known = V[V.native_global_index.notna()]; gi2obs = {int(g): (o, c) for g, o, c in zip(known.native_global_index.astype(int), known.observation_id, known.source_capture_group)}
    status, inl, err, va, vb, pose, dpts = [], [], [], [], [], [], []
    for ca, cb in zip(P.capture_a, P.capture_b):
        r = key.get(tuple(sorted((cp[ca], cp[cb]))))
        if r is None: status.append('not_checked'); inl.append(np.nan); err.append(np.nan); va.append(None); vb.append(None); pose.append(np.nan); dpts.append(np.nan); continue
        st = r.status if r.status in QUALIFICATIONS else ('geometric_failed' if r.status == 'depth_failed' else 'not_checked'); status.append(st); inl.append(r.inliers); err.append(r.median_rel_err); pose.append(r.pose_inliers); dpts.append(r.depth_points)
        oa = gi2obs.get(int(r.corresponding_gi_a)) if r.corresponding_gi_a == r.corresponding_gi_a and r.corresponding_gi_a >= 0 else None; ob = gi2obs.get(int(r.corresponding_gi_b)) if r.corresponding_gi_b == r.corresponding_gi_b and r.corresponding_gi_b >= 0 else None
        pair = {o[1]: o[0] for o in (oa, ob) if o}; va.append(pair.get(ca)); vb.append(pair.get(cb))
    P['qualification'] = status; P['correspondence_inliers'] = inl; P['correspondence_median_rel_err'] = err; P['correspondence_pose_inliers'] = pose; P['correspondence_depth_points'] = dpts; P['corr_view_a'] = va; P['corr_view_b'] = vb
    bad = P.qualification.isin(['established', 'geometric_only']) & (P.corr_view_a.isna() | P.corr_view_b.isna()); P.loc[bad, 'qualification'] = 'not_checked'
    P['correspondence_status'] = P.qualification; P['geometry_qualified'] = P.qualification.isin(['established', 'geometric_only']); return P


class UnionFind:
    def __init__(self, n): self.p = np.arange(n)
    def find(self, i):
        while self.p[i] != i: self.p[i] = self.p[self.p[i]]; i = self.p[i]
        return i
    def union(self, i, j):
        ri, rj = self.find(i), self.find(j)
        if ri != rj: self.p[max(ri, rj)] = min(ri, rj)


def settings(C, P, r_set=5.0, with_components=False):
    """Setting id per capture (components of independent pairs at r_set); with_components=True also joins equal duplicate components (protected groups)."""
    idx = pd.Series(np.arange(len(C)), index=C.capture.values); uf = UnionFind(len(C)); E = P[P.independent & (P.dist_m <= r_set)]
    for a, b in zip(idx.reindex(E.capture_a.values).values, idx.reindex(E.capture_b.values).values): uf.union(int(a), int(b))
    if with_components:
        for _, g in pd.Series(np.arange(len(C))).groupby(C.capture_component.values):
            first = int(g.iloc[0])
            for i in g.iloc[1:]: uf.union(first, int(i))
    root = np.array([uf.find(i) for i in range(len(C))]); return pd.factorize(root, sort=True)[0]


# ------------------------------------------------------------------------------------------------------------------------ protocols
def ordered_pairs(P, C, r_set):
    E = P[P.independent & (P.dist_m <= r_set)].copy(); sid = pd.Series(C.setting.values, index=C.capture.values); gid = pd.Series(C.group.values, index=C.capture.values)
    E['setting'] = sid.reindex(E.capture_a.values).values; E['group'] = gid.reindex(E.capture_a.values).values
    for col in ('qualification', 'correspondence_status', 'geometry_qualified', 'correspondence_inliers', 'corr_view_a', 'corr_view_b'):
        if col not in E: E[col] = {'qualification': 'not_checked', 'correspondence_status': 'not_checked', 'geometry_qualified': False, 'correspondence_inliers': np.nan, 'corr_view_a': None, 'corr_view_b': None}[col]
    base = ['dist_m', 'providers', 'same_provider', 'date_gap_days', 'date_gap_precision', 'direction', 'setting', 'group', 'qualification', 'correspondence_status', 'geometry_qualified', 'correspondence_inliers']
    fwd = pd.DataFrame(dict(context=E.capture_a.values, target=E.capture_b.values, context_split=E.split_a.values, target_split=E.split_b.values, context_provider=E.provider_a.values, target_provider=E.provider_b.values, context_campaign=E.campaign_a.values, target_campaign=E.campaign_b.values, context_component=E.component_a.values, target_component=E.component_b.values, corr_view_context=E.corr_view_a.values, corr_view_target=E.corr_view_b.values))
    rev = pd.DataFrame(dict(context=E.capture_b.values, target=E.capture_a.values, context_split=E.split_b.values, target_split=E.split_a.values, context_provider=E.provider_b.values, target_provider=E.provider_a.values, context_campaign=E.campaign_b.values, target_campaign=E.campaign_a.values, context_component=E.component_b.values, target_component=E.component_a.values, corr_view_context=E.corr_view_b.values, corr_view_target=E.corr_view_a.values))
    for col in base: fwd[col] = E[col].values; rev[col] = E[col].values
    O = pd.concat([fwd, rev], ignore_index=True); O['pair_id'] = [f'{c}>{t}' for c, t in zip(O.context, O.target)]; return O


def protocol_tables(O, C, seed, held_out_fraction, target_fraction=0.3, principal=('established',)):
    """Fit / evaluation pair lists per protocol with protected grouping. excluded_settings holds out whole protected GROUPS (setting + duplicate closure).
    represented withholds one seeded train capture per selected setting and removes every fitting pair touching a capture of a withheld target's
    duplicate component. Each protocol also lists its principal (qualified) subsets."""
    out = {}; g = np.random.default_rng(seed); comp = pd.Series(C.capture_component.values, index=C.capture.values)
    tr = O[(O.context_split == 'train') & (O.target_split == 'train')]
    G = np.array(sorted(set(O.group))); held_groups = set(int(x) for x in G[g.random(len(G)) < held_out_fraction]) if len(G) else set()
    fit2 = tr[~tr.group.isin(held_groups)]; ev2 = O[O.group.isin(held_groups)]
    out['excluded_settings'] = dict(fit=fit2.pair_id.tolist(), eval=ev2.pair_id.tolist(), fit_settings=sorted(int(x) for x in set(fit2.setting)), held_out_groups=sorted(held_groups), held_out_target_captures=[],
                                    principal_fit=fit2[fit2.qualification.isin(principal)].pair_id.tolist(), principal_eval=ev2[ev2.qualification.isin(principal)].pair_id.tolist())
    S = np.array(sorted(set(tr.setting))); pick = S[g.random(len(S)) < target_fraction]; held_caps = set()
    for s in pick:
        caps = sorted(set(tr.loc[tr.setting == s, 'target'])); held_caps.add(caps[int(g.integers(len(caps)))])
    held_comps = set(comp.reindex(sorted(held_caps)).values)
    fit = tr[~tr.context_component.isin(held_comps) & ~tr.target_component.isin(held_comps)]; rep_settings = set(fit.setting); fit_comps = set(comp.reindex(sorted(set(fit.context) | set(fit.target))).values)
    ev_train = tr[tr.target.isin(held_caps) & ~tr.context.isin(held_caps) & tr.setting.isin(rep_settings)]
    ev_val = O[(O.target_split == 'val') & O.setting.isin(rep_settings) & ~O.context.isin(held_caps) & ~O.target_component.isin(fit_comps)]   # a validation target whose duplicate component is fitted is not withheld
    ev = pd.concat([ev_train, ev_val]).drop_duplicates('pair_id')
    out['represented'] = dict(fit=fit.pair_id.tolist(), eval=ev.pair_id.tolist(), fit_settings=sorted(int(x) for x in rep_settings), held_out_groups=[], held_out_target_captures=sorted(held_caps), eval_strata=dict(train_held_out_target=int(ev.pair_id.isin(ev_train.pair_id).sum()), validation_target=int(ev.pair_id.isin(ev_val.pair_id).sum())),
                              principal_fit=fit[fit.qualification.isin(principal)].pair_id.tolist(), principal_eval=ev[ev.qualification.isin(principal)].pair_id.tolist())
    out['principal_qualification'] = list(principal); return out


def leakage_checks(O, C, V, protocols, fit_ids=None, eval_ids=None, name=None):
    """Fail closed on the protected rules at the component / group level. With fit_ids / eval_ids and name given, checks that subset of one protocol;
    otherwise every protocol's full lists."""
    comp = pd.Series(C.capture_component.values, index=C.capture.values); grp = pd.Series(C.group.values, index=C.capture.values); st = {}
    assert (O.context != O.target).all(), 'a pair uses one capture as its own context'
    assert (comp.reindex(O.context.values).values != comp.reindex(O.target.values).values).all(), 'a pair crosses a transitive-duplicate component'
    assert (O.context_campaign != O.target_campaign).all(), 'a pair inside one campaign proxy'
    assert set(V.split) <= set(ELIGIBLE_SPLITS) and set(C.split) <= set(ELIGIBLE_SPLITS), 'a row outside the eligible splits'
    todo = {name: (fit_ids, eval_ids)} if name else {k: (v['fit'], v['eval']) for k, v in protocols.items() if k != 'principal_qualification'}
    for pname, (fids, eids) in todo.items():
        pr = protocols[pname]; f = O[O.pair_id.isin(set(fids))]; e = O[O.pair_id.isin(set(eids))]
        assert (f.context_split == 'train').all() and (f.target_split == 'train').all(), f'{pname}: a fit pair outside train'
        fit_caps = set(f.context) | set(f.target); fit_comps = set(comp.reindex(sorted(fit_caps)).values); tgt_comps = set(comp.reindex(sorted(set(e.target))).values)
        assert not fit_caps & set(e.target), f'{pname}: an evaluation target capture also fitted'
        assert not fit_comps & tgt_comps, f'{pname}: an evaluation target shares a duplicate component with a fitted capture'
        if pname == 'excluded_settings':
            held = set(pr['held_out_groups']); assert not held & set(int(x) for x in grp.reindex(sorted(fit_caps)).values), f'{pname}: a held-out group inside the fit'
            ev_caps = set(e.context) | set(e.target); assert not fit_comps & set(comp.reindex(sorted(ev_caps)).values), f'{pname}: a held-out observation shares a duplicate component with a fitted capture'
            assert set(int(x) for x in grp.reindex(sorted(ev_caps)).values) <= held, f'{pname}: an evaluation observation outside the held-out groups'
        if pname == 'represented':
            held = set(pr['held_out_target_captures']); assert not held & fit_caps, f'{pname}: a held-out target capture inside the fit'
            assert ((e.target_split == 'val') | e.target.isin(held)).all() and not set(e.context) & held, f'{pname}: evaluation pairs violate the represented rule'
            assert set(e.setting) <= set(f.setting), f'{pname}: an evaluation setting is not fitted'
        pq_ = protocols['principal_qualification']
        st[pname] = dict(fit_pairs=int(len(f)), eval_pairs=int(len(e)), fit_settings=int(f.setting.nunique()), eval_settings=int(e.setting.nunique()), eval_campaigns=int(pd.unique(pd.concat([e.context_campaign, e.target_campaign])).size),
                         principal_fit=int(f.qualification.isin(pq_).sum()), principal_eval=int(e.qualification.isin(pq_).sum()))
    return st


def select_cohort(M, protocol, co, kind='diagnostic', log=print):
    """A bounded cohort of one protocol. kind 'principal': only qualified pairs (recipe principal_qualification) for fit AND evaluation; 'diagnostic':
    metadata candidates (no scientific verdict). Fit settings are selected first; evaluation settings come from the retained fit settings (represented)
    or the held-out groups (excluded_settings). Caps apply, then the protected checks run on the final lists. Returns (fit, eval, captures, record)
    with record['status'] in {'ok', 'not_evaluable'} and exact shortfalls."""
    O, C, V, pr = M['ordered'], M['captures'], M['views'], M['protocols'][protocol]; g = np.random.default_rng(co['seed'])
    fit = O[O.pair_id.isin(set(pr['principal_fit'] if kind == 'principal' else pr['fit']))]; ev = O[O.pair_id.isin(set(pr['principal_eval'] if kind == 'principal' else pr['eval']))]
    fs = np.array(sorted(set(fit.setting)))
    if co.get('max_fit_settings') and len(fs) > co['max_fit_settings']: fs = np.sort(g.choice(fs, co['max_fit_settings'], replace=False))
    fit = fit[fit.setting.isin(set(fs))]
    if co.get('max_pairs_per_setting') and len(fit): fit = fit.sample(frac=1.0, random_state=int(co['seed'])).groupby('setting').head(int(co['max_pairs_per_setting'])).sort_values('pair_id')
    fs = np.array(sorted(set(fit.setting)))
    if protocol == 'represented': ev = ev[ev.setting.isin(set(fs))]
    es = np.array(sorted(set(ev.setting)))
    if co.get('max_eval_settings') and len(es) > co['max_eval_settings']: es = np.sort(g.choice(es, co['max_eval_settings'], replace=False))
    ev = ev[ev.setting.isin(set(es))]
    if co.get('max_pairs_per_setting') and len(ev): ev = ev.sample(frac=1.0, random_state=int(co['seed'])).groupby('setting').head(int(co['max_pairs_per_setting'])).sort_values('pair_id')
    caps = sorted(set(fit.context) | set(fit.target) | set(ev.context) | set(ev.target)); req = co.get('minimum', {}) if kind == 'principal' else {}
    counts = dict(fit_pairs=int(len(fit)), eval_pairs=int(len(ev)), fit_settings=int(fit.setting.nunique()), eval_settings=int(ev.setting.nunique()), fit_campaigns=int(pd.unique(pd.concat([fit.context_campaign, fit.target_campaign])).size) if len(fit) else 0, eval_campaigns=int(pd.unique(pd.concat([ev.context_campaign, ev.target_campaign])).size) if len(ev) else 0)
    short = {k: dict(required=v, available=counts[k]) for k, v in req.items() if k in counts and counts[k] < v}   # pair-level minimums here; item-level minimums (admitted_*) apply after admission
    if not len(fit): short.setdefault('fit_pairs', dict(required=1, available=0))
    if not len(ev): short.setdefault('eval_pairs', dict(required=1, available=0))
    rec = dict(protocol=protocol, kind=kind, caps=co, **counts, captures=len(caps), fit_captures=sorted(set(fit.context) | set(fit.target)), eval_target_captures=sorted(set(ev.target)), bounded=bool(co.get('max_fit_settings') or co.get('max_eval_settings') or co.get('max_pairs_per_setting')),
               qualification_eval=ev.qualification.value_counts().astype(int).to_dict() if len(ev) else {}, qualification_fit=fit.qualification.value_counts().astype(int).to_dict() if len(fit) else {}, principal_qualification=M['protocols']['principal_qualification'],
               status='ok' if not short else 'not_evaluable', shortfall=short,
               verdict_capability='scientific verdict possible only for a principal cohort meeting the minimum requirements' if kind == 'principal' else 'DIAGNOSTIC cohort (metadata candidates): engineering numbers only, no scientific verdict')
    if len(fit) and len(ev): rec['checks'] = leakage_checks(O, C, V, M['protocols'], fit_ids=fit.pair_id.tolist(), eval_ids=ev.pair_id.tolist(), name=protocol)
    if protocol == 'represented' and len(ev): assert set(ev.setting) <= set(fit.setting), 'represented cohort: an evaluation setting is not fitted after caps'
    log(f'cohort {protocol}/{kind}: {rec["status"]} fit {counts["fit_pairs"]} eval {counts["eval_pairs"]} shortfall {rec["shortfall"]}'); return fit, ev, caps, rec


# ------------------------------------------------------------------------------------------------------------------------ later Apple
def later_apple_missing_inputs(out_dir, log=print):
    """Exact missing-input manifest of the cached later Apple crops (2025 / 2026): archive member locations, nearest eligible 2021 anchor and the reason
    no teacher feature exists. Reads metadata only; ledger membership is tested by a filtered read of the candidate members."""
    la = pd.read_parquet(ACQ / 'lookaround.parquet', columns=['source_id', 'captured_at', 'lv95_e', 'lv95_n', 'compass']); fp = json.loads((ACQ / 'footprint.json').read_text())
    la['pano_id'] = la.source_id.astype(str).str.split('_').str[0]; la['year'] = pd.to_datetime(la.captured_at, utc=True, format='ISO8601').dt.year
    m = pd.read_parquet(ACQ / 'collection_manifest.parquet', columns=['source', 'source_id', 'view', 'tar', 'member', 'offset_data', 'size', 'eligible', 'exclusion_reason']); ap = m[m.source == 'apple'].copy(); ap['source_id'] = ap.source_id.astype(str)
    elig_ids = set(ap[ap.eligible].source_id); exc = ap[~ap.eligible].copy(); anchors = la[(la.year == 2021) & la.pano_id.isin(elig_ids)]; tree = cKDTree(anchors[['lv95_e', 'lv95_n']].to_numpy(float))
    led = pq.read_table(IMAGES, columns=['source', 'member'], filters=[('member', 'in', sorted(set(exc.member)))]).to_pandas(); in_ledger = set(zip(led.source, led.member))
    pos = la.set_index('pano_id'); exc['year'] = pos.year.reindex(exc.source_id.values).values; exc['lv95_e'] = pos.lv95_e.reindex(exc.source_id.values).values; exc['lv95_n'] = pos.lv95_n.reindex(exc.source_id.values).values; exc['captured_at'] = pos.captured_at.reindex(exc.source_id.values).values
    d, j = tree.query(exc[['lv95_e', 'lv95_n']].to_numpy(float), k=1, workers=1); exc['nearest_2021_anchor_pano'] = anchors.pano_id.values[j]; exc['nearest_2021_anchor_m'] = d
    exc['in_images_ledger'] = [(s, mm) in in_ledger for s, mm in zip(exc.source, exc.member)]; exc['archive_path'] = [str(Path('/media/jubooz/Data_1/biel_acquisition_20260930') / t) for t in exc.tar]; exc['archive_exists'] = [Path(p).is_file() for p in exc.archive_path]
    exc['feature_status'] = np.where(exc.in_images_ledger, 'in_ledger_check_teacher', 'missing: excluded before decoding (not in the images ledger); no teacher pass exists; extraction not authorized')
    exc['required_step'] = 'decode the cached crop from the archive member (offset, size), then one frozen teacher pass (same contract as the 2021 generation), into a SEPARATE versioned dataset'
    cols = ['source', 'source_id', 'view', 'year', 'captured_at', 'lv95_e', 'lv95_n', 'tar', 'archive_path', 'archive_exists', 'member', 'offset_data', 'size', 'exclusion_reason', 'nearest_2021_anchor_pano', 'nearest_2021_anchor_m', 'in_images_ledger', 'feature_status', 'required_step']
    out = exc[cols].reset_index(drop=True); out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True); out.to_parquet(out_dir / 'later_apple_missing_inputs.parquet', index=False)
    th = {str(r): dict(cached_crops=int((out.nearest_2021_anchor_m <= r).sum()), cached_panoramas=int(out.loc[out.nearest_2021_anchor_m <= r, 'source_id'].nunique()), distinct_2021_anchors=int(out.loc[out.nearest_2021_anchor_m <= r, 'nearest_2021_anchor_pano'].nunique())) for r in (2, 5, 10, 20)}
    rec = dict(written=now(), schema='encounter-field-later-apple-missing-inputs-v2', cached_crops=int(len(out)), cached_panoramas=int(out.source_id.nunique()), by_year=out.groupby('year').source_id.nunique().astype(int).to_dict(), in_images_ledger=int(out.in_images_ledger.sum()),
               archives=out.groupby('archive_path').archive_exists.first().astype(bool).to_dict(), by_anchor_distance=th, eligible_2021_anchor_panoramas=int(len(anchors)), footprint=fp,
               inputs={k: dict(path=str(p), sha256=sha_file(p)) for k, p in dict(lookaround=ACQ / 'lookaround.parquet', collection_manifest=ACQ / 'collection_manifest.parquet', footprint=ACQ / 'footprint.json').items()},
               statement='candidate support only: proximity is not a qualified pair; no later Apple crop has teacher features; a separate versioned dataset description that admits nothing into the 2021 generation', parquet_sha256=sha_file(out_dir / 'later_apple_missing_inputs.parquet'))
    save_json(out_dir / 'later_apple_missing_inputs.json', rec); log(f'later Apple: {rec["cached_crops"]} cached crops of {rec["cached_panoramas"]} panoramas, none with features'); return out, rec


# ------------------------------------------------------------------------------------------------------------------------ build / load
def build(out_dir, r_max=20.0, r_set=5.0, seed=20261025, held_out_fraction=0.2, target_fraction=0.3, principal=('established',), log=print):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True); V, vid = views_table(log); C = captures_table(V); P = qualify(candidate_pairs(C, r_max), C, V)
    C['setting'] = settings(C, P, r_set); C['group'] = settings(C, P, r_set, with_components=True); O = ordered_pairs(P, C, r_set); prot = protocol_tables(O, C, seed, held_out_fraction, target_fraction, principal); st = leakage_checks(O, C, V, prot)
    for name, df in (('views', V), ('captures', C), ('pairs', P), ('ordered_pairs', O)): df.to_parquet(out_dir / f'{name}.parquet', index=False)
    save_json(out_dir / 'protocols.json', prot)
    indep = P[P.independent]; at_set = indep[indep.dist_m <= r_set]; multi = C.groupby('setting').agg(captures=('capture', 'size'), campaigns=('campaign_key', 'nunique'), providers=('provider', 'nunique')); multi = multi[multi.captures > 1]
    gs = C.groupby('group').agg(settings=('setting', 'nunique'), captures=('capture', 'size'))
    counts = dict(views=int(len(V)), captures=int(len(C)), usable_captures=int(C.usable.sum()), unusable={k: int(v) for k, v in C.unusable_reason.value_counts().items() if k},
                  candidate_pairs_within_r_max=int(len(P)), exclusions={k: int(v) for k, v in P.exclusion.value_counts().items() if k}, independent_pairs_within_r_max=int(len(indep)), independent_pairs_within_r_set=int(len(at_set)),
                  independent_pairs_by_providers=at_set.providers.value_counts().astype(int).to_dict(), independent_pairs_by_direction=at_set.direction.value_counts().astype(int).to_dict(), qualification_within_r_set=at_set.qualification.value_counts().astype(int).to_dict(),
                  settings_with_independent_pairs=int(len(multi)), captures_in_those_settings=int(multi.captures.sum()), campaigns_in_those_settings=int(C[C.setting.isin(multi.index)].campaign_key.nunique()), settings_with_two_providers=int((multi.providers > 1).sum()),
                  protected_groups=int(C.group.nunique()), groups_spanning_settings=int((gs.settings > 1).sum()), max_settings_in_a_group=int(gs.settings.max()), date_gap_days_quantiles={q: float(np.nanquantile(at_set.date_gap_days, q)) for q in (0.1, 0.5, 0.9)} if at_set.date_gap_days.notna().any() else None, protocols=st)
    ident = dict(schema='encounter-field-manifest-v2', written=now(), rules=dict(r_max_m=r_max, r_set_m=r_set, seed=seed, held_out_fraction=held_out_fraction, target_fraction=target_fraction, principal_qualification=list(principal), independence='distinct capture, distinct duplicate component, distinct dated campaign PROXY (provider x day / month)', exclusions=EXCLUSION),
                 views=vid, inputs=inputs_identity(), files={n: sha_file(out_dir / f'{n}.parquet') for n in ('views', 'captures', 'pairs', 'ordered_pairs')}, protocols_sha256=sha_file(out_dir / 'protocols.json'), counts=counts,
                 states=dict(candidate='metadata candidate: proximity + campaign-proxy difference (diagnostic only)', qualification='correspondence check verdict on a particular view pair; the principal protocol admits the recipe\'s principal set', feature_ready='every eligible view has a bundle row; shard digests are verified at materialisation (features.py)'),
                 claim_limits=['metadata candidates establish independence of acquisition only, not shared visible structure', 'metadata headings are unverified conventions; Google cross-capture direction is unknown', 'campaign keys are proxies for visits', 'counts are candidate support, not a power analysis'])
    ident['manifest_sha256'] = digest(dict(files=ident['files'], protocols=ident['protocols_sha256'], rules=ident['rules'])); save_json(out_dir / 'manifest.json', ident); log(json.dumps(counts['protocols'])); return ident


def load(out_dir):
    out_dir = Path(out_dir); ident = json.loads((out_dir / 'manifest.json').read_text())
    for n, h in ident['files'].items():
        if sha_file(out_dir / f'{n}.parquet') != h: raise ValueError(f'manifest table {n} differs from its recorded digest')
    if sha_file(out_dir / 'protocols.json') != ident['protocols_sha256']: raise ValueError('protocols differ from their recorded digest')
    return dict(ident=ident, views=pd.read_parquet(out_dir / 'views.parquet'), captures=pd.read_parquet(out_dir / 'captures.parquet'), pairs=pd.read_parquet(out_dir / 'pairs.parquet'), ordered=pd.read_parquet(out_dir / 'ordered_pairs.parquet'), protocols=json.loads((out_dir / 'protocols.json').read_text()))
