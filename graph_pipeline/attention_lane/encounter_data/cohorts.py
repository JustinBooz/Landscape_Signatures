"""Step 4b: protected setting / campaign cohorts over the combined population (r4 eligible anchors + the later captures with teacher features) and the
ACCEPTED r4 admission / preflight run against the actual consumed features through the versioned adapter (handoff section 4). No fitting, no
selection, no evaluation.

Population: the frozen r4 views (train + validation) plus one view per MEASURED later crop (bundle_row = r4 offset + later index; capture id
'later:<panorama>'; capture component = the inventory's duplicate component; split inherited from the later camera's own 500 m block role (train or
validation: a block atomic in the frozen partition); campaign key = provider x recorded day; heading / query source from the camera and qualify
stages: the verified clockwise azimuth with source 'apple_pano_orientation_plus_face_verified_20261026' when qualified, else the unverified label).
Pairs / qualification: encounter_field.manifest candidate_pairs (20 m, independence = distinct capture / component / dated campaign proxy), the r4
correspondence verdicts for anchor-anchor pairs and the qualify stage's verdicts for later-anchor pairs (corresponding VIEW ids preserved; a verdict
never widens to siblings); settings at 5 m; protected groups = settings + duplicate components; the r4 protocols (excluded_settings, represented) and
leakage checks unchanged; principal = established. Readiness: encounter_field.stages-equivalent admission on a token cache materialised from BOTH
readers, with the recipe's qualified-query list set to the verified label ONLY when the camera and anchor convention tests support it.

Recipe d2 (Codex d1 final review): F2 every capture carries explicit acquisition-campaign evidence (campaign_identity, campaign_identity_verified,
campaign_evidence); provider x day keys are PROXIES reported as diagnostics only, and a principal cohort is ready only when EVERY evaluation capture
carries a verified identity and the verified independent campaigns reach the descriptive minimum (recipe d3; unknown evidence is an unmet
prerequisite); the registered uncertainty rule (20 settings / 5 campaigns) is reported separately as inferential support; F3 upstream stages are authenticated before any read, the later store is
opened against the authenticated manifest identity and the merged token cache carries per-capture dataset / store / mapping provenance; the
geometry of a later-anchor verdict counts as support only when both corresponding views are in the combined measured manifest; F6 receipt paths are
relative to the stage root (cohorts/manifest/...), so exact resume works."""
import json, math, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from .common import REPO, LANE, BULK, R4, BUNDLE, DATASET, N, sha_file, digest, now, save_json, save_parquet, load_json, stage_receipt, stage_complete, block_of, upstream, authenticate_upstream, CODE
from .later_features import LaterBundle, MergedFeatures, ProvenancedCache, expected_identity, R4_DATASET

VERIFIED = 'apple_pano_orientation_plus_face_verified_20261026'


def ef():
    p = str(LANE)
    if p not in sys.path: sys.path.insert(0, p)
    from encounter_field import manifest as MF, features as FE, arms as A, evaluate as EV, stages as ST, common as EC, fit as FT
    return MF, FE, A, EV, ST, EC, FT


def r4_offset(R4V):
    """The later rows' offset in the merged bundle-row space: strictly above EVERY r4 bundle row (the r4 views' bundle_row is the position in the full
    teacher bundle index, 278,750 rows, larger than the 220,105 eligible views; an offset of len(views) collided with 46,359 eligible rows and was
    caught by the readers' identity check in the first d1g preflight). Rounded up to the next 100,000 so the boundary is visible in any row number."""
    top = int(R4V.bundle_row.max()); off = ((top // 100000) + 1) * 100000
    if not (R4V.bundle_row < off).all() or off <= len(R4V): raise RuntimeError('r4 offset does not exceed every r4 bundle row: refused')
    return off


def later_views(out, inv, cam, qual, store, R4V):
    """One view per measured later crop in the r4 views schema (row == bundle_row, as in the r4 views; bundle_row = r4_offset + position in the later teacher index)."""
    R = pd.read_parquet(out / 'inventory' / 'later_records.parquet'); P = pd.read_parquet(out / 'inventory' / 'later_panoramas.parquet').set_index('pano_id'); Q = pd.read_parquet(out / 'camera' / 'query_states.parquet').set_index('observation_id')
    L = R[R.record_admitted].copy(); L['later_index'] = [store.by_obs.get(o, -1) for o in L.observation_id]; L['status'] = [store.status(o) if o in store.by_obs else 'absent' for o in L.observation_id]; L = L[L.status == 'measured'].copy()
    blk = R4V.groupby('block').split.agg(lambda s: s.iloc[0] if s.nunique() == 1 else 'mixed'); off = r4_offset(R4V); comp = P.component.reindex(L.pano_id.values).values
    V = pd.DataFrame(dict(row=L.later_index.values.astype(np.int64) + off, observation_id=L.observation_id.values, bundle_row=L.later_index.values.astype(np.int64) + off, global_index=-1, native_global_index=pd.array([pd.NA] * len(L), dtype='Int64'), provider='apple', source='apple', provider_id=L.pano_id.values,
                          source_capture_group=['later:' + p for p in L.pano_id], source_view_group=['later:' + p + '|' + v for p, v in zip(L.pano_id, L.view)], capture_component=comp, capture_point=['apple:unified_' + p for p in L.pano_id], split=blk.reindex(L.block.values).fillna('unknown').values, block=L.block.values,
                          camera_e=L.lv95_e.values, camera_n=L.lv95_n.values, captured_at=L.captured_at.values, date_precision='day', date_num=[pd.Timestamp(str(s)[:10]).toordinal() for s in L.captured_at], campaign_key=['apple|' + d for d in L.day], campaign_date_known=True, provider_view=L.view.values, image_type=L.image_type.values,
                          face_deg=L.face.values.astype(float) * 90.0, heading_rad=[math.radians(a) if np.isfinite(a) else np.nan for a in Q.azimuth_cw_deg.reindex(L.observation_id.values).values], heading_source=Q.query_source.reindex(L.observation_id.values).values, orientation_source=Q.query_state.reindex(L.observation_id.values).values, hfov_deg=L.fov_deg.values.astype(float),
                          pixel_sha256=L.pixel_sha256.values, sample_key=L.sample_key.values))
    V['later_dataset_index'] = L.later_index.values; V['query_state'] = Q.query_state.reindex(L.observation_id.values).values; return V, off, store


def anchor_query_update(R4V, AQ):
    """Anchor views whose recorded query was verified in the qualify stage receive the verified clockwise azimuth and source; others keep the r4 label."""
    V = R4V.copy(); aq = AQ.set_index('observation_id'); m = V.observation_id.isin(aq.index); az = aq.azimuth_cw_deg.reindex(V.observation_id[m].values).values; src = aq.query_source.reindex(V.observation_id[m].values).values
    V.loc[m, 'heading_rad'] = [math.radians(a) if np.isfinite(a) else h for a, h in zip(az, V.loc[m, 'heading_rad'])]; V.loc[m, 'heading_source'] = src; V['query_state'] = aq.query_state.reindex(V.observation_id.values).fillna('not_tested').values; return V


def later_qualification(S, V):
    """The qualify stage's pano-pair verdicts in the pairs_verified schema the r4 join expects (capture points, status, corresponding view ids by capture)."""
    cp = pd.Series(V.capture_point.values, index=V.source_capture_group.values); out = []
    for r in S.itertuples(index=False):
        out.append(dict(cp_a=cp.get(r.later_capture), cp_b=cp.get(r.anchor_capture), status=r.qualification, inliers=r.inliers, median_rel_err=getattr(r, 'median_rel_err', np.nan), corresponding_gi_a=-1, corresponding_gi_b=-1, pose_inliers=getattr(r, 'pose_inliers', np.nan), depth_points=getattr(r, 'depth_points', np.nan),
                        corr_obs_a=r.corresponding_later_obs if isinstance(r.corresponding_later_obs, str) and r.corresponding_later_obs else None, corr_obs_b=r.corresponding_anchor_obs if isinstance(r.corresponding_anchor_obs, str) and r.corresponding_anchor_obs else None, later_capture=r.later_capture, anchor_capture=r.anchor_capture))
    return pd.DataFrame(out)


def campaign_evidence(C):
    """Explicit acquisition-campaign evidence per capture (Codex d1 final review F2). No manifest records a verified trip / sequence identity: the
    lookaround sequence_id is null for every later panorama and the r4 campaign_key is provider x date. Every capture therefore carries
    campaign_identity = '' and campaign_identity_verified = False, with the evidence named; the proxy key stays in campaign_key for diagnostics. A
    verified identity can only enter through a column `campaign_identity_verified` (with `campaign_identity`) already present on the captures."""
    C = C.copy(); later = C.capture.astype(str).str.startswith('later:')
    if 'campaign_identity_verified' not in C.columns: C['campaign_identity_verified'] = False
    if 'campaign_identity' not in C.columns: C['campaign_identity'] = ''
    C['campaign_identity_verified'] = C.campaign_identity_verified.fillna(False).astype(bool) & (C.campaign_identity.fillna('').astype(str) != ''); C['campaign_identity'] = np.where(C.campaign_identity_verified, C.campaign_identity.fillna('').astype(str), '')
    C['campaign_evidence'] = np.where(C.campaign_identity_verified, 'verified_identity', np.where(later, 'unknown: lookaround sequence_id null, trip identity not recorded (provider x day proxy only)', 'proxy_only: provider x capture date, no trip identity recorded')); return C


def campaign_gate(fit, ev, C, co):
    """Campaign evidence of a principal cohort (recipe d3, Codex d2 review R1). Eligibility first: EVERY evaluation capture (context and target) must
    carry a verified campaign identity, otherwise the claimed evaluation cohort is not supported (unknown targets are never covered by a few known
    contexts); only then are genuine identities counted against the registered descriptive minimum minimums.eval_campaigns. Proxies (provider x day)
    are diagnostics only. Fit captures are reported, not gated. Different captures within one campaign stay a separate question (no per-pair
    cross-campaign requirement). Returns the gate record with met and the reasons."""
    caps = lambda d: set(d.context) | set(d.target) if len(d) else set()
    ci = C.set_index('capture'); req = int(co['minimums'].get('eval_campaigns', 0))
    def count(cs):
        sub = ci.reindex(sorted(cs)); ok = {'campaign_identity_verified', 'campaign_identity'} <= set(sub.columns)   # fail closed: no explicit evidence columns = no verified campaign
        vm = (sub.campaign_identity_verified.fillna(False).astype(bool) & (sub.campaign_identity.fillna('').astype(str) != '')) if ok else pd.Series(False, index=sub.index)
        ver = sub[vm]
        return dict(captures=len(cs), verified_captures=int(len(ver)), unknown_or_proxy_captures=int(len(cs) - len(ver)), verified_campaigns=int(ver.campaign_identity.nunique()) if len(ver) else 0, proxy_campaigns=int(sub.campaign_key.nunique()) if 'campaign_key' in sub.columns else 0, unverified_examples=sorted(map(str, sub.index[~vm.values]))[:5])
    f, e = count(caps(fit)), count(caps(ev)); every = bool(e['captures'] > 0 and e['unknown_or_proxy_captures'] == 0); counted = e['verified_campaigns'] if every else 0
    why = ([] if e['captures'] else ['the principal evaluation cohort is empty']) + ([f'{e["unknown_or_proxy_captures"]} of {e["captures"]} evaluation captures lack verified campaign evidence'] if e['captures'] and not every else []) + ([f'verified independent evaluation campaigns {counted} of {req}'] if counted < req else [])
    return dict(required_verified_eval_campaigns=req, evidence_required='every evaluation capture (context and target)', every_eval_capture_verified=every, counted_verified_campaigns=counted, fit=f, eval=e, met=bool(every and counted >= req), reasons=why,
                rule='eligibility: every evaluation capture carries a verified campaign identity; then verified independent campaign identities >= minimums.eval_campaigns; provider x day proxies are diagnostics only; unknown evidence is an unmet prerequisite')


def inferential_support(state, gate, co):
    """The registered uncertainty rule (uncertainty_rule: min_settings, min_campaigns), reported SEPARATELY from cohort executability (Codex d2 review R1):
    the descriptive cohort minimums are unchanged; inferential / positive (grouped-uncertainty) claims additionally need >= min_settings evaluation
    settings and >= min_campaigns verified independent campaigns among fully verified evaluation captures."""
    u = co['uncertainty_rule']; s = int(state.get('eval_settings') or 0); c = int(gate.get('counted_verified_campaigns') or 0); short = {}
    if s < int(u['min_settings']): short['eval_settings_for_inference'] = dict(required=int(u['min_settings']), available=s)
    if c < int(u['min_campaigns']): short['verified_eval_campaigns_for_inference'] = dict(required=int(u['min_campaigns']), available=c)
    return dict(rule='uncertainty_rule (registered): inferential / grouped-uncertainty claims only; descriptive cohort minimums unchanged', min_settings=int(u['min_settings']), min_campaigns=int(u['min_campaigns']), eval_settings=s, verified_eval_campaigns=c, met=not short, shortfall=short)


def qualify_pairs(P, C, V, MF, later_pv):
    """r4 qualification join for anchor-anchor pairs (the frozen correspondence verdicts) plus the later-anchor verdicts keyed by capture (view ids
    preserved). Recipe d2: a geometric verdict counts only when BOTH corresponding views are in the combined measured manifest V (a mask-excluded view
    has no teacher cells); otherwise the image evidence is kept in image_correspondence and the pair becomes not_checked with corr_features_available False."""
    P = MF.qualify(P, C, V); key = {tuple(sorted((a, b))): r for a, b, r in zip(later_pv.later_capture, later_pv.anchor_capture, later_pv.itertuples(index=False))} if len(later_pv) else {}
    for i, (ca, cb) in enumerate(zip(P.capture_a, P.capture_b)):
        r = key.get(tuple(sorted((ca, cb))))
        if r is None: continue
        st = r.status if r.status in MF.QUALIFICATIONS else ('geometric_failed' if r.status == 'depth_failed' else 'not_checked'); P.iat[i, P.columns.get_loc('qualification')] = st; P.iat[i, P.columns.get_loc('correspondence_inliers')] = r.inliers; P.iat[i, P.columns.get_loc('correspondence_median_rel_err')] = r.median_rel_err
        va = r.corr_obs_a if ca == r.later_capture else r.corr_obs_b; vb = r.corr_obs_b if cb == r.anchor_capture else r.corr_obs_a; P.iat[i, P.columns.get_loc('corr_view_a')] = va; P.iat[i, P.columns.get_loc('corr_view_b')] = vb
    bad = P.qualification.isin(['established', 'geometric_only']) & (P.corr_view_a.isna() | P.corr_view_b.isna()); P.loc[bad, 'qualification'] = 'not_checked'; return consumable_support(P, V)


def consumable_support(P, V):
    """A geometric verdict is consumable support only when BOTH corresponding views are in the combined measured manifest V; otherwise the image evidence
    is kept in image_correspondence, corr_features_available is False and the pair becomes not_checked (no geometry_qualified support)."""
    P = P.copy(); meas = set(V.observation_id); geo = P.qualification.isin(['established', 'geometric_only']); avail = P.corr_view_a.isin(meas) & P.corr_view_b.isin(meas)
    P['image_correspondence'] = P.qualification; P['corr_features_available'] = ~geo | avail; P.loc[geo & ~avail, 'qualification'] = 'not_checked'
    P['correspondence_status'] = P.qualification; P['geometry_qualified'] = P.qualification.isin(['established', 'geometric_only']); return P


def build_manifest(recipe, rsha, out, log=print):
    MF, FE, A, EV, ST, EC, FT = ef(); cd = out / 'cohorts' / 'manifest'; cd.mkdir(parents=True, exist_ok=True); co = recipe['cohorts']
    (inv, _), (cam, _), (qual, _), (tea, a_tea) = [authenticate_upstream(out, n, recipe, rsha, log) for n in ('inventory', 'camera', 'qualify', 'teacher')]
    R4V = pd.read_parquet(R4 / 'views.parquet'); R4V = R4V[R4V.split.isin(['train', 'val'])].copy()
    if sha_file(R4 / 'views.parquet') != recipe['inputs']['r4_views']['sha256']: raise RuntimeError('r4 views differ from the recipe identity')
    AQ = pd.read_parquet(out / 'qualify' / 'anchor_query_states.parquet'); R4V = anchor_query_update(R4V, AQ); LV, off, store = later_views(out, inv, cam, qual, LaterBundle(out / 'teacher', expected_identity(tea, a_tea)), R4V)
    V = pd.concat([R4V.assign(later_dataset_index=-1), LV], ignore_index=True); V['row'] = np.arange(len(V)); V['native_global_index'] = V.native_global_index.astype('Int64')
    unknown_split = int((LV.split == 'unknown').sum() + (LV.split == 'mixed').sum())
    if unknown_split: raise RuntimeError(f'{unknown_split} later views lie in a block without a single eligible role: refused')
    C = campaign_evidence(MF.captures_table(V)); P = MF.candidate_pairs(C, recipe['inventory']['search_bound_m']); S = pd.read_parquet(out / 'qualify' / 'pairs.parquet'); P = qualify_pairs(P, C, V, MF, later_qualification(S, V) if len(S) else pd.DataFrame())
    C['setting'] = MF.settings(C, P, co['r_set_m']); C['group'] = MF.settings(C, P, co['r_set_m'], with_components=True); O = MF.ordered_pairs(P, C, co['r_set_m']); prot = MF.protocol_tables(O, C, co['seed'], co['held_out_fraction'], co['target_fraction'], ('established',)); st = MF.leakage_checks(O, C, V, prot)
    for name, df in (('views', V), ('captures', C), ('pairs', P), ('ordered_pairs', O)): save_parquet(df, cd / f'{name}.parquet')
    save_json(cd / 'protocols.json', prot); indep = P[P.independent]; at = indep[indep.dist_m <= co['r_set_m']]; later = C.capture.str.startswith('later:')
    counts = dict(views=int(len(V)), r4_views=int(len(R4V)), later_views=int(len(LV)), captures=int(len(C)), later_captures=int(later.sum()), usable_captures=int(C.usable.sum()), candidate_pairs=int(len(P)), independent_pairs_within_r_set=int(len(at)), independent_later_anchor_pairs_within_r_set=int((at.capture_a.str.startswith('later:') ^ at.capture_b.str.startswith('later:')).sum()),
                  qualification_within_r_set=at.qualification.value_counts().astype(int).to_dict(), established_later_anchor=int(((at.qualification == 'established') & (at.capture_a.str.startswith('later:') ^ at.capture_b.str.startswith('later:'))).sum()), settings=int(C.setting.nunique()), groups=int(C.group.nunique()),
                  later_campaign_days=int(C[later].campaign_key.nunique()), campaign_evidence=C.campaign_evidence.value_counts().astype(int).to_dict(), verified_campaign_identities=int(C.loc[C.campaign_identity_verified, 'campaign_identity'].nunique()),
                  geometric_without_features=int((P.image_correspondence.isin(['established', 'geometric_only']) & ~P.corr_features_available).sum()), geometric_without_features_pairs=P.loc[P.image_correspondence.isin(['established', 'geometric_only']) & ~P.corr_features_available, ['capture_a', 'capture_b', 'image_correspondence', 'corr_view_a', 'corr_view_b']].to_dict('records'), later_splits=C[later].split.value_counts().astype(int).to_dict(), protocols=st, query_sources_later=LV.heading_source.value_counts().to_dict(), query_sources_anchor_updated=int((R4V.heading_source == VERIFIED).sum()))
    ident = dict(schema='encounter-data-cohorts-manifest-v1', written=now(), recipe_sha256=rsha, r4_offset=off, dataset=DATASET, files={n: sha_file(cd / f'{n}.parquet') for n in ('views', 'captures', 'pairs', 'ordered_pairs')}, protocols_sha256=sha_file(cd / 'protocols.json'), counts=counts,
                 rules=dict(r_max_m=recipe['inventory']['search_bound_m'], r_set_m=co['r_set_m'], seed=co['seed'], held_out_fraction=co['held_out_fraction'], target_fraction=co['target_fraction'], principal_qualification=['established'], campaign_proxy=co['campaign_proxy']), inputs=dict(inventory=inv['outputs'], camera=cam['outputs'], qualify=qual['receipt']['outputs'], teacher=dict(manifest_sha256=tea['manifest_sha256'])))
    ident['manifest_sha256'] = digest(dict(files=ident['files'], protocols=ident['protocols_sha256'], rules=ident['rules'])); save_json(cd / 'manifest.json', ident); log(json.dumps(dict(counts={k: v for k, v in counts.items() if k != 'protocols'}, protocols=st), default=str)); return ident


def load_manifest(out):
    MF = ef()[0]; cd = out / 'cohorts' / 'manifest'; M = MF.load(cd); return M


def preflight(recipe, rsha, out, log=print):
    """The accepted r4 admission / preflight logic (cohort selection, cache materialisation through both readers, items, conjunctive admission, split
    feasibility) on the combined population; experiment authorization stays false; every unmet constraint is listed."""
    MF, FE, A, EV, ST, EC, FT = ef(); out = Path(out); pd_ = out / 'cohorts'; (cam, _), (qual, _), (tea, a_tea) = [authenticate_upstream(out, n, recipe, rsha, log) for n in ('camera', 'qualify', 'teacher')]; M = load_manifest(out); co = recipe['cohorts']
    caps = recipe['camera'].get('capabilities') or {}; qualified_sources = list(caps.get('full_query', [])); yaw_only = list(caps.get('yaw_only', []))   # recipe d1d: the r4 full-query whitelist (admission AND physical copy) holds the LEVEL label only; yaw-only is a reported capability, never admitted
    cfg = dict(cohort=dict(seed=co['seed'], minimum=co['minimums'], admission_rules=dict(principal=['established_corresponding_view'], diagnostic=['*']), qualified_query_sources=qualified_sources), fit=dict(val_fraction=0.2, seed=co['seed']), protocols=['represented', 'excluded_settings'])
    r4_reader = FE.BundleFeatures(); later = LaterBundle(out / 'teacher', expected_identity(tea, a_tea)); off = int(M['ident']['r4_offset']); r4v = M['views'][M['views'].bundle_row < off]
    if int(M['views'].bundle_row.max()) < off or (r4v.provider_id.str.startswith('later:')).any() or int(r4v.bundle_row.max()) >= off: raise RuntimeError('merged row space inconsistent with the r4 offset: refused')
    stores = {R4_DATASET: sha_file(BUNDLE / 'manifest.json'), DATASET: later.identity['manifest_sha256']}
    reader = MergedFeatures(r4_reader, later, off); cache = ProvenancedCache(FE.TokenCache(out / 'cohorts' / 'cache'), M['views'], off, stores); rep = dict(cache_provenance=dict(schema=ProvenancedCache.SCHEMA, stores=stores, offset=off), written=now(), recipe_sha256=rsha, qualified_query_sources=qualified_sources, cohorts={}, blockers=[], experiment_authorized=False)
    for protocol in cfg['protocols']:
        for kind in ('principal', 'diagnostic'):
            key = f'{protocol}__{kind}'
            try:
                fit, ev, caps, r = MF.select_cohort(M, protocol, dict(cfg['cohort'], **({} if kind == 'principal' else dict(max_fit_settings=24, max_eval_settings=10, max_pairs_per_setting=6))), kind, lambda s: None)
                state = {k: r[k] for k in ('status', 'shortfall', 'fit_pairs', 'eval_pairs', 'fit_settings', 'eval_settings', 'fit_campaigns', 'eval_campaigns', 'qualification_eval', 'qualification_fit')}; state['captures'] = len(caps)
                state['proxy_campaign_counts'] = dict(fit=state.pop('fit_campaigns'), eval=state.pop('eval_campaigns'), note='provider x day proxies: diagnostics only (recipe d2)'); state['campaign_gate'] = cg = campaign_gate(fit, ev, M['captures'], co)
                if 'eval_campaigns' in (state['shortfall'] or {}): state['shortfall'] = dict(state['shortfall']); state['shortfall']['eval_campaigns_proxy'] = state['shortfall'].pop('eval_campaigns')   # the r4 selector's proxy shortfall, renamed: proxies never satisfy the requirement
                if kind == 'principal' and not cg['met']:
                    state['status'] = 'not_evaluable'; sf = dict(state['shortfall'] or {})
                    if not cg['every_eval_capture_verified'] and cg['eval']['captures']: sf['verified_campaign_evidence_eval_captures'] = dict(required=cg['eval']['captures'], available=cg['eval']['verified_captures'])   # an empty evaluation cohort is reported by the selector's own shortfall and the gate reason
                    if cg['counted_verified_campaigns'] < cg['required_verified_eval_campaigns']: sf['verified_independent_eval_campaigns'] = dict(required=cg['required_verified_eval_campaigns'], available=cg['counted_verified_campaigns'])
                    state['shortfall'] = sf
                if kind == 'principal': state['inferential_support'] = inferential_support(state, cg, co)
                if r['status'] == 'ok' and caps:
                    written, verified = cache.materialise(caps, M['views'], reader, lambda s: None); state['cache'] = dict(written=written, verified=verified)
                    qs = cfg['cohort']['qualified_query_sources']; fi = A.admit(A.items_from_pairs(fit, cache, fit.pair_id.tolist(), qs), kind, cfg['cohort']['admission_rules']); ei = A.admit(A.items_from_pairs(ev, cache, ev.pair_id.tolist(), qs), kind, cfg['cohort']['admission_rules'])
                    yaw_cap = set(yaw_only) | set(qualified_sources); cnt = lambda rows: dict(items=len(rows), admitted=sum(1 for x in rows if x['admitted']), observation_admissible=sum(1 for x in rows if x.get('observation_admissible')), query_admissible=sum(1 for x in rows if x.get('query_admissible')), by_query_qualification=pd.Series([x['query_qualification'] for x in rows]).value_counts().to_dict() if rows else {}, by_query_sources=pd.Series([x['query_sources'] for x in rows]).value_counts().to_dict() if rows else {},
                                            yaw_only_capability_items=sum(1 for x in rows if x.get('observation_admissible') and x['relative_query'] == 'metadata' and all(src in yaw_cap for src in str(x['query_sources']).split('|')) and not x.get('query_admissible')))   # reported capability only: observation-admissible items whose every view carries a yaw-qualified (or level) label but not all level
                    state['admission'] = dict(fit=cnt(fi), eval=cnt(ei)); adm = [x for x in fi if x['admitted']]; mins = co['minimums'] if kind == 'principal' else {}
                    try: tr, va, srec = FT.split_fit_items(adm, cfg['fit']['val_fraction'], cfg['fit']['seed'], forbidden=set(r['eval_target_captures']), preserve_settings=sorted(set(int(x) for x in ev.setting)) if protocol == 'represented' else []); state['split'] = dict(status='ok', train_items=srec['train_items'], val_items=srec['val_items'])
                    except Exception as ex: state['split'] = dict(status='failed', error=str(ex))
                    short = {k: dict(required=v, available=state['admission'][w]['admitted']) for k, v, w in (('admitted_fit_items', mins.get('admitted_fit_items', 1), 'fit'), ('admitted_eval_items', mins.get('admitted_eval_items', 1), 'eval')) if state['admission'][w]['admitted'] < v}
                    if short: state['status'] = 'not_evaluable'; state['shortfall'] = dict(state['shortfall'], **short)
                    state['verified_inputs'] = bool(state['status'] == 'ok' and state['split']['status'] == 'ok')
                else: state['verified_inputs'] = False
                rep['cohorts'][key] = state
            except Exception as ex: rep['cohorts'][key] = dict(status='error', error=f'{type(ex).__name__}: {ex}'); rep['blockers'].append(f'{key}: {type(ex).__name__}: {ex}')
    pr = {p: rep['cohorts'].get(f'{p}__principal', {}) for p in cfg['protocols']}; rep['principal'] = {p: dict(status=s.get('status'), shortfall=s.get('shortfall'), verified_inputs=s.get('verified_inputs'), campaign_gate=s.get('campaign_gate'), inferential_support=s.get('inferential_support')) for p, s in pr.items()}
    rep['qualified_recapture_data_ready'] = bool(all(s.get('status') == 'ok' and s.get('verified_inputs') and (s.get('campaign_gate') or {}).get('met') for s in pr.values()) and not rep['blockers']); rep['uncertainty_rule'] = co['uncertainty_rule']
    unmet = []
    for p, s in pr.items():
        for k, v in (s.get('shortfall') or {}).items(): unmet.append(f'{p}: {k} {v["available"]} of {v["required"]}')
    if not any(v.get('admission', {}).get('fit', {}).get('query_admissible', 0) for v in pr.values()): unmet.append('no principal item holds a full (level-geometry) query: the rig-tilt map is not supported at the registered threshold, so yaw-qualified queries stay yaw-only and are neither admissible nor physical-copy eligible (missing input: verified level-camera geometry for every consumed view)')
    for p, s in pr.items():
        g = s.get('campaign_gate') or {}
        if not g.get('met'): unmet.append(f'{p}: verified campaign evidence unmet ({"; ".join(g.get("reasons") or ["no campaign gate record"])}) (missing input: verified trip / sequence metadata)')
    rep['inferential_claims_supported'] = bool(rep['qualified_recapture_data_ready'] and all((s.get('inferential_support') or {}).get('met') for s in pr.values()))
    for p, s in pr.items():
        for k, v in ((s.get('inferential_support') or {}).get('shortfall') or {}).items(): unmet.append(f'{p}: inferential (uncertainty rule) {k} {v["available"]} of {v["required"]} (descriptive minimums unchanged; no inferential / positive claim)')
    rep['missing_inputs'] = [dict(input='camera orientation / rig-tilt evidence for every consumed view', why='the rig-tilt map is not supported at the registered threshold on the inspected holdout; yaw-qualified queries are not full queries'),
                             dict(input='supported exact encounters across settings', why='principal fit / evaluation pairs and settings fall short of the registered minimums after the effective-support guard'),
                             dict(input='verified independent acquisition-campaign metadata (trip / sequence identities)', why='no manifest records one; provider x day proxies cannot establish independent campaigns')]
    rep['unmet_constraints'] = unmet; rep['tilt_map_supported'] = bool(cam['convention']['tilt_map_supported']); rep['qualified_faces'] = dict(later=cam['convention'].get('qualified_faces', []), anchors=qual['anchor_convention'].get('faces_qualified', [])); rep['capabilities'] = dict(full_query=qualified_sources, yaw_only=yaw_only); rep['statement'] = 'experiment authorization remains false; qualified_recapture_data_ready reports cohort executability of the prepared data under the accepted r4 admission contract with verified campaign evidence for every evaluation capture; inferential_claims_supported reports the separate registered uncertainty rule (20 settings / 5 verified campaigns)' + ('' if cam['convention']['tilt_map_supported'] else '; the rig-tilt map is not supported at the registered threshold: qualified queries are yaw-only (reported capability), not full queries')
    save_json(pd_ / 'preflight.json', rep); log(json.dumps(dict(principal=rep['principal'], unmet=unmet, qualified_sources=qualified_sources), default=str)); return rep


def run(recipe, rsha, out, log=print):
    out = Path(out); cd = out / 'cohorts'; cd.mkdir(parents=True, exist_ok=True); au = {n: authenticate_upstream(out, n, recipe, rsha, log) for n in ('inventory', 'camera', 'qualify', 'teacher')}; tea = au['teacher'][0]
    pos = {n: a['lineage_position'] for n, (_, a) in au.items()}
    consumed = dict(upstream={n: dict(record_sha256=a['record_sha256'], outputs=a['outputs'], compatibility=a.get('compatibility')) for n, (_, a) in au.items()}, teacher=dict(manifest_sha256=tea['manifest_sha256'])); rec = stage_complete(cd, 'cohorts', rsha, consumed, log)
    if rec is not None: return rec
    ident = build_manifest(recipe, rsha, out, log); pf = preflight(recipe, rsha, out, log)
    rec = dict(stage='cohorts', written=now(), recipe_sha256=rsha, upstream_recipe_lineage_position=pos, manifest=ident, preflight=dict(principal=pf['principal'], unmet_constraints=pf['unmet_constraints'], missing_inputs=pf['missing_inputs'], qualified_query_sources=pf['qualified_query_sources'], qualified_recapture_data_ready=pf['qualified_recapture_data_ready'], inferential_claims_supported=pf['inferential_claims_supported'], cache_provenance=pf['cache_provenance'], experiment_authorized=False))
    rec['receipt'] = stage_receipt('cohorts', rsha, consumed, dict(views=cd / 'manifest' / 'views.parquet', captures=cd / 'manifest' / 'captures.parquet', pairs=cd / 'manifest' / 'pairs.parquet', ordered_pairs=cd / 'manifest' / 'ordered_pairs.parquet', protocols=cd / 'manifest' / 'protocols.json', preflight=cd / 'preflight.json'), CODE['cohorts'], root=cd); save_json(cd / 'cohorts.json', rec); return rec
