"""Stage `prep_a35` (a35; Codex a34 review). Metadata, existing records and existing frozen teacher feature rows only: no pixel, request, GPU, fitting,
evaluation or registration.

  1. Qualified-camera consumer integration (camera_consumer_v1): the camera-lane labels (qual_scope_v3, authenticated native T1 / T1b / accepted
     extension) on every Apple view with an own record; the numeric query derived again per view from its own record and exact crop; the versioned
     views table and qualified-source list; the routed camera-ready pool's captures materialised through the ACCEPTED readers (BundleFeatures under
     the bound bundle manifest, TokenCache, ProvenancedCache); items / admission / collation through the ACCEPTED encounter_field code on the
     qualified-view records; query, feature, collation and admission parity; represented / excluded protections; exact remaining failures.
  2. The local correspondence tranche SCOPE for the full routed camera-ready population: every unordered pair with its qualified view pair, the
     accepted query transform of each view, the rotation-only predicted overlap of the qualified views, protocol roles, raw / crop / teacher-row /
     depth identities, the producer items and their feature-reuse status, the closure units and the protected-unit check. The pixel run itself is
     corr_tranche.py, released only by review.
  3. Corrected conditional scenarios (scenarios.py) and the dependence of the historical checked sample (A34-P1 / P3).
  4. The event-evidence intake v2 on the non-quarantined Mapillary records rebuilt from the pinned raw responses (A34-P4).
  5. An explicit non-overlapping-stratum specification with per-pair candidate labels (visibility unknown kept; failed matching never used)."""
import json, math
from pathlib import Path
import numpy as np, pandas as pd
from . import common as CO, native_te as NT, qual_scope_v3 as Q3, principal_route_v2 as PR2, camera_consumer_v1 as CC, event_evidence as EV, event_evidence_v2 as EV2, scenarios as SC, exposure as EX, dev_allocation_v2 as DA

STAGE = 'prep_a35'
OUTPUTS = dict(record='prep_a35_summary.json', decisions='adapter_decisions.parquet', views='consumer_views_v2.parquet', items='consumer_items.parquet', parity='consumer_parity.json', protections='protections.json',
               tranche='tranche_scope.json', tranche_views='tranche_views.parquet', tranche_pairs='tranche_pairs.parquet', scenarios='scenarios.json', events='events_v2.json', event_segments='event_segments_v2.parquet',
               nonoverlap='nonoverlap_spec.json', remaining='remaining.json', cache_index='cache/cache_index.json', cache_provenance='cache/provenance.json')
CODE = {f'acquisition/{n}': CO.HERE / n for n in ('__init__.py', 'common.py', 'native_te.py', 'exposure.py', 'qual_scope.py', 'qual_scope_v3.py', 'rotation.py', 'principal_route_v2.py', 'camera_consumer_v1.py', 'event_evidence.py', 'event_evidence_v2.py',
                                                 'scenarios.py', 'dev_allocation.py', 'dev_allocation_v2.py', 'prep_a35.py')}
CODE.update({f'encounter_field/{n}': CO.LANE / 'encounter_field' / n for n in ('__init__.py', 'arms.py', 'common.py', 'features.py', 'fit.py', 'model.py', 'metrics.py')})
CODE.update({f'metadata_intake/{n}': CO.LANE / 'metadata_intake' / n for n in ('__init__.py', 'common.py')})
CODE.update({f'encounter_data/{n}': CO.LANE / 'encounter_data' / n for n in ('__init__.py', 'camera.py', 'common.py', 'effective.py', 'later_features.py')})
CODE.update({f'biel_visual_graph/{n}': CO.LANE / 'biel_visual_graph' / n for n in ('archive.py', 'common.py')})
PACKAGES = ('acquisition', 'metadata_intake', 'encounter_field', 'encounter_data', 'biel_visual_graph')
S = CO.Stage(STAGE, OUTPUTS, CODE, PACKAGES)
R_COLS = ['observation_id', 'capture', 'provider', 'resolve', 'face', 'heading_rad', 'pitch_rad', 'roll_rad', 'fov_deg_recorded', 'crop_version', 'captured_at', 'apple_sidecar_source', 'apple_sidecar_sha256', 'metadata_json_sha256']
L_COLS = ['observation_id', 'generation', 'fov_variant', 'stored_width', 'stored_height', 'stored_hfov_deg', 'pixel_sha256', 'jpeg_sha256', 'payload_archive', 'payload_member', 'payload_offset', 'payload_size']


# ------------------------------------------------------------------------------------------------------------------------ inputs
def authenticate(recipe):
    pr = recipe['prep35']; paths, ident = {}, {}
    p, i = CO.authenticate_m6(recipe['m6']['consume']); paths.update({f'm6.{k}': v for k, v in p.items()}); ident['m6'] = dict(manifest=CO.M6_MANIFEST, consumed=i)
    for k, pin in pr['records'].items():
        pp, ii = NT.accepted_record(pin, k); paths.update({f'{k}.{o}': v for o, v in pp.items()}); ident[k] = ii
    for k, path in CO.authenticate_files(pr['files']).items(): paths[k] = path; ident[k] = pr['files'][k]['sha256']
    b = pr['bundle']
    for k in ('manifest', 'index'):
        if CO.sha(b[k]['path']) != b[k]['sha256']: raise RuntimeError(f'bundle {k} differs from its pin: refused')
        ident[f'bundle_{k}'] = b[k]['sha256']
    g = Path(pr['d3']['generation']); man = CO.load_json(g / 'source_manifest.json')
    if CO.sha(g / 'source_manifest.json') != pr['d3']['source_manifest_sha256'] or man['files'].get(pr['d3']['recipe']) != CO.sha(g / pr['d3']['recipe']): raise RuntimeError('the d3 recipe differs from its frozen generation: refused')
    paths['d3_recipe'] = g / pr['d3']['recipe']; ident['d3_recipe'] = man['files'][pr['d3']['recipe']]
    return paths, ident


def states(pr):
    H = EX.History(pr['exposure_history']['root'], pr['exposure_history']['anchors']); H.__enter__()
    try:
        H.load()
        if H.state() != pr['exposure_history']['expected']: raise RuntimeError(f'exposure history is at {H.state()}, not at its pin: refused')
        entries = H.entries(); hs = H.state()
    finally: H.__exit__()
    st, s, ents = DA.peek(pr['allocation_register'])
    if st != 'present' or s != pr['allocation_register']['expected']: raise RuntimeError(f'the role allocation register is {st} at {s}, not at its pin: refused')
    return entries, hs, ents, s


# ------------------------------------------------------------------------------------------------------------------------ 1: adapter
def adapter(paths, pr, log):
    import pyarrow.dataset as ds
    V6 = pd.read_parquet(paths['m6.views']); C = pd.read_parquet(paths['m6.captures'])
    R = pd.read_parquet(paths['m6.record_evidence'], columns=R_COLS, filters=[('provider', '==', 'apple')]); R = R[R.observation_id.isin(set(V6.observation_id))]
    led = pr['qualification']['images_ledger']; L = ds.dataset(led['path']).to_table(columns=L_COLS, filter=ds.field('provider') == 'apple').to_pandas(); L = L[L.observation_id.isin(set(R.observation_id))]
    Rl = R.merge(L[['observation_id', 'generation', 'fov_variant', 'stored_width']], on='observation_id', how='left')
    split = dict(zip(C.capture, C.split)); quar = set(C.capture[C.m6_quarantined.astype(bool)])
    lab, qual, ext = Q3.label(Rl, pr['qualification']['native'], led, float(pr['qualification']['level_limit_deg']), extension=pr['qualification']['accepted_extension'], roles=dict(quarantined=quar, split=split))
    z = np.load(pr['bundle']['index']['path'], allow_pickle=False); bobs = z['observation_id']
    D = CC.derive(V6, R, L, lab, qual, ext, float(pr['qualification']['level_limit_deg']), int(pr['params']['crop_px']), int(pr['params']['r4_offset']), bobs, CO.digest)
    W = CC.views_v2(V6, D); log(f'adapter: {int((D.state == "qualified").sum())} qualified of {len(D)} labelled Apple views')
    return V6, C, W, D, lab, qual, ext


# ------------------------------------------------------------------------------------------------------------------------ pool, cache, items, parity
def pool(paths, D):
    RP = pd.read_parquet(paths['prep_a34.route_pairs']); cam = RP[RP.routed & RP.common_level_face_principal_v2.ne('')].copy()
    q = D[D.state == 'qualified']; faces = q.groupby('capture').face.apply(lambda s: set(int(x) for x in s)).to_dict()
    mine = ['|'.join(str(f) for f in sorted(faces.get(a, set()) & faces.get(b, set()))) for a, b in zip(cam.context, cam.target)]
    if list(mine) != list(cam.common_level_face_principal_v2): raise RuntimeError('the adapter-qualified common faces differ from the accepted a34 camera-ready routing: refused')
    keep = q[q.capture.isin(set(cam.context) | set(cam.target))].groupby('capture').observation_id.apply(list).to_dict()
    return cam, keep


def materialise(W, caps, sd, pr, log):
    from encounter_field import features as FE
    from encounter_data import later_features as LF
    off = int(pr['params']['r4_offset']); vw = W[W.source_capture_group.isin(caps)]
    if (vw.bundle_row >= off).any(): raise RuntimeError('a pool view is not an r4 teacher row: refused (the later store is not part of this pool)')
    r4 = FE.BundleFeatures(); cache = LF.ProvenancedCache(FE.TokenCache(Path(sd) / 'cache'), W, off, {LF.R4_DATASET: pr['bundle']['manifest']['sha256']})
    written, verified = cache.materialise(sorted(caps), W, r4, log); return cache, r4, dict(written=written, verified=verified, captures=len(caps), views=int(len(vw)))


def items_for(cam, O, qcache, cache, sources, full_query):
    from encounter_field import arms as A
    rules = dict(principal=['established_corresponding_view'], diagnostic=['*']); out, ev = {}, {}
    for (p, role), g in cam.groupby(['protocol', 'role'], sort=True):
        ids = g.pair_id.tolist(); Os = O[O.pair_id.isin(set(ids))]
        it = A.admit(A.items_from_pairs(Os, qcache, ids, sources), 'principal', rules); out[(p, role)] = it
        full = A.items_from_pairs(Os, cache, ids, sources); m6 = A.items_from_pairs(Os, qcache, ids, full_query)
        vc = lambda L, k: pd.Series([x[k] for x in L], dtype=object).value_counts().astype(int).to_dict() if L else {}
        ev[f'{p}.{role}'] = dict(qualified_view_records=dict(items=len(it), query=vc(it, 'query_qualification')), full_records_same_whitelist=dict(items=len(full), query=vc(full, 'query_qualification'), statement='the unrestricted record carries refused siblings, so the accepted item code never qualifies its query'),
                                 qualified_views_m6_whitelist=dict(items=len(m6), query=vc(m6, 'query_qualification'), statement='without the adapter source the derived numbers stay unqualified'))
    return out, ev


def parity(items, qcache, r4, D, chunk):
    from encounter_field import arms as A, features as FE
    coll, qp, bad_feat, n = [], [], [], 0; rows = {}
    for (p, role), it in items.items():
        for i in range(0, len(it), chunk):
            sub = it[i:i + chunk]; cp, batch = CC.collation_parity(sub, qcache, A.collate); coll.append(cp['equal']); q = CC.query_parity(sub, batch, D, qcache); qp.append(q['equal'])
            if not q['equal']: raise RuntimeError(f'query parity failed: {q["failures"][:3]}: refused')
            if not cp['equal']: raise RuntimeError(f'collation parity failed: {cp["differing"]}: refused')
            for j, x in enumerate(sub):
                rec = qcache.read(x['target']); br = int(rec['bundle_row'][x['target_view']]); rows.setdefault(br, []).append((batch['obs'][j].numpy(), batch['scored'][j].numpy(), x['target_observation']))
            n += len(sub)
    fresh = FE.BundleFeatures(); got = fresh.rows(sorted(rows), [rows[b][0][2] for b in sorted(rows)])   # an independent reader instance: shards re-authenticated against the bundle manifest
    for b, lst in rows.items():
        want = FE.unit(got[b]['Q'])
        for obs, sc, o in lst:
            if not (np.array_equal(obs, want) and np.array_equal(sc, got[b]['S'])): bad_feat.append(o)
    if bad_feat: raise RuntimeError(f'{len(bad_feat)} collated targets differ from the bundle rows: refused')
    return dict(items=n, collation_equal_chunks=int(sum(coll)), collation_chunks=len(coll), query_equal_chunks=int(sum(qp)), feature_rows_checked=len(rows), feature_mismatches=0,
                statement='restricted-record collation == the consumer\'s own context_views subset collation on the full record (every tensor); every collated query / context token carries its own view\'s derived heading and FOV; every collated target equals unit(al_q) of its bundle row re-read by an independent reader')


def admission(items):
    exp_reason = 'observation qualification metadata_candidate is not admissible'; out = {}
    for (p, role), it in items.items():
        bad = [x['item_key'] for x in it if not (x['query_qualification'] == 'qualified' and x['query_admissible'] and not x['observation_admissible'] and not x['admitted'] and exp_reason in x['admission_reason'])]
        if bad: raise RuntimeError(f'{p}.{role}: {len(bad)} items differ from the expected admission state: refused')
        out[f'{p}.{role}'] = dict(items=len(it), query_admissible=sum(1 for x in it if x['query_admissible']), observation_admissible=sum(1 for x in it if x['observation_admissible']), admitted=sum(1 for x in it if x['admitted']),
                                  reason=exp_reason + ' (correspondence not checked yet); the query is qualified')
    return out


def protections(items, cam, prot, forbidden, holds, comp_of, seed):
    from encounter_field import fit as FT
    out = {}; qk = holds['qualified_keep']
    for (p, role), it in items.items():
        caps = {x['context'] for x in it} | {x['target'] for x in it}; tgt = {x['target'] for x in it}
        f = PR2.forbidden_captures(forbidden, p); held = set(prot[p].get('held_out_target_captures', []))
        rec = dict(items=len(it), context_equals_target=sum(1 for x in it if x['context'] == x['target']), refused_sibling_targets=sum(1 for x in it if x['target_observation'] not in qk.get(x['target'], set())),
                   holdout_captures=len(caps & holds['holdout']), reservation_captures=len(caps & holds['reservation']), other_role_captures=len(caps & holds['other_role']), quarantined=len(caps & holds['quarantined']))
        if role == 'fit': rec.update(fit_endpoints_forbidden=len(caps & f), fit_targets_held_out=len(tgt & held))
        else: rec.update(eval_contexts_forbidden=len({x['context'] for x in it} & f))
        out[f'{p}.{role}'] = rec
        if any(v for k, v in rec.items() if k != 'items'): raise RuntimeError(f'{p}.{role}: a protection is violated ({rec}): refused')
    for p in PR2.PROTOCOLS:
        fs = {int(x['setting']) for x in items.get((p, 'fit'), [])}; es = {int(x['setting']) for x in items.get((p, 'eval'), [])}
        out[f'{p}.settings'] = dict(fit=sorted(fs), eval=sorted(es), eval_not_fitted=sorted(es - fs), eval_fitted=sorted(es & fs), rule='represented: evaluation settings are fitted settings; excluded_settings: evaluation settings are never fitted')
        if p == 'excluded_settings' and es & fs: raise RuntimeError('excluded_settings: an evaluation setting is fitted: refused')
        fi = [dict(x, context_component=str(comp_of[x['context']]), target_component=str(comp_of[x['target']])) for x in items.get((p, 'fit'), [])]
        if fi:
            tr, va, srec = FT.split_fit_items(fi, 0.2, seed, forbidden=set(prot[p].get('held_out_target_captures', [])) if p == 'represented' else set(), preserve_settings=sorted(es & fs) if p == 'represented' else [])
            out[f'{p}.split_rehearsal'] = dict({k: srec[k] for k in ('train_items', 'val_items', 'train_groups', 'val_groups', 'shared_components', 'shared_groups')}, role='the accepted fit-internal split on the query-qualified fit items (none admitted yet): no final component or group crosses; a rehearsal, not a fit')
    return out


# ------------------------------------------------------------------------------------------------------------------------ 2: tranche scope
def tranche(cam, O, qcache, cache, D, L, W, pr, holds, closure_units, protected, depth):
    from encounter_field import arms as A
    from encounter_data import camera as CM
    d = D[D.state == 'qualified'].set_index('observation_id'); led = Path(pr['qualification']['images_ledger']['path']).parent; Li = L.set_index('observation_id')
    roles = cam.groupby('unordered').apply(lambda g: sorted(set(f'{p}.{r}' for p, r in zip(g.protocol, g.role)))).to_dict()
    U = cam.drop_duplicates('unordered').sort_values('unordered'); Oi = O.set_index('pair_id'); pairs = []
    for r in U.itertuples(index=False):
        a, b = sorted([r.context, r.target]); ca, cb = qcache.read(a), qcache.read(b); vps = []
        for ia, oa in enumerate(ca['observation_id']):
            for ib, ob in enumerate(cb['observation_id']):
                dy = abs(CC.wrap_deg(float(d.at[str(oa), 'azimuth_cw_deg']) - float(d.at[str(ob), 'azimuth_cw_deg'])))
                vo, co, so, rec = A.pinhole_rotation_mapping(ca, cb, ib); vo2, co2, so2, rec2 = A.pinhole_rotation_mapping(cb, ca, ia)
                vps.append(dict(obs_a=str(oa), obs_b=str(ob), face_a=int(d.at[str(oa), 'face']), face_b=int(d.at[str(ob), 'face']), abs_yaw_diff_deg=round(dy, 4), rotation_mapped_cells_b_in_a=int(rec.get('mapped_cells', 0)), rotation_mapped_cells_a_in_b=int(rec2.get('mapped_cells', 0))))
        pr_ = Oi.loc[r.pair_id]
        for v in vps:
            pairs.append(dict(unordered=r.unordered, capture_a=a, capture_b=b, setting=int(r.setting), dist_m=float(pr_.dist_m), date_gap_days=float(pr_.date_gap_days), relationship=str(r.relationship), roles='|'.join(roles[r.unordered]), qualification=str(r.qualification),
                              stratum='rotation_overlap' if (v['rotation_mapped_cells_b_in_a'] > 0 or v['rotation_mapped_cells_a_in_b'] > 0) else 'rotation_no_overlap', **v))
    TP = pd.DataFrame(pairs); obs = sorted(set(TP.obs_a) | set(TP.obs_b)); rows = []
    for o in obs:
        q = d.loc[o]; l = Li.loc[o]; dv = depth.get(o)
        it = dict(key=o, archive_path=str(led / str(l.payload_archive)), offset_data=int(l.payload_offset), size=int(l.payload_size), expected_pixel_sha256=str(l.pixel_sha256), fov_deg=float(q.hfov_deg), face_name=CC.FACE_NAME[int(q.face)], pitch=float(pr['_own'][o]['pitch_rad']), roll=float(pr['_own'][o]['roll_rad']))
        rows.append(dict(observation_id=o, capture=str(q.capture), face=int(q.face), azimuth_cw_deg=float(q.azimuth_cw_deg), heading_rad=float(q.heading_rad), hfov_deg=float(q.hfov_deg), r_cw=json.dumps(q.r_cw), face_tilt_map_pitch_deg=float(q.face_tilt_map_pitch_deg), face_tilt_map_roll_deg=float(q.face_tilt_map_roll_deg),
                         contract_digest=str(q.contract_digest), basis=str(q.basis), apple_sidecar_sha256=str(q.apple_sidecar_sha256), metadata_json_sha256=str(q.metadata_json_sha256), payload_archive=str(l.payload_archive), payload_member=str(l.payload_member), payload_offset=int(l.payload_offset), payload_size=int(l.payload_size),
                         jpeg_sha256=str(l.jpeg_sha256), pixel_sha256=str(l.pixel_sha256), bundle_row=int(q.bundle_row), teacher_shard=str(cache.read(str(q.capture))['shard'][list(cache.read(str(q.capture))['observation_id']).index(o)]), depth_valid_cells=int(dv) if dv is not None else -1,
                         producer_item=json.dumps(it, sort_keys=True), item_identity=CM.item_identity(it), units='|'.join(sorted(closure_units[str(q.capture)]))))
    TV = pd.DataFrame(rows); caps = sorted(set(TV.capture)); units = sorted(set().union(*[closure_units[c] for c in caps]))
    reuse = pr['_reuse']; prod = [o for o in TV.observation_id if o not in reuse]
    no_teacher = sorted(TV.observation_id[TV.depth_valid_cells < 0]); thin = sorted(TV.observation_id[(TV.depth_valid_cells >= 0) & (TV.depth_valid_cells < 15)])
    scope = dict(schema='a35-tranche-scope-v1', population='the full routed camera-ready population of a34 (route v2): every unordered pair with a common level-qualified face', unordered_pairs=int(TP.unordered.nunique()), view_pairs=int(len(TP)), settings=int(TP.setting.nunique()), captures=len(caps), views=int(len(TV)),
                 strata=TP.groupby('stratum').unordered.nunique().astype(int).to_dict(), roles=TP.drop_duplicates('unordered').roles.value_counts().astype(int).to_dict(), relationship=TP.drop_duplicates('unordered').relationship.value_counts().astype(int).to_dict(),
                 face_selection='only level-qualified views are views of the tranche: every qualified view of capture a against every qualified view of capture b, selected and oriented by the adapter-derived query (relative-rotation-v2); no failed or unvalidated heading convention selects a face; refused siblings are never read',
                 views_digest=CO.digest(TV.astype(str).to_dict(orient='records')), pairs_digest=CO.digest(TP.astype(str).to_dict(orient='records')), items_digest=CO.digest(sorted(TV.item_identity)),
                 features=dict(reusable_verified=len(reuse), to_produce=len(prod), produce=prod, stores_searched=pr['_reuse_stores'], rule='a stored feature is reused only when its shard sidecar names the frozen feature binding and the exact per-key input identity'),
                 teacher=dict(rows=int(len(TV)), r4_rows=int((TV.bundle_row < int(pr['params']['r4_offset'])).sum()), missing_teacher_rows=no_teacher, depth_below_15_valid_cells=thin, extraction_plan='none required: every tranche view has an authenticated r4 teacher row with depth' if not no_teacher else f'{len(no_teacher)} views need an exact teacher plan'),
                 holds=dict(closure_units=len(units), units_digest=CO.digest(units), protected_units=dict(count=len(protected), digest=EX.entry_digest(sorted(protected)), sources=holds['protected_sources']), protected_overlap=len(set(units) & protected),
                            captures_sharing_units_outside_tranche=holds['sharing'], component_holds='exposure closure (m6 components, link radius); camera-validation holdout, reservations and role allocations are protected units the run may not touch'),
                 budget=dict(pixel_reads=len(prod), payload_bytes=int(TV.set_index('observation_id').loc[prod].payload_size.sum()) if prod else 0, archives=int(TV.set_index('observation_id').loc[prod].payload_archive.nunique()) if prod else 0, view_pairs_to_match=int(len(TP)), network=0, gpu=0),
                 statement='scope frozen from metadata, existing teacher rows and existing feature sidecars only; no pixel was read to make it')
    return TP, TV, scope


# ------------------------------------------------------------------------------------------------------------------------ 3, 4, 5
def scenarios(paths, TP):
    X = pd.read_parquet(paths['prep_a34.pairs']); K = X[X.qualification != 'not_checked'].drop_duplicates('unordered'); K = K.assign(capture_a=K.context, capture_b=K.target)
    dep = SC.sample_dependence(K, set(TP.unordered)); y = dep['established'] / dep['unordered_pairs'] if dep['unordered_pairs'] else 0.0
    per = TP.drop_duplicates('unordered').groupby('setting').size().to_dict(); rows, tot = SC.setting_scenarios(per, y)
    rows0, tot0 = SC.setting_scenarios(TP[TP.stratum == 'rotation_overlap'].drop_duplicates('unordered').groupby('setting').size().to_dict(), y)
    return dict(schema='a35-scenarios-v1', historical_sample=dep, historical_frequency=round(y, 5),
                not_a_forecast=['the historical checked pairs are a convenience sample sharing captures and settings, selected through heading conventions some of which failed; their frequency is not a calibrated yield for the new pool and carries no calibrated interval',
                                'the new pool shares no pair with the historical sample', 'the tranche outcome is the measurement; no exhaustion decision is drawn from these numbers'],
                scenario=dict(transfer_assumption='IF every pool pair had the historical per-pair establishment frequency (an assumption, not evidence)', dependence='Frechet bounds (any dependence between pairs of one setting) with independence as one case',
                              per_setting=rows, settings_with_an_established_pair=tot, rotation_overlap_stratum_only=tot0),
                corrections=dict(union_formula='1 - (1 - y)^m is the independence value only; general bounds are max p_i <= P <= min(1, sum p_i)', design='settings and campaigns are crossed in the accepted comparison; single-level paired-t counts and one-level design effects are illustrations, not registered power',
                                 training='no training-size claim: there is no learning curve', strictness='low historical SIFT counts do not establish an absence of shared structure: the false-negative rate of the matcher and the effect of heading-based view selection are unmeasured; the false-match guards (effective support, depth) are calibrated protections and stay unchanged'))


def event_records(paths, C):
    G = pd.read_parquet(paths['mapillary_grouping']); M = pd.read_parquet(paths['mapillary_returned'], columns=['provider_id', 'response_sha256', 'values'])
    q = C[C.provider == 'mapillary'][['capture', 'm6_quarantined']]; G = G.merge(q, left_on='source_capture_group', right_on='capture', how='left')
    if G.capture.isna().any(): raise RuntimeError('a Mapillary grouping row has no m6 capture: refused')
    rows = []
    for r in M.itertuples(index=False):
        v = json.loads(r.values); g = lambda k: (v.get(k) or {}).get('coordinates') if isinstance(v.get(k), dict) else None; c = g('computed_geometry') or g('geometry') or [np.nan, np.nan]
        rows.append(dict(provider_id=str(r.provider_id), source_pin=str(r.response_sha256), values_sha256=EV2.sha(v), creator=str(v.get('creator')) if v.get('creator') is not None else None, captured_at_ms=v.get('captured_at'), make=v.get('make'), model=v.get('model'), sequence=v.get('sequence'),
                         lon=c[0], lat=c[1], geometry=json.dumps(v.get('geometry'), sort_keys=True), computed_geometry=json.dumps(v.get('computed_geometry'), sort_keys=True), compass_angle=v.get('compass_angle'), computed_compass_angle=v.get('computed_compass_angle'),
                         computed_rotation=json.dumps(v.get('computed_rotation'), sort_keys=True), camera_type=v.get('camera_type')))
    Mv = pd.DataFrame(rows); E = G[['provider_id', 'capture', 'm6_quarantined']].assign(provider_id=G.provider_id.astype(str)).merge(Mv, on='provider_id', how='left')
    if E.source_pin.isna().any(): raise RuntimeError('a Mapillary capture has no pinned returned metadata record: refused')
    E['provider'] = 'mapillary'; Q = E[~E.m6_quarantined.astype(bool)].drop(columns=['m6_quarantined']).copy(); Q['captured_at_ms'] = Q.captured_at_ms.astype('int64'); return Q


def events(paths, C, rule):
    Q = event_records(paths, C); code = CO.sha(CO.HERE / 'event_evidence_v2.py'); S, X = EV2.intake(Q, rule, code)
    S1, _ = EV.intake(Q[['provider', 'provider_id', 'capture', 'creator', 'captured_at_ms', 'source_pin', 'make', 'model', 'sequence', 'lon', 'lat', 'camera_type']], rule)
    v1 = dict(zip(S1.segment_id, S1.captures)); same = int(sum(1 for a, b in zip(sorted(S.captures), sorted(v1.values())) if a == b))
    return dict(schema='a35-events-v2', records=int(len(Q)), record_fields=sorted(Q.columns), segments=int(len(S)), captures=sorted(map(int, S.captures)), statuses=S.status.value_counts().astype(int).to_dict(), campaign_identity_verified=0,
                segment_membership_equal_to_v1=bool(same == len(S) == len(S1)), identity='segment_id = sha256(schema, implementation version + code digest, rule digest, creator, evidence digest over every canonical record field incl. the full-response digest)',
                review_authority='a pinned reviewer-owned artifact under the reviews root with exact digests; none exists, so every segment stays a proposal', implementation_code_sha256=code), S


def nonoverlap(TP):
    spec = dict(schema='a35-nonoverlap-stratum-spec-v1', state='specification for review; not consumed by any admission rule',
                eligible_when=['both endpoint views carry a qualified query (adapter source)', 'the pair is independently recorded (different campaign proxies, dated) and in one physical setting (independent pair within the setting radius, m6)',
                               'positive evidence about the views is recorded as a descriptor only: the rotation-only predicted overlap of the qualified queries (translation is not modelled)'],
                visibility='unknown for every pair: neither a failed correspondence nor a zero rotation-only overlap establishes that no structure is shared; a facing-each-other pair can share structure through translation',
                never=['a failed SIFT check never makes a pair non-overlapping', 'no pair moves between strata because of a matcher result alone'])
    U = TP.groupby('unordered').agg(stratum=('stratum', lambda s: 'rotation_overlap' if (s == 'rotation_overlap').any() else 'rotation_no_overlap'), setting=('setting', 'first'), roles=('roles', 'first')).reset_index()
    spec['candidates'] = dict(pairs=int(len(U)), by_rotation_stratum=U.stratum.value_counts().astype(int).to_dict(), visibility_unknown=int(len(U)), settings_by_stratum=U.groupby('stratum').setting.nunique().astype(int).to_dict())
    return spec


# ------------------------------------------------------------------------------------------------------------------------ stage
def complete(sd, rsha, inputs, log):
    rec = S.complete(sd, rsha, inputs, log)
    if rec is None: return None
    idx = CO.load_json(Path(sd) / OUTPUTS['cache_index'])
    for c, ent in idx['records'].items():
        q = Path(sd) / 'cache' / c[:2] / f'{c}.npz'
        if not q.exists() or CO.sha(q) != ent['sha256']: raise RuntimeError(f'cache record {c} is missing or differs from the cache index: refused')
    return rec


def run(recipe, rsha, out, log=print):
    CO.import_closure(CODE, PACKAGES); paths, ident = authenticate(recipe); pr = dict(recipe['prep35']); entries, hstate, ents, astate = states(pr)
    inputs = dict(identities=ident, history=hstate, allocation_register=astate); sd = Path(out) / STAGE
    rec = complete(sd, rsha, inputs, log)
    if rec is not None: return rec
    par = pr['params']; V6, C, W, D, lab, qual, ext = adapter(paths, pr, log); cam, keep = pool(paths, D); sources = CC.qualified_sources(CO.load_json(paths['m6.preflight'])['qualified_query_sources'])
    O = pd.read_parquet(paths['m6.ordered_pairs']); prot = CO.load_json(paths['m6.protocols']); forbidden = CO.load_json(paths['forbidden_sets'])
    sd.mkdir(parents=True, exist_ok=True); caps = sorted(set(cam.context) | set(cam.target)); cache, r4, cstat = materialise(W, caps, sd, pr, log); qcache = CC.QualifiedViewCache(cache, keep)
    full_query = CO.load_json(paths['m6.preflight'])['qualified_query_sources']; items, evidence = items_for(cam, O, qcache, cache, sources, full_query)
    par_ = parity(items, qcache, r4, D, int(par['collate_chunk'])); adm = admission(items)
    # holds
    G14 = pd.read_parquet(paths['prep_a14.closure_groups']); Ov = pd.read_parquet(paths['prep_a19.g2v_order']); held_groups = set(Ov.group.astype(str).iloc[:int(par['g2v_held_cap']) + int(par['g2v_buffer'])])
    holdout = set(G14.capture[G14.group.astype(str).isin(held_groups)].astype(str)); reservation = set(G14.capture[G14.reserved_role.isin(PR2.PROTECTION_RESERVATIONS)].astype(str)); other = set().union(*[set(e['captures']) for e in ents]) if ents else set()
    clo = EX.Closure(C.capture, C.m6_component, C.e, C.n, float(par['link_radius_m']), CO.M6_MANIFEST[:12]); U = {c: clo.units(c, float(e), float(n)) for c, e, n in zip(C.capture, C.e, C.n)}
    protected = set().union(*[U[c] for c in holdout if c in U]) | set().union(*[U[c] for c in reservation if c in U]) | set().union(*[set(e['units']) for e in ents])
    pu = set().union(*[U[c] for c in caps]); sharing = int(sum(1 for c, u in U.items() if c not in set(caps) and u & pu))
    holds = dict(holdout=holdout, reservation=reservation, other_role=other, quarantined=set(C.capture[C.m6_quarantined.astype(bool)]), qualified_keep={c: set(v) for c, v in keep.items()}, sharing=sharing,
                 protected_sources=dict(holdout_groups=len(held_groups), holdout_captures=len(holdout), reservation_captures=len(reservation), allocations=[e['name'] for e in ents], link_radius_m=float(par['link_radius_m'])))
    comp_of = dict(zip(C.capture, C.m6_component)); pro = protections(items, cam, prot, forbidden, holds, comp_of, int(par['seed']))
    # depth availability and feature reuse (metadata / existing sidecars only)
    from biel_visual_graph import archive as AR
    from encounter_field.common import BUNDLE_INDEX
    from encounter_data import camera as CM
    bundle = AR.Bundle(index_npz=BUNDLE_INDEX if Path(BUNDLE_INDEX).exists() else None); q = D[D.state == 'qualified'].set_index('observation_id'); depth = {}
    tv_obs = sorted(set().union(*[set(v) for v in keep.values()]))
    for o in tv_obs:
        br = int(q.at[o, 'bundle_row']); r4.authenticate(int(bundle.file_of[br])); z = bundle.npz_row(br, ['cell_depth', 'cell_valid']); dz, vz = np.asarray(z['cell_depth'], np.float32), np.asarray(z['cell_valid'], np.float32); depth[o] = int(((vz >= 0.5) & np.isfinite(dz) & (dz > 0)).sum())
    own = pd.read_parquet(paths['m6.record_evidence'], columns=['observation_id', 'pitch_rad', 'roll_rad'], filters=[('provider', '==', 'apple')]).set_index('observation_id').loc[tv_obs]; pr['_own'] = own.to_dict(orient='index')
    import pyarrow.dataset as ds
    L = ds.dataset(pr['qualification']['images_ledger']['path']).to_table(columns=L_COLS, filter=ds.field('observation_id').isin(tv_obs)).to_pandas()
    stores = {k: Path(v) for k, v in pr['feature_stores'].items()}; reuse = set(); binding = CM.feature_binding()
    want = {}
    led_parent = Path(pr['qualification']['images_ledger']['path']).parent
    for r in L.itertuples(index=False):
        it = dict(key=r.observation_id, archive_path=str(led_parent / r.payload_archive), offset_data=int(r.payload_offset), size=int(r.payload_size), expected_pixel_sha256=str(r.pixel_sha256), fov_deg=float(q.at[r.observation_id, 'hfov_deg']), face_name=CC.FACE_NAME[int(q.at[r.observation_id, 'face'])], pitch=float(pr['_own'][r.observation_id]['pitch_rad']), roll=float(pr['_own'][r.observation_id]['roll_rad']))
        want[r.observation_id] = CM.item_identity(it)
    for n, d_ in stores.items():
        for f in sorted(d_.glob('features_*.json')):
            s = CO.load_json(f)
            if s.get('binding') != binding: continue
            reuse |= {k for k, h in s['items'].items() if want.get(k) == h}
    pr['_reuse'] = reuse; pr['_reuse_stores'] = sorted(stores)
    TP, TV, scope = tranche(cam, O, qcache, cache, D, L, W, pr, holds, U, protected, depth)
    if scope['holds']['protected_overlap']: raise RuntimeError('the tranche units meet protected units: refused')
    scn = scenarios(paths, TP); ev, SG = events(paths, C, dict(max_gap_s=float(par['events']['max_gap_s']), max_step_m=float(par['events']['max_step_m']))); nov = nonoverlap(TP)
    I = pd.DataFrame([dict(protocol=p, role=r, **{k: (json.dumps(v) if isinstance(v, (list, dict, set)) else v) for k, v in x.items()}) for (p, r), it in items.items() for x in it])
    qd = D[D.state == 'qualified']; diff = qd.m6_azimuth_diff_deg.astype(float).abs()
    adapter_rec = dict(version=CC.VERSION, source=CC.SOURCE, qualified_sources=sources, labelled_views=int(len(D)), qualified=int(len(qd)), refused=int((D.state == 'refused').sum()), refusal_reasons=D[D.state == 'refused'].reason.str.split(':').str[0].value_counts().head(12).astype(int).to_dict(),
                       qualified_by_face={CC.FACE_NAME[int(k)]: int(v) for k, v in qd.face.value_counts().items()}, qualified_by_basis=qd.basis.value_counts().astype(int).to_dict(), qualified_captures=int(qd.capture.nunique()),
                       m6_numeric_parity=dict(max_abs_azimuth_diff_deg=round(float(diff.max()), 6) if len(diff) else None, median_abs_deg=round(float(diff.median()), 6) if len(diff) else None, by_face={CC.FACE_NAME[int(f)]: round(float(g.m6_azimuth_diff_deg.astype(float).abs().max()), 6) for f, g in qd.groupby('face')},
                                              m6_sources_replaced=qd.m6_heading_source.value_counts().astype(int).to_dict(), statement='the consumed number is the derived one; the m6 value it replaces and the difference are kept per view'),
                       level_contract=dict(limit_deg=float(pr['qualification']['level_limit_deg']), max_abs_face_tilt_map_deg=round(float(np.maximum(qd.face_tilt_map_pitch_deg.astype(float).abs(), qd.face_tilt_map_roll_deg.astype(float).abs()).max()), 4) if len(qd) else None,
                                           max_abs_composition_tilt_deg=round(float(np.maximum(qd.composition_pitch_deg.astype(float).abs(), qd.composition_roll_deg.astype(float).abs()).max()), 4) if len(qd) else None, consumer_assumption='the consumer pinhole reference assumes pitch = roll = 0; the level contract bounds the omitted tilt'),
                       views_v2_digest=CO.digest(W[['observation_id', 'heading_rad', 'heading_source', 'hfov_deg']].astype(str).values.tolist()))
    remaining = dict(schema='a35-remaining-v1', items=[
        dict(id='observation_qualification', state='open (tranche prepared)', detail=f'all {len(I)} pool items are metadata_candidate: the 283 pairs were never correspondence-checked; corr_tranche runs the accepted check after review'),
        dict(id='evaluation_campaign_evidence', state='open', detail='0 verified campaign identities; the consumer campaign gate refuses evaluation inference on proxies; no event evidence joins any pool pair'),
        dict(id='refused_siblings', state='by design', detail=f'{int((D[D.capture.isin(caps)].state == "refused").sum())} views of the pool captures are refused by the camera lane (faces outside the qualified contract); they are never context or target'),
        dict(id='opposite_facing_pairs', state='open (specification drafted)', detail=f'{scope["strata"].get("rotation_no_overlap", 0)} unordered pairs whose qualified views point apart have no corresponding-view route through qualified faces; they need the non-overlapping stratum (specified here, not adopted)'),
        dict(id='cohort_floors', state='open', detail={f'{p}.{r}': dict(pairs=len({x["pair_id"] for x in it}), settings=len({int(x["setting"]) for x in it})) for (p, r), it in items.items()}),
        dict(id='learning_curve', state='open', detail='no training-size claim without learning-curve evidence')],
        statement='exact remaining failures after the consumer integration; none is relabelled or relaxed here')
    CO.save_parquet(D, sd / OUTPUTS['decisions']); CO.save_parquet(W, sd / OUTPUTS['views']); CO.save_parquet(I, sd / OUTPUTS['items'])
    CO.save_json(sd / OUTPUTS['parity'], dict(schema='a35-consumer-parity-v1', adapter=adapter_rec, cache=cstat, item_evidence=evidence, parity=par_, admission=adm)); CO.save_json(sd / OUTPUTS['protections'], pro)
    CO.save_json(sd / OUTPUTS['tranche'], scope); CO.save_parquet(TV, sd / OUTPUTS['tranche_views']); CO.save_parquet(TP, sd / OUTPUTS['tranche_pairs']); CO.save_json(sd / OUTPUTS['scenarios'], scn)
    CO.save_json(sd / OUTPUTS['events'], ev); CO.save_parquet(SG.astype({c: str for c in ('devices', 'sequences', 'source_pins') if c in SG}), sd / OUTPUTS['event_segments']); CO.save_json(sd / OUTPUTS['nonoverlap'], nov); CO.save_json(sd / OUTPUTS['remaining'], remaining)
    summ = dict(schema='a35-summary-v1', status='metadata, existing records and existing frozen teacher rows only: no pixel, request, GPU, fitting, evaluation or registration', adapter=dict(qualified=adapter_rec['qualified'], source=CC.SOURCE),
                pool=dict(unordered_pairs=scope['unordered_pairs'], settings=scope['settings'], captures=scope['captures'], views=scope['views'], strata=scope['strata']), items=int(len(I)), query_qualified_items=int(sum(v['query_admissible'] for v in adm.values())), admitted=0,
                features=scope['features']['to_produce'], completion='NOT complete: zero admitted principal items until the released correspondence tranche establishes corresponding views')
    CO.save_json(sd / OUTPUTS['record'], summ)
    return S.write(sd, rsha, inputs, dict(summary=dict(qualified=adapter_rec['qualified'], items=int(len(I)), admitted=0)), log)
