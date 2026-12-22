"""Stage `intake` of the recovered local metadata (handoff steps 1-3). CPU, single process, metadata tables only.

  1. authenticate   the supplied set (every listed file) and the accepted d3 cohort mappings (authenticate.py); refuse anything altered, missing or
                    unrecognized; the Apple calibration rows must be bound to the d3-pinned tables.
  2. preserve       mapillary_sequence_intake: one row per admitted Mapillary provider ID with the raw provider sequence from BOTH supplied sources
                    (roles table and the join), their provenance and agreement, the d3 capture / inherited role it maps to (identity mismatches refuse);
                    mapillary_lens_provenance: every supplied direct lens row verbatim (duplicate provider-ID rows retained) with per-ID cross-source
                    disagreement flags; apple_calibration_metadata: every supplied Apple row verbatim with its qualification fields untouched, donor
                    pose kept unqualified and the trip identity explicitly absent. Every row carries a row_identity digest of its supplied values.
  3. protect        closure.protect over the 99,092 admitted d3 captures with capture, duplicate, inherited setting / group and recovered sequence links
                    (every recorded sequence value of every source joins its captures); initial conflicts by source, the resulting quarantine, its
                    observations and its effect on the accepted d3 established / principal pairs.
  4. report         missing_inputs.json (machine-readable) and preflight.json: camera, campaigns, protected cohort support and experiment
                    authorization separately; unready for the known missing evidence. raw sequence grouping is never verified_campaign."""
import json, time
from pathlib import Path
import numpy as np, pandas as pd
from .common import WORK, sha_bytes, now, save_json, save_parquet, load_json, stage_receipt, stage_complete
from . import authenticate as AU, closure as CL

LENS_FIELDS = ('camera_type', 'focal', 'k1', 'k2', 'sequence', 'own_lens_classification', 'make', 'model', 'captured_at')


def row_identity(df):
    """sha256 of each row's supplied values (column-name order, JSON with NaN as null): binds every derived row to the exact supplied record."""
    cols = list(df.columns); vals = df.astype(object).where(df.notna(), None).values.tolist()
    return [sha_bytes(json.dumps(dict(zip(cols, v)), sort_keys=True, default=str).encode()) for v in vals]


def mapillary_sequences(J, Ro, X, V):
    """One row per admitted Mapillary provider ID: raw sequence values from both supplied sources, agreement, d3 capture and inherited role."""
    for name, d, key in (('sequence join', J, 'source_id'), ('sequence roles', Ro, 'provider_id')):
        if d[key].duplicated().any(): raise RuntimeError(f'{name}: duplicate provider IDs: refused (the supplied snapshot is one row per ID)')
    M = V[V.provider == 'mapillary'].drop_duplicates('provider_id')[['provider_id', 'source_capture_group', 'split']]
    ids = set(M.provider_id)
    if set(J.source_id) != ids or set(Ro.provider_id) != ids: raise RuntimeError('supplied Mapillary IDs differ from the admitted d3 Mapillary provider IDs: refused')
    T = Ro.assign(row_identity=row_identity(Ro)).merge(J.rename(columns=dict(source_id='provider_id', sequence_id='join_sequence_id', provenance_path='join_provenance_path')).assign(join_row_identity=row_identity(J)), on='provider_id', how='left')
    T = T.merge(M.rename(columns=dict(source_capture_group='d3_capture', split='d3_split')), on='provider_id', how='left')
    bad = T[(T.source_capture_group != T.d3_capture) | (T.split != T.d3_split)]
    if len(bad): raise RuntimeError(f'{len(bad)} supplied rows map to another capture / inherited role than d3: refused')
    T['raw_sequence_group'] = T.sequence_id.astype(object); T['sources_agree_on_sequence'] = T.sequence_id.astype(str) == T.join_sequence_id.astype(str)
    T['initial_sequence_conflict_supplied'] = T.provider_id.isin(set(X.provider_id)); T['verified_campaign'] = False
    T['campaign_evidence'] = 'provider_sequence_unverified: a provider upload sequence grouping, not an independently verified acquisition campaign'
    T['sequence_membership_scope'] = 'eligible_snapshot_only: members of the sequence outside the admitted eligible IDs were not supplied and are not read'
    return T


def lens_provenance(I, T):
    """Every supplied direct lens row verbatim, plus per-provider-ID cross-source disagreement flags and agreement with the provider sequence."""
    L = I.copy(); L.insert(0, 'row_identity', row_identity(I)); n = L.groupby('image_id').image_id.transform('size'); L['rows_for_image_id'] = n.astype(int)
    for f in LENS_FIELDS:
        if f in L.columns:
            L[f'{f}_disagrees_across_sources'] = L.groupby('image_id')[f].transform(lambda s: s.dropna().astype(str).nunique() > 1).astype(bool)   # disagreement among recorded values only
            L[f'{f}_missing_in_some_source'] = L.groupby('image_id')[f].transform(lambda s: bool(s.isna().any() and s.notna().any())).astype(bool)
    seq = dict(zip(T.provider_id, T.sequence_id.astype(str))); L['lens_sequence_status'] = ['absent_in_source' if (v is None or (isinstance(v, float) and v != v)) else ('agrees' if str(v) == seq.get(i) else 'differs') for i, v in zip(L.image_id, L.sequence)]   # a missing value is missingness, never a disagreement
    L['calibration_evidence'] = 'none: provider lens metadata as recorded; own_lens_classification is an existing code label (estimated / default / excluded / unestimated), not calibration; no rotation, gravity, frame basis or extrinsics in the source schema'
    L['units'] = 'focal, k1, k2 as provided by the Mapillary camera_parameters fields (not converted); captured_at epoch milliseconds'
    return L


def apple_metadata(Ap, V):
    """Every supplied Apple row verbatim (qualification fields untouched) with the trip identity explicitly absent and donor pose unqualified."""
    A = Ap.copy(); A.insert(0, 'row_identity', row_identity(Ap))
    A['in_d3_cohort_manifest'] = A.observation_id.isin(set(V.observation_id)); A['trip_identity'] = ''; A['verified_campaign'] = False
    A['trip_identity_evidence'] = 'absent: lookaround / acquisition ledger sequence and collection IDs are null; the pinned parser defines no trip field; build_id is a publication revision'
    A['pose_qualification'] = np.where(A.pose_is_from_same_capture, np.where(A.tilt_verified, 'own_capture_tilt_verified', np.where(A.yaw_verified, 'own_capture_yaw_verified_only', 'own_capture_unverified')), 'donor_metadata_unqualified')
    return A


def sequence_links(T, L):
    """(capture, key) links of every recorded sequence value of every supplied source, namespaced so equal provider sequence keys unify across sources."""
    cap = dict(zip(T.provider_id, T.d3_capture)); rows = []
    for src, ids, vals in (('roles', T.provider_id, T.sequence_id), ('join', T.provider_id, T.join_sequence_id), ('lens', L.image_id, L.sequence), ('lens_tile', L.image_id, L.census_tile_sequence_id)):
        for i, v in zip(ids, vals):
            if v is None or (isinstance(v, float) and v != v) or str(v) in ('', 'None', '<NA>'): continue
            rows.append(dict(capture=cap[i], key=f'seq:{v}', source=src))
    return pd.DataFrame(rows).drop_duplicates(['capture', 'key'])


def closure_table(C, links):
    """Admitted captures with their link columns; the recovered sequence links are folded into one canonical per-capture sequence column after a
    pre-union of all sequence keys (a capture with several recorded keys joins all of them)."""
    C = C[['capture', 'provider', 'split', 'n_splits', 'capture_component', 'setting', 'group']].copy(); C['setting'] = 'set:' + C.setting.astype(str); C['group'] = 'grp:' + C.group.astype(str); C['capture_component'] = 'dup:' + C.capture_component.astype(str)
    K = links.drop_duplicates(['capture', 'key']); keys = sorted(set(K.key)); kid = {k: i for i, k in enumerate(keys)}; uf = CL.UF(len(keys))
    for cap, g in K.groupby('capture'):
        ks = [kid[k] for k in g.key]
        for k in ks[1:]: uf.union(ks[0], k)
    canon = {cap: keys[uf.find(kid[g.key.iloc[0]])] for cap, g in K.groupby('capture')}
    C['raw_sequence_group'] = C.capture.map(canon).astype(object); return C


def d3_effect(Cq, P, O, prot):
    """Accepted d3 established pairs and principal pair lists touching quarantined captures (reported, the d3 tables are not modified)."""
    q = set(Cq.capture[Cq.quarantined]); est = P[P.qualification == 'established']
    out = dict(established_pairs=int(len(est)), established_pairs_touching_quarantine=int((est.capture_a.isin(q) | est.capture_b.isin(q)).sum()))
    for p in ('represented', 'excluded_settings'):
        for k in ('principal_fit', 'principal_eval'):
            ids = set(prot[p][k]); sub = O[O.pair_id.isin(ids)]; out[f'{p}_{k}'] = dict(pairs=int(len(sub)), touching_quarantine=int((sub.context.isin(q) | sub.target.isin(q)).sum()))
    return out


def missing_inputs(T, L, A, fresh, bounds, rec):
    lens_ids = set(L.image_id)
    return [dict(id='apple_trip_sequence_identity', affects=['campaigns', 'protection'], state=f'absent for all {A.pano_id.nunique()} admitted later panoramas ({len(A)} crops)', needed='an acquisition-event / trip identity per later panorama from an authenticated provider or capture record', not_substitutable_by=['capture day', 'build_id', 'position'], evidence='reviews/trip_audit/review.md'),
            dict(id='verified_acquisition_campaign_identity', affects=['campaigns', 'protected_cohort_support'], state=f'0 verified identities; {T.sequence_id.nunique()} raw Mapillary provider sequences cover all {len(T)} admitted Mapillary IDs but are upload groupings, not verified campaigns', needed='genuine acquisition-event evidence linking sequences / captures to independent campaigns', evidence='reviews/trip_audit/review.md'),
            dict(id='apple_full_camera_calibration', affects=['camera'], state=f'{int(A.metadata_present.sum())} rows with raw orientation / FOV; {int(A.yaw_verified.sum())} yaw-verified; {int(A.tilt_verified.sum())} tilt-verified; {int(A.calibration_verified.sum())} calibration-verified; {int((~A.pose_is_from_same_capture).sum())} donor poses unqualified', needed='exact per-face camera_metadata (fov_s, fov_h, cy, oriented position yaw / pitch / roll) keyed by panorama ID and build with a documented rig-to-world convention, or independently surveyed / IMU orientation with uncertainty', evidence='reviews/calibration_audit/review.md'),
            dict(id='mapillary_camera_frame_basis', affects=['camera'], state=f'direct lens rows for {len(lens_ids)} of {len(T)} IDs ({len(set(T.provider_id) - lens_ids)} without); no rotation, gravity, frame basis or extrinsics in the source schemas; own_lens_classification is a code label', needed='calibrated orientation / frame basis and the transform into the corrected crop', evidence='reviews/trip_audit/intake_manifest.json'),
            dict(id='complete_provider_sequence_membership', affects=['protection'], kind='protected_membership', state=f'the {T.sequence_id.nunique()} sequences are known only through admitted eligible IDs; whether any sequence also holds sealed outer-test or excluded images is unknown', needed='a membership attestation for every sequence (or an authorized protected-side check) without this intake reading outer-test rows', note='not read and not invented; sequence-level separation from sealed data is NOT asserted'),
            dict(id='fresh_camera_validation_cohort', affects=['camera'], state=f'{fresh.get("fresh_eligible_panoramas")} fresh eligible panoramas under the accepted closure (all {fresh.get("all_camera_inspected_panoramas")} camera-admitted panoramas inspected)', needed='new protected components registered before their outcomes are viewed, with known camera calibration and independent trip identities', evidence='reviews/acquisition_scope/fresh_camera_holdout.json'),
            dict(id='qualified_encounters_across_settings', affects=['protected_cohort_support'], state=f'{bounds.get("established_settings_within_5m")} established settings within 5 m across all providers; descriptive minimum 10 and inferential 20 evaluation settings per protocol', needed='further qualified exact encounters (existing data under a separately specified qualification, or new capture)', evidence='reviews/acquisition_scope/metadata_bounds.json')]


def expected_inputs(recipe):
    """(supplied file paths, d3 table paths, the input identity the intake stage records): authenticated afresh from the recipe."""
    use, sup = AU.supplied(recipe, WORK if recipe['inputs']['supplied'].get('root') is None else recipe['inputs']['supplied']['root']); paths, d3 = AU.d3(recipe); return use, paths, dict(supplied=sup, d3=d3)


def cohort_support(crec, eff):
    return dict(ready=False, quarantined_captures=crec['quarantined_captures'], quarantined_components=crec['quarantined_components'], d3_effect=eff, statement='this intake adds no qualified encounter; the accepted d3 readiness (not ready) is unchanged and the quarantine only removes support for this intake')


def run(recipe, rsha, out, log=print):
    out = Path(out); od = out / 'intake'; od.mkdir(parents=True, exist_ok=True); t0 = time.time()
    use, paths, inputs = expected_inputs(recipe); d3 = inputs['d3']
    rec = stage_complete(od, 'intake', rsha, inputs, log)
    if rec is not None: return rec
    J = pd.read_parquet(use['sequence_join']); Ro = pd.read_parquet(use['sequence_roles']); X = pd.read_parquet(use['sequence_conflicts']); I = pd.read_parquet(use['direct_intrinsics']); Ap = pd.read_parquet(use['apple_calibration'])
    V = pd.read_parquet(paths['views'], columns=['observation_id', 'provider', 'provider_id', 'source_capture_group', 'split']); C = pd.read_parquet(paths['captures']); P = pd.read_parquet(paths['pairs'], columns=['capture_a', 'capture_b', 'qualification']); O = pd.read_parquet(paths['ordered_pairs'], columns=['pair_id', 'context', 'target']); prot = load_json(paths['protocols'])
    bind = AU.apple_bindings(Ap, d3['pins']); fresh = load_json(use['fresh_camera_holdout']); bounds = load_json(use['metadata_bounds'])
    T = mapillary_sequences(J, Ro, X, V); L = lens_provenance(I, T); A = apple_metadata(Ap, V); log(f'preserved: {len(T)} Mapillary IDs / {T.sequence_id.nunique()} raw sequences, {len(L)} lens rows / {L.image_id.nunique()} IDs, {len(A)} Apple rows')
    links = sequence_links(T, L); CC = closure_table(C, links); link_cols = ['capture_component', 'setting', 'group', 'raw_sequence_group']
    init = CL.initial_conflicts(CC.assign(seq=T.set_index('d3_capture').sequence_id.reindex(CC.capture).values), ['capture_component', 'setting', 'group', 'seq'])
    sup_seq = set(X.sequence_id.astype(str)); got_seq = set(init['seq']['conflicting_values'])
    if sup_seq != got_seq or init['seq']['captures'] != int(X.provider_id.nunique()): raise RuntimeError(f'recomputed sequence conflicts ({len(got_seq)} sequences / {init["seq"]["captures"]} IDs) differ from the supplied table ({len(sup_seq)} / {X.provider_id.nunique()}): refused')
    Cq, K, crec = CL.protect(CC, link_cols); log(f'closure: {crec["components"]} components; quarantined {crec["quarantined_components"]} components / {crec["quarantined_captures"]} captures ({crec["quarantined_by_sequence_links"]["captures"]} newly by sequence links)')
    Vq = V.merge(Cq[['capture', 'component', 'quarantined', 'quarantined_by_sequence_links', 'quarantine_reason']], left_on='source_capture_group', right_on='capture', how='left')
    if Vq.quarantined.isna().any(): raise RuntimeError('a d3 view maps to no admitted capture: refused')
    QO = Vq[Vq.quarantined].drop(columns=['capture']).reset_index(drop=True); eff = d3_effect(Cq, P, O, prot)
    T['quarantined'] = T.d3_capture.map(dict(zip(Cq.capture, Cq.quarantined))).astype(bool); A['d3_capture'] = 'later:' + A.pano_id.astype(str); A['in_admitted_capture_population'] = A.d3_capture.isin(set(Cq.capture)); qmap = dict(zip(Cq.capture, Cq.quarantined)); A['closure_status'] = ['outside_admitted_capture_population' if c not in qmap else ('quarantined' if qmap[c] else 'not_quarantined') for c in A.d3_capture]   # later crops without measured views are not admitted captures of d3
    miss = missing_inputs(T, L, A, fresh, bounds, crec)
    seqq = T.groupby('sequence_id').quarantined.agg(['all', 'any'])
    closure_rec = dict(scope=dict(population='the admitted d3 combined eligible manifest: r4 eligible train / validation captures of every provider plus the later Apple captures with measured views', captures=int(len(Cq)), observations=int(len(V)), mapillary_ids=int(len(T)), apple_later_metadata_rows=int(len(A)), apple_later_captures_in_population=int(A.loc[A.in_admitted_capture_population, 'd3_capture'].nunique()),
                                    bounded_by='admitted eligible identities only: sequence members, duplicates or settings outside the eligible snapshot (sealed outer test, excluded rows) are not read and not represented', links=link_cols, positive_protection='admitted d3 capture with exactly one inherited role in {train, val}'),
                       initial_conflicts=dict(provider_sequences=dict(sequences=init['seq']['values'], admitted_ids=init['seq']['captures'], equals_supplied_table=True), inherited_settings=dict(settings=init['setting']['values'], captures=init['setting']['captures'], note='already spanning both roles in accepted d3 (pre-existing; independent of the recovered sequences)'),
                                              inherited_groups=dict(groups=init['group']['values'], captures=init['group']['captures']), duplicate_components=dict(components=init['capture_component']['values'], captures=init['capture_component']['captures'])),
                       resulting=crec, quarantined_observations=int(len(QO)), quarantined_observations_by_provider=QO.provider.value_counts().astype(int).to_dict(), sequences=dict(total=int(T.sequence_id.nunique()), wholly_quarantined=int(seqq['all'].sum()), partly_quarantined=int((seqq['any'] & ~seqq['all']).sum()), untouched=int((~seqq['any']).sum())),
                       mapillary_ids_quarantined=int(T.quarantined.sum()), apple_later_captures_quarantined=int(A.loc[A.closure_status == 'quarantined', 'd3_capture'].nunique()), d3_effect=eff, d3_records_modified=False)
    pf = dict(recipe_sha256=rsha,   # outputs carry no timestamp (deterministic bytes); the stage record holds the write time
              camera=dict(qualified=False, apple=dict(rows=int(len(A)), metadata_present=int(A.metadata_present.sum()), own_capture=int(A.pose_is_from_same_capture.sum()), donor_unqualified=int((~A.pose_is_from_same_capture).sum()), yaw_verified=int(A.yaw_verified.sum()), tilt_verified=int(A.tilt_verified.sum()), calibration_verified=int(A.calibration_verified.sum()), full_queries=0, query_states=A.query_state.value_counts().astype(int).to_dict()),
                          mapillary=dict(ids=int(len(T)), ids_with_direct_lens=int(L.image_id.nunique()), lens_rows=int(len(L)), classification_rows=L.own_lens_classification.value_counts().astype(int).to_dict(), camera_qualified=int(L.camera_qualified.sum()), rotation_present=int(L.rotation_present.sum()), gravity_present=int(L.gravity_present.sum()), frame_basis_verified=int(L.frame_basis_verified.sum())), statement='no new camera conversion or qualification; recorded orientation / FOV / lens values are supplied metadata, not calibration'),
              campaigns=dict(verified_campaigns=0, raw_provider_sequences=int(T.sequence_id.nunique()), mapillary_ids_with_raw_sequence=int(T.sequence_id.notna().sum()), apple_panoramas_without_trip_identity=int(A.pano_id.nunique()), raw_sequence_is_verified_campaign=False, campaign_ready=False),
              protected_cohort_support=cohort_support(crec, eff),
              experiment_ready=False, experiment_authorized=False, missing_inputs=[m['id'] for m in miss])
    outs = dict(mapillary_sequence_intake=od / 'mapillary_sequence_intake.parquet', mapillary_lens_provenance=od / 'mapillary_lens_provenance.parquet', apple_calibration_metadata=od / 'apple_calibration_metadata.parquet', closure_captures=od / 'protection_closure_captures.parquet', closure_components=od / 'protection_closure_components.parquet', quarantined_observations=od / 'quarantined_observations.parquet', missing_inputs=od / 'missing_inputs.json', preflight=od / 'preflight.json')
    for k, df in (('mapillary_sequence_intake', T), ('mapillary_lens_provenance', L), ('apple_calibration_metadata', A), ('closure_captures', Cq), ('closure_components', K), ('quarantined_observations', QO)): save_parquet(df, outs[k])
    save_json(outs['missing_inputs'], dict(schema='metadata-intake-missing-inputs-v1', recipe_sha256=rsha, missing=miss)); save_json(outs['preflight'], pf)
    rec = dict(stage='intake', written=now(), recipe_sha256=rsha, apple_bindings=bind, preserved=dict(mapillary_ids=int(len(T)), raw_sequences=int(T.sequence_id.nunique()), sources_disagree_on_sequence=int((~T.sources_agree_on_sequence).sum()), lens_rows=int(len(L)), lens_ids=int(L.image_id.nunique()), lens_ids_with_multiple_rows=int(L.loc[L.rows_for_image_id > 1, 'image_id'].nunique()), lens_ids_with_any_disagreement=int(L.loc[L.filter(like='_disagrees_across_sources').any(axis=1), 'image_id'].nunique()), lens_ids_with_missing_in_some_source=int(L.loc[L.filter(like='_missing_in_some_source').any(axis=1), 'image_id'].nunique()), lens_rows_sequence_status=L.lens_sequence_status.value_counts().astype(int).to_dict(), apple_rows=int(len(A)), apple_in_d3_manifest=int(A.in_d3_cohort_manifest.sum())),
               closure=closure_rec, preflight=pf, seconds=round(time.time() - t0, 1))
    rec['receipt'] = stage_receipt('intake', rsha, inputs, outs, od); save_json(od / 'intake.json', rec); log(json.dumps(dict(closure={k: closure_rec[k] for k in ('initial_conflicts', 'quarantined_observations', 'sequences', 'mapillary_ids_quarantined', 'apple_later_captures_quarantined', 'd3_effect')}), default=str)[:3000]); return rec
