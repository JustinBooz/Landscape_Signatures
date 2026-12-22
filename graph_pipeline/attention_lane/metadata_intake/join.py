"""Stage `provider_join` (provider_metadata_handoff.md, Delivery; m2 join review J1..J3): deterministic join of the provider outcomes into the
metadata intake, the protection closure re-derived with every recorded sequence value, the updated missing-input manifest and a runnable preflight.

J1 upstream compatibility: before any upstream table is read, each upstream stage record (intake, provider_apple, provider_mapillary) must carry the
CURRENT recipe digest and exactly the input / config identity the current recipe implies (the supplied set and d3 chain re-authenticated afresh, the
provider manifest and request manifests, the provider / rate / timeout config), complete registered code identity equal to the current code, exactly
the registered outputs with their recorded digests, and (provider stages) a ledger state that is a prefix of the authorization's one ledger (obtained through its registered binding). An internally
consistent upstream from another recipe or input set refuses; it is never rehashed into a new dependency.

J2 consistent protection: the closure is recomputed from the intake links plus every returned sequence identifier, and EVERY published protection
claim derives from that one closure: per-capture / per-component tables, quarantined observations, per-ID quarantine in the joined tables, component
counts, the d3 effect (established pairs and principal lists touching quarantine) and the preflight cohort support. The intake values are published
beside them, labelled `baseline_intake`. Inherited roles are never reassigned and d3 is not modified.

J3 source-aware disagreement: every cached observation (role table, sequence join table, each lens-provenance row, the census-tile sequence) and every
refresh value is kept as its own row with source and source-row / response identity (mapillary_source_observations); per ID and field (sequence,
captured_at, camera_type, make, model, focal, k1, k2) the joined table reports the values by source, whether ANY two present sources disagree, and the
refresh-vs-cached status (agrees / agrees_with_some_cached / disagrees / missing_in_refresh / missing_in_cached / missing_in_both / not_returned /
not_refreshed). Missing values are missingness, never imputed. A sequence becomes a closure edge only when it is a provider identifier (string /
integer); null, empty and malformed values (arrays, objects) never create edges.

Readiness stays separate and false: raw metadata present / conventions documented / camera independently qualified / campaign independently verified
/ experiment ready are distinct statuses."""
import json, math, time
from pathlib import Path
import pandas as pd
from .common import OUTPUTS, iso_ms, sha_file, now, save_json, save_parquet, load_json, code_hashes, required_code, required_outputs, stage_receipt, stage_complete
from . import closure as CL, dispatch as DS, intake as IN, mapillary_meta as MM, provider as PV

FIELDS = ('sequence', 'captured_at', 'camera_type', 'make', 'model', 'focal', 'k1', 'k2')
LINK_COLS = ['capture_component', 'setting', 'group', 'raw_sequence_group']


def authenticate_stage(folder, name, rsha, expected_inputs):
    """A completed upstream stage, authenticated against the CURRENT run before any of its outputs is read. Returns (record, {output key: sha256})."""
    folder = Path(folder); p = folder / f'{name}.json'
    if not p.exists(): raise RuntimeError(f'{name}: upstream stage record is missing: refused')
    rec = load_json(p); r = rec.get('receipt') or {}
    if r.get('recipe_sha256') != rsha or rec.get('recipe_sha256') != rsha: raise RuntimeError(f'{name}: upstream ran under another recipe: refused')
    if r.get('inputs') != expected_inputs: raise RuntimeError(f'{name}: upstream input / config identity differs from the one the current recipe implies: refused')
    code = required_code(name, r)
    if code != code_hashes(list(code)): raise RuntimeError(f'{name}: upstream ran under another code identity: refused')
    if not r.get('outputs'): raise RuntimeError(f'{name}: upstream lists no outputs: refused')
    required_outputs(name, list(r['outputs']), {k: e.get('path') for k, e in r['outputs'].items()})
    for k, e in r['outputs'].items():
        q = folder / e['path']
        if not q.exists() or sha_file(q) != e['sha256']: raise RuntimeError(f'{name}: output {k} is missing or differs from its recorded identity: refused')
    return rec, {k: e['sha256'] for k, e in r['outputs'].items()}


# ------------------------------------------------------------------------------------------------------------------------ Mapillary observations
def _present(v):
    if v is None or v is pd.NA: return False
    if isinstance(v, float) and not math.isfinite(v): return False
    return not (isinstance(v, str) and v.strip() in ('', 'None', '<NA>', 'nan'))


def _norm(field, v):
    if field == 'captured_at': return int(round(float(v)))
    if field in ('focal', 'k1', 'k2'): return float(v)
    return str(v)


def mapillary_observations(T, L, R):
    """One row per (ID, field, source observation): cached role / join rows, every lens-provenance row (and its census-tile sequence) and every
    refresh value, each with its source-row or response identity. Absent / null values are not rows (missingness is derived, never imputed)."""
    rows = []
    def add(i, f, src, row, origin, v):
        if f == 'sequence' and src == 'm2_refresh' and not MM._ident(v): return   # a malformed sequence is never an observation / edge
        if _present(v): rows.append(dict(provider_id=str(i), field=f, source=src, source_row=str(row), origin=str(origin), value=json.dumps(_norm(f, v))))
    for r in T.itertuples(index=False):
        add(r.provider_id, 'sequence', 'roles', r.row_identity, r.source, r.sequence_id); add(r.provider_id, 'sequence', 'join', r.join_row_identity, r.join_provenance_path, r.join_sequence_id)
    for r in L.itertuples(index=False):
        for f in FIELDS: add(r.image_id, f, 'lens', r.row_identity, r.intrinsics_source_path, getattr(r, f))
        add(r.image_id, 'sequence', 'lens_tile', r.row_identity, r.sequence_source_path, r.census_tile_sequence_id)
    for r in R.itertuples(index=False):
        v = json.loads(r.values); cp = v.get('camera_parameters'); src_row = f'attempt:{r.attempt}'
        for f in ('sequence', 'captured_at', 'camera_type', 'make', 'model'): add(r.provider_id, f, 'm2_refresh', src_row, r.response_sha256, v.get(f))
        if isinstance(cp, list) and len(cp) == 3:
            for f, x in zip(('focal', 'k1', 'k2'), cp): add(r.provider_id, f, 'm2_refresh', src_row, r.response_sha256, x)
    return pd.DataFrame(rows, columns=['provider_id', 'field', 'source', 'source_row', 'origin', 'value'])


def disagreements(Obs, ids, refresh_state):
    """Per ID: for every field the values by source, whether any two present sources disagree, and the refresh-vs-cached status."""
    by = {k: g for k, g in Obs.groupby(['provider_id', 'field'])}; out = []
    for i in ids:
        row = dict(provider_id=i); st = refresh_state.get(i, 'not_refreshed')
        for f in FIELDS:
            g = by.get((i, f)); vals = {} if g is None else {s: sorted(set(x.value)) for s, x in g.groupby('source')}
            cached = {v for s in vals if s != 'm2_refresh' for v in vals[s]}; new = set(vals.get('m2_refresh', []))
            row[f'{f}_sources'] = json.dumps(vals, sort_keys=True); row[f'{f}_disagrees_across_sources'] = len(cached | new) > 1
            if st != 'returned': s = 'not_refreshed' if st in ('not_refreshed', 'not_requested_refresh_skipped') else 'not_returned'
            elif not new and not cached: s = 'missing_in_both'
            elif not new: s = 'missing_in_refresh'
            elif not cached: s = 'missing_in_cached'
            elif new == cached: s = 'agrees'
            elif new & cached: s = 'agrees_with_some_cached'
            else: s = 'disagrees'
            row[f'{f}_refresh_status'] = s
        out.append(row)
    return pd.DataFrame(out)


def refresh_links(T, R):
    """(capture, key) edges of every returned sequence identifier; malformed / null sequences never become edges."""
    cap = dict(zip(T.provider_id.astype(str), T.d3_capture)); rows = []
    for r in R.itertuples(index=False):
        v = json.loads(r.values).get('sequence')
        if MM._ident(v): rows.append(dict(capture=cap[str(r.provider_id)], key=f'seq:{v}', source='m2_refresh'))
    return pd.DataFrame(rows, columns=['capture', 'key', 'source'])


def combined_closure(C, T, L, R):
    links = IN.sequence_links(T, L); extra = refresh_links(T, R)
    links = pd.concat([links, extra], ignore_index=True).drop_duplicates(['capture', 'key']) if len(extra) else links
    CC = IN.closure_table(C, links); Cq, K, crec = CL.protect(CC, LINK_COLS); return Cq, K, crec, len(extra)


def mapillary_join(T, MO, R, D, Cq):
    q = dict(zip(Cq.capture, Cq.quarantined)); qs = dict(zip(Cq.capture, Cq.quarantined_by_sequence_links))
    J = T[['provider_id', 'd3_capture', 'split', 'sequence_id', 'join_sequence_id', 'raw_sequence_group', 'quarantined']].rename(columns=dict(quarantined='baseline_intake_quarantined', raw_sequence_group='baseline_intake_raw_sequence_group'))
    J['quarantined'] = J.d3_capture.map(q).astype(bool); J['quarantined_by_sequence_links'] = J.d3_capture.map(qs).astype(bool); J['raw_sequence_group'] = J.d3_capture.map(dict(zip(Cq.capture, Cq.raw_sequence_group)))
    J = J.merge(MO[['provider_id', 'state', 'batch', 'attempt_used', 'response_sha256']].rename(columns=dict(state='provider_refresh_state', response_sha256='provider_response_sha256')), on='provider_id', how='left')
    vals = {str(i): (json.loads(v), json.loads(m)) for i, v, m in zip(R.provider_id, R['values'], R['malformed_fields'])}
    J['returned_values'] = [json.dumps(vals[i][0], sort_keys=True) if i in vals else '' for i in J.provider_id]; J['returned_malformed_fields'] = [json.dumps(vals[i][1], sort_keys=True) if i in vals else '' for i in J.provider_id]
    for f in ('computed_rotation', 'computed_geometry', 'computed_altitude', 'computed_compass_angle', 'compass_angle', 'exif_orientation', 'creator', 'organization'):
        J[f'returned_{f}'] = [json.dumps(vals[i][0][f]) if i in vals and f in vals[i][0] else '' for i in J.provider_id]
    J = J.merge(D, on='provider_id', how='left')
    J['computed_rotation_semantics'] = MM.SEMANTICS['computed_rotation']; J['sequence_semantics'] = MM.SEMANTICS['sequence']; J['verified_campaign'] = False; J['camera_qualified'] = False; return J


# ------------------------------------------------------------------------------------------------------------------------ Apple
def apple_join(A, O, P, Cm, Cq):
    O = O.astype({'pano_id': str, 'build_id': str}); A = A.copy(); A['pano_id'] = A.pano_id.astype(str); A['build_id'] = A.build_id.astype(str)
    q = dict(zip(Cq.capture, Cq.quarantined)); A = A.rename(columns=dict(closure_status='baseline_intake_closure_status'))
    A['closure_status'] = ['outside_admitted_capture_population' if c not in q else ('quarantined' if q[c] else 'not_quarantined') for c in A.d3_capture]
    J = A.merge(O[['pano_id', 'build_id', 'state', 'detail', 'tile_state', 'attempt_used', 'response_sha256', 'etag']].rename(columns=dict(state='provider_state', detail='provider_detail', response_sha256='provider_response_sha256', etag='provider_etag', attempt_used='provider_attempt')), on=['pano_id', 'build_id'], how='left')
    if J.provider_state.isna().any(): raise RuntimeError('an Apple crop has no provider outcome for its exact (pano, build): refused')
    cols = dict(revision='provider_revision', timestamp_ms='provider_timestamp_ms', raw_yaw='provider_raw_yaw', raw_pitch='provider_raw_pitch', raw_roll='provider_raw_roll', camera_metadata_idx='provider_camera_metadata_idx')
    if len(P) and 'revision' in P: J = J.merge(P.astype({'pano_id': str})[['pano_id', *cols]].rename(columns=cols), on='pano_id', how='left')
    else:
        for c in cols.values(): J[c] = pd.NA
    nc = Cm.groupby('pano_id').size() if len(Cm) and 'camera_order' in Cm else pd.Series(dtype=int); J['provider_camera_records'] = J.pano_id.map(nc).fillna(0).astype(int)
    sel = (J.provider_state == 'selected').values; ms = iso_ms(J.captured_at)
    J['raw_orientation_agrees'] = pd.array([bool(a == x and b == y and c == z) if s else pd.NA for s, a, b, c, x, y, z in zip(sel, J.provider_raw_yaw, J.provider_raw_pitch, J.provider_raw_roll, J.raw_yaw, J.raw_pitch, J.raw_roll)], dtype='boolean')
    J['timestamp_agrees'] = pd.array([bool(int(p) == int(m)) if s else pd.NA for s, p, m in zip(sel, J.provider_timestamp_ms, ms)], dtype='boolean')
    J['camera_face_association'] = 'unknown: no documented mapping from cropped face to provider camera record'; J['camera_qualified'] = False; return J


# ------------------------------------------------------------------------------------------------------------------------ stage
def run(recipe, rsha, out, log=print, registry=None):
    out = Path(out); sd = out / 'provider_join'; sd.mkdir(parents=True, exist_ok=True); t0 = time.time()
    use, paths, iin = IN.expected_inputs(recipe)
    expected = dict(intake=iin, provider_apple=PV.stage_inputs(recipe, 'provider_apple'), provider_mapillary=PV.stage_inputs(recipe, 'provider_mapillary'))
    ups = {n: authenticate_stage(out / n, n, rsha, expected[n]) for n in ('intake', 'provider_apple', 'provider_mapillary')}
    with DS.ledger_for(recipe, registry) as ledger:   # the authorization's one ledger (never the output root's)
        for n in ('provider_apple', 'provider_mapillary'):
            led = ups[n][0]['receipt'].get('ledger') or {}
            if led.get('path') != str(ledger.path) or not ledger.has_prefix(led): raise RuntimeError(f'{n}: its recorded ledger state is not a prefix of the authorization ledger: refused')
        lstate = ledger.state(); lsum = ledger.summary()
    inputs = {n: dict(record_sha256=sha_file(out / n / f'{n}.json'), outputs=ups[n][1]) for n in ups}; inputs['ledger'] = lstate
    rec = stage_complete(sd, 'provider_join', rsha, inputs, log)
    if rec is not None: return rec
    i = out / 'intake'; A = pd.read_parquet(i / 'apple_calibration_metadata.parquet'); T = pd.read_parquet(i / 'mapillary_sequence_intake.parquet'); L = pd.read_parquet(i / 'mapillary_lens_provenance.parquet'); Q0 = pd.read_parquet(i / 'protection_closure_captures.parquet')
    a = out / 'provider_apple'; O = pd.read_parquet(a / 'apple_outcome_ledger.parquet'); P = pd.read_parquet(a / 'apple_selected_panos.parquet'); Cm = pd.read_parquet(a / 'apple_selected_cameras.parquet')
    m = out / 'provider_mapillary'; MO = pd.read_parquet(m / 'mapillary_outcome_ledger.parquet'); MR = pd.read_parquet(m / 'mapillary_returned_metadata.parquet')
    C = pd.read_parquet(paths['captures']); V = pd.read_parquet(paths['views'], columns=['observation_id', 'provider', 'provider_id', 'source_capture_group', 'split']); Pp = pd.read_parquet(paths['pairs'], columns=['capture_a', 'capture_b', 'qualification']); Op = pd.read_parquet(paths['ordered_pairs'], columns=['pair_id', 'context', 'target']); prot = load_json(paths['protocols'])
    Cq, K, crec, n_new_links = combined_closure(C, T, L, MR); eff = IN.d3_effect(Cq, Pp, Op, prot)
    Vq = V.merge(Cq[['capture', 'component', 'quarantined', 'quarantined_by_sequence_links', 'quarantine_reason']], left_on='source_capture_group', right_on='capture', how='left')
    if Vq.quarantined.isna().any(): raise RuntimeError('a d3 view maps to no admitted capture: refused')
    QO = Vq[Vq.quarantined].drop(columns=['capture']).reset_index(drop=True)
    changed = int((Cq.set_index('capture').quarantined != Q0.set_index('capture').quarantined.reindex(Cq.capture)).sum())
    Obs = mapillary_observations(T, L, MR); D = disagreements(Obs, T.provider_id.astype(str).tolist(), dict(zip(MO.provider_id.astype(str), MO.state)))
    MJ = mapillary_join(T, MO, MR, D, Cq); AJ = apple_join(A, O, P, Cm, Cq)
    pf0 = load_json(i / 'preflight.json'); miss0 = load_json(i / 'missing_inputs.json')['missing']
    ast = AJ.drop_duplicates(['pano_id', 'build_id']).provider_state.value_counts().astype(int).to_dict(); ms = MO.state.value_counts().astype(int).to_dict()
    nsel = int((AJ.drop_duplicates(['pano_id', 'build_id']).provider_state == 'selected').sum()); rot = int((MJ.returned_computed_rotation != '').sum())
    disc = {f: dict(any_source_disagreement=int(D[f'{f}_disagrees_across_sources'].sum()), refresh_status=D[f'{f}_refresh_status'].value_counts().astype(int).to_dict()) for f in FIELDS}
    miss = []
    for e in miss0:
        e = dict(e)
        if e['id'] == 'apple_full_camera_calibration': e['provider_recovery'] = f'{nsel} of {AJ.pano_id.nunique()} panoramas returned exact pano / build / millisecond records with their referenced camera records; per-face association, crop transform and physical calibration remain unestablished; outcome states {ast}'
        if e['id'] == 'apple_trip_sequence_identity': e['provider_recovery'] = 'the pinned coverage-tile schema defines no trip / sequence field; revision, build and timestamp are provenance, not trips'
        if e['id'] == 'mapillary_camera_frame_basis': e['provider_recovery'] = f'computed_rotation returned for {rot} IDs: {MM.SEMANTICS["computed_rotation"]}; refresh states {ms}'
        if e['id'] == 'verified_acquisition_campaign_identity': e['provider_recovery'] = 'no provider field with documented acquisition-event independence was found; sequences and creators are not campaigns'
        if e['id'] == 'complete_provider_sequence_membership': e['provider_recovery'] = 'not requested: whole-sequence enumeration is outside the authorized metadata request; membership remains unknown'
        miss.append(e)
    support = IN.cohort_support(crec, eff)
    pf = dict(recipe_sha256=rsha, camera=dict(raw_metadata_present=dict(apple_selected_panoramas=nsel, apple_camera_records=int(len(Cm)), mapillary_rotation_estimates=rot), conventions_documented=dict(apple='proto field names only; several lens semantics marked uncertain in the pinned schema', mapillary=MM.SEMANTICS['computed_rotation']),
                                                camera_independently_qualified=False, baseline_intake=pf0['camera']),
              campaigns=dict(pf0['campaigns'], campaign_independently_verified=False, provider_trip_field_found=False),
              protected_cohort_support=support, baseline_intake_protected_cohort_support=pf0['protected_cohort_support'], closure=dict(components=crec['components'], quarantined_components=crec['quarantined_components'], quarantined_captures=crec['quarantined_captures'], quarantine_changed_vs_intake=changed, new_refresh_sequence_edges=n_new_links, quarantined_observations=int(len(QO))),
              source_disagreement=disc, experiment_ready=False, experiment_authorized=False, missing_inputs=[e['id'] for e in miss])
    outs = {k: sd / v for k, v in OUTPUTS['provider_join'].items()}
    save_parquet(AJ, outs['apple_provider_join']); save_parquet(MJ, outs['mapillary_provider_join']); save_parquet(Obs, outs['mapillary_observations']); save_parquet(Cq, outs['closure_captures']); save_parquet(K, outs['closure_components']); save_parquet(QO, outs['quarantined_observations'])
    save_json(outs['missing_inputs'], dict(schema='metadata-intake-missing-inputs-v2', recipe_sha256=rsha, missing=miss)); save_json(outs['preflight'], pf)
    rec = dict(stage='provider_join', written=now(), recipe_sha256=rsha, apple_states=ast, mapillary_states=ms, source_disagreement=disc, raw_orientation_disagreements=int((AJ.raw_orientation_agrees == False).sum()), timestamp_disagreements=int((AJ.timestamp_agrees == False).sum()),
               closure=crec, quarantine_changed_vs_intake=changed, quarantined_observations=int(len(QO)), d3_effect=eff, ledger=lsum, preflight=pf, seconds=round(time.time() - t0, 1))
    rec['receipt'] = stage_receipt('provider_join', rsha, inputs, outs, sd); save_json(sd / 'provider_join.json', rec); log(json.dumps({k: rec[k] for k in ('apple_states', 'mapillary_states', 'quarantine_changed_vs_intake')}, default=str)); return rec
