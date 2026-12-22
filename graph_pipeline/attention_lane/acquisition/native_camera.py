"""Stage `native_camera`: the existing camera tests on the frozen native panel, under the unchanged d3 thresholds (a1 handoff step 2; camera plan
step 3). CPU only.

Test identity and exposure (A1-C2). Before any pixel access or reuse the stage authenticates:
  * the panel's canonical receipt: code, registered output set and paths, digests, and its recipe linkage to the pinned panel recipe;
  * the d3 thresholds, the producer binding (code and the queried runtime) and, in reanalysis, the original feature store and records.
It then forms a canonical TEST IDENTITY: panel outputs, hypothesis, thresholds, domain policy, full code, inputs, producer binding, dependence closure
evidence and mode. The persistent exposure HISTORY (acquisition/exposure.py: hash-chained events, entry digests, anchors on two disks, a recipe-pinned
expected state; explicit one-time initialization that imports the preserved earlier records only after authenticating them against their stage
records) is opened and validated BEFORE completed reuse, pixels or feature reuse, independently of the output root:
  * missing or truncated history refuses;
  * an identical test recovers only with identical dependence units; completed reuse requires the test's registered entry;
  * a test whose dependence units (captures, final m6 components of the captures and of every closure capture within the link radius, panel groups)
    meet ANY unit of another test refuses, unless the recipe declares an authenticated REANALYSIS of that test's lineage. A reanalysis reads no new
    pixel, reuses the original authenticated feature store, and is labelled reanalysis: never fresh validation.
Exposure is never undone or relabelled.

Pixels (fresh mode only): the accepted bound producer (encounter_data.camera.produce_features in the pinned attention_pass runtime; decode,
ledger-digest check with refusal, SIFT, the vertical-vanishing tilt estimate). Tests:
  * TA (order-free absolute azimuth): per frozen VALID pair and common face, the accepted matcher (effective support), az = phi_AB - atan2(c_x, c_z)
    (>= 40 effective inliers, |c_y| <= 0.5); encounter_data.camera.azimuth_scores.
  * TB (relative yaw / handedness): encounter_data.camera.yaw_scores on |dheading| in [5, 60] deg.
  * TE (tilt): ok estimator faces vs the recorded rig tilt through the signed map; encounter_data.camera.tilt_scores / tilt_supported, PER FACE and
    pooled.
  * relative-rotation-v2 (source composition, acquisition/rotation.py): the composition-vs-empirical-map check and, on admitted same-face matches,
    the predicted relative yaw / pitch / roll against the matcher's estimate (diagnostic; no new threshold).
Qualification (A1-C3), per face, all under the unchanged criteria:
  * a face is general-rotation qualified only when its own TA, its own TE and the handedness rule hold for that face;
  * a pooled result never overrides a face's failure;
  * both handedness rules (d2 holdout with TB; the d3 anchor rule) are reported, and nothing is promoted to the full-query label here.
A native result qualifies only the tested native face / rig / crop domain."""
import fcntl, json, math, os, time
from pathlib import Path
import numpy as np, pandas as pd
from encounter_data import camera as CM
from . import common as CO, exposure as EX, native_panel as NP, rotation as RO

STAGE = 'native_camera'
OUTPUTS = dict(test_identity='test_identity.json', exposure='exposure.json', features_manifest='features_manifest.json', matches='matches.parquet', azimuth_observations='azimuth_observations.parquet', tilt='tilt.parquet', rotation='rotation_diagnostic.parquet', results='results.json')
CODE = {'acquisition/__init__.py': CO.HERE / '__init__.py', 'acquisition/common.py': CO.HERE / 'common.py', 'acquisition/native_panel.py': CO.HERE / 'native_panel.py', 'acquisition/native_camera.py': CO.HERE / 'native_camera.py', 'acquisition/rotation.py': CO.HERE / 'rotation.py', 'acquisition/exposure.py': CO.HERE / 'exposure.py',
        **{f'metadata_intake/{n}': CO.LANE / 'metadata_intake' / n for n in ('__init__.py', 'common.py', 'closure.py')}, **{f'encounter_data/{n}': CO.LANE / 'encounter_data' / n for n in ('__init__.py', 'common.py', 'camera.py', 'effective.py')}}
PACKAGES = ('acquisition', 'metadata_intake', 'encounter_data')
S = CO.Stage(STAGE, OUTPUTS, CODE, PACKAGES)
FACE_OF = {v: k for k, v in NP.FACE_NAME.items()}


def authenticate(recipe):
    nc = recipe['native_camera']; paths, ident = {}, {}
    pdir = Path(nc['panel_dir']); prec = CO.load_json(pdir / f'{NP.STAGE}.json'); r = prec['receipt']
    if r['code'] != CO.code_hashes(NP.CODE): raise RuntimeError('native panel ran under another code identity: refused')
    if set(r['outputs']) != set(NP.OUTPUTS) or any(e['path'] != NP.OUTPUTS[k] for k, e in r['outputs'].items()): raise RuntimeError('native panel receipt names another output set / paths: refused')
    for k, e in r['outputs'].items():
        if CO.sha(pdir / e['path']) != e['sha256']: raise RuntimeError(f'native panel output {k} differs from its receipt: refused')
        paths[f'panel_{k}'] = pdir / e['path']
    pr = nc['panel_recipe']
    if CO.sha(pr['path']) != pr['sha256'] or r['recipe_sha256'] != pr['sha256']: raise RuntimeError('native panel was produced under another recipe than the pinned panel recipe: refused')
    if CO.load_json(pr['path'])['panel'] != recipe['panel']: raise RuntimeError('panel rules differ between the pinned panel recipe and this recipe: refused')
    ident['native_panel'] = dict(record_sha256=CO.sha(pdir / f'{NP.STAGE}.json'), outputs={k: e['sha256'] for k, e in r['outputs'].items()}, recipe_sha256=r['recipe_sha256'], dir=str(pdir))
    g = Path(recipe['d3']['generation']); man = CO.load_json(g / 'source_manifest.json')
    if CO.sha(g / 'source_manifest.json') != recipe['d3']['source_manifest_sha256'] or CO.sha(g / recipe['d3']['recipe']) != man['files'][recipe['d3']['recipe']]: raise RuntimeError('d3 recipe not attested: refused')
    paths['d3_recipe'] = g / recipe['d3']['recipe']; ident['d3_recipe'] = man['files'][recipe['d3']['recipe']]
    binding = CM.feature_binding(); ident['feature_binding'] = binding['sha256']
    ra = nc.get('reanalysis_of')
    if ra:
        for k in ('registry_entry', 'features_manifest', 'original_record'):
            if CO.sha(ra[k]['path']) != ra[k]['sha256']: raise RuntimeError(f'reanalysis input {k} differs from its pin: refused')
        fm = CO.load_json(ra['features_manifest']['path'])
        if fm['binding'] != binding: raise RuntimeError('the original feature store was produced under another feature binding: refused')
        for name, e in fm['shards'].items():
            f = Path(ra['features_dir']) / name
            if CO.sha(f) != e['npz'] or CO.sha(CM.sidecar_path(f)) != e['sidecar']: raise RuntimeError(f'original feature shard {name} differs from its manifest: refused')
        ident['reanalysis_of'] = {k: ra[k]['sha256'] for k in ('registry_entry', 'features_manifest', 'original_record')}
    return paths, ident, binding


def test_identity(recipe, ident, mode, cev):
    return CO.digest(dict(panel=ident['native_panel']['outputs'], hypothesis=recipe['camera_test'], domain=recipe['panel'].get('domain'), code=CO.code_hashes(CODE), inputs=ident, closure=cev, mode=mode))


def closure_of(recipe):
    """The dependence closure of exposure units: authenticated m6 captures (final component, position) and the panel link radius."""
    p, i = CO.authenticate_m6({'captures': recipe['m6']['consume']['captures']}); C = pd.read_parquet(p['captures'], columns=['capture', 'm6_component', 'e', 'n'])
    r = float(recipe['panel']['pair_max_m']); ev = dict(m6_manifest=CO.M6_MANIFEST, m6_captures_sha256=i['captures'], final_component='m6_component', link_radius_m=r)
    return EX.Closure(C.capture, C.m6_component, C.e, C.n, r, CO.M6_MANIFEST[:12]), ev


def history_entry(name, tid, mode, reanalysis_of, M, closure, cev, new_pixel_reads, extra=None):
    return dict(schema='a1-exposure-entry-v1', name=name, test_identity=tid, mode=mode, reanalysis_of=reanalysis_of, new_pixel_reads=bool(new_pixel_reads), captures=sorted(set(M.source_capture_group)), views=int(len(M)),
                units=sorted(closure.units_of(M)), cohorts={c: sorted(set(M.source_capture_group[M.cohort == c])) for c in sorted(set(M.cohort))}, closure=cev, **(extra or {}))


def legacy_imports(recipe, M, closure, cev):
    """(name, entry, evidence) of every preserved earlier exposure record, each authenticated against the stage record that wrote it."""
    out = []
    for spec in recipe['exposure_history']['initialize']['imports']:
        src = Path(spec['entry']['path']); rp = Path(spec['stage_record']['path'])
        if CO.sha(src) != spec['entry']['sha256'] or CO.sha(rp) != spec['stage_record']['sha256']: raise EX.HistoryRefused(f'preserved exposure evidence for {spec["name"]} differs from its pins: refused')
        old = CO.load_json(src); r = CO.load_json(rp)['receipt']['outputs']['exposure']; ef = rp.parent / spec.get('exposure_output_dir', '.') / r['path']
        if CO.sha(ef) != r['sha256']: raise EX.HistoryRefused(f'the exposure output of {rp} differs from its receipt: refused')
        ex = CO.load_json(ef)
        if any(ex.get(k) != v for k, v in old.items()): raise EX.HistoryRefused(f'registry record {src.name} differs from the exposure output its stage wrote: refused')
        if (old.get('reanalysis_of_entry') or None) != (f'{spec["reanalysis_of"]}.json' if spec.get('reanalysis_of') else None): raise EX.HistoryRefused(f'{src.name}: declared reanalysis lineage differs from the record: refused')
        Mx = M[M.source_capture_group.isin(set(old['captures']))]
        if set(Mx.source_capture_group) != set(old['captures']) or {c: sorted(v) for c, v in old['cohorts'].items()} != {c: sorted(set(Mx.source_capture_group[Mx.cohort == c])) for c in sorted(set(Mx.cohort))}: raise EX.HistoryRefused(f'{src.name}: captures / cohorts differ from the authenticated panel: refused')
        tid = old.get('test_identity') or f'legacy-membership:{old["membership_sha256"]}'; mode = old.get('mode', 'fresh')
        entry = history_entry(spec['name'], tid, mode, spec.get('reanalysis_of'), Mx, closure, cev, old.get('new_pixel_reads', True), dict(imported_record=old, imported_from=str(src)))
        out.append((spec['name'], entry, dict(entry_file=spec['entry'], stage_record=spec['stage_record'], exposure_output=dict(path=str(ef), sha256=r['sha256']))))
    return out


def initialize_history(recipe, log=print):
    """Explicit one-time initialization of the exposure history (imports the authenticated preserved records)."""
    paths, ident, binding = authenticate(recipe); M = pd.read_parquet(paths['panel_membership']); closure, cev = closure_of(recipe); cfg = recipe['exposure_history']
    init = dict(authorization=cfg['initialize']['authorization'], statement=cfg['initialize']['statement'], imports=legacy_imports(recipe, M, closure, cev))
    H = EX.open_history(cfg, init)
    try: log(f'exposure history {H.root}: {H.state()}'); return H.state()
    finally: H.__exit__()


def items(M):
    return [dict(key=r.observation_id, archive_path=r.archive_path, offset_data=int(r.payload_offset), size=int(r.payload_size), expected_pixel_sha256=str(r.pixel_sha256), fov_deg=float(r.fov_deg_recorded), face_name=r.face_name, pitch=float(r.pitch_rad), roll=float(r.roll_rad)) for r in M.itertuples(index=False)]


def per_face_qualification(ho, teh):
    """Per-face states under the unchanged criteria: TA (own face), TE (own face, own minimum), handedness; a pooled pass never overrides a face."""
    out = {}
    for f in ('back', 'front', 'left', 'right'):
        ta_ok = f in ho['faces_ta_supported']; te_f = teh.get('by_face', {}).get(f, {}); te_ok = bool(te_f.get('supported'))
        out[f] = dict(ta_supported=ta_ok, ta_observations=ho['per_face_observations'].get(f, 0), tilt_faces=int(te_f.get('faces', 0)), tilt_supported=te_ok, tilt_share_within_3deg=te_f.get('share_within_3deg'),
                      tilt_median_residual_deg=math.hypot(te_f['median_abs_pitch_residual_deg'], te_f['median_abs_roll_residual_deg']) if te_f.get('faces') else None,
                      yaw_supported_d3_anchor_rule=ta_ok, yaw_supported_d2_holdout_rule=bool(ta_ok and ho['handedness_supported']),
                      general_rotation_qualified_d3_anchor_rule=bool(ta_ok and te_ok), general_rotation_qualified_d2_holdout_rule=bool(ta_ok and te_ok and ho['handedness_supported']))
    return out


def run(recipe, rsha, out, log=print, workers=4):
    sd = Path(out) / STAGE; sd.mkdir(parents=True, exist_ok=True); t0 = time.time(); CO.import_closure(CODE, PACKAGES)
    paths, ident, binding = authenticate(recipe); mode = 'reanalysis' if recipe['native_camera'].get('reanalysis_of') else 'fresh'
    closure, cev = closure_of(recipe); M = pd.read_parquet(paths['panel_membership']); tid = test_identity(recipe, ident, mode, cev); units = sorted(closure.units_of(M))
    inputs = dict(identities=ident, closure=cev, mode=mode, history_expected=recipe['exposure_history']['expected'])
    H = EX.open_history(recipe['exposure_history'])   # validated continuity BEFORE completed reuse, pixels or reuse of features
    try: return _run(recipe, rsha, sd, t0, paths, ident, binding, mode, closure, cev, M, tid, units, inputs, H, log, workers)
    finally: H.__exit__()


def _run(recipe, rsha, sd, t0, paths, ident, binding, mode, closure, cev, M, tid, units, inputs, H, log, workers):
    rec = S.complete(sd, rsha, inputs, log)
    if rec is not None: EX.require_registered(H, tid, units); return rec
    cfg = CO.load_json(paths['d3_recipe'])['camera']; hyp = recipe['camera_test']
    if {k: cfg[k] for k in ('absolute_azimuth', 'relative_yaw', 'tilt')} != hyp['thresholds']: raise RuntimeError('recipe thresholds differ from the accepted d3 camera thresholds: refused (thresholds unchanged)')
    comp = RO.composition_check(); PR = pd.read_parquet(paths['panel_pairs'])
    CO.save_json(sd / OUTPUTS['test_identity'], dict(test_identity=tid, mode=mode, fresh_validation=mode == 'fresh', panel=ident['native_panel'], hypothesis=hyp, thresholds=hyp['thresholds'], closure=cev, code=CO.code_hashes(CODE), feature_binding=binding['sha256']))
    ra = recipe['native_camera'].get('reanalysis_of'); name = f'test_{tid[:16]}'
    entry, how, hits = EX.register(H, history_entry(name, tid, mode, ra['history_entry'] if ra else None, M, closure, cev, mode == 'fresh', dict(output_root=str(Path(sd).parent))))
    CO.save_json(sd / OUTPUTS['exposure'], dict(entry, history=dict(root=str(H.root), state=H.state()), registration=how, prior_overlapping_entries=hits)); log(f'exposure {how}: {name} ({len(entry["captures"])} captures, {len(entry["units"])} units; lineage overlaps {hits})')
    its = items(M); ids = {it['key']: CM.item_identity(it) for it in its}
    if mode == 'fresh':
        _, prod = CM.produce_features(its, sd / 'features', workers, log); fdir = sd / 'features'; store = None; produced, reused = prod['produced'], prod['reused']
    else:
        ra = recipe['native_camera']['reanalysis_of']; fdir = Path(ra['features_dir']); store = CO.load_json(ra['features_manifest']['path']); produced, reused = 0, len(its)
    F = CM.Features(fdir, set(ids), identities=ids, binding=binding, store=store)
    unverified = [k for k in M.observation_id if k in F and not F[k][3]]
    CO.save_json(sd / OUTPUTS['features_manifest'], dict(schema='a1-native-features-v1', mode=mode, features_dir=str(fdir), binding=binding, shards={f.name: dict(npz=CO.sha(f), sidecar=CO.sha(CM.sidecar_path(f))) for f in sorted(fdir.glob('features_*.npz'))}, produced=produced, reused=reused, pixel_identity_refused=len(unverified), new_pixel_reads=mode == 'fresh'))
    by = {(r.source_capture_group, int(r.face)): r for r in M.itertuples(index=False)}; cap = M.groupby('source_capture_group').agg(e=('camera_e', 'first'), n=('camera_n', 'first'), heading=('heading_rad', 'first'), day=('captured_at', lambda s: str(s.iloc[0])[:10]))
    rows = []
    for p in PR[PR.valid_paired_comparison & PR.cohort.isin(['development', 'holdout'])].itertuples(index=False):
        a, b = cap.loc[p.capture_a], cap.loc[p.capture_b]; phi = math.degrees(math.atan2(b.e - a.e, b.n - a.n)) % 360.0; dh = float(CM.wrap_deg(math.degrees(b.heading - a.heading)))
        for fn in p.common_faces.split('|'):
            va, vb = by[(p.capture_a, FACE_OF[fn])], by[(p.capture_b, FACE_OF[fn])]
            if va.observation_id not in F or vb.observation_id not in F: continue
            m = CM.match_pose(F[va.observation_id], F[vb.observation_id], float(va.fov_deg_recorded), float(vb.fov_deg_recorded))
            rows.append(dict(pano_a=p.capture_a, pano_b=p.capture_b, view_a=va.observation_id, view_b=vb.observation_id, face=FACE_OF[fn], face_name=fn, cohort=p.cohort, group=p.group, day_a=a.day, day_b=b.day, same_day=a.day == b.day, heading_a=float(a.heading), heading_b=float(b.heading), dheading_deg=dh, phi_ab_deg=phi, dist_m=float(p.dist_m), **m))
    Mt = pd.DataFrame(rows); thr = cfg['absolute_azimuth']
    Mok = Mt[Mt.ok & (Mt.n_inl >= thr['min_inliers']) & (np.abs(Mt.cy) <= 0.5)] if len(Mt) else Mt
    O = CM.azimuth_observations(Mok) if len(Mok) else pd.DataFrame(columns=['pano', 'face', 'cohort', 'day', 'heading_rad', 'az_obs_deg', 'dist_m', 'n_inl'])
    res = dict(schema='a1-native-camera-results-v2', mode=mode, fresh_validation=mode == 'fresh', test_identity=tid, hypothesis=hyp, pixel_identity_refused=len(unverified), matches=dict(attempted=int(len(Mt)), ok=int(Mt.ok.sum()) if len(Mt) else 0, admitted=int(len(Mok)), reasons=Mt.reason.value_counts().astype(int).to_dict() if len(Mt) else {}))
    win = (float(cfg['relative_yaw']['min_abs_dheading_deg']), float(cfg['relative_yaw']['max_abs_dheading_deg']))
    for c in ('development', 'holdout'):
        o = O[O.cohort == c] if len(O) else O; mk = Mok[Mok.cohort == c] if len(Mok) else Mok
        TA = CM.azimuth_scores(o, thr) if len(o) else dict(readings={}, best=None, supported=False, pairs=0)
        turns = mk[(np.abs(mk.dheading_deg) >= win[0]) & (np.abs(mk.dheading_deg) <= win[1])] if len(mk) else mk
        TB = CM.yaw_scores(turns, cfg['relative_yaw']) if len(turns) else dict(readings={}, best=None, supported=False, pairs=0)
        fixed = TA.get('readings', {}).get(hyp['reading'], {}); pf = fixed.get('per_face_supported', {}); sign_ok = bool(TB.get('best') and ('west' in TB['best']) == ('west' in hyp['reading']) and TB['supported'])
        res[c] = dict(TA=TA, TB=TB, fixed_reading=dict(reading=hyp['reading'], best_equals_fixed=TA.get('best') == hyp['reading'], per_face_supported=pf, per_face_observations={f: v['pairs'] for f, v in fixed.get('per_face', {}).items()}, handedness_supported=sign_ok,
                                                     faces_ta_supported=sorted(f for f, ok in pf.items() if ok and TA.get('best') == hyp['reading'])))
    recs = M.assign(day=M.captured_at.astype(str).str[:10], pitch=M.pitch_rad, roll=M.roll_rad, resolve='metadata', camera_cohort=M.cohort)[['observation_id', 'day', 'face', 'camera_cohort', 'pitch', 'roll', 'resolve']]
    T = CM.tilt_table(F, recs); CO.save_parquet(T, sd / OUTPUTS['tilt']); tok = T[T.est_ok] if len(T) else T
    for c, cs in (('development', ['development']), ('holdout_all', ['holdout', 'holdout_tilt_only']), ('holdout', ['holdout']), ('holdout_tilt_only', ['holdout_tilt_only'])):
        tt = tok[tok.camera_cohort.isin(cs)] if len(tok) else tok; te = CM.tilt_scores(tt); te['supported'] = CM.tilt_supported(te, cfg); te['faces_tried'] = int(T.camera_cohort.isin(cs).sum()) if len(T) else 0
        te['by_face'] = {NP.FACE_NAME[int(f)]: dict(CM.tilt_scores(tt[tt.face == f]), supported=CM.tilt_supported(CM.tilt_scores(tt[tt.face == f]), cfg)) for f in sorted(tt.face.unique())} if len(tt) else {}
        res.setdefault('TE', {})[c] = te
    drow = []   # relative-rotation-v2 diagnostic (source composition)
    for r in (Mok.itertuples(index=False) if len(Mok) else []):
        va, vb = by[(r.pano_a, int(r.face))], by[(r.pano_b, int(r.face))]
        Rp = RO.relative(RO.apple_face_camera(va.heading_rad, va.pitch_rad, va.roll_rad, r.face_name), RO.apple_face_camera(vb.heading_rad, vb.pitch_rad, vb.roll_rad, r.face_name)); py, pp, pr_ = RO.yaw_of(Rp), RO.pitch_of(Rp), RO.roll_of(Rp)
        drow.append(dict(cohort=r.cohort, face_name=r.face_name, pano_a=r.pano_a, pano_b=r.pano_b, yaw_est=r.yaw_deg, yaw_pred=py, pitch_est=r.pitch_deg, pitch_pred=pp, roll_est=r.roll_deg, roll_pred=pr_, yaw_res=float(CM.wrap_deg(r.yaw_deg - py)), pitch_res=float(CM.wrap_deg(r.pitch_deg - pp)), roll_res=float(CM.wrap_deg(r.roll_deg - pr_))))
    D = pd.DataFrame(drow, columns=['cohort', 'face_name', 'pano_a', 'pano_b', 'yaw_est', 'yaw_pred', 'pitch_est', 'pitch_pred', 'roll_est', 'roll_pred', 'yaw_res', 'pitch_res', 'roll_res'])
    res['rotation_diagnostic'] = dict(version=RO.VERSION, composition_check_max_deg=comp, **{c: dict(pairs=int((D.cohort == c).sum()), by_face=D[D.cohort == c].face_name.value_counts().astype(int).to_dict(), **{f'median_abs_{k}_residual_deg': float(np.median(np.abs(D[D.cohort == c][f'{k}_res']))) if (D.cohort == c).any() else None for k in ('yaw', 'pitch', 'roll')}) for c in ('development', 'holdout')})
    ho = res['holdout']['fixed_reading']; tb = res['holdout']['TB']; ta = res['holdout']['TA']; teh = res['TE']['holdout_all']; pfq = per_face_qualification(ho, teh)
    lim = cfg['qualification']['level_limit_deg']; lvl = M[M.cohort.isin(['holdout', 'holdout_tilt_only'])]; lt = [RO.face_tilt(f, p_, r_) for f, p_, r_ in zip(lvl.face_name, lvl.pitch_rad, lvl.roll_rad)]
    res['native_domain_qualification'] = dict(domain='2021 native Apple rig, own native sidecar, crop_version 2 / fov_capped, the tested capture days only', mode=mode, fresh_validation=mode == 'fresh',
        pooled_tilt=dict(faces=teh['faces'], supported=bool(teh['supported']), statement='pooled result recorded; it never overrides a face'), per_face=pfq,
        handedness=dict(relative_yaw_pairs_in_window=int(tb.get('pairs', 0)), relative_yaw_required=int(cfg['relative_yaw']['min_pairs']), relative_yaw_supported=bool(tb.get('supported')), sign_resolved_by_absolute_azimuth=bool(ta.get('best') and 'west' in ta['best']),
                        readings={k: dict(observations=v['pairs'], median_abs_deg=v['median_abs_deg'], share_within_10deg=v['share_within_10deg']) for k, v in ta.get('readings', {}).items()}),
        faces_general_rotation_qualified=dict(d3_anchor_rule=sorted(f for f, v in pfq.items() if v['general_rotation_qualified_d3_anchor_rule']), d2_holdout_rule=sorted(f for f, v in pfq.items() if v['general_rotation_qualified_d2_holdout_rule'])),
        composition=dict(version=RO.VERSION, source='pinned parser decomposition Ry(heading) Rx(-pitch) Rz(-roll); faces = rig-frame yaw offsets (H1)', check_vs_empirical_signed_map_max_deg=comp, residuals=res['rotation_diagnostic']['holdout']),
        level_limit_deg=lim, holdout_views_within_level_limit=int(sum(abs(a) <= lim and abs(b) <= lim for a, b in lt)), holdout_views=int(len(lvl)), full_query_promotion='none in a1',
        statement='qualifies only the tested native face / rig / crop domain; later Apple cameras, Google and other rendering paths are not qualified; failed criteria stay failed; a pooled pass never overrides a face')
    CO.save_parquet(Mt, sd / OUTPUTS['matches']); CO.save_parquet(O, sd / OUTPUTS['azimuth_observations']); CO.save_parquet(D, sd / OUTPUTS['rotation']); CO.save_json(sd / OUTPUTS['results'], res)
    rec = S.write(sd, rsha, inputs, dict(mode=mode, test_identity=tid, results=dict(native_domain_qualification={k: res['native_domain_qualification'][k] for k in ('pooled_tilt', 'faces_general_rotation_qualified', 'handedness')}, matches=res['matches']), seconds=round(time.time() - t0, 1)), log)
    log(json.dumps(rec['results'], default=str)[:3000]); return rec
