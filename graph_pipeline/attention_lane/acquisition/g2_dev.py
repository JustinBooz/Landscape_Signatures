"""Stages `g2dx_preflight` / `g2dx` (a21; Codex a20 review): the G2-DX development diagnostic on the EXPOSED Google crops of the authenticated G2-D
outcome. Built and certified on CPU / fake data in a21; NOT executed, NOT registered: both stages need review first.

Development only. Every capture lies inside the T1b exposure entry: the development entry (exposure_dev_v2, development-on-exposed-v2) adds 0 new
units. Its outcomes never qualify a face. They fix the predeclared TE / TA readings and the group-level yields that size G2-V
(g2_sizing.v_prefix_v2).

Inputs (all authenticated):
  * the executed G2-D run:
      - the run record (pinned digest) and its execution recipe;
      - every admitted record re-verified through g2_refresh.verify_sources against the G2-D ledger (read-only), equal to the report's sources;
  * the a14 closure groups (T1b groups) and the m6 captures / views;
  * the images ledger (view provenance via g2_plan.view_provenance);
  * d3 thresholds, the exposure history pin, and the a19 / a20 frozen G2-V order and cap.
Membership (pure, deterministic; `membership`):
  * every provenance-verified producer view of a G2-D capture with an admitted record;
  * pairs = google_ta.corresponding_pairs over those captures (refreshed headings, the same T1b group, 2..15 m, union of both signs).

`g2dx_preflight` (pixels_released false):
  * writes the items, pairs, the development entry and a resource ledger;
  * checks resources and the rule core read-only;
  * reads no pixel and registers nothing.
`g2dx` (release fields: stage, pixels_released, reviewed_base, preflight_record; CUDA hidden). Under the bounded history lock:
  1. register the development entry (exposure_dev_v2.register; exact recovery only) BEFORE the first pixel;
  2. produce features with the bound producer. FOV 90; face_name 'front' with pitch = roll = 0 is the estimator-enabling placeholder: the vertical-
     vanishing estimate depends only on the pixels and the focal length, and the producer's rec_pitch / rec_roll are never read;
  3. match the frozen pairs (t1b_front.match_pairs);
  4. score: the TE and TA reading tables, the decisions (fixed in a19), the group-level yields, and v_prefix_v2.
One evaluation. Refused views are counted and never replaced; failed pairs are preserved."""
import copy, json, math, os, shutil, time
from pathlib import Path
import numpy as np, pandas as pd
from encounter_data import camera as CM
from . import common as CO, exposure as EX, exposure_dev_v2 as XD2, native_te as NT, t1b_front as TB, google_ta as GT, g2_plan as G2, g2_sizing as GS, g2_refresh as GR, screen_budget as SB, raw_records as RR, providers as P, prep_a14 as PA14

CODE = {**GR.CODE, **TB.CODE, **{f'acquisition/{n}': CO.HERE / n for n in ('exposure_dev_v2.py', 'google_ta.py', 'rotation.py', 'g2_plan.py', 'g2_sizing.py', 'prep_a14.py', 'qual_scope.py', 'g2_dev.py')},
        **{f'metadata_intake/{n}': CO.LANE / 'metadata_intake' / n for n in ('__init__.py', 'common.py', 'closure.py', 'budget.py')}}
PACKAGES = ('acquisition', 'metadata_intake', 'encounter_data')
S_PRE = CO.Stage('g2dx_preflight', dict(preflight='preflight.json', items='items.parquet', pairs='pairs.parquet', entry='entry.json'), CODE, PACKAGES)
S_RUN = CO.Stage('g2dx', dict(test_identity='test_identity.json', exposure='exposure.json', features_manifest='features_manifest.json', tilt='tilt.parquet', matches='matches.parquet', observations='observations.parquet', results='results.json'), CODE, PACKAGES)
EXECUTION_FIELDS = ('stage', 'pixels_released', 'reviewed_base', 'preflight_record')
FACE_OF_VIEW = {'0_180.img1': 0.0, '0_180.img2': 180.0, '90_270.img1': 90.0, '90_270.img2': 270.0}


# ------------------------------------------------------------------------------------------------------------------------ authenticated G2-D outcome
def g2d_outcome(cfg):
    """{capture: dict(heading_deg, pitch_rad, roll_rad, provider_id, source_record_sha256, image_sizes, tile_size)} of every admitted G2-D record,
    re-verified against the G2-D ledger (read-only) and equal to the run report's sources; plus the key table."""
    rr = Path(cfg['run_record']['path']); er = Path(cfg['execution_recipe']['path'])
    if CO.sha(rr) != cfg['run_record']['sha256'] or CO.sha(er) != cfg['execution_recipe']['sha256']: raise RuntimeError('the G2-D run record / execution recipe differs from its pin: refused')
    rec = CO.load_json(rr); r = CO.load_json(er)
    if rec['receipt']['stage'] != GR.S_RUN_NAME or rec['recipe_sha256'] != CO.sha(er): raise RuntimeError('the pinned record is not the G2-D run made under the pinned execution recipe: refused')
    for k, e in rec['receipt']['outputs'].items():
        if CO.sha(rr.parent / e['path']) != e['sha256']: raise RuntimeError(f'G2-D output {k} differs from its receipt: refused')
    rep = CO.load_json(rr.parent / rec['receipt']['outputs']['report']['path']); K = GR.keys_table(r); cfg2 = r['provider_screen']; mods = P.pinned(cfg2['streetlevel_pins'])
    with SB.ledger_for(r, cfg.get('registry')) as L:
        src = GR.verify_sources(L, K, RR.Store(cfg2['raw_store_root']), cfg2, mods, r['g2']['phase']); out = {}
        if CO.digest(src) != rep['sources']['digest'] or (rec.get('sources') or {}).get('digest') != rep['sources']['digest']: raise RuntimeError('the G2-D sources differ from the authenticated ledger answers: refused')
        for x in rep['items']:
            if not x['admitted_record']: continue
            recs = [rr_ for q, c in L.history('google', x['key']) if c is not None and (c.get('record') or {}).get('state') == 'ok' for rr_ in ((c.get('result') or {}).get('records') or []) if rr_.get('source_record_sha256') == x['source_record_sha256']]
            if len(recs) != 1: raise RuntimeError(f'{x["key"]}: the admitted answer is not exactly one ledger record: refused')
            q = recs[0]; out[x['capture']] = dict(provider_id=str(q['provider_id']), heading_deg=math.degrees(float(q['heading_rad'])) % 360.0, pitch_rad=float(q['pitch_rad']), roll_rad=float(q['roll_rad']), source_record_sha256=x['source_record_sha256'], image_sizes=q.get('image_sizes'), tile_size=q.get('tile_size'))
    return out, K, rep, dict(run_record=CO.sha(rr), execution_recipe=CO.sha(er), sources_digest=rep['sources']['digest'], admitted=len(out), keys=int(len(K)))


# ------------------------------------------------------------------------------------------------------------------------ membership (pure)
def membership(rec, K, views, ledger_rows, groups, pos, min_m=2.0, max_m=15.0):
    """(items table, pair table). views: m6 Google views (observation_id, source_capture_group, provider_view); ledger_rows: the images ledger Google
    rows; groups: {capture: T1b group}; pos: m6 captures indexed by capture (e, n)."""
    PV = G2.view_provenance(ledger_rows); ok = set(PV.observation_id[PV.provenance_ok])
    V = views[views.source_capture_group.isin(set(rec)) & views.observation_id.isin(ok)].merge(ledger_rows[['observation_id', 'payload_archive', 'payload_offset', 'payload_size', 'pixel_sha256', 'jpeg_sha256']], on='observation_id', how='left')
    V['face_deg'] = V.provider_view.map(FACE_OF_VIEW)
    if V.face_deg.isna().any(): raise RuntimeError('a Google view with an unknown producer face: refused')
    V['capture'] = V.source_capture_group; V['group'] = V.capture.map(groups)
    if V.group.isna().any(): raise RuntimeError('a G2-DX capture outside the T1b groups: refused')
    V = V.sort_values('observation_id').reset_index(drop=True)
    C = pd.DataFrame([dict(capture=c, group=groups[c], e=float(pos.at[c, 'e']), n=float(pos.at[c, 'n']), heading_deg=v['heading_deg']) for c, v in sorted(rec.items()) if c in set(V.capture)])
    faces = {c: {float(f): o for f, o in zip(g.face_deg, g.observation_id)} for c, g in V.groupby('capture')}
    Pp = GT.corresponding_pairs(C, faces, min_m, max_m) if len(C) > 1 else pd.DataFrame(columns=['capture_a', 'capture_b', 'group', 'view_a', 'view_b', 'face_a', 'face_b', 'dist_m', 'phi_ab_deg', 'heading_a', 'heading_b', 'signs'])
    Pp = Pp.assign(fov_a=90.0, fov_b=90.0); Pp.insert(0, 'pair_id', [CO.digest([a, b]) for a, b in zip(Pp.view_a, Pp.view_b)]); return V, Pp


def items_of(V, ledger_root):
    return [dict(key=str(r.observation_id), archive_path=str(Path(ledger_root) / r.payload_archive), offset_data=int(r.payload_offset), size=int(r.payload_size), expected_pixel_sha256=str(r.pixel_sha256), fov_deg=90.0, face_name='front', pitch=0.0, roll=0.0)
            for r in V.sort_values('observation_id').itertuples(index=False)]


def recipe_core(recipe):
    r = copy.deepcopy(recipe)
    for k in EXECUTION_FIELDS: r['g2dx'].pop(k, None)
    return r


def dev_entry(V, closure, pos, t1b_name, recipe):
    caps = sorted(set(V.capture)); units = sorted(set().union(*[closure.units(c, float(pos.at[c, 'e']), float(pos.at[c, 'n'])) for c in caps]))
    core = CO.digest(recipe_core(recipe)); tid = CO.digest(dict(kind='g2dx', captures=caps, views=sorted(V.observation_id), recipe_core=core, code=CO.code_hashes(CODE)))
    return dict(schema=EX.SCHEMA, name=f'g2dx_dev2_{tid[:16]}', test_identity=tid, mode=XD2.MODE, role=XD2.ROLE, rule=XD2.RULE, reuses=[t1b_name], captures=caps, units=units, new_pixel_reads=int(len(V)), reanalysis_of=None,
                recipe_sha256=core, source_identity=CO.digest(CO.code_hashes(CODE)), closure=dict(m6=CO.M6_MANIFEST, link_radius_m=float(recipe['g2dx']['exposure_link_radius_m'])))


def resource_ledger(g, n_views, n_pairs):
    c = g['resources']['cost']; w = int(g['workers']); mw = int(g['match_workers'])
    prod = n_views * float(c['producer_seconds_per_view']); match = n_pairs * float(c['match_seconds_per_pair_max'])
    ram = float(c['producer_peak_rss_gib']) * w + float(c['match_peak_rss_gib_per_worker']) * mw + float(c['driver_rss_gib'])
    return dict(producer=dict(views=n_views, workers=w, cpu_seconds=round(prod, 1)), matching=dict(pairs=n_pairs, workers=mw, cpu_seconds=round(match, 1), wall_seconds=round(match / max(1, mw), 1)), ram_peak_gib_forecast=round(ram, 2),
                ram_gate_need_gib=int(g['resources']['ram_gate']['need_gib']), ram_gate_covers_forecast=bool(ram <= float(g['resources']['ram_gate']['need_gib'])), storage_bytes_forecast=int(g['resources']['forecast_bytes']), gpu=0, network=0, basis=c['basis'])


# ------------------------------------------------------------------------------------------------------------------------ scoring (pure)
SELECTION_RULE = 'reading-selection-v2'
SELECTION_NOTE = ('v2 (a21, proposed for review) replaces the a19 selection statistic. a19 pooled the component medians across faces, i.e. hypot(median |pitch|, median |roll|) for TE '
                  'and median |azimuth residual| for TA. A wrong sign shows on some faces only (TE: as pitch on one face pair, as roll on the other; TA: an s flip moves only the 90 / 270 faces), '
                  'so the pooled medians hide it: on synthetic +-4 deg tilts a pitch-sign flip scored only 0.44 deg worse than the truth. v2 scores each reading by its WORST face: the '
                  'per-face median of the per-view residual magnitude. Thresholds are unchanged (TE: winner <= 1 deg and every other reading >= winner + 1 deg; TA: winner = the producer-derived '
                  'reading and every other >= winner + 10 deg). The a19 statistics stay reported beside v2')


def _select(stat, margin, cap=None, must=None):
    ranked = sorted((v, k) for k, v in stat.items() if v is not None)
    if len(ranked) < 2: return None, None, None, 'too few readings scored'
    (b, best), (s2, _) = ranked[0], ranked[1]; ok = (s2 - b) >= margin and (cap is None or b <= cap) and (must is None or best == must)
    return (best if ok else None), best, round(s2 - b, 4), ('' if ok else f'unresolved: margin {s2 - b:.2f} deg (needs >= {margin})' + (f', winner {b:.2f} deg (needs <= {cap})' if cap is not None else '') + (', winner is not the producer-derived reading' if must is not None and best != must else ''))


def te_tables(Tt, meta, sel, min_face_views=5):
    """Tt: verified views with est_ok (observation_id, capture, face_deg, est_pitch, est_roll); meta: {capture: heading / pitch / roll}. Per reading,
    per face and pooled: n, median |pitch| / |roll| residual and their hypot (the a19 statistic, reported), median per-view residual hypot, share
    within 3 deg. Selection (reading-selection-v2): the worst-face median per-view hypot over faces with >= min_face_views views."""
    out = {}
    for name in GT.TE_READINGS:
        res = []
        for r in Tt.itertuples(index=False):
            m = meta[r.capture]; pp, pr = GT.face_tilt(m['heading_deg'], m['pitch_rad'], m['roll_rad'], r.face_deg, name); res.append((r.face_deg, r.est_pitch - pp, r.est_roll - pr))
        R = pd.DataFrame(res, columns=['face', 'rp', 'rr']); R['rv'] = np.hypot(R.rp, R.rr); tab = {}
        for key, sub in [('pooled', R)] + [(str(int(f)), R[R.face == f]) for f in GT.FACES]:
            tab[key] = dict(n=int(len(sub)), median_abs_pitch=float(np.median(np.abs(sub.rp))) if len(sub) else None, median_abs_roll=float(np.median(np.abs(sub.rr))) if len(sub) else None,
                            hypot_a19=float(math.hypot(np.median(np.abs(sub.rp)), np.median(np.abs(sub.rr)))) if len(sub) else None, median_view_hypot=float(np.median(sub.rv)) if len(sub) else None, share_within_3deg=float((sub.rv <= 3.0).mean()) if len(sub) else None)
        faces = [tab[str(int(f))]['median_view_hypot'] for f in GT.FACES if tab[str(int(f))]['n'] >= min_face_views]
        tab['worst_face'] = max(faces) if faces else None; out[name] = tab
    sel_v2, best, margin, why = _select({k: v['worst_face'] for k, v in out.items()}, float(sel['margin_deg']), cap=float(sel['max_median_deg']))
    a19, best19, m19, why19 = _select({k: v['pooled']['hypot_a19'] for k, v in out.items()}, float(sel['margin_deg']), cap=float(sel['max_median_deg']))
    return dict(rule=SELECTION_RULE, note=SELECTION_NOTE, readings=out, selected=sel_v2, best=best, margin_deg=margin, reason=why, a19_statistic=dict(selected=a19, best=best19, margin_deg=m19, reason=why19))


def ta_tables(M, thr, sel, min_face_obs=5):
    Mok = M[M.ok & (M.n_inl >= thr['min_inliers']) & (np.abs(M.cy) <= TB.MAX_ABS_CY)] if len(M) else M
    O = GT.observations(Mok) if len(Mok) else pd.DataFrame(columns=['capture', 'face', 'heading_deg', 'az_obs_deg', 'n_inl']); S = GT.scores(O, thr)
    worst = {}
    for k in GT.READINGS:
        res = np.abs(GT.wrap(O.az_obs_deg.values - GT.predicted(O.heading_deg.values, O.face.values, k))) if len(O) else np.array([])
        fm = [float(np.median(res[O.face.values == f])) for f in GT.FACES if len(O) and (O.face.values == f).sum() >= min_face_obs]; worst[k] = max(fm) if fm else None
    sel_v2, best, margin, why = _select(worst, float(sel['margin_deg']), must=GT.PREDECLARED)
    a19, best19, m19, why19 = _select({k: v['median_abs_deg'] for k, v in S['readings'].items()}, float(sel['margin_deg']), must=GT.PREDECLARED)
    return dict(rule=SELECTION_RULE, note=SELECTION_NOTE, scores=S, worst_face_median_abs_deg=worst, selected=sel_v2, best=best, margin_deg=margin, reason=why, a19_statistic=dict(selected=a19, best=best19, margin_deg=m19, reason=why19)), Mok, O


def group_yields(V, verified, Tt, rec_groups, meta_items, O, Pp):
    """Per dependence group: per face (estimator-ok, verified); (admitted, keys); per face (TA observations, capture pairs)."""
    ok = set(Tt.observation_id) if len(Tt) else set(); V = V.assign(verified=V.observation_id.isin(verified), est_ok=V.observation_id.isin(ok)); groups = sorted(set(rec_groups.values()))
    faces = {f: [(int(g_.est_ok.sum()), int(g_.verified.sum())) for _, g_ in V[V.face_deg == f].groupby('group')] for f in GT.FACES}
    meta = [(sum(1 for it in meta_items if it['group'] == g and it['admitted']), sum(1 for it in meta_items if it['group'] == g)) for g in groups]
    cp = Pp[['capture_a', 'capture_b', 'group']].drop_duplicates().groupby('group').size().to_dict() if len(Pp) else {}; capg = dict(zip(V.capture, V.group))
    Og = O.assign(group=O.capture.map(capg)) if len(O) else O
    ta = {f: [(int((Og[(Og.group == g) & (Og.face == f)]).shape[0]) if len(Og) else 0, int(cp.get(g, 0))) for g in groups if cp.get(g, 0) > 0] for f in GT.FACES}
    return dict(faces=faces, meta=meta, ta=ta)


# ------------------------------------------------------------------------------------------------------------------------ context, stages
def context(recipe, workers=None):
    g = recipe['g2dx']; rec, K, rep, ident = g2d_outcome(g['g2d'])
    paths14, i14 = PA14.accepted_record(g['prep_a14'], 'prep_a14'); G14 = pd.read_parquet(paths14['closure_groups']); t1b = G14[G14.reserved_role == 't1b']; groups = dict(zip(t1b.capture, t1b.group))
    rec = {c: v for c, v in rec.items() if c in groups}
    if len(rec) != ident['admitted']: raise RuntimeError('an admitted G2-D capture lies outside the T1b groups: refused')
    p, im = CO.authenticate_m6(recipe['m6']['consume']); cap = pd.read_parquet(p['captures'], columns=['capture', 'e', 'n', 'm6_component']); pos = cap.set_index('capture')
    views = pd.read_parquet(p['views'], columns=['observation_id', 'source_capture_group', 'provider', 'provider_view']); views = views[views.provider == 'google']
    led = g['images_ledger']
    if CO.sha(led['path']) != led['sha256']: raise RuntimeError('the images ledger differs from its pin: refused')
    import pyarrow.dataset as ds
    LG = ds.dataset(led['path']).to_table(columns=['observation_id', 'provider_id', 'generation', 'metadata_json', 'archive_path', 'stored_width', 'stored_height', 'payload_archive', 'payload_offset', 'payload_size', 'pixel_sha256', 'jpeg_sha256'], filter=ds.field('provider') == 'google').to_pandas()
    V, Pp = membership(rec, K, views, LG, groups, pos, g['pair_min_m'], g['pair_max_m']); closure = EX.Closure(cap.capture, cap.m6_component, cap.e, cap.n, float(g['exposure_link_radius_m']), CO.M6_MANIFEST[:12])
    d3 = CO.load_json(Path(recipe['d3']['generation']) / recipe['d3']['recipe']); thr = d3['camera']
    meta_items = [dict(group=groups.get(x['capture']), admitted=bool(x['admitted_record'])) for x in rep['items'] if x['capture'] in groups]
    T = V.assign(archive_path=[str(Path(led['path']).parent / a) for a in V.payload_archive], source_capture_group=V.capture); items = items_of(V, Path(led['path']).parent); x = g.get('expected') or {}
    got = dict(views=int(len(V)), views_digest=CO.digest(sorted(V.observation_id)), items_digest=CO.digest([CM.item_identity(it) for it in items]), pairs=int(len(Pp)), pairs_digest=CO.digest(Pp.pair_id.tolist()))
    if not x or any(got[k] != x.get(k) for k in got): raise RuntimeError(f'the G2-DX membership differs from the reviewed recipe ({ {k: got[k] == x.get(k) for k in got} }): refused')
    if CO.sha(g['g2v']['order_path']) != g['g2v']['order_sha256']: raise RuntimeError('the G2-V order differs from its pin: refused')
    return dict(recipe=recipe, g=g, rec=rec, K=K, V=V, T=T, P=Pp, groups=groups, closure=closure, pos=pos, thr=thr, meta_items=meta_items, ident=dict(g2d=ident, prep_a14=i14, m6=im), items=items,
                binding=CM.feature_binding(), workers=int(workers or g['workers']), match_workers=int(g['match_workers']), match_chunk=int(g['match_chunk']), history=recipe['exposure_history'], lock_timeout_s=float(g['lock_timeout_s']), producer=CM.produce_features)


def preflight(ctx, sd, rsha, inputs, log=print):
    rec = S_PRE.complete(sd, rsha, inputs, log)
    if rec is not None: return rec
    H = EX.History(ctx['history']['root'], ctx['history']['anchors']); H.__enter__()
    try:
        H.load()
        if H.state() != ctx['history']['expected']: raise EX.HistoryRefused('exposure history is not at its pinned state: refused (re-plan)')
        t1b = next(e['name'] for e in H.entries() if e['name'].startswith('t1b_front_')); entry = dev_entry(ctx['V'], ctx['closure'], ctx['pos'], t1b, ctx['recipe']); parents = XD2.check(H, entry)
    finally: H.__exit__()
    res = NT.resource_checks(ctx['T'], ctx['g']['resources'])
    pre = dict(schema='a21-g2dx-preflight-v1', status='preflight: no pixel read, nothing registered', views=int(len(ctx['V'])), captures=int(ctx['V'].capture.nunique()), groups=int(ctx['V'].group.nunique()), pairs=int(len(ctx['P'])), pairs_digest=CO.digest(ctx['P'].pair_id.tolist()),
               items_digest=CO.digest([CM.item_identity(it) for it in ctx['items']]), entry=dict(name=entry['name'], test_identity=entry['test_identity'], parents=parents, new_units=0, units=len(entry['units'])), resources=res, resource_ledger=resource_ledger(ctx['g'], len(ctx['V']), len(ctx['P'])),
               feature_binding=ctx['binding']['sha256'], g2d=ctx['ident']['g2d'], passed=bool(res['ok']))
    CO.save_parquet(ctx['V'], sd / S_PRE.outputs['items']); CO.save_parquet(ctx['P'], sd / S_PRE.outputs['pairs']); CO.save_json(sd / S_PRE.outputs['entry'], entry); CO.save_json(sd / S_PRE.outputs['preflight'], pre)
    return S_PRE.write(sd, rsha, inputs, dict(preflight=dict(views=pre['views'], pairs=pre['pairs'], passed=pre['passed'])), log)


def gate(recipe, entry, pdig):
    g = recipe['g2dx']
    if g.get('stage') != 'run' or g.get('pixels_released') is not True: raise RuntimeError('G2-DX pixels are not released (g2dx.stage run + pixels_released true required): refused before any registration')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '': raise RuntimeError('G2-DX runs CPU-only: CUDA_VISIBLE_DEVICES must be empty: refused')
    rb = g.get('reviewed_base') or {}
    if not rb.get('path') or CO.sha(rb['path']) != rb.get('sha256'): raise RuntimeError('the reviewed base recipe is missing or differs from its pin: refused')
    base = CO.load_json(rb['path'])
    if recipe_core(base) != recipe_core(recipe) or base['g2dx'].get('stage') != 'preflight' or base['g2dx'].get('pixels_released') is not False: raise RuntimeError('the execution recipe differs from the reviewed preflight-only base beyond the release fields: refused')
    rec = g.get('preflight_record') or {}
    if not rec.get('path') or CO.sha(rec['path']) != rec.get('sha256'): raise RuntimeError('the reviewed preflight record is missing or differs from its pin: refused')
    p = Path(rec['path']); r = CO.load_json(p)
    if r['receipt']['stage'] != S_PRE.name or r['receipt']['code'] != CO.code_hashes(CODE) or r['recipe_sha256'] != rb['sha256']: raise RuntimeError('the preflight record was made by other code / under another recipe: refused')
    for k, e in r['receipt']['outputs'].items():
        if CO.sha(p.parent / e['path']) != e['sha256']: raise RuntimeError(f'preflight output {k} differs from its receipt: refused')
    pre = CO.load_json(p.parent / r['receipt']['outputs']['preflight']['path']); pe = CO.load_json(p.parent / r['receipt']['outputs']['entry']['path'])
    if not pre['passed'] or pe != entry or pre['pairs_digest'] != pdig: raise RuntimeError('the preflight did not pass or names another entry / pair list: refused')
    return dict(reviewed_base=rb, preflight_record=rec)


def execute(ctx, sd, rsha, inputs, entry, log=print):
    sd.mkdir(parents=True, exist_ok=True); g = ctx['g']
    res = NT.resource_checks(ctx['T'], g['resources'])
    if not res['ok']: raise RuntimeError(f'resource check failed before registration: {res}: refused')
    H = NT.open_history_bounded(ctx['history'], ctx['lock_timeout_s'])
    try:
        NT.history_extension(H, ctx['history']['expected'], entry['test_identity'])
        rec = S_RUN.complete(sd, rsha, inputs, log)
        if rec is not None: XD2.register(H, entry); return rec   # completed reuse: the exact registration must be present (recovery), else it refuses
        e, how, parents = XD2.register(H, entry)   # BEFORE the first pixel
        CO.save_json(sd / S_RUN.outputs['test_identity'], dict(test_identity=entry['test_identity'], role=XD2.ROLE, code=CO.code_hashes(CODE), feature_binding=ctx['binding']['sha256'], pairs_digest=CO.digest(ctx['P'].pair_id.tolist())))
        CO.save_json(sd / S_RUN.outputs['exposure'], dict(e, history=dict(root=str(H.root), state=H.state()), registration=how, parents=parents)); log(f'development entry {how}: {e["name"]} (0 new units)')
        fdir = sd / 'features'; t0 = time.time(); _, prod = ctx['producer'](ctx['items'], fdir, ctx['workers'], log); t_prod = time.time() - t0
        ids = {it['key']: CM.item_identity(it) for it in ctx['items']}; F = CM.Features(fdir, set(ids), identities=ids, binding=ctx['binding'])
        miss = sorted(set(ids) - set(F.F))
        if miss: raise RuntimeError(f'{len(miss)} produced views have no feature record: refused (missing features)')
        verified = sorted(k for k in ids if F[k][3]); refused = sorted(set(ids) - set(verified))
        CO.save_json(sd / S_RUN.outputs['features_manifest'], dict(schema='a21-g2dx-features-v1', features_dir=str(fdir), binding=ctx['binding'], shards={f.name: dict(npz=CO.sha(f), sidecar=CO.sha(CM.sidecar_path(f))) for f in sorted(fdir.glob('features_*.npz'))}, produced=prod['produced'], reused=prod['reused'], views=len(ids), verified=len(verified), refused=refused))
        t1 = time.time(); M, mb = TB.match_pairs(ctx['P'], F, fdir, sd / 'matches_chunks', ctx['match_workers'], ctx['match_chunk'], log, ctx.get('pool_factory')); t_match = time.time() - t1
        V = ctx['V']; Tt = pd.DataFrame([dict(observation_id=k, capture=c, face_deg=f, **F.tilt[k]) for k, c, f in zip(V.observation_id, V.capture, V.face_deg) if k in verified and k in F.tilt and F.tilt[k]['est_ok']]) if verified else pd.DataFrame(columns=['observation_id', 'capture', 'face_deg', 'est_pitch', 'est_roll'])
        te = te_tables(Tt, ctx['rec'], g['te_selection']); ta, Mok, O = ta_tables(M, ctx['thr']['absolute_azimuth'], g['ta_selection'])
        y = group_yields(V, set(verified), Tt, ctx['groups'], ctx['meta_items'], O, ctx['P'])
        Op = pd.read_parquet(ctx['g']['g2v']['order_path']); cap = int(ctx['g']['g2v']['cap_groups'])
        vp = GS.v_prefix_v2(Op, dict(faces=y['faces'], meta=y['meta'], ta=y['ta']), cap, ctx['thr']['absolute_azimuth'], int(ctx['thr']['tilt']['min_faces']))
        out = dict(schema='a21-g2dx-results-v1', role=XD2.ROLE, test_identity=entry['test_identity'], views=len(ids), verified=len(verified), refused=len(refused), pairs=int(len(M)), admitted_pairs=int(len(Mok)), observations=int(len(O)),
                   te=te, ta=ta, group_yields=dict(faces={str(int(f)): v for f, v in y['faces'].items()}, meta=y['meta'], ta={str(int(f)): v for f, v in y['ta'].items()}), g2v_prefix=vp, seconds=dict(producer=round(t_prod, 1), matching=round(t_match, 1)),
                   statement='development only: no face is qualified; the selected readings (if any) and the prefix become predeclared inputs of a separately reviewed G2-V')
        CO.save_parquet(Tt, sd / S_RUN.outputs['tilt']); CO.save_parquet(M, sd / S_RUN.outputs['matches']); CO.save_parquet(O, sd / S_RUN.outputs['observations']); CO.save_json(sd / S_RUN.outputs['results'], out)
        return S_RUN.write(sd, rsha, inputs, dict(results=dict(verified=len(verified), te_selected=te['selected'], ta_selected=ta['selected'], prefix_groups=vp['groups'])), log)
    finally: H.__exit__()


def run(recipe, rsha, out, log=print, workers=None, context_override=None):
    CO.import_closure(CODE, PACKAGES); g = recipe['g2dx']
    if g.get('stage') not in ('preflight', 'run'): raise RuntimeError(f'unknown g2dx stage {g.get("stage")!r}: refused')
    ctx = context_override(recipe) if context_override else context(recipe, workers)
    inputs = dict(g2d=ctx['ident']['g2d'], prep_a14=ctx['ident']['prep_a14'], m6=ctx['ident']['m6'], items=CO.digest([CM.item_identity(it) for it in ctx['items']]), pairs=CO.digest(ctx['P'].pair_id.tolist()), feature_binding=ctx['binding']['sha256'], history=ctx['history']['expected'])
    if g['stage'] == 'preflight':
        if g.get('pixels_released') is not False: raise RuntimeError('a preflight recipe must carry pixels_released false: refused')
        return preflight(ctx, Path(out) / S_PRE.name, rsha, inputs, log)
    H = EX.History(ctx['history']['root'], ctx['history']['anchors']); H.__enter__()
    try: H.load(); t1b = next(e['name'] for e in H.entries() if e['name'].startswith('t1b_front_'))
    finally: H.__exit__()
    base = CO.load_json(g['reviewed_base']['path']) if g.get('reviewed_base') else recipe
    entry = dev_entry(ctx['V'], ctx['closure'], ctx['pos'], t1b, base); rel = gate(recipe, entry, CO.digest(ctx['P'].pair_id.tolist()))
    return execute(ctx, Path(out) / S_RUN.name, rsha, dict(inputs, release=rel), entry, log)
