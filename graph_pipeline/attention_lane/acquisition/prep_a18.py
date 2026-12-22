"""Stage `prep_a18` (a18; Codex a17 review): CPU-only integration and planning after the accepted a17 runs. No pixel, no request, no GPU, no
exposure, no promotion, no self-approval.

1. Qualification (qual_scope_v3).
   - The native base contract and the archive-front evidence contract, both from pinned frozen records.
   - The CANDIDATE extension artifact (decision 'proposed') for Codex review. It lives in this stage's outputs, never under the reviews root.
2. Setting capability. Every Apple view of the 55 planned settings is labelled through the role gate (quarantine / non train / val / exposed):
   - level_qualified: the actual capability, native contract only;
   - hypothetical_pending_review: inside the candidate front-archive scope, usable only after an accepted review.
3. Strict represented / excluded preflight. Pair-support readiness of the accepted m6 lists at the planned settings: a pair is label-ready on a face
   when both endpoints have a level view of that face, under the actual and under the pending scope. The principal counts are recomputed with
   the accepted structural-ceiling rule (gap_plan.structural_ceiling) and set against the unchanged d3 minima; the campaign gate stays separate
   (0 verified).
4. P3 recompute. Untested Apple 2021 cross-day fit pairs whose endpoints are label-ready on a common face, under the actual and pending scopes,
   with whole-group allocation (prep_a14 rule) against the CURRENT exposure history (incl. the T1b reservation).
5. Google camera validation proposal (google_ta).
   - Producer conventions: yaw and tilt controls measured on the producer's own renderer; recorded-orientation meaning as reading families.
   - The 106 refreshed source records authenticated (p4_refresh.verify_sources).
   - The exact face pairs of the fresh 45-capture cohort in its 8 whole groups (producer-generation views only), protection against the
     current exposure history.
   - TA structural ceiling with a labelled heuristic forecast; TE structural ceiling (per-face view counts against the d3 minimum).
   - The fresh pool a new authorization could draw from, and its sizing. Not executed; no executor is built here.
6. Campaign / encounter / protected-support inventory: m6 fields as recorded, contributor blocks never split, event hierarchy unchanged (P5
   proposal). Verified campaigns stay 0.
7. Next tranche. An exact finite proposal only where the inventories support one; otherwise the precise missing evidence."""
import hashlib, importlib.util, json, math, time
from pathlib import Path
import numpy as np, pandas as pd
import pyarrow.dataset as ds
from metadata_intake import closure as CL
from . import common as CO, exposure as EX, qual_scope as QS, qual_scope_v3 as Q3, google_ta as GT, prep_a14 as PA14, gap_plan as GP, rotation as RO

STAGE = 'prep_a18'
OUTPUTS = dict(candidate_extension='candidate_extension_review.json', setting_labels='setting_labels.parquet', capability='capability.json', protocol_preflight='protocol_preflight.json', google_pairs='google_pairs.parquet',
               google_proposal='google_proposal.json', p3_pairs='p3_pairs.parquet', p3_inventory='p3_inventory.json', inventory='inventory.json', next_tranche='next_tranche.json', summary='summary.json')
from . import p4_refresh as PR
CODE = {**PR.CODE, **{f'acquisition/{n}': CO.HERE / n for n in ('__init__.py', 'common.py', 'exposure.py', 'qual_scope.py', 'qual_scope_v3.py', 'rotation.py', 'google_ta.py', 'prep_a14.py', 'gap_plan.py', 'prep_a18.py')},
        **{f'metadata_intake/{n}': CO.LANE / 'metadata_intake' / n for n in ('__init__.py', 'common.py', 'closure.py')}}   # incl. the accepted P4 request path (its source verification is consumed)
PACKAGES = ('acquisition', 'metadata_intake')
S = CO.Stage(STAGE, OUTPUTS, CODE, PACKAGES)
FACE_NAME = {0: 'back', 2: 'front', 1: 'left', 3: 'right'}


def accepted_record(pin, name): return PA14.accepted_record(pin, name)


def authenticate(recipe):
    pr = recipe['prep18']; paths, ident = {}, {}
    for k, pin in pr['inputs'].items():
        p, i = accepted_record(pin, k); paths.update({f'{k}.{o}': v for o, v in p.items()}); ident[k] = i
    p, i = CO.authenticate_m6(recipe['m6']['consume']); paths.update({f'm6.{k}': v for k, v in p.items()}); ident['m6'] = dict(manifest=CO.M6_MANIFEST, consumed=i)
    g = Path(recipe['d3']['generation']); man = CO.load_json(g / 'source_manifest.json')
    if CO.sha(g / 'source_manifest.json') != recipe['d3']['source_manifest_sha256'] or CO.sha(g / recipe['d3']['recipe']) != man['files'][recipe['d3']['recipe']]: raise RuntimeError('d3 recipe not attested: refused')
    paths['d3_recipe'] = g / recipe['d3']['recipe']; ident['d3_recipe'] = man['files'][recipe['d3']['recipe']]
    for k, path in CO.authenticate_files(pr['files']).items(): paths[k] = path; ident[k] = pr['files'][k]['sha256']
    led = dict(path=pr['files']['images_ledger']['path'], sha256=pr['files']['images_ledger']['sha256'])
    ident['native_qualification'] = Q3.qualification(pr['qualification']['native'], led)['identity']; ident['t1b_evidence'] = CO.digest(Q3.contract(pr['qualification']['t1b_front'], led))   # authenticated before any work
    return paths, ident


def history_exact(cfg): return PA14.history_exact(cfg)


def run(recipe, rsha, out, log=print):
    sd = Path(out) / STAGE; sd.mkdir(parents=True, exist_ok=True); t0 = time.time(); CO.import_closure(CODE, PACKAGES)
    paths, ident = authenticate(recipe); entries, hstate = history_exact(recipe['exposure_history']); lstate = authorization_state(recipe); inputs = dict(identities=ident, exposure_history=hstate, authorization_ledger=lstate)
    rec = S.complete(sd, rsha, inputs, log)
    if rec is not None: return rec
    res = compute(paths, recipe, entries, log)
    for k, v in res['tables'].items(): CO.save_parquet(v, sd / OUTPUTS[k])
    for k, v in res['json'].items(): CO.save_json(sd / OUTPUTS[k], v)
    rec = S.write(sd, rsha, inputs, dict(summary=res['json']['summary'], seconds=round(time.time() - t0, 1)), log); log(json.dumps(res['json']['summary'], default=str)[:3000]); return rec


def authorization_state(recipe):
    """The authorization ledger, read under its lock; it must be at the pinned (post-a17) state."""
    from . import screen_budget as SB
    r = CO.load_json(recipe['prep18']['p4_recipe']['path'])
    if CO.sha(recipe['prep18']['p4_recipe']['path']) != recipe['prep18']['p4_recipe']['sha256']: raise RuntimeError('P4 execution recipe differs from its pin: refused')
    with SB.ledger_for(r) as L:
        st = L.state(); g = L.totals('google'); t = L.totals(); caps = L.caps
    if st != recipe['prep18']['authorization_expected']: raise RuntimeError(f'authorization ledger is not at its pinned state ({st}): refused (re-plan)')
    return dict(state=st, google_attempts=g[0], google_cap=caps['providers']['google']['attempts'], total_attempts=t[0], total_cap=caps['total']['attempts'])


def producer_renderer(src):
    """The producer's own equi_to_pers from the pinned working file (loaded by path, never imported as a package module)."""
    p = Path(src['path'])
    if CO.sha(p) != src['working_sha256']: raise RuntimeError('producer source differs from its pin: refused')
    spec = importlib.util.spec_from_file_location('reproject_fix_pinned', p); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m.equi_to_pers


# ------------------------------------------------------------------------------------------------------------------------ compute
def compute(paths, recipe, entries, log=print):
    pr = recipe['prep18']; d3 = CO.load_json(paths['d3_recipe']); thr = d3['camera']; mins = d3['cohorts']['minimums']; lvl = float(pr['level_limit_deg']); W = CO.WORK
    led = dict(path=pr['files']['images_ledger']['path'], sha256=pr['files']['images_ledger']['sha256'])
    S_ = pd.read_parquet(paths['settings_plan.settings']); sset = set(S_.setting.astype(int)); srole = dict(zip(S_.setting.astype(int), S_.role))
    cap = pd.read_parquet(paths['m6.captures'], columns=['capture', 'provider', 'split', 'setting', 'group', 'e', 'n', 'm6_component', 'm6_quarantined', 'captured_at', 'campaign_key', 'campaign_identity_verified', 'campaign_date_known']).rename(columns={'group': 'm6_group'})
    RE = pd.read_parquet(paths['m6.records'], columns=['observation_id', 'capture', 'provider', 'apple_sidecar_source', 'resolve', 'face', 'heading_rad', 'pitch_rad', 'roll_rad', 'fov_deg_recorded', 'crop_version', 'captured_at'])
    Vw = pd.read_parquet(paths['m6.views'], columns=['observation_id', 'source_capture_group', 'provider', 'provider_id', 'provider_view', 'face_deg', 'camera_e', 'camera_n', 'captured_at', 'split', 'block'])
    OP = pd.read_parquet(paths['m6.ordered_pairs']); prot = CO.load_json(paths['m6.protocols']); pre6 = CO.load_json(paths['m6.preflight'])
    L = ds.dataset(str(paths['images_ledger'])).to_table(columns=['observation_id', 'generation', 'fov_variant', 'stored_width', 'pixel_sha256', 'payload_archive', 'payload_size'], filter=ds.field('provider').isin(['apple', 'google'])).to_pandas()
    pos = cap.set_index('capture'); closure = EX.Closure(cap.capture, cap.m6_component, cap.e, cap.n, float(pr['exposure_link_radius_m']), CO.M6_MANIFEST[:12])
    exp_units = set().union(*[set(e['units']) for e in entries]) if entries else set(); exposed_caps = set().union(*[set(e.get('captures') or []) for e in entries]) if entries else set()
    roles = dict(quarantined=set(cap.capture[cap.m6_quarantined.astype(bool)]), exposed=exposed_caps, split=dict(zip(cap.capture, cap.split)))

    # ============================================================================ 1. qualification + candidate artifact
    q = Q3.qualification(pr['qualification']['native'], led); cand = Q3.candidate_extension(q, pr['qualification']['t1b_front'], led, faces=tuple(pr['candidate_faces'])); hyp = cand['scope']

    # ============================================================================ 2. setting capability (all Apple views of the planned settings)
    RA = RE[RE.provider == 'apple'].merge(L[['observation_id', 'generation', 'fov_variant', 'stored_width']], on='observation_id', how='left')
    RA['generation'] = RA.generation.fillna('none'); RA['stored_width'] = RA.stored_width.fillna(0)
    setv = RA[RA.capture.isin(set(cap.capture[cap.setting.isin(sset)]))].copy()
    lab, _, _ = Q3.label(setv, pr['qualification']['native'], led, lvl, roles=roles, hypothetical_scope=hyp)
    SL = setv[['observation_id', 'capture', 'face', 'apple_sidecar_source', 'generation', 'captured_at', 'fov_deg_recorded']].merge(lab, on='observation_id'); SL['setting'] = SL.capture.map(pos.setting).astype(int); SL['plan_role'] = SL.setting.map(srole); SL['face_name'] = SL.face.astype(float).astype(int).map(FACE_NAME)
    SL = SL.sort_values(['setting', 'capture', 'face', 'observation_id']).reset_index(drop=True)
    def cnt(m): return dict(views=int(m.sum()), captures=int(SL[m].capture.nunique()), settings=int(SL[m].setting.nunique()), by_face=SL[m].face_name.value_counts().astype(int).to_dict(), by_role=SL[m].plan_role.value_counts().astype(int).to_dict())
    capab = dict(schema='a18-capability-v1', qualification_identity=q['identity'], setting_apple_views=int(len(SL)), actual=cnt(SL.label == 'level_qualified'), pending_review=cnt(SL.label == 'hypothetical_pending_review'),
                 refusals=SL[SL.label == 'refused'].reason.str.replace(r'\s*\(.*?\)', '', regex=True).value_counts().astype(int).to_dict(), candidate_scope=hyp,
                 statement='actual = the native contract only (the capability today); pending_review = views inside the candidate front-archive scope, usable only after Codex accepts an extension artifact; nothing is written into a consumer')

    # ============================================================================ 3. strict represented / excluded preflight (pair-support readiness)
    def ready_faces(level_set):
        lv = SL[SL.label.isin(level_set)]; return lv.groupby('capture').face_name.apply(lambda s: set(s)).to_dict()
    rf_act, rf_pen = ready_faces({'level_qualified'}), ready_faces({'level_qualified', 'hypothetical_pending_review'})
    ap = (OP.context_provider == 'apple') & (OP.target_provider == 'apple'); OPs = OP[OP.setting.isin(sset)].copy()
    for tag, rf in (('actual', rf_act), ('pending', rf_pen)): OPs[f'ready_{tag}'] = [bool(rf.get(a, set()) & rf.get(b, set())) for a, b in zip(OPs.context, OPs.target)]
    pf = {}
    for tag, mask in (('no_camera_requirement', np.ones(len(OPs), bool)), ('actual', OPs.ready_actual.values), ('pending_review', OPs.ready_pending.values)):
        ceil, _ = GP.structural_ceiling(OPs[mask], prot, mins, sset)
        pf[tag] = {p: dict(ceiling=v['ceiling'], against_descriptive_minimums=v['against_descriptive_minimums'], eval_campaigns=v['eval_campaigns']) for p, v in ceil.items()}
    lvl_act, lvl_pen = set(SL[SL.label == 'level_qualified'].capture), set(SL[SL.label.isin(['level_qualified', 'hypothetical_pending_review'])].capture)
    ag = OPs[OPs.providers == 'apple-google'].copy(); ag['apple_end'] = np.where(ag.context_provider == 'apple', ag.context, ag.target)
    lists = {f'{p}_{r}': set(prot[p][r]) for p in ('represented', 'excluded_settings') for r in ('fit', 'eval')}
    mixed = dict(provider_mix=OPs.providers.value_counts().astype(int).to_dict(), apple_google_pairs=int(len(ag)), apple_end_level=dict(actual=int(ag.apple_end.isin(lvl_act).sum()), pending_review=int(ag.apple_end.isin(lvl_pen).sum())),
                 apple_end_pending_by_list={k: int((ag.apple_end.isin(lvl_pen) & ag.pair_id.isin(v)).sum()) for k, v in lists.items()},
                 statement='an Apple-Google pair needs BOTH cameras qualified on the corresponding views; no Google camera qualification exists, so these stay blocked; the Apple count is an upper bound (the corresponding Apple face is unestablished without a correspondence check)')
    proto = dict(schema='a18-protocol-preflight-v1', mixed_provider_pairs=mixed, rule='structural ceiling (gap_plan.structural_ceiling, unchanged): untested admissible pairs GRANTED; established count; failed keep outcome; represented evaluation only at fitted settings; plus, for actual / pending, both endpoints level-qualified on a common Apple face',
                 settings=len(sset), apple_pairs_at_settings=int((OPs.context_provider == 'apple').sum()), label_ready_pairs=dict(actual=int(OPs.ready_actual.sum()), pending_review=int(OPs.ready_pending.sum())), protocols=pf,
                 m6_preflight_status={p: v['status'] for p, v in pre6['protocols'].items()}, verified_eval_campaigns=0, ready=False,
                 statement='no protocol is evaluable under any scope: the verified-campaign gate (0 of 5 required) and the item admission stay unmet; the counts are ceilings, not forecasts')

    # ============================================================================ 4. P3 recompute (label-ready common face, whole groups, current exposure)
    p3c = pr['p3']; a21 = lambda s: s.astype(str).str.startswith('apple|2021'); fitl = {p: set(prot[p]['fit']) for p in ('represented', 'excluded_settings')}
    X = OP[OP.pair_id.isin(fitl['represented'] | fitl['excluded_settings']) & a21(OP.context_campaign) & a21(OP.target_campaign) & (OP.qualification == 'not_checked')].copy()
    XL = RA[RA.capture.isin(set(X.context) | set(X.target))].copy(); xl, _, _ = Q3.label(XL, pr['qualification']['native'], led, lvl, roles=roles, hypothetical_scope=hyp)
    XL = XL[['observation_id', 'capture', 'face']].merge(xl, on='observation_id'); XL['face_name'] = XL.face.astype(float).astype(int).map(FACE_NAME)
    rdy = {t: XL[XL.label.isin(s)].groupby('capture').face_name.apply(set).to_dict() for t, s in (('actual', {'level_qualified'}), ('pending', {'level_qualified', 'hypothetical_pending_review'}))}
    for t in ('actual', 'pending'): X[f'common_faces_{t}'] = ['|'.join(sorted(rdy[t].get(a, set()) & rdy[t].get(b, set()))) for a, b in zip(X.context, X.target)]
    Gc = cap[['capture', 'provider', 'split', 'setting', 'm6_component', 'e', 'n']].copy(); U = {c_: closure.units(c_, e_, n_) for c_, e_, n_ in Gc[['capture', 'e', 'n']].itertuples(index=False)}
    held_t = set(map(str, prot['represented']['held_out_target_captures'])) | set(map(str, prot['excluded_settings']['held_out_target_captures'])); held_g = set(map(str, prot['represented']['held_out_groups'])) | set(map(str, prot['excluded_settings']['held_out_groups']))
    evp = OP[OP.pair_id.isin(set(prot['represented']['eval']) | set(prot['excluded_settings']['eval']))]
    mem = dict(quarantined=roles['quarantined'], eval_held=held_t | set(evp.context) | set(evp.target) | set(cap.capture[cap.m6_group.astype(str).isin(held_g)]), plan=set(cap.capture[cap.setting.isin(sset)]))
    cu = {k: set().union(*[U[c_] for c_ in v if c_ in U]) if v else set() for k, v in mem.items()}
    for r in pd.read_parquet(paths['provider_screen.candidates'])[['provider', 'capture_key', 'e', 'n']].itertuples(index=False):
        if pd.notna(r.e) and pd.notna(r.n): cu['plan'] |= closure.units(f'{r.provider}:{r.capture_key}', float(r.e), float(r.n))   # the a14 plan class (planned candidates)
    cu['exposed'] = exp_units
    for k in PA14.CLASSES: Gc[k] = [bool(U[c_] & cu[k]) for c_ in Gc.capture]
    G14 = pd.read_parquet(paths['prep_a14.closure_groups']); g14 = G14.set_index('capture').reindex(Gc.capture)
    for k in ('quarantined', 'eval_held', 'plan'):
        if not (g14[k].astype(bool).values == Gc[k].values).all(): raise RuntimeError(f'the recomputed {k} class differs from the accepted a14 class: refused')
    new_exp = Gc.exposed.values & ~g14.exposed.astype(bool).values; t1b_caps = set(G14.capture[G14.reserved_role == 't1b'])
    if g14.exposed.astype(bool).values[~Gc.exposed.values].any() or not set(Gc.capture[new_exp]) <= t1b_caps: raise RuntimeError('exposure changed outside the T1b reservation since a14: refused')
    drift = dict(classes_equal_to_a14=['quarantined', 'eval_held', 'plan'], newly_exposed_captures=int(new_exp.sum()), all_in_t1b_reservation=True)
    Gc['bad_role'] = ~Gc.split.isin(['train', 'val']); Gc['group'] = PA14.closure_groups(Gc.capture, Gc.m6_component, Gc[['e', 'n']].to_numpy(float), float(pr['exposure_link_radius_m'])); GF = PA14.group_flags(Gc, 'group'); gof = dict(zip(Gc.capture, Gc.group))
    X['group'] = X.context.map(gof); X['same_group'] = X.group.values == X.target.map(gof).values; X['group_allocatable_fit'] = X.group.map(GF.allocatable_fit).fillna(False).astype(bool)
    for k in ('exposed', 'eval_held', 'quarantined'): X[f'group_{k}'] = X.group.map(GF[k] > 0).fillna(True).astype(bool)
    for t in ('actual', 'pending'): X[f'eligible_{t}'] = (X[f'common_faces_{t}'] != '') & X.same_group & X.group_allocatable_fit
    X['unordered'] = [CO.digest(sorted([a, b])) for a, b in zip(X.context, X.target)]
    P3 = X[['pair_id', 'unordered', 'context', 'target', 'setting', 'dist_m', 'date_gap_days', 'qualification', 'common_faces_actual', 'common_faces_pending', 'group', 'same_group', 'group_exposed', 'group_eval_held', 'group_quarantined', 'group_allocatable_fit', 'eligible_actual', 'eligible_pending']].sort_values(['pair_id']).reset_index(drop=True)
    p3 = dict(schema='a18-p3-inventory-v1', status='conditional; unexecuted; no tranche released', candidates=int(len(X)), label_ready=dict(actual=int((X.common_faces_actual != '').sum()), pending_review=int((X.common_faces_pending != '').sum())),
              eligible=dict(actual=int(X.eligible_actual.sum()), pending_review=int(X.eligible_pending.sum())), eligible_groups=dict(actual=int(X[X.eligible_actual].group.nunique()), pending_review=int(X[X.eligible_pending].group.nunique())),
              label_ready_but_blocked_by={k: int(((X.common_faces_pending != '') & X[f'group_{k}']).sum()) for k in ('exposed', 'eval_held', 'quarantined')}, closure=dict(groups=int(len(GF)), allocatable_fit=int(GF.allocatable_fit.sum()), exposure_registrations=len(entries), against_a14=drift),
              rule='a pair is label-ready on a face when both endpoints have a level view of that face (actual: native contract; pending: plus the candidate front-archive scope); eligible = label-ready AND both endpoints in one complete allocatable fit group (no quarantine, exposure, evaluation / held or non train / val units anywhere in it), against the current history')

    # ============================================================================ 5. Google corresponding-face validation proposal (metadata only)
    gp = pr['google']; tthr = thr['absolute_azimuth']; K = pd.read_parquet(paths['p4_plan.keys']); rep = CO.load_json(paths['p4_refresh.report']); items = {x['key']: x for x in rep['items']}
    srcs = verify_p4_sources(pr, K); acq = gp['producer_generation']
    def own(k, f): x = items.get(k, {}); return x.get(f) if x.get('admitted_record') else np.nan
    co = K[K.admitted & (K.scope == 'fresh_validation_cohort')].copy(); co['heading_deg'] = [own(k, 'heading_rad') for k in co.key]; co['heading_deg'] = np.degrees(co.heading_deg.astype(float)) % 360.0
    co['pitch_rad'] = [own(k, 'pitch_rad') for k in co.key]; co['roll_rad'] = [own(k, 'roll_rad') for k in co.key]
    gv = Vw[(Vw.provider == 'google') & Vw.source_capture_group.isin(set(co.capture))].merge(L, on='observation_id', how='left'); gva = gv[gv.generation == acq]
    faces = {c_: {float(f): o for f, o in zip(g_.face_deg, g_.observation_id)} for c_, g_ in gva.groupby('source_capture_group')}
    GP_ = GT.corresponding_pairs(co[co.heading_deg.notna()][['capture', 'group', 'e', 'n', 'heading_deg']], faces, gp['pair_min_m'], gp['pair_max_m'])
    gyear = dict(zip(gv.observation_id, gv.captured_at.astype(str).str[:4])); GP_['year_a'] = GP_.view_a.map(gyear); GP_['year_b'] = GP_.view_b.map(gyear)
    ceil = GT.ceiling(GP_, tthr); y = float(gp['heuristic_admitted_per_pair']); exp_obs = {f: round(v * y, 1) for f, v in ceil['observations_by_face'].items()}
    te_c = GT.te_ceiling(gva.face_deg.value_counts().reindex(GT.FACES, fill_value=0), thr['tilt']['min_faces'])
    rf = producer_renderer(pr['files_producer']); yc = GT.yaw_control(rf); tc = GT.tilt_control(rf)
    wr = lambda x: (np.asarray(x, float) + np.pi) % (2 * np.pi) - np.pi; ptilt = np.degrees(np.hypot(wr(co.pitch_rad), wr(co.roll_rad)))   # the parsed roll is raw degrees in [0, 360) as radians: wrapped
    sep = {}
    for nme in GT.TE_READINGS:
        pt = np.array([GT.face_tilt(h, p, r, f, nme) for h, p, r, f in zip(gva.source_capture_group.map(dict(zip(co.capture, co.heading_deg))), gva.source_capture_group.map(dict(zip(co.capture, co.pitch_rad))), gva.source_capture_group.map(dict(zip(co.capture, co.roll_rad))), gva.face_deg)]) if len(gva) else np.zeros((0, 2))
        sep[nme] = pt
    p0 = sep[GT.TE_PREDECLARED]; te_sep = {k: dict(median_hypot_difference_deg=round(float(np.median(np.hypot(*(v - p0).T))), 3) if len(v) else None) for k, v in sep.items() if k != GT.TE_PREDECLARED}
    cg = set(co.group); res_caps = set(G14.capture[G14.group.isin(cg)])
    if not (G14[G14.group.isin(cg)].reserved_role == 'p4_google_cohort').all(): raise RuntimeError('a cohort group is not reserved whole for the Google cohort: refused')
    if not G14.set_index('capture').group.reindex(Gc.capture).fillna('').values.tolist() == Gc.group.tolist(): raise RuntimeError('the recomputed closure differs from the accepted a14 closure: refused')
    gun = set().union(*[closure.units(c_, float(pos.at[c_, 'e']), float(pos.at[c_, 'n'])) for c_ in sorted(res_caps)])
    vread = sorted(set(GP_.view_a) | set(GP_.view_b)); vr = gv[gv.observation_id.isin(vread)]
    # the fresh pool a NEW authorization could draw from: Google captures of complete allocatable validation groups that no role reserves (current exposure)
    resv = set(G14.group[G14.reserved_role != '']); okg = set(GF.index[GF.allocatable_validation]) - resv; pool = Gc[(Gc.provider == 'google') & Gc.group.isin(okg)]
    pv = Vw[(Vw.provider == 'google') & Vw.source_capture_group.isin(set(pool.capture))].merge(L[['observation_id', 'generation']], on='observation_id', how='left'); pva = pv[pv.generation == acq]
    pvf = pva.groupby('source_capture_group').face_deg.apply(lambda s: set(s)).to_dict(); paired = set()
    if len(pool) > 1:
        xy = pool[['e', 'n']].to_numpy(float); cc = pool.capture.values; gr = pool.group.values
        from scipy.spatial import cKDTree
        for a, b in cKDTree(xy).query_pairs(float(gp['pair_max_m'])):
            if gr[a] == gr[b] and math.hypot(*(xy[a] - xy[b])) >= float(gp['pair_min_m']) and pvf.get(cc[a]) and pvf.get(cc[b]): paired.add(gr[a])
    eo = float(gp['heuristic_estimator_ok_rate']); need_h = int(math.ceil(thr['tilt']['min_faces'] / eo))
    gset = cap[(cap.provider == 'google') & cap.setting.isin(sset)]; ks = K[K.admitted & (K.scope == 'planned_setting_capture')]; sv = Vw[(Vw.provider == 'google') & Vw.source_capture_group.isin(set(gset.capture))].merge(L[['observation_id', 'generation']], on='observation_id', how='left')
    gprop = dict(schema='a18-google-validation-proposal-v1', status='proposal for review; NOT released; no executor built; G1 is NOT proposed (see te_structural_ceiling)',
                 producer_conventions=dict(source=dict(path=pr['files_producer']['path'], working_sha256=pr['files_producer']['working_sha256'], commit=pr['files_producer']['commit']), generation=acq,
                                           render='equi_to_pers(equirect, yaw, fov 90) at 518 x 518 with roll = pitch = 0 (no levelling); faces 0_180.img1 / .img2 / 90_270.img1 / .img2 = yaw 0 / 180 / 90 / 270 deg = m6 face_deg; equirect at zoom min(3, levels - 1)',
                                           yaw_control=yc, tilt_control=tc, heading='pinned streetlevel: compass heading of the panorama (0 N, 90 E); pitch = 90 deg - raw tilt and roll = raw roll (raw roll lies in [0, 360) deg, so 358.6 means -1.4; rotations are periodic, summaries wrap), both upright-correction offsets that the producer never applies',
                                           ta_readings=list(GT.READINGS), ta_predeclared=GT.PREDECLARED, te_readings=list(GT.TE_READINGS), te_predeclared_proposal=GT.TE_PREDECLARED, te_reading_separation=dict(vs_predeclared=te_sep, recorded_panorama_tilt_deg=dict(median=round(float(np.median(ptilt)), 3), p90=round(float(np.quantile(ptilt, 0.9)), 3), max=round(float(ptilt.max()), 3)), statement='readings differing from the predeclared one by more than the 1 deg TE criterion are separable by a TE run; how far they separate is metadata, never qualification'),
                                           residual_hypotheses=['the stitched Google equirect has its centre column at the recorded heading and columns increasing clockwise (alternatives scored as TA readings)', 'the meaning and signs of the recorded Google pitch / roll (alternatives scored as TE readings; the predeclared one is a proposal for review)', 'the equilib version used at production time equals the installed one (production environment unrecorded)', 'the accepted vertical-vanishing tilt estimator, tuned on Apple crops, behaves on Google crops (never measured)']),
                 sources=srcs, cohort=dict(captures=int(len(co)), with_refreshed_orientation=int(co.heading_deg.notna().sum()), groups=int(co.group.nunique()), reserved_captures=len(res_caps), corpus_views=int(len(gv)), views_by_generation=gv.generation.value_counts().astype(int).to_dict(),
                                           producer_views=int(len(gva)), producer_views_by_face={f'{int(k)}': int(v) for k, v in gva.face_deg.value_counts().sort_index().items()}, views_by_year=gv.captured_at.astype(str).str[:4].value_counts().astype(int).to_dict(),
                                           excluded_views=dict(native_corpus=int((gv.generation != acq).sum()), reason='missing source evidence stays missing: the native-corpus run predates the producer code history (a13 P1: code state unrecorded), so its crop / face / rotation convention is unestablished')),
                 pairs=dict(rule=f'two captures of one complete cohort group, {gp["pair_min_m"]}..{gp["pair_max_m"]} m, producer-generation views only; face pairs looking within {GT.CORR_TOL_DEG:.0f} deg of the same direction under EITHER sign (union: reading-free)', face_pairs=int(len(GP_)), capture_pairs=int(GP_[['capture_a', 'capture_b']].drop_duplicates().shape[0]),
                            same_year=int((GP_.year_a == GP_.year_b).sum()), digest=CO.digest(GP_[['view_a', 'view_b']].values.tolist())),
                 ta_structural_ceiling=ceil, ta_heuristic_forecast=dict(admitted_per_pair=y, basis=gp['heuristic_basis'], expected_observations_by_face=exp_obs, expected_total=round(sum(exp_obs.values()), 1),
                                                                        reaches=dict(per_face={f: bool(v >= tthr['min_pairs_per_face']) for f, v in exp_obs.items()}, total=bool(sum(exp_obs.values()) >= tthr['min_pairs'])), statement='a heuristic from the Apple T1b run (another provider and route): never a bound or a threshold (A10-P1)'),
                 te_structural_ceiling=dict(per_face=te_c, statement=f'STRUCTURAL (no yield assumed): the d3 TE needs >= {thr["tilt"]["min_faces"]} estimator-ok views PER FACE; the cohort holds at most {int(gva.face_deg.value_counts().max()) if len(gva) else 0} producer views of any face, so no Google face can meet the d3 anchor rule (own TA AND own TE) from this cohort at any yield'),
                 protection=dict(reserved_captures=len(res_caps), units=len(gun), units_met_by_exposure_entries=sorted(e['name'] for e in entries if set(e['units']) & gun), whole_groups=True, positive_blocks=bool(K[K.admitted & (K.scope == 'fresh_validation_cohort')].block_positive.all()), excluded_cohort_captures_kept=int((~K.admitted & (K.scope == 'fresh_validation_cohort')).sum())),
                 g1_resources_if_ever_released=dict(local_pixel_reads=len(vread), payload_bytes=int(vr.payload_size.sum()), matches=int(len(GP_)), cpu_seconds_forecast=round(len(vread) * float(gp['seconds_per_view']) + len(GP_) * float(gp['seconds_per_pair']), 1), network=0, gpu=0, note='a TA-only run cannot qualify a face (the d3 anchor rule needs own TE) and would expose the only fresh Google cohort'),
                 fresh_pool=dict(rule='Google captures of complete allocatable validation groups (no quarantine / exposure / evaluation / held / plan units, train / val only) that no role reserves, against the current history; producer-generation views', captures=int(len(pool)), groups=int(pool.group.nunique()),
                                 groups_with_a_2_15m_google_pair=len(paired), producer_views_by_face={f'{int(k)}': int(v) for k, v in pva.face_deg.value_counts().sort_index().items()}, structurally_sufficient_for_te=bool(len(pva) and pva.face_deg.value_counts().reindex(GT.FACES, fill_value=0).min() >= thr['tilt']['min_faces'])),
                 sizing=dict(te_min_estimator_ok_views_per_face=int(thr['tilt']['min_faces']), structural_min_captures_per_face=int(thr['tilt']['min_faces']), heuristic_estimator_ok_rate=eo, heuristic_basis=gp['heuristic_estimator_ok_basis'], heuristic_captures_per_face=need_h,
                             google_attempts_left=int(lstate_google_left(paths, pr)), google_cap_per_authorization=int(gp['google_cap_per_authorization']),
                             statement=f'a Google validation needs a NEW provider authorization of at least {thr["tilt"]["min_faces"]} exact-id refreshes per face (structural, every view granted) and about {need_h} per face at the Apple heuristic (not a bound); the current authorization has 1 Google attempt left'),
                 setting_captures=dict(captures=int(len(gset)), with_refreshed_orientation=int(len(ks)), views=int(len(sv)), views_by_generation=sv.generation.value_counts().astype(int).to_dict(), state='no Google camera qualification: no Google view is labelable; the refreshed records stay unused until a Google face qualifies'),
                 missing_evidence=['a new provider authorization for fresh Google exact-id refreshes (structural minimum 100 estimator-ok views per face; the current authorization has 1 Google attempt left)', 'a reviewed Google TE reading (meaning / signs of the recorded pitch / roll) and a measurement of the tilt estimator on Google crops',
                                   'the production-time equilib version (unrecorded)', 'the native-corpus Google producer code state (unrecorded; those views stay excluded)'])

    # ============================================================================ 6. campaign / encounter / protected-support inventory (no block split)
    sc = cap[cap.setting.isin(sset)]; ev_caps = set(evp.context) | set(evp.target)
    inv = dict(schema='a18-inventory-v1', event_hierarchy='unchanged: the a13 P5 specification stays a proposal (contributor / creator blocks never split; runs only from recorded run ids or reviewed reconstructions)', verified_campaigns=int(cap.campaign_identity_verified.astype(bool).sum()),
               settings=dict(n=len(sset), captures=int(len(sc)), by_provider=sc.provider.value_counts().astype(int).to_dict(), campaign_keys=int(sc.campaign_key.nunique()), campaign_keys_by_provider=sc.groupby('provider').campaign_key.nunique().astype(int).to_dict(), campaign_date_known=int(sc.campaign_date_known.astype(bool).sum())),
               evaluation=dict(captures=len(ev_caps), with_verified_campaign=int(cap[cap.capture.isin(ev_caps)].campaign_identity_verified.astype(bool).sum()), campaign_keys=int(cap[cap.capture.isin(ev_caps)].campaign_key.nunique()), statement='campaign keys are provider x day proxies, never verified runs'),
               encounters=dict(apple_setting_captures_with_actual_level_view=int(SL[SL.label == 'level_qualified'].capture.nunique()), with_pending_level_view=int(SL[SL.label.isin(['level_qualified', 'hypothetical_pending_review'])].capture.nunique())),
               protected_support=dict(status='unresolved', m6=pre6['protocols']['represented'].get('campaign_gate', {}).get('required_verified_eval_campaigns'), reason='0 verified evaluation campaigns; no accepted source records a run / session identity'))

    # ============================================================================ 7. next tranche (evidence-gated)
    nxt = dict(schema='a18-next-tranche-v1', image_or_teacher_tranche='none supported', reasons=[f'P3: {p3["eligible"]["pending_review"]} eligible pairs even under the pending front-archive scope (whole groups, current exposure); {p3["label_ready"]["pending_review"]} label-ready pairs mostly sit in groups holding exposure / evaluation units',
                                                                                                f'Google: the cohort cannot meet the d3 TE minimum ({thr["tilt"]["min_faces"]} estimator-ok views per face; at most {int(gva.face_deg.value_counts().max()) if len(gva) else 0} producer views of any face) at any yield, so no Google face can qualify from it; its TA ceiling ({ceil["observations"]} observations) clears the TA minima but the heuristic forecast ({round(sum(exp_obs.values()), 1)}) does not',
                                                                                                'protocols: 0 verified evaluation campaigns; no protocol is evaluable under any scope'],
               immediate_steps=['Codex review of the candidate front-archive extension artifact (accept / reject / amend); only an accepted artifact under the reviews root changes the capability',
                                f'on acceptance: setting capability actual {capab["actual"]["views"]} -> {capab["actual"]["views"] + capab["pending_review"]["views"]} level views; no image or teacher run follows from it alone'],
               binding_gate=f'pair support at the planned settings: {mixed["apple_google_pairs"]} Apple-Google pairs ({mixed["apple_end_level"]["pending_review"]} with a pending-level Apple endpoint) against {int(((OPs.context_provider == "apple") & (OPs.target_provider == "apple")).sum())} Apple-Apple pairs: the Google camera qualification is the binding camera gate',
               google=dict(G1='not proposed: TA-only (no face can meet own TE from this cohort) and it would expose the only fresh Google cohort', pairs=int(len(GP_)), fresh_pool_captures=int(len(pool)), next_needs='a new provider authorization (external)'),
               external_missing_evidence=gprop['missing_evidence'] + ['verified run / session identities for evaluation captures'])
    summ = dict(qualification_identity=q['identity'], candidate=dict(faces=list(hyp), scope=hyp), capability=dict(actual=capab['actual']['views'], pending_review=capab['pending_review']['views']), label_ready_pairs=proto['label_ready_pairs'], apple_google_pairs=mixed['apple_google_pairs'], apple_google_pending_apple_end=mixed['apple_end_level']['pending_review'], protocols_ready=False,
                google=dict(cohort=len(co), producer_views=int(len(gva)), face_pairs=int(len(GP_)), ta_ceiling=ceil['observations_by_face'], ta_forecast_total=round(sum(exp_obs.values()), 1), te_reachable={k: v['reachable'] for k, v in te_c.items()}, yaw_control=yc['producer_convention_holds'], tilt_control=tc['composition_matches_renderer'], sources_authenticated=srcs['n'], fresh_pool_captures=int(len(pool))), p3=dict(eligible=p3['eligible'], label_ready=p3['label_ready']),
                verified_campaigns=inv['verified_campaigns'], next=nxt['image_or_teacher_tranche'])
    return dict(tables=dict(setting_labels=SL, google_pairs=GP_, p3_pairs=P3), json=dict(candidate_extension=cand, capability=capab, protocol_preflight=proto, google_proposal=gprop, p3_inventory=p3, inventory=inv, next_tranche=nxt, summary=summ))


def lstate_google_left(paths, pr):
    from . import screen_budget as SB
    with SB.ledger_for(CO.load_json(pr['p4_recipe']['path'])) as L: return L.caps['providers']['google']['attempts'] - L.totals('google')[0]


def verify_p4_sources(pr, K):
    """All admitted P4 source records authenticated through the accepted p4_refresh.verify_sources (read-only ledger + store)."""
    from . import p4_refresh as PR, screen_budget as SB, raw_records as RR, providers as P
    r = CO.load_json(pr['p4_recipe']['path']); cfg = r['provider_screen']; mods = P.pinned(cfg['streetlevel_pins'])
    with SB.ledger_for(r) as L: src = PR.verify_sources(L, K, RR.Store(cfg['raw_store_root']), cfg, mods)
    return dict(n=sum(len(v) for v in src.values()), keys=len(src), digest=CO.digest(src), rule='p4_refresh.verify_sources: digest + exact provider / panorama / request / endpoint / body / parser / admission binding')
