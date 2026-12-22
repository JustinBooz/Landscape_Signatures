"""Stage `prep_a19` (a19; Codex a18 review): CPU-only consumer integration of the reviewer-accepted front-archive extension, and the exact G2
Google development / validation tranche proposal (A18-P1). No pixel, no request, no GPU, no exposure registration, no authorization registration.

1. Consume `reviews/a18/accepted_front_archive_extension.json` by its EXACT digest through qual_scope_v3.resolve_extension; native identity unchanged.
2. Actual setting capability, consumer roles and refusals (role gate: quarantine, non train / val, exposed).
3. Actual pair-support readiness and the strict represented / excluded preflight (unchanged structural-ceiling rule), P3 under the actual scope,
   campaign / encounter / protected-support inventory (contributor blocks never split; 0 verified campaigns stays 0).
4. G2 (g2_plan):
   - G2-D development metadata keys inside the T1b reservation, every dependence unit already exposed; the proposed development exposure entry
     (exposure_dev rule), checked read-only against the live history;
   - the G2-V frozen whole-group order (refreshed cohort first), the frozen cap at a stated planning floor, the yield sizing table, and the
     predeclared prefix rule;
   - per-phase caps, the closed a1 phase pinned at its final state, cumulative accounting;
   - the G2-DX development diagnostic and G2-P producer-parity specifications;
   - the newly pinned producer assessment, and inaccessible source fields kept apart from internal planning work.
5. Current top-level status counts (camera scope by domain, requests, bytes, reads), for a coherent status record."""
import json, math, time
from pathlib import Path
import numpy as np, pandas as pd
import pyarrow.dataset as ds
from scipy.spatial import cKDTree
from . import common as CO, exposure as EX, exposure_dev as XD, qual_scope_v3 as Q3, gap_plan as GP, prep_a14 as PA14, prep_a18 as PA18, g2_plan as G2, google_ta as GT, screen_budget as SB

STAGE = 'prep_a19'
OUTPUTS = dict(capability='capability.json', setting_labels='setting_labels.parquet', protocol_preflight='protocol_preflight.json', p3_inventory='p3_inventory.json', inventory='inventory.json',
               g2_plan='g2_plan.json', g2d_keys='g2d_keys.parquet', g2d_refusals='g2d_refusals.parquet', g2dx_entry='g2dx_proposed_entry.json', g2v_order='g2v_order.parquet', g2v_keys_max='g2v_keys_max.parquet',
               parity_candidates='parity_candidates.parquet', status_counts='status_counts.json', summary='summary.json')
from . import p4_refresh as PR
CODE = {**PR.CODE, **{f'acquisition/{n}': CO.HERE / n for n in ('__init__.py', 'common.py', 'exposure.py', 'exposure_dev.py', 'qual_scope.py', 'qual_scope_v3.py', 'rotation.py', 'google_ta.py', 'prep_a14.py', 'gap_plan.py', 'prep_a18.py', 'g2_plan.py', 'prep_a19.py')},
        **{f'metadata_intake/{n}': CO.LANE / 'metadata_intake' / n for n in ('__init__.py', 'common.py', 'closure.py')}}
PACKAGES = ('acquisition', 'metadata_intake')
S = CO.Stage(STAGE, OUTPUTS, CODE, PACKAGES)
FACE_NAME = PA18.FACE_NAME


def authenticate(recipe):
    paths, ident = PA18.authenticate(dict(recipe, prep18=recipe['prep19']))
    a = recipe['prep19']['accepted_extension']
    if CO.sha(a['path']) != a['sha256']: raise RuntimeError('the accepted extension artifact differs from its exact pinned digest: refused')
    ident['accepted_extension'] = a['sha256']; return paths, ident


def run(recipe, rsha, out, log=print):
    sd = Path(out) / STAGE; sd.mkdir(parents=True, exist_ok=True); t0 = time.time(); CO.import_closure(CODE, PACKAGES)
    paths, ident = authenticate(recipe); entries, hstate = PA14.history_exact(recipe['exposure_history']); lstate = PA18.authorization_state(dict(recipe, prep18=recipe['prep19']))
    inputs = dict(identities=ident, exposure_history=hstate, authorization_ledger=lstate)
    rec = S.complete(sd, rsha, inputs, log)
    if rec is not None: return rec
    res = compute(paths, recipe, entries, lstate, log)
    for k, v in res['tables'].items(): CO.save_parquet(v, sd / OUTPUTS[k])
    for k, v in res['json'].items(): CO.save_json(sd / OUTPUTS[k], v)
    rec = S.write(sd, rsha, inputs, dict(summary=res['json']['summary'], seconds=round(time.time() - t0, 1)), log); log(json.dumps(res['json']['summary'], default=str)[:3000]); return rec


def compute(paths, recipe, entries, lstate, log=print):
    pr = recipe['prep19']; d3 = CO.load_json(paths['d3_recipe']); thr = d3['camera']; mins = d3['cohorts']['minimums']; lvl = float(pr['level_limit_deg'])
    led = dict(path=pr['files']['images_ledger']['path'], sha256=pr['files']['images_ledger']['sha256']); apin = dict(path=pr['accepted_extension']['path'], sha256=pr['accepted_extension']['sha256'], reviews_root=pr['accepted_extension']['reviews_root'])
    S_ = pd.read_parquet(paths['settings_plan.settings']); sset = set(S_.setting.astype(int)); srole = dict(zip(S_.setting.astype(int), S_.role))
    cap = pd.read_parquet(paths['m6.captures'], columns=['capture', 'provider', 'split', 'setting', 'group', 'e', 'n', 'm6_component', 'm6_quarantined', 'captured_at', 'campaign_key', 'campaign_identity_verified', 'campaign_date_known']).rename(columns={'group': 'm6_group'})
    RE = pd.read_parquet(paths['m6.records'], columns=['observation_id', 'capture', 'provider', 'apple_sidecar_source', 'resolve', 'face', 'heading_rad', 'pitch_rad', 'roll_rad', 'fov_deg_recorded', 'crop_version', 'captured_at'])
    Vw = pd.read_parquet(paths['m6.views'], columns=['observation_id', 'source_capture_group', 'provider', 'provider_id', 'face_deg', 'captured_at', 'block'])
    OP = pd.read_parquet(paths['m6.ordered_pairs']); prot = CO.load_json(paths['m6.protocols']); pre6 = CO.load_json(paths['m6.preflight'])
    LA = ds.dataset(str(paths['images_ledger'])).to_table(columns=['observation_id', 'generation', 'fov_variant', 'stored_width'], filter=ds.field('provider') == 'apple').to_pandas()
    LG = ds.dataset(str(paths['images_ledger'])).to_table(columns=['observation_id', 'provider_id', 'generation', 'metadata_json', 'archive_path', 'stored_width', 'stored_height', 'payload_size'], filter=ds.field('provider') == 'google').to_pandas()
    pos = cap.set_index('capture'); closure = EX.Closure(cap.capture, cap.m6_component, cap.e, cap.n, float(pr['exposure_link_radius_m']), CO.M6_MANIFEST[:12])
    E = {e['name']: e for e in entries}; exp_units = set().union(*[set(e['units']) for e in entries]); exposed_caps = set().union(*[set(e.get('captures') or []) for e in entries])
    roles = dict(quarantined=set(cap.capture[cap.m6_quarantined.astype(bool)]), exposed=exposed_caps, split=dict(zip(cap.capture, cap.split)))

    # ============================================================================ 1-2. accepted artifact, actual capability, roles
    q = Q3.qualification(pr['qualification']['native'], led); ext = Q3.resolve_extension(apin, q, led)
    if ext['review_sha256'] != pr['accepted_extension']['sha256'] or set(ext['scope']) != {'front'}: raise RuntimeError('the resolved extension is not the exact accepted front artifact: refused')
    RA = RE[RE.provider == 'apple'].merge(LA, on='observation_id', how='left'); RA['generation'] = RA.generation.fillna('none'); RA['stored_width'] = RA.stored_width.fillna(0)
    setv = RA[RA.capture.isin(set(cap.capture[cap.setting.isin(sset)]))].copy(); lab, _, _ = Q3.label(setv, pr['qualification']['native'], led, lvl, extension=apin, roles=roles)
    SL = setv[['observation_id', 'capture', 'face', 'apple_sidecar_source', 'generation', 'captured_at', 'fov_deg_recorded']].merge(lab, on='observation_id'); SL['setting'] = SL.capture.map(pos.setting).astype(int); SL['plan_role'] = SL.setting.map(srole); SL['face_name'] = SL.face.astype(float).astype(int).map(FACE_NAME)
    SL = SL.sort_values(['setting', 'capture', 'face', 'observation_id']).reset_index(drop=True); lv = SL.label == 'level_qualified'
    capab = dict(schema='a19-capability-v1', qualification_identity=q['identity'], accepted_extension=dict(sha256=ext['review_sha256'], scope=ext['scope'], evidence_identity=ext['evidence_identity']), setting_apple_views=int(len(SL)),
                 actual=dict(views=int(lv.sum()), captures=int(SL[lv].capture.nunique()), settings=int(SL[lv].setting.nunique()), by_basis=SL[lv].basis.value_counts().astype(int).to_dict(), by_face=SL[lv].face_name.value_counts().astype(int).to_dict(), by_role=SL[lv].plan_role.value_counts().astype(int).to_dict()),
                 refusals=SL[~lv].reason.str.replace(r'\s*\(.*?\)', '', regex=True).value_counts().astype(int).to_dict(), preserved_failures=['back / left / right on the archive route: no accepted evidence', 'left / right natively: not qualified', 'a1 TE failure (a1 record)'],
                 statement='actual = native contract + the reviewer-accepted front archive extension, through the consumer role gate; no face, day, producer or role beyond the accepted scope')

    # ============================================================================ 3. readiness, preflight, P3, inventory (actual)
    rf = SL[lv].groupby('capture').face_name.apply(set).to_dict(); OPs = OP[OP.setting.isin(sset)].copy(); OPs['ready'] = [bool(rf.get(a, set()) & rf.get(b, set())) for a, b in zip(OPs.context, OPs.target)]
    pf = {}
    for tag, mask in (('no_camera_requirement', np.ones(len(OPs), bool)), ('actual', OPs.ready.values)):
        ceil, _ = GP.structural_ceiling(OPs[mask], prot, mins, sset); pf[tag] = {p: dict(ceiling=v['ceiling'], against_descriptive_minimums=v['against_descriptive_minimums'], eval_campaigns=v['eval_campaigns']) for p, v in ceil.items()}
    lvc = set(SL[lv].capture); ag = OPs[OPs.providers == 'apple-google'].copy(); ag['apple_end'] = np.where(ag.context_provider == 'apple', ag.context, ag.target)
    lists = {f'{p}_{r}': set(prot[p][r]) for p in ('represented', 'excluded_settings') for r in ('fit', 'eval')}
    proto = dict(schema='a19-protocol-preflight-v1', settings=len(sset), provider_mix=OPs.providers.value_counts().astype(int).to_dict(), label_ready_pairs=int(OPs.ready.sum()), protocols=pf,
                 apple_google=dict(pairs=int(len(ag)), apple_end_level=int(ag.apple_end.isin(lvc).sum()), by_list={k: int((ag.apple_end.isin(lvc) & ag.pair_id.isin(v)).sum()) for k, v in lists.items()}, google_end_qualified=0,
                                   statement='both cameras must be qualified on the corresponding views; no Google face is qualified, so these stay blocked (the Apple count is an upper bound before a correspondence check)'),
                 m6_preflight_status={p: v['status'] for p, v in pre6['protocols'].items()}, verified_eval_campaigns=0, evaluable=False, statement='no protocol is evaluable: 0 label-ready setting pairs, 0 qualified Google faces, 0 of 5 verified evaluation campaigns')
    X, p3, Gc, GF, drift = p3_actual(OP, prot, RA, cap, closure, roles, exp_units, sset, paths, pr, led, lvl)
    sc = cap[cap.setting.isin(sset)]; evp = OP[OP.pair_id.isin(set(prot['represented']['eval']) | set(prot['excluded_settings']['eval']))]; ev_caps = set(evp.context) | set(evp.target)
    inv = dict(schema='a19-inventory-v1', event_hierarchy='unchanged (a13 P5 specification stays a proposal; contributor / creator blocks never split; proxy day / sequence labels are never verified campaigns)', verified_campaigns=int(cap.campaign_identity_verified.astype(bool).sum()),
               settings=dict(n=len(sset), captures=int(len(sc)), by_provider=sc.provider.value_counts().astype(int).to_dict(), campaign_keys=int(sc.campaign_key.nunique())), evaluation=dict(captures=len(ev_caps), with_verified_campaign=int(cap[cap.capture.isin(ev_caps)].campaign_identity_verified.astype(bool).sum())),
               encounters=dict(apple_setting_captures_with_level_view=int(SL[lv].capture.nunique())), diagnostic_roles=dict(teacher_rows=13, pilot_captures=5, role='development_render_diagnostic (permanent)'),
               protected_support=dict(status='unresolved', reason='0 verified evaluation campaigns; no accessible source records a run / session identity'))

    # ============================================================================ 4. G2
    g2, tables = g2_section(pr, recipe['exposure_history'], thr, cap, Vw, LG, Gc, GF, closure, pos, E, exp_units, paths, lstate)

    # ============================================================================ 5. status counts
    st = status_counts(pr, lstate, capab, ext, q)
    summ = dict(qualification_identity=q['identity'], accepted_extension=ext['review_sha256'], capability=capab['actual']['views'], by_basis=capab['actual']['by_basis'], label_ready_pairs=proto['label_ready_pairs'], apple_google_level_apple_end=proto['apple_google']['apple_end_level'],
                p3=p3['eligible'], verified_campaigns=inv['verified_campaigns'], g2=g2['summary'])
    return dict(tables=dict(setting_labels=SL, **tables), json=dict(capability=capab, protocol_preflight=proto, p3_inventory=p3, inventory=inv, g2_plan=g2, g2dx_entry=g2['g2dx_entry'], status_counts=st, summary=summ))


def p3_actual(OP, prot, RA, cap, closure, roles, exp_units, sset, paths, pr, led, lvl):
    """P3 under the actual scope (accepted extension), whole groups against the current history; class equality with a14 checked."""
    a21 = lambda s: s.astype(str).str.startswith('apple|2021'); fitl = set(prot['represented']['fit']) | set(prot['excluded_settings']['fit'])
    X = OP[OP.pair_id.isin(fitl) & a21(OP.context_campaign) & a21(OP.target_campaign) & (OP.qualification == 'not_checked')].copy()
    apin = dict(path=pr['accepted_extension']['path'], sha256=pr['accepted_extension']['sha256'], reviews_root=pr['accepted_extension']['reviews_root'])
    XL = RA[RA.capture.isin(set(X.context) | set(X.target))].copy(); xl, _, _ = Q3.label(XL, pr['qualification']['native'], led, lvl, extension=apin, roles=roles)
    XL = XL[['observation_id', 'capture', 'face']].merge(xl, on='observation_id'); XL['face_name'] = XL.face.astype(float).astype(int).map(FACE_NAME); rdy = XL[XL.label == 'level_qualified'].groupby('capture').face_name.apply(set).to_dict()
    X['common_faces'] = ['|'.join(sorted(rdy.get(a, set()) & rdy.get(b, set()))) for a, b in zip(X.context, X.target)]
    Gc = cap[['capture', 'provider', 'split', 'setting', 'm6_component', 'e', 'n']].copy(); U = {c_: closure.units(c_, e_, n_) for c_, e_, n_ in Gc[['capture', 'e', 'n']].itertuples(index=False)}
    held_t = set(map(str, prot['represented']['held_out_target_captures'])) | set(map(str, prot['excluded_settings']['held_out_target_captures'])); held_g = set(map(str, prot['represented']['held_out_groups'])) | set(map(str, prot['excluded_settings']['held_out_groups']))
    evp = OP[OP.pair_id.isin(set(prot['represented']['eval']) | set(prot['excluded_settings']['eval']))]
    mem = dict(quarantined=roles['quarantined'], eval_held=held_t | set(evp.context) | set(evp.target) | set(cap.capture[cap.m6_group.astype(str).isin(held_g)]), plan=set(cap.capture[cap.setting.isin(sset)]))
    cu = {k: set().union(*[U[c_] for c_ in v if c_ in U]) if v else set() for k, v in mem.items()}
    for r in pd.read_parquet(paths['provider_screen.candidates'])[['provider', 'capture_key', 'e', 'n']].itertuples(index=False):
        if pd.notna(r.e) and pd.notna(r.n): cu['plan'] |= closure.units(f'{r.provider}:{r.capture_key}', float(r.e), float(r.n))
    cu['exposed'] = exp_units
    for k in PA14.CLASSES: Gc[k] = [bool(U[c_] & cu[k]) for c_ in Gc.capture]
    G14 = pd.read_parquet(paths['prep_a14.closure_groups']); g14 = G14.set_index('capture').reindex(Gc.capture)
    for k in ('quarantined', 'eval_held', 'plan'):
        if not (g14[k].astype(bool).values == Gc[k].values).all(): raise RuntimeError(f'the recomputed {k} class differs from the accepted a14 class: refused')
    new_exp = Gc.exposed.values & ~g14.exposed.astype(bool).values
    if g14.exposed.astype(bool).values[~Gc.exposed.values].any() or not set(Gc.capture[new_exp]) <= set(G14.capture[G14.reserved_role == 't1b']): raise RuntimeError('exposure changed outside the T1b reservation since a14: refused')
    Gc['bad_role'] = ~Gc.split.isin(['train', 'val']); Gc['group'] = PA14.closure_groups(Gc.capture, Gc.m6_component, Gc[['e', 'n']].to_numpy(float), float(pr['exposure_link_radius_m']))
    if not (g14.group.values == Gc.group.values).all(): raise RuntimeError('the recomputed closure differs from the accepted a14 closure: refused')
    Gc['reserved_role'] = g14.reserved_role.fillna('').values; GF = PA14.group_flags(Gc, 'group'); gof = dict(zip(Gc.capture, Gc.group))
    X['group'] = X.context.map(gof); X['same_group'] = X.group.values == X.target.map(gof).values; X['allocatable'] = X.group.map(GF.allocatable_fit).fillna(False).astype(bool)
    for k in ('exposed', 'eval_held', 'quarantined'): X[f'group_{k}'] = X.group.map(GF[k] > 0).fillna(True).astype(bool)
    X['eligible'] = (X.common_faces != '') & X.same_group & X.allocatable
    p3 = dict(schema='a19-p3-inventory-v1', status='conditional; unexecuted; no tranche released', candidates=int(len(X)), label_ready=int((X.common_faces != '').sum()), eligible=int(X.eligible.sum()),
              label_ready_but_blocked_by={k: int(((X.common_faces != '') & X[f'group_{k}']).sum()) for k in ('exposed', 'eval_held', 'quarantined')},
              closure=dict(groups=int(len(GF)), allocatable_fit=int(GF.allocatable_fit.sum()), against_a14=dict(classes_equal_to_a14=['quarantined', 'eval_held', 'plan'], newly_exposed_captures=int(new_exp.sum()), all_in_t1b_reservation=True)))
    return X, p3, Gc, GF, p3['closure']['against_a14']


def g2_section(pr, hist, thr, cap, Vw, LG, Gc, GF, closure, pos, E, exp_units, paths, lstate):
    g = pr['g2']; tthr, te = thr['absolute_azimuth'], thr['tilt']; target, conf = int(te['min_faces']), float(g['confidence'])
    P = G2.view_provenance(LG); gv = Vw[Vw.provider == 'google'][['observation_id', 'source_capture_group', 'face_deg', 'captured_at', 'block']].merge(P[['observation_id', 'provider_id', 'provenance_ok', 'provenance_why', 'payload_size']], on='observation_id', how='left')
    gv['provenance_ok'] = gv.provenance_ok.fillna(False).astype(bool); ok = gv[gv.provenance_ok]
    pf = ok.groupby('source_capture_group').face_deg.apply(lambda s: frozenset(s)).to_dict(); pid = gv.drop_duplicates('source_capture_group').set_index('source_capture_group').provider_id.to_dict()
    K4 = pd.read_parquet(paths['p4_plan.keys']); rep = CO.load_json(paths['p4_refresh.report']); okrec = {x['capture'] for x in rep['items'] if x.get('admitted_record')}
    gg = Gc[Gc.provider == 'google'][['capture', 'split', 'group', 'reserved_role', 'e', 'n', 'quarantined']].copy(); gg['provider_id'] = gg.capture.map(pid).astype(str); gg['prov_faces'] = gg.capture.map(lambda c: pf.get(c, frozenset())); gg['prov_views'] = gg.prov_faces.map(len)
    gg['refreshed'] = gg.capture.isin(okrec); gg['block'] = [f'{int(math.floor(e / 500))}:{int(math.floor(n / 500))}' for e, n in zip(gg.e, gg.n)]
    V = pd.read_parquet(paths['m6.views'], columns=['split', 'block']); bl = V.groupby('block').split.agg(lambda s: sorted(set(s))); positive = {b for b, r in bl.items() if len(r) == 1 and r[0] in ('train', 'val')}
    gg['block_positive'] = gg.block.isin(positive)
    # ---------------------------------------------------------------- G2-D development keys and the proposed development entry
    t1b = next(e for n, e in E.items() if n.startswith('t1b_front_')); t1b_groups = set(Gc.group[Gc.reserved_role == 't1b'])
    D, Dref = G2.development_keys(gg, lambda c: closure.units(c, float(pos.at[c, 'e']), float(pos.at[c, 'n'])), set(t1b['units']), t1b_groups, positive, lambda r: r.block)
    D = D.sort_values(['group', 'capture']).reset_index(drop=True); D.insert(0, 'order', range(len(D))); D['phase'] = 'G2-D'; D['block'] = D.capture.map(gg.set_index('capture').block); D['block_positive'] = D.block.isin(positive)
    dunits = sorted(set().union(*[closure.units(c, float(pos.at[c, 'e']), float(pos.at[c, 'n'])) for c in D.capture]))
    dviews = ok[ok.source_capture_group.isin(set(D.capture))]
    entry = dict(schema=EX.SCHEMA, name=f'g2dx_dev_{CO.digest(sorted(D.capture))[:16]}', mode=XD.MODE, role=XD.ROLE, rule=XD.RULE, reuses=[t1b['name']], captures=sorted(D.capture), units=dunits, new_pixel_reads=int(len(dviews)),
                 test_identity=CO.digest(dict(kind='g2dx', captures=sorted(D.capture), views=sorted(dviews.observation_id))), closure=dict(m6=CO.M6_MANIFEST, link_radius_m=float(pr['exposure_link_radius_m'])), reanalysis_of=None,
                 statement='PROPOSED, not registered: registration needs the reviewed development-on-exposed-v1 rule and the G2-DX release')
    H = EX.History(hist['root'], hist['anchors']); H.__enter__()   # read-only rule check (no append)
    try: H.load(); reused = XD.check(H, entry)
    finally: H.__exit__()
    # ---------------------------------------------------------------- G2-V frozen order, cap, sizing
    cohort_groups = sorted(set(K4[K4.admitted & (K4.scope == 'fresh_validation_cohort')].group)); excl_groups = sorted(set(K4[~K4.admitted & (K4.scope == 'fresh_validation_cohort')].group) - set(cohort_groups))
    resv = set(Gc.group[Gc.reserved_role != '']); pool_groups = sorted(set(GF.index[GF.allocatable_validation]) - resv)
    gv_ = gg[gg.block_positive].copy()   # captures in non-positive blocks are reserved with their group but never requested and never read
    O = G2.validation_order(gv_, cohort_groups, pool_groups, g['seed'], GF['captures'].to_dict(), g['pair_min_m'], g['pair_max_m'])
    rep_ok = sum(1 for x in rep['items'] if x.get('admitted_record')); meta_low = G2.wilson_low(rep_ok, len(rep['items']))
    capg = G2.frozen_cap(O, float(g['p_floor']), meta_low, target, conf); kmax = capg['groups']
    Vmax = gv_[gv_.group.isin(set(O.group[:kmax])) & (gv_.prov_views > 0) & ~gv_.refreshed].merge(O[['group', 'rank']], on='group').sort_values(['rank', 'capture']).reset_index(drop=True)
    Vmax.insert(0, 'order', range(len(Vmax))); Vmax['phase'] = 'G2-V'; Vmax['faces'] = Vmax.prov_faces.map(lambda s: '|'.join(str(int(f)) for f in sorted(s))); Vmax = Vmax.drop(columns=['prov_faces'])
    yl = g['yield_evidence']; apple = [(f'Apple T1b archive front ({yl["t1b"][0]} / {yl["t1b"][1]})', yl['t1b'][0] / yl['t1b'][1]), ('its Wilson 95 % lower bound', G2.wilson_low(*yl['t1b'])),
             (f'Apple native T1 back + front ({yl["t1"][0]} / {yl["t1"][1]})', yl['t1'][0] / yl['t1'][1]), ('its Wilson 95 % lower bound', G2.wilson_low(*yl['t1']))]
    table = G2.sizing_table(O, [*apple, ('optimistic 0.5', 0.5), ('pessimistic 0.12', 0.12)], meta_low, target, conf)
    # ---------------------------------------------------------------- caps, cumulative accounting
    c = g['caps']; dcaps = G2.metadata_caps(len(D), c['per_attempt_bytes'], c['mean_bytes_cap'], c['retry_share'], c['deadline_s'], c['interval_s'], c['max_wait_s']); vcaps = G2.metadata_caps(len(Vmax), c['per_attempt_bytes'], c['mean_bytes_cap'], c['retry_share'], c['deadline_s'], c['interval_s'], c['max_wait_s'])
    pc = g['parity']; ptiles = int(pc['panoramas'] * pc['max_tiles_per_panorama'])
    with SB.ledger_for(CO.load_json(pr['p4_recipe']['path'])) as L:
        t = L.totals(); gt = L.totals('google'); p1 = dict(name='P1 a1 authorization (closed)', state='final', ledger=dict(path=str(L.path), **L.state()), attempts=int(t[0]), google_attempts=int(gt[0]), decoded_bytes=int(t[1]), wire_bytes=int(t[2]), active_s=round(L.active_seconds(), 3))
    if p1['ledger']['events'] != lstate['state']['events'] or p1['ledger']['head'] != lstate['state']['head']: raise RuntimeError('the closed a1 ledger moved during planning: refused')
    ph = [p1, dict(name='G2-D development metadata', state='cap', attempts=dcaps['total']['attempts'], google_attempts=dcaps['providers']['google']['attempts'], decoded_bytes=dcaps['total']['decoded_bytes'], wire_bytes=dcaps['total']['wire_bytes'], active_s=dcaps['total']['active_s']),
          dict(name='G2-P development parity tiles (image requests)', state='cap', attempts=ptiles, google_attempts=ptiles, decoded_bytes=int(pc['max_total_bytes']), wire_bytes=int(pc['max_total_bytes']), active_s=int(ptiles * (c['deadline_s'] + c['interval_s']))),
          dict(name='G2-V validation metadata (frozen maximum)', state='cap', attempts=vcaps['total']['attempts'], google_attempts=vcaps['providers']['google']['attempts'], decoded_bytes=vcaps['total']['decoded_bytes'], wire_bytes=vcaps['total']['wire_bytes'], active_s=vcaps['total']['active_s'])]
    cum = G2.cumulative(ph)
    # ---------------------------------------------------------------- parity candidates (development only)
    d4 = D[D.faces == '0|90|180|270'].copy(); d4['year'] = d4.capture.map(gv.drop_duplicates('source_capture_group').set_index('source_capture_group').captured_at.astype(str).str[:4]); d4['stratum'] = np.where(d4.year.astype(str) <= '2015', 'early', 'late')
    d4['order_key'] = [G2.order_key(g['seed'], 'g2p', c_) for c_ in d4.capture]; half = int(pc['panoramas']) // 2; par = []
    for s_ in ('early', 'late'): par.append(d4[d4.stratum == s_].sort_values('order_key').head(half))
    PCAND = pd.concat(par).sort_values(['stratum', 'order_key']).reset_index(drop=True)
    if len(PCAND) < int(pc['panoramas']): PCAND = pd.concat([PCAND, d4[~d4.capture.isin(set(PCAND.capture))].sort_values('order_key').head(int(pc['panoramas']) - len(PCAND))]).reset_index(drop=True)
    PCAND = PCAND[['capture', 'provider_id', 'group', 'year', 'stratum', 'order_key']]
    plan = dict(schema='a19-g2-plan-v1', status='PROPOSAL for review: no authorization registered, no request, no pixel; each phase is released separately',
                tranche=dict(id='G2', basis='Codex a18 review A18-P1: the initial Google cap is not a user-permission prerequisite; the handoff permits reviewed finite subsequent tranches under the standing authorization', handoff_sha256=pr['handoff_sha256'],
                             phases=['G2-D', 'G2-DX', 'G2-P', 'G2-V'], order='G2-D -> (G2-DX and G2-P, development) -> review -> G2-V metadata (prefix by the predeclared rule) -> review -> validation run'),
                old_ledger=dict(state='closed', final=p1, statement='never extended, reset or enlarged; every G2 run verifies it byte-for-byte at this state before any reservation'),
                phases=dict(
                    G2_D=dict(kind='metadata (exact-id photometa)', authorization=dict(id='predictive-acquisition-a19-g2-d-development-metadata', tranche='G2', phase='G2-D'), ledger=str(CO.WORK / 'provider_ledger/g2_d_development_metadata.jsonl'),
                              keys=dict(n=int(len(D)), digest=CO.digest(sorted(D.capture)), groups=int(D.group.nunique()), producer_views=int(len(dviews)), views_by_face={str(int(f)): int(dviews.face_deg.eq(f).sum()) for f in G2.FACES}, refused=int(len(Dref)), refusals=Dref.why.value_counts().astype(int).to_dict() if len(Dref) else {}),
                              caps=dcaps, protection='inside the T1b reservation; every dependence unit already registered by the T1b entry (checked); no fresh unit is exposed', role='development_only'),
                    G2_DX=dict(kind='local development diagnostic (pixels; no network)', views=f'every provenance-verified producer view of a G2-D capture with an admitted refreshed record (at most {len(dviews)} views)',
                               registration=dict(rule=XD.RULE, proposed_entry=entry['name'], new_units=0, reuses=reused),
                               measures=['estimator-ok rate per face (accepted vertical-vanishing TE estimator settings, unchanged) with Wilson 95 % bounds', 'the TE reading: per reading, per face median |pitch|/|roll| residual hypot and share within 3 deg',
                                         'TA: reading-free corresponding pairs (google_ta) with the accepted matcher; admitted share; residuals per TA reading'],
                               decisions=dict(te_reading='the reading with the smallest pooled median residual hypot, selected only when it beats every other reading by >= 1 deg and its own pooled median <= 1 deg; otherwise unresolved (no V run)',
                                              ta_reading='the reading with the smallest pooled median |residual|, selected only when it beats every other by >= 10 deg; it must equal the producer-derived reading, else the convention is unresolved (no V run)',
                                              yields='per-face estimator-ok counts feed the G2-V prefix rule'),
                               statement='development semantics only: its outcomes fix the predeclared readings and the size of G2-V; they never qualify a face'),
                    G2_P=dict(kind='development parity (tile images)', panoramas=PCAND.capture.tolist(), n=int(len(PCAND)), stratified_by='capture year (<= 2015 vs later)', authorization=dict(id='predictive-acquisition-a19-g2-p-development-parity', tranche='G2', phase='G2-P'),
                              tiles='the producer route (streetviewpixels tile endpoint, zoom min(3, levels - 1), the producer tile grid); the exact tile list is fixed from each panorama\'s G2-D source record (image sizes) before any request',
                              caps=dict(max_tiles_per_panorama=int(pc['max_tiles_per_panorama']), max_tile_bytes=int(pc['max_tile_bytes']), max_total_bytes=int(pc['max_total_bytes']), max_requests=ptiles, retries='none beyond the per-key cap 2'),
                              criterion=dict(geometry='per face, phase-correlation shift between the re-rendered crop (pinned producer, installed pyequilib 0.5.8 numerics) and the stored corpus crop <= 0.25 px and rotation-free',
                                             intensity='mean |difference| <= 2.0 grey levels and 99th percentile <= 12 (JPEG round trip)', identity='historical producer identity is RECOVERED for this route only if every face of every parity panorama passes; any failure: not recovered'),
                              if_not_recovered='validate a NEWLY PINNED renderer instead: fetch the tiles of every G2-V capture and re-render with the pinned producer; the historical corpus Google crops (incl. the 61 setting captures) stay unvalidated unless re-rendered the same way'),
                    G2_V=dict(kind='metadata (exact-id photometa) for fresh whole validation groups', authorization=dict(id='predictive-acquisition-a19-g2-v-validation-metadata', tranche='G2', phase='G2-V'), ledger=str(CO.WORK / 'provider_ledger/g2_v_validation_metadata.jsonl'),
                              order=dict(groups=int(len(O)), cohort_first=dict(groups=len(cohort_groups), refreshed_producer_captures=int(O[O.source == 'cohort_refreshed'].google_producer_captures.sum()), requests=0), allocatable_unreserved_groups=len(pool_groups), seed=g['seed'], digest=CO.digest(O.group.tolist()), metadata_admission=dict(evidence=f'a17 P4: {rep_ok} / {len(rep["items"])} admitted', wilson_low=round(meta_low, 4))),
                              excluded=dict(cohort_captures_not_refreshed=int((~K4.admitted & (K4.scope == 'fresh_validation_cohort')).sum()), their_groups=len(excl_groups), statement='the 55 excluded cohort captures stay excluded (not requested, not used)'),
                              frozen_cap=capg, keys_max=dict(n=int(len(Vmax)), digest=CO.digest(Vmax.capture.tolist())), caps_at_max=vcaps,
                              prefix_rule=dict(function='g2_plan.v_prefix', inputs='per-face (estimator-ok, read) counts of G2-DX only', rule='Wilson 95 % lower bound p_low per face; needed n = smallest n with P(Bin(n, p_low) >= 100) >= 0.95; prefix = smallest whole-group prefix of the frozen order reaching it on every face reachable within the cap',
                                               statement='fixed BEFORE any validation pixel or validation metadata: never depends on validation outcomes; the prefix can only shrink the frozen maximum'),
                              sizing=table, protection='whole groups (all providers reserved; only Google producer captures in positive blocks requested and read), unexposed, allocatable for validation, against the current history')),
                cumulative=cum, unchanged_criteria=dict(ta=tthr, te=te),
                assessments=dict(historical_producer=dict(source=dict(path=pr['files_producer']['path'], working_sha256=pr['files_producer']['working_sha256']), equilib='installed pyequilib 0.5.8: all 40 numeric files match its install RECORD and none changed after 2026-03-11 (the run was 2026-09-30); equilib/__init__.py is a local re-export shim (no numerics)',
                                                         unrecorded=['the interpreter / environment that ran the 2026-09-30 Google producer', 'the tile pixels at production time (only crops were stored)'], route='G2-P tests the identity functionally; it is not claimed from file dates'),
                                 newly_pinned_producer=dict(when='only if G2-P does not recover the historical identity', cost=dict(tiles_per_panorama='about 28-32 at zoom 3', bytes_per_panorama='about 1-2 MB (unmeasured)', panoramas='every G2-V capture of the chosen prefix (+ the 61 setting captures if the experiment is to use validated Google crops)'),
                                                            consequence='the validated domain becomes the newly rendered crops, not the historical corpus crops')),
                inaccessible_source_fields=['run / session (campaign) identities: no accessible provider record carries them (verified campaigns stay 0)', 'the production environment of the 2026-09-30 Google run (functional parity is the substitute)',
                                            'the native-corpus Google producer code state (its July run predates the code history; that scope stays excluded)', 'a documented meaning of the Google pitch / roll fields (empirical development reading only)'],
                internal_planning_work=['G2 phase recipes and their review', 'the G2-DX executor (estimator / matcher on Google crops) and the G2-P tile fetcher + parity comparator: to build and certify before their release', 'registration of each phase authorization at its release'],
                summary=dict(d_keys=int(len(D)), d_views=int(len(dviews)), v_order_groups=int(len(O)), v_cap_groups=kmax, v_keys_max=int(len(Vmax)), parity_panoramas=int(len(PCAND)), p1=dict(attempts=p1['attempts'], google=p1['google_attempts'])),
                g2dx_entry=entry)
    return plan, dict(g2d_keys=D, g2d_refusals=Dref if len(Dref) else pd.DataFrame(columns=['capture', 'why']), g2v_order=O, g2v_keys_max=Vmax, parity_candidates=PCAND)


def status_counts(pr, lstate, capab, ext, q):
    return dict(schema='a19-status-counts-v1', provider_requests=dict(a1_authorization_total=lstate['total_attempts'], google=lstate['google_attempts'], google_cap=lstate['google_cap'], state='closed (final)'),
                camera_scope=[dict(domain='native 2021 Apple rig, own native sidecar, crop v2 / fov_capped, T1 capture days', faces=['back', 'front'], basis='a12 T1 (d3 anchor rule)', identity=q['identity']),
                              dict(domain='archive_metadata_json / acquisition_20260930 / crop v2 / width 518 / FOV 38.95, 66.50 / 2021-08-28, 08-30, 09-02, 09-03, 09-04', faces=['front'], basis='a17 T1b, accepted by review (reviews/a18)', artifact_sha256=ext['review_sha256'])],
                google_faces_qualified=0, setting_level_views=capab['actual']['views'], verified_campaigns=0)
