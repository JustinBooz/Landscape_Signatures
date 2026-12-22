"""Stages `pano_preflight2` / `pano_tranche2` (a37; Codex a36 review): the same reviewed 185-pair / 175-setting panorama-first tranche as the a36
`pano_tranche` (unchanged, receipt-bound), now aligned with pano-align-v2. Only the NO-PIXEL preflight is executed in a37; a run needs its review.

Changes against pano_tranche (everything else is reused from it unchanged: scope rule, protocol rows, view table, items, holds, entry rule,
attempt log, usage meter, teacher depth store, rings):
  * A36-P1: pano_align_v2 restricts every inlier set to valid triangulation in both cameras after decomposition; the alignment rows persist the
    cheirality evidence (epipolar inliers before cheirality, valid inliers, rejected rays by reason, refits);
  * A36-P2: derived view pairs are depth-checked against the FIXED pooled pose (pooled-pose-depth-v1, teacher depth of the pooled teacher-row views,
    one common relative depth unit, one fitted translation length, unchanged 0.5 / 0.15 / 15 numbers); the frozen per-crop refit
    (correspondence._depth_check) is recorded beside it as `legacy_depth_status` only and never decides a state;
  * resources: the CPU / wall / storage caps are checked after EVERY alignment chunk (the chunk is persisted first, so a stop is resumable), not
    only after all pairs; the per-attempt wall deadline and the attempt cap stay;
  * authentication additionally checks the pooled-pose depth numbers against the frozen r4 rules.
All alignment outputs stay registration_derived; predictor query qualification stays separate."""
import copy, json, math, os, signal, time
from pathlib import Path
import numpy as np, pandas as pd
from encounter_data import camera as CM, effective as EF
from . import common as CO, native_te as NT, exposure as EX, exposure_principal as EP, dev_allocation_v2 as DA, principal_route_v2 as PR2, pano_layouts as PL, pano_tranche as PT1, pano_align_v2 as PA2

CODE = dict(PT1.CODE); CODE.update({f'acquisition/{n}': CO.HERE / n for n in ('pano_align_v2.py', 'pano_tranche_v2.py')})
PACKAGES = PT1.PACKAGES
PRE_OUTPUTS = dict(PT1.PRE_OUTPUTS)
RUN_OUTPUTS = dict(PT1.RUN_OUTPUTS)
S_PRE = CO.Stage('pano_preflight2', PRE_OUTPUTS, CODE, PACKAGES)
S_RUN = CO.Stage('pano_tranche2', RUN_OUTPUTS, CODE, PACKAGES)
EXECUTION_FIELDS = PT1.EXECUTION_FIELDS
CHUNKS = PT1.CHUNKS
Refused, CapReached = PT1.Refused, PT1.CapReached
recipe_core, _pin, select_scope, protocol_rows, view_table, items_of, Usage, attempts, log_attempt, FNS, rings_of, depth_store, inputs_of = (PT1.recipe_core, PT1._pin, PT1.select_scope, PT1.protocol_rows, PT1.view_table, PT1.items_of, PT1.Usage,
                                                                                                                                         PT1.attempts, PT1.log_attempt, PT1.FNS, PT1.rings_of, PT1.depth_store, PT1.inputs_of)
DEPTH_RULES = (('depth_valid', 'depth_valid'), ('max_median_rel_depth_err', 'max_median_rel_depth_err'), ('min_depth_points', 'min_depth_points'), ('depth_grid', 'grid'), ('depth_crop', 'crop'))
VP_COLUMNS = ['unordered', 'view_a', 'view_b', 'key_a', 'key_b', 'inliers', 'cells_a', 'cells_b', 'extent_a_px', 'extent_b_px', 'predicted_overlap_rotation', 'label', 'depth_version', 'depth_points', 'pose_inconsistent_points',
              'median_rel_err', 'median_forward_rel_err', 'scale', 'depth_reason', 'legacy_depth_status', 'legacy_note', 'state']


def params_digest(g): return CO.digest(dict(params=g['params']['align'], seed=g['params']['seed'], layouts=g['layouts_expected'], version=PA2.VERSION, depth=PA2.POOLED_DEPTH))


# ------------------------------------------------------------------------------------------------------------------------ inputs
def authenticate(recipe):
    """PT1.authenticate's checks (records, pins, reviewer snapshot, bundle, renderer, d3 rules, m4 template) for the v2 parameters."""
    g = recipe['pano']; al = g['params']['align']
    if al != PA2.PARAMS: raise Refused('the recipe alignment parameters differ from the code (pano-align-v2): refused')
    shared = {k: al[k] for k in PT1.PA.PARAMS}; r1 = copy.deepcopy(recipe); r1['pano']['params']['align'] = shared   # the v1 keys go through the frozen v1 checks unchanged
    paths, ident, rules = PT1.authenticate(r1)
    for k, rk in DEPTH_RULES:
        if abs(float(al[k]) - float(rules['CR'].RULES[rk])) > 1e-9: raise Refused(f'pooled-pose depth parameter {k} {al[k]} differs from the frozen r4 rule {rk} {rules["CR"].RULES[rk]}: refused (no threshold change)')
    return paths, ident, rules


def measure_alignment(seed=0, n=3):
    """Cost basis of one pooled v2 alignment (cheirality refits and the pooled-pose depth check included) on a synthetic full-ring pair."""
    rng = np.random.default_rng(seed); X = np.c_[rng.uniform(-40, 40, 9000), rng.choice([-8, 8], 9000), rng.uniform(-10, 2.5, 9000)]; D = rng.uniform(0, 100, (9000, 128)).astype(np.float32); out = []
    def ring_at(c, az0, tag):
        vs, dep = [], {}
        for i, a in enumerate((0.0, 180.0, -90.0, 90.0)):
            f = PA2.focal(90.0); cam = (X - c) @ PA2.rz(az0) @ PA2.rz(a); xy, ok = PA2.project(cam, f); idx = np.flatnonzero(ok)[:1000]
            vs.append(dict(key=f'{tag}{i}', view=i, azimuth_deg=a, fov_deg=90.0, layout_state='renderer_defined', kp=xy[idx] + rng.normal(0, 0.3, (len(idx), 2)), desc=D[idx] + rng.normal(0, 1, (len(idx), 128)).astype(np.float32)))
            dep[f'{tag}{i}'] = (np.full((33, 33), 10.0, np.float32), np.ones((33, 33), np.float32))   # cost only: the values do not matter
        return vs, dep
    (va, da), (vb, db) = ring_at(np.zeros(3), 0.0, 'a'), ring_at(np.array([1.0, 2.0, 0.0]), 70.0, 'b'); A, B = PA2.ring(va), PA2.ring(vb); keys = {('a', v['view']): v['key'] for v in va} | {('b', v['view']): v['key'] for v in vb}
    for _ in range(n): t0 = time.process_time(); rec, _ = PA2.align(A, B, PA2.PARAMS, FNS, seed, keys, depth={**da, **db}); out.append(time.process_time() - t0)
    return dict(cpu_seconds_per_pair=float(np.median(out)), outcome=rec['outcome'], trials=n, version=PA2.VERSION)


# ------------------------------------------------------------------------------------------------------------------------ context
def context(recipe, workers=None, check=True):
    g = recipe['pano']; paths, ident, rules = authenticate(recipe); par = g['params']
    import pyarrow.dataset as ds
    RP = pd.read_parquet(paths['prep_a34.route_pairs']); led = _pin(g['images_ledger'], 'images ledger')
    L = ds.dataset(str(led)).to_table(columns=['observation_id', 'provider', 'provider_view', 'source_capture_group', 'generation', 'stored_width', 'stored_height', 'stored_hfov_deg', 'metadata_json', 'payload_archive', 'payload_offset', 'payload_size', 'pixel_sha256', 'jpeg_sha256']).to_pandas()
    nv = L.groupby('source_capture_group').size().to_dict(); pv = L.groupby('source_capture_group').provider.first().to_dict()
    P = select_scope(RP, nv, pv, par['selection']); pinned = pd.read_parquet(paths['scope_parquet'])
    if list(P.unordered) != list(pinned.unordered) or list(P.selection_key) != list(pinned.selection_key) or list(P.setting) != list(pinned.setting): raise Refused('the pilot scope re-derived from the accepted routing differs from the reviewed snapshot: refused')
    prot = CO.load_json(paths['m6.protocols']); forbidden = CO.load_json(paths['forbidden_sets']); R = protocol_rows(P, RP, prot, forbidden)
    caps = sorted(set(P.context) | set(P.target)); V6 = pd.read_parquet(paths['m6.views'], columns=['observation_id', 'bundle_row', 'heading_source', 'source_capture_group'])
    Rv = pd.read_parquet(paths['m6.record_evidence'], columns=['observation_id', 'pitch_rad', 'roll_rad', 'resolve'], filters=[('provider', '==', 'apple')])
    lay = PL.derive()
    if not lay['ok'] or {k: round(v['azimuth_deg'], 6) for k, v in lay['google'].items()} != g['layouts_expected']['google']: raise Refused('the renderer-derived layouts differ from the pinned expectation: refused')
    bobs = np.load(g['bundle']['index']['path'], allow_pickle=False)['observation_id']; V = view_table(caps, L, V6, Rv, lay, bobs, int(par['r4_offset']), int(par['crop_px']))
    V = V.merge(V6[['observation_id', 'heading_source']].rename(columns=dict(heading_source='recorded_query_source')), on='observation_id', how='left')
    if len(V) != int((L.source_capture_group.isin(caps)).sum()): raise Refused('the view table does not cover every stored view of the scope: refused')
    teacher_plan = V[~V.teacher_row][['observation_id', 'capture', 'provider', 'provider_view', 'payload_archive', 'payload_offset', 'payload_size', 'pixel_sha256']]   # isolated: listed, never extracted here
    items = items_of(V, led.parent)
    C = pd.read_parquet(paths['m6.captures'], columns=['capture', 'e', 'n', 'm6_component'])
    clo = EX.Closure(C.capture, C.m6_component, C.e, C.n, float(par['link_radius_m']), CO.M6_MANIFEST[:12]); U = {c: clo.units(c, float(e), float(n)) for c, e, n in zip(C.capture, C.e, C.n)}
    G14 = pd.read_parquet(paths['prep_a14.closure_groups']); Ov = pd.read_parquet(paths['prep_a19.g2v_order']); held = set(Ov.group.astype(str).iloc[:int(par['g2v_held_cap']) + int(par['g2v_buffer'])])
    holdout = set(G14.capture[G14.group.astype(str).isin(held)].astype(str)); reservation = set(G14.capture[G14.reserved_role.isin(PR2.PROTECTION_RESERVATIONS)].astype(str))
    st, astate, ents = DA.peek(g['allocation_register'])
    if st != 'present' or astate != g['allocation_register']['expected']: raise Refused(f'the role allocation register is {st} at {astate}, not at its pin: refused')
    protected = set().union(*[U[c] for c in holdout if c in U]) | set().union(*[U[c] for c in reservation if c in U]) | set().union(*[set(e['units']) for e in ents])
    units = sorted(set().union(*[U[c] for c in caps])); overlap = sorted(set(units) & protected)
    holds = dict(captures=len(caps), units=len(units), units_digest=CO.digest(units), protected=dict(count=len(protected), digest=EX.entry_digest(sorted(protected)), sources=dict(holdout_groups=len(held), holdout_captures=len(holdout), reservation_captures=len(reservation), allocations=[e['name'] for e in ents], link_radius_m=float(par['link_radius_m']))),
                 protected_overlap=len(overlap), captures_sharing_units_outside_scope=int(sum(1 for c, u in U.items() if c not in set(caps) and u & set(units))), rule='whole-component camera hold: the read captures\' closure units (m6 components + link radius) may not meet any protected unit; the run registers exactly these units before its first pixel')
    if overlap: raise Refused(f'{len(overlap)} closure units of the scope are protected: refused')
    binding = CM.feature_binding()
    if binding['sha256'] != g['feature_binding_sha256']: raise Refused('the feature binding (producer code and runtime) differs from the frozen one: refused')
    got = dict(pairs=int(len(P)), settings=int(P.setting.nunique()), captures=len(caps), views=int(len(V)), pooled_views=int(V.pooled.sum()), items=len(items), scope_digest=CO.digest(P.unordered.tolist()), roles_digest=CO.digest(R.astype(str).to_dict(orient='records')),
               views_with_teacher_row=int(V.teacher_row.sum()), views_without_teacher_row=int((~V.teacher_row).sum()), views_digest=CO.digest(V.astype(str).to_dict(orient='records')), items_digest=CO.digest([CM.item_identity(it) for it in items]), units_digest=holds['units_digest'], protected_digest=holds['protected']['digest'], params_digest=params_digest(g))
    x = g.get('expected') or {}
    if check and (not x or any(got[k] != x.get(k) for k in got)): raise Refused(f'the pano tranche inputs differ from the reviewed recipe ({ {k: got[k] == x.get(k) for k in got} }): refused')
    return dict(recipe=recipe, g=g, paths=paths, ident=ident, rules=rules, P=P, R=R, V=V, teacher_plan=teacher_plan, items=items, U=U, units=units, protected=protected, holds=holds, layouts=lay, binding=binding, summary=got, caps=caps, ledger_root=led.parent,
                allocation_state=astate, history=recipe['exposure_history'], workers=int(workers or par['workers']), chunk=int(par['chunk_pairs']), lock_timeout_s=float(par['lock_timeout_s']), producer=CM.produce_features, inventory_src=CO.load_json(paths['inventory']))


def entry_of(ctx, recipe):
    core = CO.digest(recipe_core(recipe)); tid = CO.digest(dict(kind='pano_tranche2', scope=ctx['summary']['scope_digest'], views=ctx['summary']['views_digest'], items=ctx['summary']['items_digest'], recipe_core=core, code=CO.code_hashes(CODE)))
    return dict(schema=EX.SCHEMA, name=f'pano_tranche2_{tid[:16]}', test_identity=tid, mode=EP.MODE, role=EP.ROLE, rule=EP.RULE, captures=sorted(ctx['caps']), units=list(ctx['units']), new_pixel_reads=len(ctx['items']), reanalysis_of=None, recipe_sha256=core, source_identity=CO.digest(CO.code_hashes(CODE)),
                closure=dict(m6=CO.M6_MANIFEST, link_radius_m=float(ctx['g']['params']['link_radius_m'])), protected_units=dict(digest=ctx['holds']['protected']['digest'], count=ctx['holds']['protected']['count'], sources=ctx['holds']['protected']['sources']),
                method_development=dict(params_digest=ctx['summary']['params_digest'], pairs_digest=ctx['summary']['scope_digest'], eval_role_pairs=int(ctx['P'].roles.str.contains('eval').sum()), statement='every pilot pair, eval-role pairs included, is method-development exposed once its outputs are read; a later parameter change marks them tuned-on'))


def plan(ctx):
    g = ctx['g']; r = g['resources']; caps = r['caps']; m = ctx.get('measured') or measure_alignment(); n_items = len(ctx['items']); n_pairs = len(ctx['P'])
    prod = n_items * float(r['cost_basis']['production_cpu_s_per_crop']); align = n_pairs * m['cpu_seconds_per_pair'] * float(r['cost_basis']['alignment_safety_factor']); cpu = prod + align; wall = prod / max(1, ctx['workers']) + align
    storage = int(n_items * int(r['cost_basis']['feature_bytes_per_crop']) + n_pairs * int(r['cost_basis']['output_bytes_per_pair']))
    cover = dict(cpu=caps['cpu_seconds'] >= cpu, wall=caps['wall_seconds'] >= wall, storage=caps['storage_bytes'] >= storage, attempts=int(caps['max_attempts']) >= 1)
    return dict(forecast=dict(cpu_seconds=round(cpu, 1), wall_seconds=round(wall, 1), storage_bytes=storage, production_cpu_s=round(prod, 1), alignment_cpu_s=round(align, 1)), measured=dict(alignment=m, production_basis=r['cost_basis']), caps=caps, caps_cover_forecast=cover,
                total_bound=dict(cpu_seconds=caps['cpu_seconds'] * caps['max_attempts'], wall_seconds=caps['wall_seconds'] * caps['max_attempts'], storage_bytes=caps['storage_bytes']),
                gate=dict(command=f'CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 SETTLE_S=20 scripts/one_off/_gated_run.sh {int(r["ram_gate_gib"])} pano-tranche2 <baukultur_vpr python> scripts/acquisition/run_acquisition.py --recipe <execution recipe> --out <BULK>/<dir> pano_tranche_v2', ram_gate_gib=int(r['ram_gate_gib']), workers=ctx['workers'], gpu=0, network=0),
                cap_checks='after production and after EVERY alignment chunk (the chunk is persisted first); a per-attempt wall deadline (SIGALRM); at most max_attempts attempts (persistent log)',
                statement='forecasts, never thresholds; a stopped attempt resumes from its bound feature shards and alignment chunks')


def inventory(ctx): return dict(PT1.inventory(ctx), schema='a37-inventory-corrections-v1')   # the a36 corrections, unchanged


# ------------------------------------------------------------------------------------------------------------------------ preflight
def preflight(ctx, sd, rsha, inputs, log=print):
    rec = S_PRE.complete(sd, rsha, inputs, log)
    if rec is not None: return rec
    H = EX.History(ctx['history']['root'], ctx['history']['anchors']); H.__enter__()
    try:
        H.load()
        if H.state() != ctx['history']['expected']: raise EX.HistoryRefused('exposure history is not at its pinned state: refused (re-plan)')
        entry = entry_of(ctx, ctx['recipe']); EP.check(entry, ctx['protected'])
        if any(e.get('test_identity') == entry['test_identity'] for e in H.entries()): raise Refused('the pano tranche entry is already registered: refused (registration belongs to the reviewed release)')
        exposed = len(set(entry['units']) & set().union(*[set(e['units']) for e in H.entries()])); hstate = H.state()
    finally: H.__exit__()
    pl = plan(ctx); V, P, R = ctx['V'], ctx['P'], ctx['R']; ok = bool(all(pl['caps_cover_forecast'].values()) and ctx['holds']['protected_overlap'] == 0)
    pre = dict(schema='a37-pano-preflight-v1', status='preflight: no pixel read, no image decode, no request, nothing registered', **ctx['summary'],
               strata={f'{a}|{b}': int(v) for (a, b), v in P.groupby(['providers', 'stratum_role']).size().items()}, protocol_rows={f'{p}.{r}': int(v) for (p, r), v in R.groupby(['protocol', 'role']).size().items()},
               views_by_layout={f'{p}|{s}': int(v) for (p, s), v in V.groupby(['provider', 'layout_state']).size().items()}, captures_with_pooled_views=dict(both_sides=int(sum(1 for r in P.itertuples(index=False) if V[V.capture == r.context].pooled.sum() >= 2 and V[V.capture == r.target].pooled.sum() >= 2)), pairs=int(len(P))),
               holds=ctx['holds'], entry=dict(name=entry['name'], test_identity=entry['test_identity'], captures=len(entry['captures']), units=len(entry['units']), new_pixel_reads=entry['new_pixel_reads'], previously_exposed_units=exposed, method_development=entry['method_development']), history=hstate,
               plan=dict(forecast=pl['forecast'], caps=pl['caps'], total_bound=pl['total_bound'], caps_cover_forecast=pl['caps_cover_forecast'], cap_checks=pl['cap_checks']), feature_binding=ctx['binding']['sha256'], layouts_ok=ctx['layouts']['ok'], passed=ok,
               geometry=dict(alignment=PA2.VERSION, cheirality='inliers = epipolar inliers with valid triangulation in both cameras (finite, positive, non-parallel); rejected rays persisted by reason', depth=PA2.POOLED_DEPTH, depth_scale='one common relative teacher-depth unit for both views, one fitted translation length per view pair, no metric claim',
                             legacy_depth='correspondence._depth_check (per-crop refit) recorded as legacy_depth_status only; it never decides a state'),
               labels=dict(alignment=PA2.LABEL, predictor_query='separate: recorded camera query only, qualified only where the camera lane qualifies it'), statement='no camera qualification, cohort readiness or experiment authorization')
    sd.mkdir(parents=True, exist_ok=True)
    CO.save_parquet(P, sd / PRE_OUTPUTS['scope']); CO.save_parquet(R, sd / PRE_OUTPUTS['roles']); CO.save_parquet(V, sd / PRE_OUTPUTS['views']); CO.save_json(sd / PRE_OUTPUTS['layouts'], ctx['layouts']); CO.save_json(sd / PRE_OUTPUTS['holds'], ctx['holds'])
    pl['teacher_plan'] = dict(views=int(len(ctx['teacher_plan'])), captures=int(ctx['teacher_plan'].capture.nunique()), digest=CO.digest(ctx['teacher_plan'].astype(str).to_dict(orient='records')), state='isolated: these stored crops have no teacher row (not in the m6 consumer or the r4 bundle); they are aligned (SIFT only) but their view pairs end depth_unavailable; any extraction needs its own reviewed exact teacher plan',
                              by_provider=ctx['teacher_plan'].provider.value_counts().astype(int).to_dict())
    CO.save_json(sd / PRE_OUTPUTS['entry'], entry); CO.save_json(sd / PRE_OUTPUTS['plan'], pl); CO.save_json(sd / PRE_OUTPUTS['inventory'], inventory(ctx)); CO.save_json(sd / PRE_OUTPUTS['preflight'], pre)
    if not ok: raise Refused(f'preflight did not pass (caps {pl["caps_cover_forecast"]}, protected overlap {ctx["holds"]["protected_overlap"]}): refused')
    return S_PRE.write(sd, rsha, inputs, dict(preflight=dict(pairs=pre['pairs'], views=pre['views'], passed=ok)), log)


# ------------------------------------------------------------------------------------------------------------------------ run
def gate(recipe, base, inputs, entry):
    g = recipe['pano']
    if g.get('stage') != 'run' or g.get('pixels_released') is not True: raise Refused('pano tranche pixels are not released (pano.stage run + pixels_released true required): refused before any registration')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '': raise Refused('the pano tranche runs CPU-only: CUDA_VISIBLE_DEVICES must be empty: refused')
    rb = g['reviewed_base']
    if recipe_core(base) != recipe_core(recipe) or base['pano'].get('stage') != 'preflight' or base['pano'].get('pixels_released') is not False: raise Refused('the execution recipe differs from the reviewed preflight-only base beyond the release fields: refused')
    p = _pin(g.get('preflight_record') or {}, 'reviewed preflight record'); r = CO.load_json(p); rc = r.get('receipt') or {}
    if rc.get('stage') != S_PRE.name or rc.get('code') != CO.code_hashes(CODE) or rc.get('recipe_sha256') != rb['sha256'] or r.get('recipe_sha256') != rb['sha256']: raise Refused('the preflight record was made by other code / under another recipe: refused')
    outs = rc.get('outputs') or {}
    if set(outs) != set(PRE_OUTPUTS) or any(outs[k].get('path') != v for k, v in PRE_OUTPUTS.items()): raise Refused('the preflight receipt does not name exactly the registered outputs: refused')
    for k, e in outs.items():
        f = p.parent / e['path']
        if not f.is_file() or f.stat().st_size != e.get('bytes') or CO.sha(f) != e.get('sha256'): raise Refused(f'preflight output {k} is missing or differs from its receipt: refused')
    if rc.get('inputs') != inputs: raise Refused('the preflight was made from other inputs: refused')
    pre = CO.load_json(p.parent / outs['preflight']['path']); pe = CO.load_json(p.parent / outs['entry']['path'])
    if not pre.get('passed') or pe != entry: raise Refused('the preflight did not pass or names another entry: refused')
    return dict(reviewed_base=rb, preflight_record=g['preflight_record'])


def chunk_binding(ctx, fm_digest): return CO.digest(dict(features=fm_digest, params=ctx['summary']['params_digest'], scope=ctx['summary']['scope_digest'], code=CO.code_hashes(CODE)))


def _jsonable(v): return json.dumps(v) if isinstance(v, (list, dict)) else (None if isinstance(v, float) and not math.isfinite(v) else v)


def alignment_row(r, rec):
    ch = rec.get('cheirality') or {}
    return dict(unordered=r.unordered, context=r.context, target=r.target, setting=int(r.setting), providers=r.providers, stratum_role=r.stratum_role, roles=r.roles, outcome=rec['outcome'], reason=rec.get('reason', ''), ratio_matches=rec.get('ratio_matches', 0), effective=rec.get('effective', 0),
                epipolar_inliers=int(ch.get('epipolar_inliers', rec.get('essential_inliers', 0)) or 0), valid_inliers=int(rec.get('valid_inliers', 0) or 0), cheirality_rejected=int(ch.get('rejected', 0) or 0), cheirality_rejected_by_reason=json.dumps(ch.get('rejected_by_reason', {})), cheirality_refits=int(ch.get('refits', 0) or 0),
                rotation_inliers=rec.get('rotation_inliers', 0), inliers=int(rec.get('inliers', 0) or 0), rotation_dominated=bool(rec.get('rotation_dominated', False)), rotation=json.dumps(rec.get('rotation')), translation_direction=json.dumps(rec.get('translation_direction')),
                rotation_angle_deg=rec.get('rotation_angle_deg'), single_crop_support=bool(rec.get('single_crop_support', False)), support=json.dumps(dict(a=rec.get('support_a'), b=rec.get('support_b'))), layout=json.dumps(rec.get('layout')), corresponding_view_pairs=int(rec.get('corresponding_view_pairs', 0)),
                metric_scale=rec.get('metric_scale'), version=PA2.VERSION, label=PA2.LABEL)


def align_chunks(ctx, rings, sd, fm_digest, depth, legacy, between, log):
    """Chunked, bound, resumable alignment; `between(name)` (the cap check) runs after every chunk is persisted."""
    cd = Path(sd) / CHUNKS; cd.mkdir(parents=True, exist_ok=True); P = ctx['P']; seed = int(ctx['g']['params']['seed']); bind = chunk_binding(ctx, fm_digest); A_all, VP_all, LC = [], [], {}
    for i in range(0, len(P), ctx['chunk']):
        sub = P.iloc[i:i + ctx['chunk']]; name = f'chunk_{i // ctx["chunk"]:03d}'; jp, ap, vp = cd / f'{name}.json', cd / f'{name}_alignments.parquet', cd / f'{name}_view_pairs.parquet'
        if jp.exists():
            j = CO.load_json(jp)
            if j.get('binding') != bind or j.get('pairs') != sub.unordered.tolist() or CO.sha(ap) != j.get('alignments') or CO.sha(vp) != j.get('view_pairs'): raise Refused(f'alignment chunk {name} is not bound to these features / parameters / pairs: refused (delete it to recompute)')
            A_all.append(pd.read_parquet(ap)); VP_all.append(pd.read_parquet(vp)); LC.update(j.get('layout_checks', {})); continue
        arows, vrows, lc = [], [], {}
        for r in sub.itertuples(index=False):
            (va, xa), (vb, xb) = rings[r.context], rings[r.target]; A, B = PA2.ring(va), PA2.ring(vb); keys = {('a', v['view']): v['key'] for v in va} | {('b', v['view']): v['key'] for v in vb}
            rec, pairs = PA2.align(A, B, PA2.PARAMS, FNS, seed, keys, depth=depth, legacy_depth_check=legacy); lc[r.unordered] = PA2.layout_check(rec, A, B, dict(a=xa, b=xb), PA2.PARAMS, FNS)
            arows.append(alignment_row(r, rec))
            for p in pairs: vrows.append(dict(unordered=r.unordered, **{k: _jsonable(p.get(k)) for k in VP_COLUMNS[1:]}))
        Aa = pd.DataFrame(arows); Vv = pd.DataFrame(vrows, columns=VP_COLUMNS)
        CO.save_parquet(Aa, ap); CO.save_parquet(Vv, vp); CO.save_json(jp, dict(binding=bind, pairs=sub.unordered.tolist(), alignments=CO.sha(ap), view_pairs=CO.sha(vp), layout_checks=lc, written=CO.now()))
        A_all.append(Aa); VP_all.append(Vv); LC.update(lc); log(f'pano tranche2: {min(i + ctx["chunk"], len(P))}/{len(P)} pairs aligned'); between(name)
    return pd.concat(A_all, ignore_index=True), pd.concat(VP_all, ignore_index=True), LC


def legacy_check(ctx, depth):
    """The frozen per-crop refit with its own cameras and the same teacher depth: recorded as legacy only."""
    from encounter_data import qualify as QF
    CR = QF.corr(); CR._G['cam'] = {r.observation_id: (PA2.focal(r.fov_deg), PA2.C0, PA2.C0) for r in ctx['V'].itertuples(index=False)}; CR._G['depth'] = depth; return CR._depth_check


def execute(ctx, sd, rsha, inputs, entry, log=print):
    g = ctx['g']; caps = g['resources']['caps']
    H = NT.open_history_bounded(ctx['history'], ctx['lock_timeout_s'])
    try:
        NT.history_extension(H, ctx['history']['expected'], entry['test_identity'])
        rec = S_RUN.complete(sd, rsha, inputs, log)
        if rec is not None:
            EP.exact_registration(H, entry); fm = CO.load_json(sd / RUN_OUTPUTS['features_manifest'])
            for name, e in fm['shards'].items():
                f = Path(fm['features_dir']) / name
                if not f.is_file() or CO.sha(f) != e['npz'] or CO.sha(CM.sidecar_path(f)) != e['sidecar']: raise Refused(f'feature shard {name} is missing or differs from the completed manifest: refused')
            return rec
        sd.mkdir(parents=True, exist_ok=True); n = len([a for a in attempts(sd) if a['event'] == 'start'])
        if n >= int(caps['max_attempts']): raise CapReached(f'{n} attempts already made (cap {caps["max_attempts"]}): refused (a new attempt needs review)')
        log_attempt(sd, dict(event='start', attempt=n + 1, at=CO.now(), test_identity=entry['test_identity'])); u = Usage(sd); checks = []
        def deadline(*a): raise CapReached(f'wall deadline of {caps["wall_seconds"]} s reached: stopped (resumable)')
        def between(name): checks.append(dict(after=name, **u.check(caps, f'alignment {name}')))
        old = signal.signal(signal.SIGALRM, deadline); signal.alarm(int(math.ceil(caps['wall_seconds']))); status = 'failed'
        try:
            e, how = EP.register(H, entry, ctx['protected'])   # BEFORE the first pixel
            CO.save_json(sd / RUN_OUTPUTS['test_identity'], dict(test_identity=entry['test_identity'], code=CO.code_hashes(CODE), feature_binding=ctx['binding']['sha256'], params_digest=ctx['summary']['params_digest'], scope_digest=ctx['summary']['scope_digest']))
            CO.save_json(sd / RUN_OUTPUTS['exposure'], dict(e, history=dict(root=str(H.root), state=H.state()), registration=how)); log(f'principal-qualification entry {how}: {e["name"]} ({len(e["units"])} units)')
            fdir = sd / 'features'; _, prod = ctx['producer'](ctx['items'], fdir, ctx['workers'], log); u1 = u.check(caps, 'production')
            ids = {it['key']: CM.item_identity(it) for it in ctx['items']}; F = CM.Features(fdir, set(ids), identities=ids, binding=ctx['binding'])
            miss = sorted(set(ids) - set(F.F))
            if miss: raise Refused(f'{len(miss)} produced views have no feature record: refused (missing features)')
            verified = {k for k in ids if F[k][3]}; refused = sorted(set(ids) - verified); shards = {f.name: dict(npz=CO.sha(f), sidecar=CO.sha(CM.sidecar_path(f))) for f in sorted(fdir.glob('features_*.npz'))}
            fm = dict(schema='a37-pano-features-v1', features_dir=str(fdir), binding=ctx['binding'], shards=shards, produced=prod['produced'], reused=prod['reused'], views=len(ids), verified=len(verified), refused=refused); CO.save_json(sd / RUN_OUTPUTS['features_manifest'], fm)
            depth = ctx['depth'] if 'depth' in ctx else depth_store(ctx)   # pooled teacher-row views only; any other view -> depth_unavailable
            legacy = ctx['legacy_depth_check'] if 'legacy_depth_check' in ctx else legacy_check(ctx, depth)
            Aall, VP, LC = align_chunks(ctx, rings_of(ctx, F, verified), sd, CO.digest(shards), depth, legacy, between, log)
            res = results(ctx, Aall, VP, LC, len(verified), refused, dict(production=u1, alignment_chunks=checks), n + 1)
            CO.save_parquet(Aall, sd / RUN_OUTPUTS['alignments']); CO.save_parquet(VP, sd / RUN_OUTPUTS['view_pairs']); CO.save_json(sd / RUN_OUTPUTS['layout_checks'], LC); CO.save_json(sd / RUN_OUTPUTS['results'], res)
            CO.save_json(sd / RUN_OUTPUTS['method_development'], dict(params_digest=ctx['summary']['params_digest'], pairs=ctx['P'].unordered.tolist(), eval_role_pairs=entry['method_development']['eval_role_pairs'], state='method-development exposed: outputs read; any later parameter change marks these pairs tuned-on'))
            r = S_RUN.write(sd, rsha, inputs, dict(results=dict(aligned_translation=res['outcomes'].get('aligned_translation', 0), established_view_pairs=res['established_view_pairs'])), log); status = 'completed'; return r
        except BaseException as ex: status = f'{type(ex).__name__}: {str(ex)[:200]}'; raise
        finally:
            signal.alarm(0); signal.signal(signal.SIGALRM, old); log_attempt(sd, dict(event='end', attempt=n + 1, at=CO.now(), status=status, usage=u.now()))
    finally: H.__exit__()


def results(ctx, Aall, VP, LC, verified, refused, usage, attempt):
    est = VP[VP.state == 'established']; usable = Aall[(Aall.outcome == 'aligned_translation') & Aall.unordered.isin(set(est.unordered))]
    by = lambda col: {str(k): v for k, v in Aall.groupby(col).outcome.value_counts().unstack(fill_value=0).astype(int).to_dict('index').items()}
    R = ctx['R']; roles = R.merge(Aall[['unordered', 'outcome']], on='unordered'); per_protocol = {f'{p}.{r}': g.drop_duplicates('unordered').outcome.value_counts().astype(int).to_dict() for (p, r), g in roles.groupby(['protocol', 'role'])}
    rej = {}
    for s in Aall.cheirality_rejected_by_reason:
        for k, v in json.loads(s).items(): rej[k] = rej.get(k, 0) + int(v)
    chk = VP[VP.depth_version == PA2.POOLED_DEPTH]; legacy = {f'{a}|{b}': int(v) for (a, b), v in chk.groupby([chk.state, chk.legacy_depth_status.fillna('not_run')]).size().items()} if len(chk) else {}
    return dict(schema='a37-pano-results-v1', label=PA2.LABEL, version=PA2.VERSION, depth_version=PA2.POOLED_DEPTH, pairs=int(len(Aall)), outcomes=Aall.outcome.value_counts().astype(int).to_dict(), by_stratum=by('stratum_role'), by_providers=by('providers'), per_protocol_role=per_protocol,
                cheirality=dict(epipolar_inliers=int(Aall.epipolar_inliers.sum()), valid_inliers=int(Aall.valid_inliers.sum()), rejected=int(Aall.cheirality_rejected.sum()), rejected_by_reason=rej),
                view_pair_states=VP.state.value_counts().astype(int).to_dict() if len(VP) else {}, established_view_pairs=int(len(est)), usable_pairs=int(len(usable)), usable_settings=int(usable.setting.nunique()),
                pooled_vs_legacy_depth=dict(counts=legacy, statement='pooled-pose state | legacy per-crop refit status; the legacy status decides nothing'),
                reasons=Aall[Aall.outcome == 'not_aligned'].reason.str.split(';').str[0].value_counts().astype(int).to_dict(), layout_flags=int(sum(1 for d in LC.values() for v in d.values() if v.get('state') == 'layout_inconsistent')),
                views_verified=verified, views_refused=len(refused), usage=usage, attempt=attempt, metric_scale='not estimated', statement='alignment outcomes are registration-derived; usable = aligned_translation pairs with at least one view pair established by the pooled-pose depth check; predictor query qualification is separate')


def run(recipe, rsha, out, log=print, workers=None, context_override=None):
    CO.import_closure(CODE, PACKAGES); g = recipe['pano']
    if g.get('stage') not in ('preflight', 'run'): raise Refused(f'unknown pano stage {g.get("stage")!r}: refused')
    if g['stage'] == 'run':
        if g.get('pixels_released') is not True: raise Refused('pano tranche pixels are not released: refused before any registration')
        _pin(g.get('reviewed_base'), 'reviewed base recipe')
    ctx = context_override(recipe) if context_override else context(recipe, workers); inputs = inputs_of(ctx)
    if g['stage'] == 'preflight':
        if g.get('pixels_released') is not False: raise Refused('a preflight recipe must carry pixels_released false: refused')
        return preflight(ctx, Path(out) / S_PRE.name, rsha, inputs, log)
    base = CO.load_json(g['reviewed_base']['path']); entry = entry_of(ctx, base); rel = gate(recipe, base, inputs, entry)
    return execute(ctx, Path(out) / S_RUN.name, rsha, dict(inputs, release=rel), entry, log)
