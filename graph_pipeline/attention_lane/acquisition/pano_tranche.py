"""Stages `pano_preflight` / `pano_tranche` (a36; Codex a35 plan review): the first panorama-first alignment tranche on the reviewed 185-pair /
175-setting pilot scope. Built and certified on synthetic data in a36; only the NO-PIXEL preflight is executed here. A run needs its own review.

Preflight (no pixel, no request, nothing registered):
  * scope: the reviewed pilot scope (reviews/a35 snapshot, pinned by plan_pins.json) is re-derived from the accepted a34 routing and the images
    ledger with its frozen rule; any difference refuses;
  * protocol-specific roles: one row per (pair, protocol, ordered direction) with that protocol's own role and route flags, re-checked against that
    protocol's own forbidden sets and held-out targets; represented and excluded_settings are never merged;
  * views: every stored view of the 369 captures with its own record (FOV per record), crop identity (payload, pixel / JPEG digests), teacher row,
    and its layout: Google renderer_defined (derived from the renderer, pano_layouts), Apple source_template when its own FOV equals the template
    face's achieved FOV, otherwise layout_unverified; native-corpus crops renderer_unidentified. Only the first two are pooled;
  * holds: the exposure closure units of the read captures may not meet a protected unit (camera-validation holdout, reservations, role
    allocations); the principal-qualification entry (exposure_principal) is built here and registered by the run BEFORE its first pixel;
  * method-development exposure: every pilot pair, eval-role pairs included, is declared method-development exposed once its outputs are read; the
    alignment parameters are frozen (digest) before pixels, and a later parameter change marks these units tuned-on (never presented as untouched);
  * resources: a measured synthetic alignment prices the matching; production uses the a33 measured basis; caps, attempts and the gate command.
Run (released only by review): the accepted bound producer (pixel digests verified before any feature) for every pooled and checked view, the
teacher depth rows (shards authenticated), pano_align on each pair (frozen depth check for derived view pairs), chunked resumable outputs, and the
method-development record. All alignment outputs are registration_derived; predictor query qualification stays separate."""
import copy, hashlib, json, math, os, signal, time
from pathlib import Path
import numpy as np, pandas as pd
from encounter_data import camera as CM, effective as EF
from . import common as CO, native_te as NT, exposure as EX, exposure_principal as EP, dev_allocation_v2 as DA, principal_route_v2 as PR2, pano_align as PA, pano_layouts as PL

CODE = {f'acquisition/{n}': CO.HERE / n for n in ('__init__.py', 'common.py', 'native_te.py', 'exposure.py', 'exposure_principal.py', 'dev_allocation.py', 'dev_allocation_v2.py', 'principal_route_v2.py', 'pano_align.py', 'pano_layouts.py', 'pano_tranche.py')}
CODE.update({f'encounter_data/{n}': CO.LANE / 'encounter_data' / n for n in ('__init__.py', 'camera.py', 'common.py', 'effective.py', 'qualify.py', 'later_features.py')})
CODE.update({f'encounter_field/{n}': CO.LANE / 'encounter_field' / n for n in ('__init__.py', 'common.py', 'features.py')})
CODE.update({f'biel_visual_graph/{n}': CO.LANE / 'biel_visual_graph' / n for n in ('archive.py', 'common.py')})
CODE['place_model/eval2/correspondence.py'] = CO.LANE / 'place_model/eval2/correspondence.py'
PACKAGES = ('acquisition', 'encounter_data', 'encounter_field', 'biel_visual_graph')
PRE_OUTPUTS = dict(preflight='preflight.json', scope='scope.parquet', roles='roles.parquet', views='views.parquet', layouts='layouts.json', holds='holds.json', entry='entry.json', plan='plan.json', inventory='inventory.json')
RUN_OUTPUTS = dict(test_identity='test_identity.json', exposure='exposure.json', features_manifest='features_manifest.json', alignments='alignments.parquet', view_pairs='view_pairs.parquet', layout_checks='layout_checks.json', results='results.json', method_development='method_development.json')
S_PRE = CO.Stage('pano_preflight', PRE_OUTPUTS, CODE, PACKAGES)
S_RUN = CO.Stage('pano_tranche', RUN_OUTPUTS, CODE, PACKAGES)
EXECUTION_FIELDS = ('stage', 'pixels_released', 'reviewed_base', 'preflight_record')
ORDER = ['represented.eval', 'excluded_settings.eval', 'represented.fit', 'excluded_settings.fit']
ATTEMPTS, CHUNKS = 'attempts.jsonl', 'chunks'
POOLED = ('renderer_defined', 'source_template')
APPLE_ACHIEVED = {0: 66.5, 2: 66.5, 1: 64.125, 3: 64.125}   # m4: achieved FOV of the template faces (stored rounded 66.50 / 64.12)


class Refused(RuntimeError): pass
class CapReached(RuntimeError): pass


def recipe_core(recipe):
    r = copy.deepcopy(recipe)
    for k in EXECUTION_FIELDS: r['pano'].pop(k, None)
    return r


def _pin(p, label):
    if not p or not p.get('path') or not Path(p['path']).is_file() or CO.sha(p['path']) != p.get('sha256'): raise Refused(f'the {label} is missing or differs from its pin: refused')
    return Path(p['path'])


def params_digest(g): return CO.digest(dict(params=g['params']['align'], seed=g['params']['seed'], layouts=g['layouts_expected'], version=PA.VERSION))


# ------------------------------------------------------------------------------------------------------------------------ inputs
def authenticate(recipe):
    g = recipe['pano']; paths, ident = {}, {}
    p, i = CO.authenticate_m6(recipe['m6']['consume']); paths.update({f'm6.{k}': v for k, v in p.items()}); ident['m6'] = dict(manifest=CO.M6_MANIFEST, consumed=i)
    for k, pin in g['records'].items():
        pp, ii = NT.accepted_record(pin, k); paths.update({f'{k}.{o}': v for o, v in pp.items()}); ident[k] = ii
    for k, path in CO.authenticate_files(g['files']).items(): paths[k] = path; ident[k] = g['files'][k]['sha256']
    pins = CO.load_json(paths['plan_pins'])   # the reviewer's snapshot pins: {file name: sha256}
    for k, name in (('scope_parquet', 'a35_panorama_pilot_scope.parquet'), ('scope_json', 'a35_panorama_pilot_scope.json'), ('inventory', 'a35_panorama_inventory.json')):
        if pins.get(name) != CO.sha(paths[k]) or Path(paths[k]).name != name: raise Refused(f'the {k} is not the file the reviewer pinned as {name} in plan_pins.json: refused')
    for k in ('manifest', 'index'):
        if CO.sha(g['bundle'][k]['path']) != g['bundle'][k]['sha256']: raise Refused(f'bundle {k} differs from its pin: refused')
        ident[f'bundle_{k}'] = g['bundle'][k]['sha256']
    rid = PL.renderer_identity()
    if {k: rid[k] for k in ('renderer_sha256', 'equilib_version', 'equilib_files')} != g['renderer']: raise Refused('the renderer source or installed library differs from the pinned identity: refused')
    ident['renderer'] = g['renderer']
    g3 = Path(g['d3']['generation']); man = CO.load_json(g3 / 'source_manifest.json')
    if CO.sha(g3 / 'source_manifest.json') != g['d3']['source_manifest_sha256'] or man['files'].get(g['d3']['recipe']) != CO.sha(g3 / g['d3']['recipe']): raise Refused('the d3 recipe differs from its frozen generation: refused')
    q = CO.load_json(g3 / g['d3']['recipe'])['qualification']; ident['d3_recipe'] = man['files'][g['d3']['recipe']]
    from encounter_data import qualify as QF
    CR = QF.corr(); QF.check_rules(q['rules'], CR); eff = EF.settings(q['effective_support']); al = g['params']['align']
    for k, v in (('ratio', eff['ratio']), ('dedup_px', eff['dedup_px']), ('min_inliers', eff['min_effective_inliers']), ('support_grid', eff['support_grid']), ('min_cells', eff['min_cells']), ('min_minor_extent_px', eff['min_minor_extent_px']), ('threshold_px', q['rules']['ransac_px'])):
        if abs(float(al[k]) - float(v)) > 1e-9: raise Refused(f'alignment parameter {k} {al[k]} differs from the accepted rule {v}: refused (no threshold change)')
    if al != PA.PARAMS: raise Refused('the recipe alignment parameters differ from the code (pano-align-v1): refused')
    m4 = CO.load_json(paths['m4_side_camera']); side = {int(f): v for f, v in m4['per_camera_order'].items() if int(f) in PA.APPLE_TEMPLATE_DEG}   # faces 0-3 (4 / 5 are top / bottom, not in the ring)
    for f, v in side.items():
        if not v.get('constant_within_tolerance') or abs(((math.degrees(v['nominal_yaw']) - PA.APPLE_TEMPLATE_DEG[f]) + 180) % 360 - 180) > 1e-6 or v.get('max_abs_yaw_deviation_deg', 1) > 1e-6 or max(v.get('max_abs_pitch_deg', 1), v.get('max_abs_roll_deg', 1)) > 1e-6: raise Refused(f'the m4 Apple camera template for face {f} differs from the code layout: refused')
    if set(side) != set(PA.APPLE_TEMPLATE_DEG): raise Refused('the m4 Apple camera template does not cover faces 0-3: refused')
    return paths, ident, dict(rules=q['rules'], eff=eff, CR=CR)


def select_scope(RP, nv, pv, rule):
    """The frozen a35 selection rule (reproduced): routed pairs with full 4-view rings on both sides, stratum = provider pair x first role, one pair
    per setting per stratum in seeded order, quotas."""
    F = RP[RP.routed & (RP.context.map(nv).fillna(0) >= 4) & (RP.target.map(nv).fillna(0) >= 4)].copy(); F['providers'] = ['-'.join(sorted([pv[a], pv[b]])) for a, b in zip(F.context, F.target)]
    U = F.groupby('unordered').agg(context=('context', 'first'), target=('target', 'first'), setting=('setting', 'first'), providers=('providers', 'first'), relationship=('relationship', 'first')).reset_index()
    roles = F.assign(r=F.protocol + '.' + F.role).groupby('unordered').r.apply(lambda s: sorted(set(s))).to_dict(); U['roles'] = U.unordered.map(lambda u: '|'.join(roles[u])); U['stratum_role'] = U.unordered.map(lambda u: next(r for r in ORDER if r in roles[u]))
    U['selection_key'] = [hashlib.sha256(f'{rule["seed"]}|{u}'.encode()).hexdigest() for u in U.unordered]
    pick = [g.drop_duplicates('setting').head(rule['quotas'].get(pp, {}).get(rr, 0)) for (pp, rr), g in U.sort_values('selection_key').groupby(['providers', 'stratum_role'], sort=True)]
    return pd.concat(pick).sort_values(['providers', 'stratum_role', 'selection_key']).reset_index(drop=True)


def protocol_rows(P, RP, prot, forbidden):
    """One row per (pair, protocol, ordered direction): that protocol's own role and route flags, checked against its own forbidden sets."""
    rows = []; X = RP[RP.unordered.isin(set(P.unordered))]
    for r in X.itertuples(index=False):
        f = PR2.forbidden_captures(forbidden, r.protocol); held = set(prot[r.protocol].get('held_out_target_captures', []))
        bad = []
        if not r.routed: bad.append('not routed')
        if r.role == 'fit' and ({r.context, r.target} & f): bad.append('fit endpoint forbidden in this protocol')
        if r.role == 'eval' and r.context in f: bad.append('eval context forbidden in this protocol')
        if r.role == 'fit' and r.target in held: bad.append('held-out target as a fit target')
        if r.camera_validation_holdout or r.other_role_allocation or r.camera_reservation or r.quarantine_removed: bad.append('protected capture')
        rows.append(dict(unordered=r.unordered, protocol=r.protocol, pair_id=r.pair_id, context=r.context, target=r.target, role=r.role, routed=bool(r.routed), target_held_out_in_protocol=bool(r.target in held), context_forbidden=bool(r.context in f), target_forbidden=bool(r.target in f), violations='; '.join(bad)))
    R = pd.DataFrame(rows).sort_values(['unordered', 'protocol', 'pair_id']).reset_index(drop=True)
    if (R.violations != '').any(): raise Refused(f'{int((R.violations != "").sum())} protocol rows violate their own protocol protections: refused')
    return R


def view_table(caps, L, V6, Rv, layouts, bobs, r4_offset, crop_px):
    """Every stored view of the read captures with its own ledger record (resolve, orientation, FOV), crop identity, teacher row and layout state."""
    led = L[L.source_capture_group.isin(caps)].copy(); v6 = V6.set_index('observation_id'); rr = Rv.set_index('observation_id'); goog = {k: v['azimuth_deg'] for k, v in layouts['google'].items()}; rows = []
    for r in led.sort_values(['source_capture_group', 'provider_view']).itertuples(index=False):
        m = json.loads(r.metadata_json) if isinstance(r.metadata_json, str) else {}; o = r.observation_id; why = ''; az = np.nan; face = -1; pitch = roll = 0.0
        br = int(v6.at[o, 'bundle_row']) if o in v6.index else -1; teacher = bool(0 <= br < r4_offset and br < len(bobs) and str(bobs[br]) == o)
        fov = float(r.stored_hfov_deg)
        if r.generation != 'acquisition_20260930': state, why = 'renderer_unidentified', f'generation {r.generation}: crops of another producer path (not the pinned renderer)'
        elif int(m.get('crop_version', 0) or 0) != 2 or int(r.stored_width) != crop_px or int(r.stored_height) != crop_px: state, why = 'renderer_unidentified', 'not a crop_version 2 square crop of the pinned renderer'
        elif r.provider == 'google':
            if r.provider_view not in goog or m.get('fov_variant') != 'fov90' or abs(fov - 90.0) > 1e-6: state, why = 'layout_unverified', f'google view {r.provider_view} / {m.get("fov_variant")} / {fov} outside the derived fov90 layout'
            else: state, az = 'renderer_defined', float(goog[r.provider_view])
        elif r.provider == 'apple':
            a, b, img = r.provider_view.split('.')[0].split('_')[0], r.provider_view.split('.')[0].split('_')[1], r.provider_view.split('.')[1]; face = int((a if img == 'img1' else b)[4:])
            po = m.get('pano_orientation') or {}; fin = lambda x: isinstance(x, (int, float)) and math.isfinite(float(x)); pitch = float(po['pitch']) if fin(po.get('pitch')) else np.nan; roll = float(po['roll']) if fin(po.get('roll')) else np.nan   # the crop's own ledger record
            az = PA.APPLE_TEMPLATE_DEG[face]
            if m.get('fov_variant') != 'fov_capped': state, why = 'layout_unverified', f'apple fov variant {m.get("fov_variant")}'
            elif abs(fov - APPLE_ACHIEVED[face]) > 0.006: state, why = 'layout_unverified', f'own FOV {fov} is not the template face achieved FOV {APPLE_ACHIEVED[face]} (off-template camera record; its yaw is not source-defined here)'
            elif m.get('resolve') != 'metadata': state, why = 'layout_unverified', f'crop record resolve {m.get("resolve")}: donor / fallback camera, not this capture\'s template camera'
            else: state = 'source_template'
        else: state, why = 'renderer_unidentified', f'provider {r.provider} has no ring layout in this version'
        rows.append(dict(observation_id=o, capture=r.source_capture_group, provider=r.provider, provider_view=r.provider_view, generation=r.generation, face=face, fov_deg=fov, azimuth_deg=az, layout_state=state, layout_reason=why, pooled=state in POOLED,
                         bundle_row=br, teacher_row=teacher, payload_archive=r.payload_archive, payload_offset=int(r.payload_offset), payload_size=int(r.payload_size), pixel_sha256=str(r.pixel_sha256), jpeg_sha256=str(r.jpeg_sha256),
                         item_face_name=CM.FACE_NAME.get(face, 'front') if r.provider == 'apple' else 'front', item_pitch=pitch if r.provider == 'apple' else 0.0, item_roll=roll if r.provider == 'apple' else 0.0))
    return pd.DataFrame(rows)


def items_of(V, ledger_root):
    keep = V[V.pooled | (V.layout_state == 'layout_unverified')]
    return [dict(key=str(r.observation_id), archive_path=str(Path(ledger_root) / r.payload_archive), offset_data=int(r.payload_offset), size=int(r.payload_size), expected_pixel_sha256=str(r.pixel_sha256), fov_deg=float(r.fov_deg), face_name=str(r.item_face_name), pitch=float(r.item_pitch), roll=float(r.item_roll))
            for r in keep.sort_values('observation_id').itertuples(index=False)]


def measure_alignment(seed=0, n=3):
    """Cost basis of one pooled alignment on a synthetic full-ring pair (the same code path, no image)."""
    rng = np.random.default_rng(seed); X = np.c_[rng.uniform(-40, 40, 9000), rng.choice([-8, 8], 9000), rng.uniform(-10, 2.5, 9000)]; D = rng.uniform(0, 100, (9000, 128)).astype(np.float32); out = []
    fns = dict(ratio=EF.ratio_matches, mutual=EF.mutual_filter, dedup=EF.dedup, support=lambda p, g, q: EF.support(p, g, q), support_ok=lambda s, p: EF.support_ok(s, dict(min_cells=p['min_cells'], min_minor_extent_px=p['min_minor_extent_px'])), depth_points=EF.depth_points)
    def ring_at(c, az0):
        vs = []
        for i, a in enumerate((0.0, 180.0, -90.0, 90.0)):
            f = PA.focal(90.0); cam = (X - c) @ PA.rz(az0) @ PA.rz(a); xy, ok = PA.project(cam, f); idx = np.flatnonzero(ok)[:1000]
            vs.append(dict(view=i, azimuth_deg=a, fov_deg=90.0, layout_state='renderer_defined', kp=xy[idx] + rng.normal(0, 0.3, (len(idx), 2)), desc=D[idx] + rng.normal(0, 1, (len(idx), 128)).astype(np.float32)))
        return PA.ring(vs)
    A, B = ring_at(np.zeros(3), 0.0), ring_at(np.array([1.0, 2.0, 0.0]), 70.0)
    for _ in range(n): t0 = time.process_time(); rec, _ = PA.align(A, B, PA.PARAMS, fns, None, seed); out.append(time.process_time() - t0)
    return dict(cpu_seconds_per_pair=float(np.median(out)), outcome=rec['outcome'], trials=n)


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
    items = CM_items = items_of(V, led.parent)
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
    core = CO.digest(recipe_core(recipe)); tid = CO.digest(dict(kind='pano_tranche', scope=ctx['summary']['scope_digest'], views=ctx['summary']['views_digest'], items=ctx['summary']['items_digest'], recipe_core=core, code=CO.code_hashes(CODE)))
    return dict(schema=EX.SCHEMA, name=f'pano_tranche_{tid[:16]}', test_identity=tid, mode=EP.MODE, role=EP.ROLE, rule=EP.RULE, captures=sorted(ctx['caps']), units=list(ctx['units']), new_pixel_reads=len(ctx['items']), reanalysis_of=None, recipe_sha256=core, source_identity=CO.digest(CO.code_hashes(CODE)),
                closure=dict(m6=CO.M6_MANIFEST, link_radius_m=float(ctx['g']['params']['link_radius_m'])), protected_units=dict(digest=ctx['holds']['protected']['digest'], count=ctx['holds']['protected']['count'], sources=ctx['holds']['protected']['sources']),
                method_development=dict(params_digest=ctx['summary']['params_digest'], pairs_digest=ctx['summary']['scope_digest'], eval_role_pairs=int(ctx['P'].roles.str.contains('eval').sum()), statement='every pilot pair, eval-role pairs included, is method-development exposed once its outputs are read; a later parameter change marks them tuned-on'))


def plan(ctx):
    g = ctx['g']; r = g['resources']; caps = r['caps']; m = ctx.get('measured') or measure_alignment(); n_items = len(ctx['items']); n_pairs = len(ctx['P'])
    prod = n_items * float(r['cost_basis']['production_cpu_s_per_crop']); align = n_pairs * m['cpu_seconds_per_pair'] * float(r['cost_basis']['alignment_safety_factor']); cpu = prod + align; wall = prod / max(1, ctx['workers']) + align
    storage = int(n_items * int(r['cost_basis']['feature_bytes_per_crop']) + n_pairs * int(r['cost_basis']['output_bytes_per_pair']))
    cover = dict(cpu=caps['cpu_seconds'] >= cpu, wall=caps['wall_seconds'] >= wall, storage=caps['storage_bytes'] >= storage, attempts=int(caps['max_attempts']) >= 1)
    return dict(forecast=dict(cpu_seconds=round(cpu, 1), wall_seconds=round(wall, 1), storage_bytes=storage, production_cpu_s=round(prod, 1), alignment_cpu_s=round(align, 1)), measured=dict(alignment=m, production_basis=r['cost_basis']), caps=caps, caps_cover_forecast=cover,
                total_bound=dict(cpu_seconds=caps['cpu_seconds'] * caps['max_attempts'], wall_seconds=caps['wall_seconds'] * caps['max_attempts'], storage_bytes=caps['storage_bytes']),
                gate=dict(command=f'CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 SETTLE_S=20 scripts/one_off/_gated_run.sh {int(r["ram_gate_gib"])} pano-tranche <baukultur_vpr python> scripts/acquisition/run_acquisition.py --recipe <execution recipe> --out <BULK>/<dir> pano_tranche', ram_gate_gib=int(r['ram_gate_gib']), workers=ctx['workers'], gpu=0, network=0),
                statement='forecasts, never thresholds; each attempt has a wall deadline and CPU / wall / storage caps at phase boundaries; at most max_attempts attempts (persistent log); a stopped attempt resumes from its bound feature shards and alignment chunks')


def inventory(ctx):
    src = ctx['inventory_src']; V = ctx['V']
    return dict(schema='a36-inventory-corrections-v1', source=dict(path=str(ctx['paths']['inventory']), sha256=CO.sha(ctx['paths']['inventory'])),
                corrections=['complete spherical coverage: none of the corpus captures has its full sphere stored locally as far as the a35 search reached (mount roots to depth 5, named patterns); that search does not establish absence on every mount',
                             '8 Google panoramas DO have complete zoom-3 tile sets locally (a24 G2-P, 28-32 tiles each; development-exposed captures): an exception to "no full panorama", usable as a ring-versus-full control only',
                             'Apple crop FOV is per own record, not a universal 64-66.5 deg: ' + json.dumps({str(k): int(v) for k, v in V[V.provider == 'apple'].fov_deg.round(3).value_counts().items()}) + ' in this scope; the 38.95 / 62.05 deg crops are off-template camera records (layout_unverified here)',
                             'the provider pair missing from the a35 full-ring list is google-mapillary (1 pair)', 'different provider / date proxies make CANDIDATE repeat captures; no pair is a verified independent campaign',
                             'observed supply only: 32,004 full-ring candidate pairs within 5 m (21,676 after route-v2 protections); no historical crop yield is extrapolated to them',
                             f'"full ring" counted stored ledger crops; in this scope only {ctx["summary"].get("views_with_teacher_row")} of {ctx["summary"].get("views")} stored views have a teacher row (m6 consumer / r4 bundle); the other {ctx["summary"].get("views_without_teacher_row")} crops can contribute alignment coverage but never a depth-qualified view pair'],
                pair_supply=src.get('pair_supply'), google_full_tiles=src.get('google_full_tiles'), apple_source_faces=src.get('apple_source_faces'))


def inputs_of(ctx):
    if 'inputs' in ctx: return ctx['inputs']   # synthetic contexts (tests) supply their own identity
    return dict(m6=ctx['ident']['m6'], prep_a34=ctx['ident']['prep_a34'], prep_a14=ctx['ident']['prep_a14'], prep_a19=ctx['ident']['prep_a19'], files={k: ctx['ident'][k] for k in ctx['g']['files']}, renderer=ctx['ident']['renderer'], d3_recipe=ctx['ident']['d3_recipe'],
                bundle=dict(manifest=ctx['ident']['bundle_manifest'], index=ctx['ident']['bundle_index']), summary=ctx['summary'], feature_binding=ctx['binding']['sha256'], history=ctx['history']['expected'], allocation_register=ctx['allocation_state'])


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
    pre = dict(schema='a36-pano-preflight-v1', status='preflight: no pixel read, no image decode, no request, nothing registered', **ctx['summary'],
               strata={f'{a}|{b}': int(v) for (a, b), v in P.groupby(['providers', 'stratum_role']).size().items()}, protocol_rows={f'{p}.{r}': int(v) for (p, r), v in R.groupby(['protocol', 'role']).size().items()},
               views_by_layout={f'{p}|{s}': int(v) for (p, s), v in V.groupby(['provider', 'layout_state']).size().items()}, captures_with_pooled_views=dict(both_sides=int(sum(1 for r in P.itertuples(index=False) if V[V.capture == r.context].pooled.sum() >= 2 and V[V.capture == r.target].pooled.sum() >= 2)), pairs=int(len(P))),
               holds=ctx['holds'], entry=dict(name=entry['name'], test_identity=entry['test_identity'], captures=len(entry['captures']), units=len(entry['units']), new_pixel_reads=entry['new_pixel_reads'], previously_exposed_units=exposed, method_development=entry['method_development']), history=hstate,
               plan=dict(forecast=pl['forecast'], caps=pl['caps'], total_bound=pl['total_bound'], caps_cover_forecast=pl['caps_cover_forecast']), feature_binding=ctx['binding']['sha256'], layouts_ok=ctx['layouts']['ok'], passed=ok,
               labels=dict(alignment=PA.LABEL, predictor_query='separate: recorded camera query only, qualified only where the camera lane qualifies it'), statement='no camera qualification, cohort readiness or experiment authorization')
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


class Usage:
    def __init__(self, sd):
        import resource; self.r = resource; self.sd = Path(sd); self.t0 = time.time(); self.c0 = self.cpu()
    def cpu(self):
        a, b = self.r.getrusage(self.r.RUSAGE_SELF), self.r.getrusage(self.r.RUSAGE_CHILDREN); return a.ru_utime + a.ru_stime + b.ru_utime + b.ru_stime
    def now(self): return dict(cpu_seconds=round(self.cpu() - self.c0, 2), wall_seconds=round(time.time() - self.t0, 2), storage_bytes=int(sum(p.stat().st_size for p in self.sd.rglob('*') if p.is_file())))
    def check(self, caps, phase):
        u = self.now(); over = [k for k in ('cpu_seconds', 'wall_seconds', 'storage_bytes') if u[k] > caps[k]]
        if over: raise CapReached(f'resource cap reached after {phase}: {over} ({u}): stopped (resumable)')
        return u


def attempts(sd):
    f = Path(sd) / ATTEMPTS; return [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []


def log_attempt(sd, row):
    with open(Path(sd) / ATTEMPTS, 'a') as fh: fh.write(json.dumps(row, sort_keys=True) + '\n'); fh.flush(); os.fsync(fh.fileno())


FNS = dict(ratio=EF.ratio_matches, mutual=EF.mutual_filter, dedup=EF.dedup, support=lambda p, g, q: EF.support(p, g, q), support_ok=lambda s, p: EF.support_ok(s, dict(min_cells=p['min_cells'], min_minor_extent_px=p['min_minor_extent_px'])), depth_points=EF.depth_points)


def rings_of(ctx, F, verified):
    V = ctx['V'].set_index('observation_id'); out = {}
    for c, g in ctx['V'].groupby('capture'):
        views, extra = [], []
        for r in g.sort_values('provider_view').itertuples(index=False):
            if r.observation_id not in verified: continue
            kp, d, _, _ = F[r.observation_id]; v = dict(key=r.observation_id, view=int(len(views) + len(extra)), azimuth_deg=float(r.azimuth_deg) if r.azimuth_deg == r.azimuth_deg else 0.0, fov_deg=float(r.fov_deg), layout_state=r.layout_state, kp=np.asarray(kp, float), desc=np.asarray(d, np.float32))
            (views if r.pooled else extra).append(v)
        out[c] = (views, extra)
    return out


def chunk_binding(ctx, fm_digest): return CO.digest(dict(features=fm_digest, params=ctx['summary']['params_digest'], scope=ctx['summary']['scope_digest'], code=CO.code_hashes(CODE)))


def align_chunks(ctx, rings, sd, fm_digest, depth_check, log):
    cd = Path(sd) / CHUNKS; cd.mkdir(parents=True, exist_ok=True); P = ctx['P']; seed = int(ctx['g']['params']['seed']); bind = chunk_binding(ctx, fm_digest); A_all, VP_all, LC = [], [], {}
    for i in range(0, len(P), ctx['chunk']):
        sub = P.iloc[i:i + ctx['chunk']]; name = f'chunk_{i // ctx["chunk"]:03d}'; jp, ap, vp = cd / f'{name}.json', cd / f'{name}_alignments.parquet', cd / f'{name}_view_pairs.parquet'
        if jp.exists():
            j = CO.load_json(jp)
            if j.get('binding') != bind or j.get('pairs') != sub.unordered.tolist() or CO.sha(ap) != j.get('alignments') or CO.sha(vp) != j.get('view_pairs'): raise Refused(f'alignment chunk {name} is not bound to these features / parameters / pairs: refused (delete it to recompute)')
            A_all.append(pd.read_parquet(ap)); VP_all.append(pd.read_parquet(vp)); LC.update(j.get('layout_checks', {})); continue
        arows, vrows, lc = [], [], {}
        for r in sub.itertuples(index=False):
            (va, xa), (vb, xb) = rings[r.context], rings[r.target]; A, B = PA.ring(va), PA.ring(vb); keys = {('a', v['view']): v['key'] for v in va} | {('b', v['view']): v['key'] for v in vb}
            rec, pairs = PA.align(A, B, PA.PARAMS, FNS, depth_check, seed, keys); lc[r.unordered] = PA.layout_check(rec, A, B, dict(a=xa, b=xb), PA.PARAMS, FNS)
            arows.append(dict(unordered=r.unordered, context=r.context, target=r.target, setting=int(r.setting), providers=r.providers, stratum_role=r.stratum_role, roles=r.roles, outcome=rec['outcome'], reason=rec.get('reason', ''), ratio_matches=rec.get('ratio_matches', 0), effective=rec.get('effective', 0),
                              essential_inliers=rec.get('essential_inliers', 0), rotation_inliers=rec.get('rotation_inliers', 0), rotation_dominated=bool(rec.get('rotation_dominated', False)), rotation=json.dumps(rec.get('rotation')), translation_direction=json.dumps(rec.get('translation_direction')),
                              rotation_angle_deg=rec.get('rotation_angle_deg'), single_crop_support=bool(rec.get('single_crop_support', False)), support=json.dumps(dict(a=rec.get('support_a'), b=rec.get('support_b'))), layout=json.dumps(rec.get('layout')), corresponding_view_pairs=int(rec.get('corresponding_view_pairs', 0)), label=PA.LABEL))
            for p in pairs: vrows.append(dict(unordered=r.unordered, **{k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in p.items()}))
        Aa = pd.DataFrame(arows); Vv = pd.DataFrame(vrows, columns=['unordered', 'view_a', 'view_b', 'key_a', 'key_b', 'inliers', 'cells_a', 'cells_b', 'extent_a_px', 'extent_b_px', 'predicted_overlap_rotation', 'label', 'depth_points', 'median_rel_err', 'state'])
        CO.save_parquet(Aa, ap); CO.save_parquet(Vv, vp); CO.save_json(jp, dict(binding=bind, pairs=sub.unordered.tolist(), alignments=CO.sha(ap), view_pairs=CO.sha(vp), layout_checks=lc, written=CO.now()))
        A_all.append(Aa); VP_all.append(Vv); LC.update(lc); log(f'pano tranche: {min(i + ctx["chunk"], len(P))}/{len(P)} pairs aligned')
    return pd.concat(A_all, ignore_index=True), pd.concat(VP_all, ignore_index=True), LC


def teacher_gated(check, teacher):
    """The frozen depth check, refused explicitly for a view without a teacher row (no depth exists for it): depth_unavailable, never established."""
    def dc(ka, kb, pts, seed):
        if ka not in teacher or kb not in teacher: return dict(depth_status='depth_unavailable', depth_reason='a view of the pair has no teacher row (no teacher depth)', depth_points=0, median_rel_err=None)
        return check(ka, kb, pts, seed)
    return dc


def depth_store(ctx):
    """Teacher depth of every pooled view through the authenticated r4 bundle (shard digests checked against the bound manifest)."""
    from biel_visual_graph import archive as AR
    from encounter_field import features as FE
    from encounter_field.common import BUNDLE_INDEX
    bundle = AR.Bundle(index_npz=BUNDLE_INDEX if Path(BUNDLE_INDEX).exists() else None); r4 = FE.BundleFeatures(bundle); depth = {}
    for r in ctx['V'][ctx['V'].pooled & ctx['V'].teacher_row].itertuples(index=False):
        r4.authenticate(int(bundle.file_of[r.bundle_row])); z = bundle.npz_row(int(r.bundle_row), ['cell_depth', 'cell_valid']); depth[r.observation_id] = (np.asarray(z['cell_depth'], np.float32), np.asarray(z['cell_valid'], np.float32))
    return depth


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
        log_attempt(sd, dict(event='start', attempt=n + 1, at=CO.now(), test_identity=entry['test_identity'])); u = Usage(sd)
        def deadline(*a): raise CapReached(f'wall deadline of {caps["wall_seconds"]} s reached: stopped (resumable)')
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
            fm = dict(schema='a36-pano-features-v1', features_dir=str(fdir), binding=ctx['binding'], shards=shards, produced=prod['produced'], reused=prod['reused'], views=len(ids), verified=len(verified), refused=refused); CO.save_json(sd / RUN_OUTPUTS['features_manifest'], fm)
            dc = ctx.get('depth_check')
            if dc is None:
                from encounter_data import qualify as QF
                CR = QF.corr(); CR._G['cam'] = {r.observation_id: (PA.focal(r.fov_deg), PA.C0, PA.C0) for r in ctx['V'].itertuples(index=False)}; CR._G['depth'] = ctx.get('depth') or depth_store(ctx); dc = teacher_gated(CR._depth_check, set(ctx['V'].observation_id[ctx['V'].teacher_row]))
            Aall, VP, LC = align_chunks(ctx, rings_of(ctx, F, verified), sd, CO.digest(shards), dc, log); u2 = u.check(caps, 'alignment')
            res = results(ctx, Aall, VP, LC, len(verified), refused, dict(production=u1, alignment=u2), n + 1)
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
    return dict(schema='a36-pano-results-v1', label=PA.LABEL, pairs=int(len(Aall)), outcomes=Aall.outcome.value_counts().astype(int).to_dict(), by_stratum=by('stratum_role'), by_providers=by('providers'), per_protocol_role=per_protocol,
                view_pair_states=VP.state.value_counts().astype(int).to_dict() if len(VP) else {}, established_view_pairs=int(len(est)), usable_pairs=int(len(usable)), usable_settings=int(usable.setting.nunique()),
                reasons=Aall[Aall.outcome == 'not_aligned'].reason.str.split(';').str[0].value_counts().astype(int).to_dict(), layout_flags=int(sum(1 for d in LC.values() for v in d.values() if v.get('state') == 'layout_inconsistent')),
                views_verified=verified, views_refused=len(refused), usage=usage, attempt=attempt, metric_scale='not estimated', statement='alignment outcomes are registration-derived; usable = aligned_translation pairs with at least one established corresponding view pair; predictor query qualification is separate')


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
