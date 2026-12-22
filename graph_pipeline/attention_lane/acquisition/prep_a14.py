"""Stage `prep_a14` (a14; Codex a13 review A13-P1 / A13-P2): CPU repairs of the a13 preparation. No pixel, no network, no GPU / teacher, no
exposure, no promotion. a13 stays unchanged.

A13-P1  Explicit transitive WHOLE-GROUP allocation.
        Closure: the registered rule, union-find over EVERY m6 capture (any provider) through its final m6 component and every <= 15 m link.
        Exclusions apply to whole groups, through the registered dependence units (capture, final component, every component within 15 m):
          * m6 quarantine;
          * any exposure-history unit;
          * any evaluation / held capture (eval-pair endpoint, held target, held group);
          * any non train / val role;
          * for the validation roles (T1b, the Google cohort) also the 55-setting population.
        Roles reserve COMPLETE groups, each for one role, in the registered order: the P3 fit tranche, then T1b, then the P4 cohort. Inside a
        reserved group only a prespecified view subset is read; it is reported apart and never presented as an independent block.
        Feasibility is computed on the full allocatable pool. A requirement that complete groups cannot meet is reported as an exact shortfall,
        and the registered rule then gives only the faces it can validate. A descriptive feasibility sweep over allocation link radii (with the
        same 15 m unit exclusions), plus the a10 pool-only closure, shows whether any amendment would reach the shortfall. Nothing in the sweep
        is applied or proposed by this stage.
A13-P2  qual_scope: the per-face contract (route, generation, FOV variant, width, evidence FOVs, evidence days) is rebuilt from pinned frozen
        records; an extension resolves only through an authenticated review artifact. None exists, so the capability is the tested contract
        only. Counts for the T1b scopes are labelled hypothetical and kept apart.
The a13 P1 provenance trace and P5 specification are carried by authenticated reference."""
import hashlib, json, math, time
from pathlib import Path
import numpy as np, pandas as pd
import pyarrow.dataset as ds
from scipy.spatial import cKDTree
from scipy.stats import binom
from metadata_intake import closure as CL
from . import common as CO, exposure as EX, qual_scope as QS, rotation as RO

STAGE = 'prep_a14'
OUTPUTS = dict(closure_groups='closure_groups.parquet', allocation='allocation.json', p3_pairs='p3_pairs.parquet', p3_proposal='p3_proposal.json', t1b_feasibility='t1b_feasibility.json', t1b_membership='t1b_membership.parquet',
               t1b_proposal='t1b_proposal.json', p4_scope='p4_scope.parquet', p4_cohort='p4_cohort.parquet', p4_proposal='p4_proposal.json', p2_capability='p2_capability.json', summary='summary.json')
CODE = {**{f'acquisition/{n}': CO.HERE / n for n in ('__init__.py', 'common.py', 'exposure.py', 'qual_scope.py', 'rotation.py', 'prep_a14.py')}, **{f'metadata_intake/{n}': CO.LANE / 'metadata_intake' / n for n in ('__init__.py', 'common.py', 'closure.py')}}
PACKAGES = ('acquisition', 'metadata_intake')
S = CO.Stage(STAGE, OUTPUTS, CODE, PACKAGES)
FACE_NAME = {0: 'back', 2: 'front', 1: 'left', 3: 'right'}
CLASSES = ('quarantined', 'exposed', 'eval_held', 'plan')


def _order(seed, key): return hashlib.sha256(f'{seed}|{key}'.encode()).hexdigest()


def _need(p, n_min, prob): return next(N for N in range(n_min, 1_000_000) if binom.sf(n_min - 1, N, p) >= prob)


def accepted_record(pin, name):
    g = Path(pin['generation']); mp = g / 'source_manifest.json'
    if CO.sha(mp) != pin['manifest_sha256']: raise RuntimeError(f'{name}: generation manifest differs from its pin: refused')
    man = CO.load_json(mp)['files']; rel = pin['frozen_record']; rp = Path(pin['record'])
    if man.get(rel) is None or CO.sha(rp) != man[rel]: raise RuntimeError(f'{name}: stage record is not the frozen copy: refused')
    r = CO.load_json(rp)['receipt']; paths, outs = {}, {}
    for k, e in r['outputs'].items():
        f = rp.parent / e['path']; h = CO.sha(f); fr = str(Path(rel).parent / e['path'])
        if h != e['sha256'] or (fr in man and man[fr] != h): raise RuntimeError(f'{name}: output {k} differs from its receipt / frozen copy: refused')
        paths[k] = f; outs[k] = h
    return paths, dict(record_sha256=man[rel], generation_manifest_sha256=pin['manifest_sha256'], outputs=outs)


def authenticate(recipe):
    pr = recipe['prep']; paths, ident = {}, {}
    for k, pin in pr['inputs'].items():
        p, i = accepted_record(pin, k); paths.update({f'{k}.{o}': v for o, v in p.items()}); ident[k] = i
    p, i = CO.authenticate_m6(recipe['m6']['consume']); paths.update({f'm6.{k}': v for k, v in p.items()}); ident['m6'] = dict(manifest=CO.M6_MANIFEST, consumed=i)
    g = Path(recipe['d3']['generation']); man = CO.load_json(g / 'source_manifest.json')
    if CO.sha(g / 'source_manifest.json') != recipe['d3']['source_manifest_sha256'] or CO.sha(g / recipe['d3']['recipe']) != man['files'][recipe['d3']['recipe']]: raise RuntimeError('d3 recipe not attested: refused')
    paths['d3_recipe'] = g / recipe['d3']['recipe']; ident['d3_recipe'] = man['files'][recipe['d3']['recipe']]
    for k, path in CO.authenticate_files(pr['files']).items(): paths[k] = path; ident[k] = pr['files'][k]['sha256']
    q = QS.qualification(pr['qualification'], ledger_pin(pr)); ident['qualification'] = dict(identity=q['identity'], pins=pr['qualification'])   # authenticated before any work
    return paths, ident


def history_exact(cfg):
    H = EX.History(cfg['root'], cfg.get('anchors', ())); H.__enter__()
    try:
        H.load()
        if H.state() != dict(events=int(cfg['expected']['events']), head=cfg['expected']['head']): raise EX.HistoryRefused(f'exposure history is not at its pinned state ({H.state()}): refused (re-plan)')
        return [dict(e) for e in H.entries()], H.state()
    finally: H.__exit__()


def run(recipe, rsha, out, log=print):
    sd = Path(out) / STAGE; sd.mkdir(parents=True, exist_ok=True); t0 = time.time(); CO.import_closure(CODE, PACKAGES)
    paths, ident = authenticate(recipe); entries, hstate = history_exact(recipe['exposure_history']); inputs = dict(identities=ident, exposure_history=hstate)
    rec = S.complete(sd, rsha, inputs, log)
    if rec is not None: return rec
    res = compute(paths, recipe, entries, log)
    for k, v in res['tables'].items(): CO.save_parquet(v, sd / OUTPUTS[k])
    for k, v in res['json'].items(): CO.save_json(sd / OUTPUTS[k], v)
    rec = S.write(sd, rsha, inputs, dict(summary=res['json']['summary'], seconds=round(time.time() - t0, 1)), log); log(json.dumps(res['json']['summary'], default=str)[:3000]); return rec


# ------------------------------------------------------------------------------------------------------------------------ allocation primitives
def closure_groups(keys, comps, xy, link_m):
    """Transitive allocation closure: union-find over every capture through its final component and every <= link_m link. Returns, per capture,
    the smallest capture key of its group (a deterministic group id)."""
    keys = np.asarray(list(map(str, keys)), dtype=object); n = len(keys); uf = CL.UF(n)
    if link_m > 0 and n > 1:
        for a, b in cKDTree(np.asarray(xy, float)).query_pairs(float(link_m)): uf.union(a, b)
    first = {}
    for i, c in enumerate(map(str, comps)):
        if c in first: uf.union(first[c], i)
        else: first[c] = i
    root = np.array([uf.find(i) for i in range(n)]); mins = pd.Series(keys).groupby(root).min()
    return mins.loc[root].to_numpy()


def group_flags(G, col):
    """Per-group exclusion state (whole group) from per-capture unit-based flags."""
    g = G.groupby(col).agg(captures=('capture', 'size'), **{c: (c, 'sum') for c in CLASSES}, bad_role=('bad_role', 'sum'))
    g['allocatable_fit'] = (g.quarantined == 0) & (g.exposed == 0) & (g.eval_held == 0) & (g.bad_role == 0)
    g['allocatable_validation'] = g.allocatable_fit & (g.plan == 0); return g


def face_tables(A, gcol, pos, pmin, pmax):
    """Per group and face: views, and same-face pair instances (pmin..pmax m) with both captures inside that one group."""
    views = A.groupby([gcol, 'face']).size(); vf = A.groupby('capture').face.apply(lambda s: {int(x) for x in s}).to_dict(); cg = dict(zip(A.capture, A[gcol]))
    caps = sorted(vf); inst = {}
    if len(caps) > 1:
        xy = pos.loc[caps][['e', 'n']].to_numpy(float)
        for a, b in cKDTree(xy).query_pairs(float(pmax)):
            ca, cb = caps[a], caps[b]
            if cg[ca] != cg[cb] or math.hypot(*(xy[a] - xy[b])) < float(pmin): continue
            for f in vf[ca] & vf[cb]: inst[(cg[ca], f)] = inst.get((cg[ca], f), 0) + 1
    return {(g, int(f)): int(v) for (g, f), v in views.items()}, inst


def allocate(groups, views, inst, size, faces, need, cap, seed, tag):
    """Whole groups in seeded order; a group is taken whole (reserved) and only the faces still needed are read in it (all its views of that
    face). Groups whose reservation would exceed the cap are skipped, never split."""
    got_v = {f: 0 for f in faces}; got_i = {f: 0 for f in faces}; taken, read, reserved, skipped_cap = [], {}, 0, 0
    def met(): return all(got_i[f] >= need['ta'][f] and got_v[f] >= need['te'][f] for f in faces) and sum(got_i.values()) >= need['ta_total']
    for g in sorted(groups, key=lambda g: _order(seed, f'{tag}|{g}')):
        if met(): break
        want = [f for f in faces if (got_i[f] < need['ta'][f] or got_v[f] < need['te'][f]) and views.get((g, f), 0)]
        if not want and sum(got_i.values()) < need['ta_total']: want = [f for f in faces if inst.get((g, f), 0)]
        if not want: continue
        if reserved + int(size[g]) > cap: skipped_cap += 1; continue
        taken.append(g); reserved += int(size[g]); read[g] = want
        for f in want: got_v[f] += views.get((g, f), 0); got_i[f] += inst.get((g, f), 0)
    short = {**{f'ta_{FACE_NAME[f]}': need['ta'][f] - got_i[f] for f in faces}, **{f'te_{FACE_NAME[f]}': need['te'][f] - got_v[f] for f in faces}, 'ta_total': need['ta_total'] - sum(got_i.values())}
    return dict(groups=taken, read=read, reserved_captures=reserved, skipped_for_cap=skipped_cap, reached=dict(ta_pair_instances={FACE_NAME[f]: got_i[f] for f in faces}, te_views={FACE_NAME[f]: got_v[f] for f in faces}),
                requirements_met=bool(met()), shortfall={k: int(v) for k, v in short.items() if v > 0})


def whole_group_integrity(G, link_m):
    """Independent check of the reservation: no final component and no <= link_m capture pair carries two different reservation states."""
    comp = int((G.groupby('m6_component').reserved_role.nunique() > 1).sum()); xy = G[['e', 'n']].to_numpy(float); r = G.reserved_role.to_numpy(); split = 0
    for a, b in cKDTree(xy).query_pairs(float(link_m)): split += int(r[a] != r[b])
    return dict(components_split=comp, links_split=split, checked_link_m=float(link_m), reserved_by_role=G.reserved_role.replace('', 'unreserved').value_counts().astype(int).to_dict())


def ledger_pin(pr): return dict(path=pr['files']['images_ledger']['path'], sha256=pr['files']['images_ledger']['sha256'])


# ------------------------------------------------------------------------------------------------------------------------ compute
def compute(paths, recipe, entries, log=print):
    pr = recipe['prep']; d3 = CO.load_json(paths['d3_recipe']); thr = d3['camera']; lvl = float(pr['level_limit_deg'])
    S_ = pd.read_parquet(paths['settings_plan.settings']); sset = set(S_.setting.astype(int)); role = dict(zip(S_.setting.astype(int), S_.role))
    cap = pd.read_parquet(paths['m6.captures'], columns=['capture', 'provider', 'split', 'setting', 'group', 'e', 'n', 'm6_component', 'm6_quarantined', 'captured_at']).rename(columns={'group': 'm6_group'})
    RE = pd.read_parquet(paths['m6.records'], columns=['observation_id', 'capture', 'provider', 'apple_sidecar_source', 'resolve', 'face', 'heading_rad', 'pitch_rad', 'roll_rad', 'fov_deg_recorded', 'crop_version', 'captured_at'])
    Vw = pd.read_parquet(paths['m6.views'], columns=['observation_id', 'source_capture_group', 'provider', 'provider_id', 'provider_view', 'camera_e', 'camera_n'])
    OP = pd.read_parquet(paths['m6.ordered_pairs']); prot = CO.load_json(paths['m6.protocols']); C = pd.read_parquet(paths['provider_screen.candidates'])
    p1 = CO.load_json(paths['prep_a13.p1_provenance']); known = sorted(float(x) for x in p1['achieved_fov']['known_lens_set_fovs'])
    L = ds.dataset(str(paths['images_ledger'])).to_table(columns=['observation_id', 'generation', 'fov_variant', 'stored_width'], filter=ds.field('provider') == 'apple').to_pandas()
    RE = RE.merge(L, on='observation_id', how='left')
    closure = EX.Closure(cap.capture, cap.m6_component, cap.e, cap.n, float(pr['exposure_link_radius_m']), CO.M6_MANIFEST[:12]); pos = cap.set_index('capture')
    U = {c_: closure.units(c_, e_, n_) for c_, e_, n_ in cap[['capture', 'e', 'n']].itertuples(index=False)}
    # ---------------------------------------------------------------------------- exclusion classes as dependence units
    held_t = set(map(str, prot['represented']['held_out_target_captures'])) | set(map(str, prot['excluded_settings']['held_out_target_captures']))
    held_g = set(map(str, prot['represented']['held_out_groups'])) | set(map(str, prot['excluded_settings']['held_out_groups']))
    ev_ids = set(prot['represented']['eval']) | set(prot['excluded_settings']['eval']); evp = OP[OP.pair_id.isin(ev_ids)]
    members = dict(quarantined=set(cap.capture[cap.m6_quarantined.astype(bool)]), eval_held=held_t | set(evp.context) | set(evp.target) | set(cap.capture[cap.m6_group.astype(str).isin(held_g)]), plan=set(cap.capture[cap.setting.isin(sset)]))
    cu = {k: set().union(*[U[c_] for c_ in v if c_ in U]) if v else set() for k, v in members.items()}
    for r in C[['provider', 'capture_key', 'e', 'n']].itertuples(index=False):
        if pd.notna(r.e) and pd.notna(r.n): cu['plan'] |= closure.units(f'{r.provider}:{r.capture_key}', float(r.e), float(r.n))
    cu['exposed'] = set().union(*[set(e['units']) for e in entries]) if entries else set()
    G = cap[['capture', 'provider', 'split', 'setting', 'm6_component', 'e', 'n']].copy()
    for k in CLASSES: G[k] = [bool(U[c_] & cu[k]) for c_ in G.capture]
    G['bad_role'] = ~G.split.isin(['train', 'val'])
    link = float(pr['closure_link_m']); xy = G[['e', 'n']].to_numpy(float)
    G['group'] = closure_groups(G.capture, G.m6_component, xy, link); GF = group_flags(G, 'group'); size = GF.captures; gof = dict(zip(G.capture, G.group))

    # ============================================================================ P3 (fit tranche): complete allocatable groups
    te_rec = CO.load_json(paths['native_te.results']); days_t1 = set(te_rec['per_face']['back']['capture_days']) | set(te_rec['per_face']['front']['capture_days'])
    bf = RE[(RE.provider == 'apple') & (RE.resolve == 'metadata') & RE.face.isin([0, 2]) & (RE.crop_version == 2)].copy()
    tl = [RO.face_tilt(FACE_NAME[int(f)], p_, r_) for f, p_, r_ in zip(bf.face, bf.pitch_rad, bf.roll_rad)]
    bf = bf[np.array([abs(a) <= lvl and abs(b) <= lvl for a, b in tl], bool) & bf.captured_at.astype(str).str[:10].isin(days_t1) & np.isfinite(bf.heading_rad.astype(float)) & (bf.fov_deg_recorded.astype(float) > 0)]
    has_native = set(bf.capture[bf.apple_sidecar_source == 'native_archive_sidecar']); has_any = set(bf.capture); bfv = bf.groupby('capture').size().to_dict()
    p3c = pr['p3']; a21 = lambda s: s.astype(str).str.startswith('apple|2021'); fitl = {p: set(prot[p]['fit']) for p in ('represented', 'excluded_settings')}
    X = OP[OP.pair_id.isin(fitl['represented'] | fitl['excluded_settings']) & a21(OP.context_campaign) & a21(OP.target_campaign) & (OP.qualification == 'not_checked')].copy()
    X['in_represented_fit'] = X.pair_id.isin(fitl['represented']); X['in_excluded_fit'] = X.pair_id.isin(fitl['excluded_settings']); X['unordered'] = [CO.digest(sorted([a, b])) for a, b in zip(X.context, X.target)]
    X['scope_native_only'] = X.context.isin(has_native) & X.target.isin(has_native); X['scope_archive_conditional'] = X.context.isin(has_any) & X.target.isin(has_any)
    X['group'] = X.context.map(gof); X['same_group'] = X.group.values == X.target.map(gof).values
    X['group_allocatable_fit'] = X.group.map(GF.allocatable_fit).fillna(False).astype(bool); X['order'] = X.group.map(lambda g_: _order(p3c['seed'], f'p3|{g_}'))
    for k in ('quarantined', 'exposed', 'eval_held', 'bad_role'): X[f'group_{k}'] = X.group.map(GF[k] > 0).fillna(True).astype(bool)
    sel3 = {}
    for scope in ('native_only', 'archive_conditional'):
        X[f'eligible_{scope}'] = X[f'scope_{scope}'] & X.same_group & X.group_allocatable_fit; e = X[X[f'eligible_{scope}']]; taken, n = [], 0
        for g_, gg in sorted(e.groupby('group'), key=lambda t: _order(p3c['seed'], f'p3|{t[0]}')):
            u = gg.unordered.nunique()
            if n + u > int(p3c['max_unordered_pairs']): continue   # a group exceeding the remaining cap is skipped, never split
            taken.append(g_); n += u
        X[f'tranche_{scope}'] = X[f'eligible_{scope}'] & X.group.isin(taken); sel3[scope] = taken
    p3_groups = set(sel3['archive_conditional']) | set(sel3['native_only'])
    def p3b(scope):
        t = X[X[f'tranche_{scope}']]; caps_ = set(t.context) | set(t.target); views = int(sum(bfv.get(c_, 0) for c_ in caps_)); gs = sorted(set(t.group))
        return dict(unordered_pairs=int(t.unordered.nunique()), ordered_pairs=int(len(t)), groups=len(gs), reserved_captures=int(size.loc[gs].sum()) if gs else 0, read_captures=len(caps_), read_views=views, settings=int(t.setting.nunique()),
                    cpu_seconds_forecast=round(views * float(p3c['seconds_per_view']), 1), feature_bytes_forecast=int(views * int(p3c['feature_bytes_per_view'])))
    sc = X.scope_archive_conditional
    X['binding_exclusion'] = np.select([~X.same_group, X.group_exposed, X.group_eval_held, X.group_quarantined, X.group_bad_role], ['endpoints in two groups', 'exposure units in the group', 'evaluation / held units in the group (no exposure)', 'quarantine units only', 'role only'], 'none')
    P3 = X[['pair_id', 'unordered', 'context', 'target', 'setting', 'dist_m', 'date_gap_days', 'context_campaign', 'target_campaign', 'qualification', 'in_represented_fit', 'in_excluded_fit', 'scope_native_only', 'scope_archive_conditional', 'group', 'same_group',
           'group_quarantined', 'group_exposed', 'group_eval_held', 'group_bad_role', 'group_allocatable_fit', 'binding_exclusion', 'eligible_native_only', 'eligible_archive_conditional', 'order', 'tranche_native_only', 'tranche_archive_conditional']].sort_values(['order', 'unordered', 'pair_id']).reset_index(drop=True)
    p3 = dict(schema='a14-p3-proposal-v2', status='frozen candidate membership; NOT released; no pixel read',
              allocation='complete registered groups; a group is allocatable for the fit role only without quarantine, exposure, evaluation / held or non train / val units anywhere in it; the whole group is reserved; only the tranche pairs\' endpoint back / front views are read',
              scopes={s_: dict(candidates=int(X[f'scope_{s_}'].sum()), eligible=int(X[f'eligible_{s_}'].sum()), tranche=p3b(s_)) for s_ in ('native_only', 'archive_conditional')},
              candidate_groups=dict(groups=int(X[sc].group.nunique()), allocatable=int(X[sc & X.group_allocatable_fit].group.nunique()), pairs_in_groups_with={k: int((sc & X[f'group_{k}']).sum()) for k in ('quarantined', 'exposed', 'eval_held', 'bad_role')},
                                    archive_candidates_by_binding_exclusion=X[sc].binding_exclusion.value_counts().astype(int).to_dict(), largest_candidate_group_captures=int(size.loc[X[sc].group.unique()].max()) if sc.any() else 0,
                                    note='the represented protocol evaluates at fitted settings, so a component-wide evaluation / held exclusion also removes fit pairs that share a group with evaluation captures'),
              budgets=dict(max_unordered_pairs=int(p3c['max_unordered_pairs']), network=0, gpu=0), yield_statement='no yield is forecast or claimed (A10-P1)',
              usable_only_if='the archive scope needs an accepted archive-route qualification; the native-only scope is today\'s qualification')

    # ============================================================================ T1b (archive-route validation): feasibility, registered membership, sweep
    t1b = pr['t1b']; ar = RE[(RE.provider == 'apple') & (RE.apple_sidecar_source == 'archive_metadata_json') & (RE.resolve == 'metadata') & (RE.crop_version == 2) & RE.face.isin([0, 2]) & RE.captured_at.astype(str).str.startswith('2021')].copy()
    ar = ar[np.isfinite(ar.heading_rad.astype(float)) & np.isfinite(ar.pitch_rad.astype(float)) & np.isfinite(ar.roll_rad.astype(float)) & ar.fov_deg_recorded.astype(float).apply(lambda v: math.isfinite(v) and v > 0 and any(abs(v - k) < 0.006 for k in known))].copy()
    ar['face'] = ar.face.astype(int); ar['group'] = ar.capture.map(gof)
    yl = lambda f: float(t1b['ta_yield'][FACE_NAME[f]]); pp = float(t1b['pass_probability']); mpf, mp, mf = int(thr['absolute_azimuth']['min_pairs_per_face']), int(thr['absolute_azimuth']['min_pairs']), int(thr['tilt']['min_faces'])
    def need_for(faces): return dict(ta={f: _need(yl(f), mpf, pp) for f in faces}, te={f: _need(float(t1b['te_yield'][FACE_NAME[f]]), mf, pp) for f in faces}, ta_total=_need(float(np.mean([yl(f) for f in faces])), mp, pp) if faces else 0)
    need = need_for((0, 2))
    def feasibility(A, gcol, ok):
        v, i = face_tables(A[A[gcol].isin(ok)], gcol, pos, t1b['pair_min_m'], t1b['pair_max_m']); out = {}
        for f in (0, 2):
            nv = sum(x for (g, ff), x in v.items() if ff == f); ni = sum(x for (g, ff), x in i.items() if ff == f); nf = need_for((f,))
            out[FACE_NAME[f]] = dict(views=int(nv), pair_instances=int(ni), te_views_needed=nf['te'][f], ta_instances_needed=max(nf['ta'][f], nf['ta_total']),
                                     p_te_min_count_if_all_taken=round(float(binom.sf(mf - 1, int(nv), float(t1b['te_yield'][FACE_NAME[f]]))), 6), p_ta_min_count_if_all_taken=round(float(binom.sf(mp - 1, int(ni), yl(f))), 6),
                                     feasible=bool(nv >= nf['te'][f] and ni >= max(nf['ta'][f], nf['ta_total'])))
        return dict(allocatable_groups=len(ok), groups_with_pool_views=len({g for (g, _) in v}), faces=out), v, i
    excl_p3 = set(p3_groups); ok_r = set(GF.index[GF.allocatable_validation]) - excl_p3
    feas_r, v_r, i_r = feasibility(ar, 'group', ok_r)
    sweep = []
    for L in pr['feasibility_links_m']:   # descriptive only: the same unit exclusions, groups at another link radius, P3 groups kept out
        gl = closure_groups(G.capture, G.m6_component, xy, float(L)); Gl = G.assign(gl=gl); Fl = group_flags(Gl, 'gl'); par = dict(zip(Gl.gl, Gl.group))
        okl = {g for g in Fl.index[Fl.allocatable_validation] if par[g] not in excl_p3}; f_, _, _ = feasibility(ar.assign(gl=ar.capture.map(dict(zip(Gl.capture, gl)))), 'gl', okl)
        sweep.append(dict(link_m=float(L), groups=int(len(Fl)), largest=int(Fl.captures.max()), **{k: f_[k] for k in ('allocatable_groups', 'groups_with_pool_views')}, faces=f_['faces']))
    pc = G[G.capture.isin(set(ar.capture)) & ~G.group.isin(excl_p3)].copy(); pc['pg'] = closure_groups(pc.capture, pc.m6_component, pc[['e', 'n']].to_numpy(float), link)   # the a10 T1 grouping: closure over the role's own pool only
    badp = set(pc.pg[pc[list(CLASSES)].any(axis=1) | pc.bad_role]); feas_pool, _, _ = feasibility(ar.assign(pg=ar.capture.map(dict(zip(pc.capture, pc.pg)))), 'pg', set(pc.pg) - badp)
    fr = tuple(f for f in (0, 2) if feas_r['faces'][FACE_NAME[f]]['feasible']); capn = int(t1b['max_reserved_captures'])
    al_r = allocate(ok_r, v_r, i_r, size, fr, need_for(fr), capn, t1b['seed'], 'registered') if fr else None
    Mr = ar[[g_ in al_r['read'] and f in al_r['read'][g_] for g_, f in zip(ar.group, ar.face)]].copy() if al_r else ar.iloc[0:0].copy()
    lg = ds.dataset(str(paths['images_ledger'])).to_table(columns=['observation_id', 'pixel_sha256', 'payload_archive', 'payload_offset', 'payload_size'], filter=ds.field('observation_id').isin(Mr.observation_id.tolist())).to_pandas()
    Mr = Mr.merge(lg, on='observation_id', how='left').merge(Vw[['observation_id', 'camera_e', 'camera_n']], on='observation_id', how='left'); Mr['face_name'] = Mr.face.map(FACE_NAME); Mr['split'] = Mr.capture.map(pos.split)
    if Mr.payload_archive.isna().any(): raise RuntimeError('a T1b view has no images-ledger payload: refused')
    Mr = Mr[['observation_id', 'capture', 'group', 'face', 'face_name', 'split', 'captured_at', 'heading_rad', 'pitch_rad', 'roll_rad', 'fov_deg_recorded', 'apple_sidecar_source', 'generation', 'fov_variant', 'stored_width', 'resolve', 'crop_version',
             'pixel_sha256', 'payload_archive', 'payload_offset', 'payload_size', 'camera_e', 'camera_n']].sort_values(['group', 'capture', 'face']).reset_index(drop=True)
    res_r = set(G.capture[G.group.isin(al_r['groups'])]) if al_r else set()
    u_r = sorted(closure.units_of(Mr[['capture', 'camera_e', 'camera_n']].drop_duplicates('capture'), capture_col='capture', group_col='__none__')) if len(Mr) else []
    if set(u_r) & cu['exposed']: raise RuntimeError('T1b units meet an exposure entry: refused')
    memb = dict(views=int(len(Mr)), views_by_face={FACE_NAME[int(f)]: int(n) for f, n in Mr.face.value_counts().sort_index().items()}, read_captures=int(Mr.capture.nunique()), reserved_groups=len(al_r['groups']) if al_r else 0, reserved_captures=len(res_r),
                reserved_by_provider=G[G.capture.isin(res_r)].provider.value_counts().astype(int).to_dict(), roles=Mr.drop_duplicates('capture').split.value_counts().astype(int).to_dict(), days_by_face={FACE_NAME[int(f)]: sorted(set(g.captured_at.astype(str).str[:10])) for f, g in Mr.groupby('face')},
                fov_by_face={FACE_NAME[int(f)]: {f'{k:.2f}': int(v) for k, v in g.fov_deg_recorded.astype(float).round(2).value_counts().sort_index().items()} for f, g in Mr.groupby('face')},
                digest=CO.digest(dict(views=Mr.observation_id.tolist(), pixels=Mr.pixel_sha256.tolist(), groups=sorted(al_r['groups']) if al_r else [])), reserved_captures_digest=CO.digest(sorted(res_r)), dependence_units=len(u_r), dependence_units_digest=CO.digest(u_r), payload_bytes=int(Mr.payload_size.sum()),
                local_pixel_reads=int(len(Mr)), cpu_seconds_forecast=round(len(Mr) * float(t1b['seconds_per_view']), 1), feature_bytes_forecast=int(len(Mr) * int(t1b['feature_bytes_per_view'])), network=0, gpu=0)
    reach = [s['link_m'] for s in sweep if s['faces']['back']['feasible']]
    t1bf = dict(schema='a14-t1b-feasibility-v1', requirements=dict(per_face={FACE_NAME[f]: dict(te_views=need['te'][f], ta_pair_instances=need['ta'][f], ta_single_face_total=need_for((f,))['ta_total']) for f in (0, 2)}, ta_total_both_faces=need['ta_total'],
                                                                    rule='N with P(Binomial(N, p) >= minimum) >= 0.95 at the a1 match / T1 estimator-ok yields: resource forecasts, never thresholds; a single-face test also needs the d3 total of 30 admitted pairs from that face'),
                pool='Apple 2021, archive metadata JSON route, own record, crop_version 2, back / front, finite orientation, recorded FOV on a known Apple 2021 lens set (a13 P1)',
                registered=dict(link_m=link, closure='all m6 captures', **feas_r), a10_pool_closure=dict(link_m=link, closure='the archive pool\'s own captures only (the a10 T1 grouping); the same unit exclusions', **feas_pool),
                link_sweep=sweep, sweep_statement=('DESCRIPTIVE ONLY, not a proposal: the same 15 m unit exclusions with groups chained at other link radii; ' + (f'the back counts reach the planning requirement only at {reach} m, a radius with no registered basis' if reach else 'no tested radius reaches the back planning requirement')))
    t1bp = dict(schema='a14-t1b-proposal-v2', status='PROPOSED; frozen before pixels; NOT released', requirements=t1bf['requirements'],
                registered_rule=dict(link_m=link, faces=[FACE_NAME[f] for f in fr], infeasible_faces=[FACE_NAME[f] for f in (0, 2) if f not in fr], allocation={k: v for k, v in (al_r or {}).items() if k not in ('groups', 'read')}, max_reserved_captures=capn, membership=memb, membership_file='t1b_membership.parquet'),
                back_face=('the complete allocatable groups hold too few archive back views for the back requirement under the registered closure (and under the a10 pool closure); the shortfall is preserved; no amendment is proposed by this stage; the reviewed alternatives are a reviewed rule change or a new back population, both outside a14' if 0 not in fr else 'feasible'),
                protection='complete registered groups only, reserved whole for this role; component-wide exclusion through 15 m dependence units (quarantine, exposure, evaluation / held, the 55-setting population) and non train / val roles; groups reserved by P3 are excluded; only the needed face\'s views of a reserved group are read',
                tests='per face: own fresh TA (a1 absolute azimuth, same-face 2..15 m pairs inside one allocation group) and own fresh TE (hypot of the median absolute pitch and roll residuals <= 1.0 deg; share within 3 deg >= 0.8; >= 100 faces); never pooled')

    # ============================================================================ P4 Google: scope A + cohort from complete validation groups
    p4c = pr['p4']; gs = cap[(cap.provider == 'google') & cap.setting.isin(sset)]
    gv = Vw[Vw.provider == 'google']; gpid = gv.drop_duplicates('source_capture_group').set_index('source_capture_group').provider_id; gvf = gv.groupby('source_capture_group').provider_view.apply(lambda s: set(s)).to_dict()
    A1 = gs[['capture', 'setting', 'split', 'm6_component']].assign(plan_role=lambda d: d.setting.map(role), provider_id=lambda d: d.capture.map(gpid), scope='planned_setting_capture', request='exact-id provider metadata (orientation) refresh', max_attempts=int(p4c['max_attempts'])).sort_values(['setting', 'capture']).reset_index(drop=True)
    excl4 = set(p3_groups) | {gof[c_] for c_ in res_r}
    ok4 = set(GF.index[GF.allocatable_validation]) - excl4; gg_ = G[(G.provider == 'google') & G.group.isin(ok4)]; paired = set()
    if len(gg_) > 1:
        xy4 = gg_[['e', 'n']].to_numpy(float); cc = gg_.capture.values; gr = gg_.group.values
        for a, b in cKDTree(xy4).query_pairs(float(p4c['pair_max_m'])):
            if gr[a] == gr[b] and math.hypot(*(xy4[a] - xy4[b])) >= float(p4c['pair_min_m']) and gvf.get(cc[a], set()) & gvf.get(cc[b], set()): paired.add(gr[a])
    rem = int(p4c['authorization_remaining_attempts']); capn4 = min(int(p4c['max_cohort_captures']), rem // int(p4c['max_attempts']) - len(A1)); took, gsel = 0, []
    for g_ in sorted(paired, key=lambda g_: _order(p4c['seed'], f'p4|{g_}')):
        k = int((gg_.group == g_).sum())
        if took + k > capn4: continue
        took += k; gsel.append(g_)
    A2 = gg_[gg_.group.isin(gsel)][['capture', 'group', 'split', 'e', 'n']].assign(provider_id=lambda d: d.capture.map(gpid), views=lambda d: d.capture.map(lambda c_: '|'.join(sorted(gvf.get(c_, set())))), scope='fresh_validation_cohort', request='exact-id provider metadata (orientation) refresh', max_attempts=int(p4c['max_attempts'])).sort_values(['group', 'capture']).reset_index(drop=True)
    p4 = dict(schema='a14-p4-proposal-v2', status='designed; NO request is sent; execution needs review and a release',
              scope_a=dict(rule='every Google capture of the 55 planned settings (metadata only; no allocation)', captures=int(len(A1)), by_role=A1.plan_role.value_counts().astype(int).to_dict()),
              cohort=dict(rule='every Google capture of complete allocatable validation groups that neither P3 nor T1b reserves, each group holding a same-view 2..15 m Google pair inside it; seeded group order; a group exceeding the remaining cap is skipped, never split',
                          captures=int(len(A2)), groups=len(gsel), reserved_captures=int(size.loc[gsel].sum()) if gsel else 0, reserved_by_provider=G[G.group.isin(gsel)].provider.value_counts().astype(int).to_dict(), eligible_groups=len(paired), allocatable_groups_with_google=int(gg_.group.nunique()),
                          read_subset='the Google captures of each reserved group (its other-provider captures are reserved, not read)'),
              requests=dict(per_capture=1, max_attempts=int(p4c['max_attempts']), max_bytes_per_attempt=int(p4c['max_bytes_per_attempt']), expected_attempts=int(len(A1) + len(A2)), worst_case_attempts=int(int(p4c['max_attempts']) * (len(A1) + len(A2))), authorization_remaining_attempts=rem,
                            within_budget=bool(int(p4c['max_attempts']) * (len(A1) + len(A2)) <= rem)),
              validation_design='unchanged from a13 (TA on same-view Google pairs inside one group; TE only if the producer applies no levelling and the record carries pitch / roll; conventions fixed from the producer source before any pixel)')

    # ============================================================================ P2 v2: capability (authenticated, no extension) vs hypothetical planning counts
    setv = RE[RE.capture.isin(members['plan']) & (RE.provider == 'apple')].copy()
    lab, qual, _ = QS.label(setv, pr['qualification'], ledger_pin(pr), lvl)
    def hyp_scope(M):
        out = {}
        for f, g in M.groupby('face'):
            vals = {k: {QS._none(x) for x in g[c]} for k, c in (('route', 'apple_sidecar_source'), ('generation', 'generation'), ('crop_version', 'crop_version'), ('fov_variant', 'fov_variant'), ('stored_width', 'stored_width'))}
            if any(len(v) != 1 for v in vals.values()): raise RuntimeError('a T1b membership face is not single-contract: refused')
            out[FACE_NAME[int(f)]] = dict({k: (int(next(iter(v))) if k in ('crop_version', 'stored_width') else next(iter(v))) for k, v in vals.items()}, fov_set=sorted({round(float(x), 2) for x in g.fov_deg_recorded}), days=sorted(set(g.captured_at.astype(str).str[:10])))
        return out
    qf = setv.face.astype(float); ok_lab = lab.label.values == 'level_qualified'
    p2 = dict(schema='a14-p2-capability-v2', qualification=dict(identity=qual['identity'], faces=qual['faces'], pins=qual['pins']), extension='none: no accepted domain-extension review artifact exists',
              capability=dict(setting_apple_views=int(len(setv)), level_qualified=int(ok_lab.sum()), level_qualified_by_face={FACE_NAME[int(f)]: int(n) for f, n in qf[ok_lab].value_counts().sort_index().items()},
                              refusals=lab[lab.label == 'refused'].reason.str.replace(r'\s*\(.*?\)', '', regex=True).str.strip().value_counts().astype(int).to_dict()),
              hypothetical_planning_only=dict(statement='NOT a capability. Counts of setting views that WOULD meet a scope equal to a T1b membership\'s own route / generation / FOV / day contract, as if that T1b had passed and an accepted review had granted exactly that scope; an estimator-ok evidence scope would be narrower',
                                              t1b_registered_scope=QS.hypothetical_count(setv, hyp_scope(Mr), lvl) if len(Mr) else {}),
              promotion='none')

    # ============================================================================ outputs
    G['reserved_role'] = np.select([G.group.isin(p3_groups), G.capture.isin(res_r), G.group.isin(gsel)], ['p3_fit_tranche', 't1b', 'p4_google_cohort'], '')
    roles_disjoint = not (p3_groups & set(al_r['groups'] if al_r else ())) and not (set(gsel) & excl4)
    integrity = whole_group_integrity(G, link)
    if integrity['components_split'] or integrity['links_split']: raise RuntimeError(f'a reservation splits a component or a <= {link} m link: refused ({integrity})')
    alloc = dict(schema='a14-allocation-v1', closure=dict(rule=f'union-find over all m6 captures (every provider) through the final m6 component and every <= {link:.0f} m link (registered)', captures=int(len(G)), groups=int(len(GF)), largest=int(GF.captures.max()),
                                                          allocatable_fit=int(GF.allocatable_fit.sum()), allocatable_validation=int(GF.allocatable_validation.sum()), captures_in_allocatable_validation=int(GF[GF.allocatable_validation].captures.sum()),
                                                          largest_allocatable_validation=int(GF[GF.allocatable_validation].captures.max()), groups_excluded_by={k: int((GF[k] > 0).sum()) for k in CLASSES + ('bad_role',)}),
                 exclusions='whole group, through dependence units (capture, final component, every component within 15 m): ' + ', '.join(CLASSES) + ' (plan for validation roles only), and non train / val roles',
                 roles=dict(order=['p3_fit_tranche', 't1b', 'p4_google_cohort'], p3_groups=len(p3_groups), t1b_groups=len(al_r['groups']) if al_r else 0, p4_groups=len(gsel), disjoint=bool(roles_disjoint)),
                 integrity=integrity, statement='complete groups are reserved for exactly one role; only the reported view subsets are read; a view subset is never presented as an independent block')
    carried = dict(p1_provenance_sha256=CO.sha(paths['prep_a13.p1_provenance']), p5_event_hierarchy_sha256=CO.sha(paths['prep_a13.p5_event_hierarchy']), statement='a13 P1 provenance (unresolved; no transfer) and P5 specification carried unchanged by authenticated reference')
    summ = dict(closure=alloc['closure'], t1b=dict(faces=t1bp['registered_rule']['faces'], infeasible=t1bp['registered_rule']['infeasible_faces'], feasibility=feas_r['faces'], a10_pool_closure=feas_pool['faces'], sweep_back_feasible_at_m=reach,
                                                   membership={k: memb.get(k) for k in ('views', 'views_by_face', 'reserved_captures', 'digest')}, met=(al_r or {}).get('requirements_met')),
                p3={k: v['tranche'] for k, v in p3['scopes'].items()}, p3_eligible={k: v['eligible'] for k, v in p3['scopes'].items()}, p4=dict(scope_a=len(A1), cohort=len(A2), groups=len(gsel), requests=p4['requests']),
                p2=dict(capability=p2['capability']['level_qualified'], hypothetical=p2['hypothetical_planning_only']), roles_disjoint=bool(roles_disjoint), carried=carried)
    tab = G[['capture', 'provider', 'split', 'group', *CLASSES, 'bad_role', 'reserved_role']].sort_values(['group', 'capture']).reset_index(drop=True)
    return dict(tables=dict(closure_groups=tab, p3_pairs=P3, t1b_membership=Mr, p4_scope=A1, p4_cohort=A2), json=dict(allocation=alloc, p3_proposal=p3, t1b_feasibility=t1bf, t1b_proposal=t1bp, p4_proposal=p4, p2_capability=p2, summary=summ))
