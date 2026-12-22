"""Stage `prep_a13` (a13; Codex a12 review): CPU preparation from existing records only. No pixel, no network, no GPU / teacher, no exposure.

P1  Crop / face / rotation producer provenance of the two Apple 2021 crop routes (native archive sidecar = generation native_corpus; archive
    metadata JSON = generation acquisition_20260930), traced from the images ledger, the producer run records (status rows, done ledgers), the
    sidecar schemas, the producer source history and the live provider lens records:
      - the achieved-FOV part of the render is recomputed from the live lens parameters of every in-corpus panorama the a1 remote metadata
        returned (pinned parser) and compared with each view's recorded FOV;
      - what the records cannot establish is listed as residual uncertainty.
    Equal orientation values and an equal crop_version label never authorize a transfer. Because the records leave the render code state of the
    July native run unrecorded, an exact INDEPENDENT validation of the archive route (T1b) is frozen here before pixels: membership,
    protection, resources. It is not executed.
P2  Dry-run counts of the designed level label (acquisition.level_label) under the executed T1 record, plus a HYPOTHETICAL accepted archive-
    route extension. Status design_dry_run_not_promoted; nothing is written into a consumer.
P3  Exact candidate pair membership for a first correspondence tranche on Apple 2021 cross-day fit-list pairs. Two scopes (native route only,
    i.e. today's qualification; archive route conditional on P1). Whole-component protection, append-only roles and finite budgets. No pixels.
P4  The exact-id metadata scope of the Google captures at the planned settings and a fresh Google validation cohort, under the authorization
    ledger's remaining balance. No request.
P5  Specification of the evidential limits and a versioned, conservative event hierarchy (proposed, not applied). Creator / contributor blocks are
    never split, and nothing is certified by dates or sequences alone."""
import hashlib, json, math, subprocess, time, base64
from pathlib import Path
import numpy as np, pandas as pd
import pyarrow.dataset as ds, pyarrow.parquet as pq
from scipy.spatial import cKDTree
from scipy.stats import binom
from metadata_intake import closure as CL
from . import common as CO, exposure as EX, level_label as LV, providers as P, rotation as RO

STAGE = 'prep_a13'
OUTPUTS = dict(p1_provenance='p1_provenance.json', p1_fov_check='p1_fov_check.parquet', t1b_pool='t1b_pool.parquet', t1b_membership='t1b_membership.parquet', p1_proposal='p1_proposal.json',
               p2_dry_run='p2_dry_run.json', p3_pairs='p3_pairs.parquet', p3_proposal='p3_proposal.json', p4_scope='p4_scope.parquet', p4_cohort='p4_cohort.parquet', p4_proposal='p4_proposal.json',
               p5_event_hierarchy='p5_event_hierarchy.json', summary='summary.json')
CODE = {**{f'acquisition/{n}': CO.HERE / n for n in ('__init__.py', 'common.py', 'exposure.py', 'level_label.py', 'providers.py', 'rotation.py', 'transport.py', 'prep_a13.py')},
        **{f'metadata_intake/{n}': CO.LANE / 'metadata_intake' / n for n in ('__init__.py', 'common.py', 'closure.py', 'apple_tiles.py', 'fetch.py')}}
PACKAGES = ('acquisition', 'metadata_intake')
S = CO.Stage(STAGE, OUTPUTS, CODE, PACKAGES)
FACE_NAME = {0: 'back', 2: 'front', 1: 'left', 3: 'right'}


def _order(seed, key): return hashlib.sha256(f'{seed}|{key}'.encode()).hexdigest()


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
    src = pr['producer_source']; repo = Path(src['repository'])   # an external input (the live repository), never this stage's own source tree
    blob = subprocess.run(['git', '-C', str(repo), 'show', f'{src["commit"]}:{src["path"]}'], capture_output=True, check=True).stdout
    if hashlib.sha256(blob).hexdigest() != src['committed_sha256']: raise RuntimeError('committed producer source differs from its pin: refused')
    ident['producer_source'] = dict(repository=str(repo), commit=src['commit'], committed_sha256=src['committed_sha256'], working_sha256=src['working_sha256'])
    if CO.sha(repo / src['path']) != src['working_sha256']: raise RuntimeError('working producer source differs from its pin: refused')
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
    paths, ident = authenticate(recipe); entries, hstate = history_exact(recipe['exposure_history'])
    inputs = dict(identities=ident, exposure_history=hstate)
    rec = S.complete(sd, rsha, inputs, log)
    if rec is not None: return rec
    res = compute(paths, recipe, entries, log)
    for k, v in res['tables'].items(): CO.save_parquet(v, sd / OUTPUTS[k])
    for k, v in res['json'].items(): CO.save_json(sd / OUTPUTS[k], v)
    rec = S.write(sd, rsha, inputs, dict(summary=res['json']['summary'], seconds=round(time.time() - t0, 1)), log); log(json.dumps(res['json']['summary'], default=str)[:2500]); return rec


# ------------------------------------------------------------------------------------------------------------------------ helpers
def achieved_fov(fov_s, fov_h, cy):
    """reproject_fix._apple_face_to_rect_p achieved FOV (deg), rounded as the producer records it."""
    below = math.degrees(fov_h / 2 - cy); return round(min(2 * below * 0.95, math.degrees(fov_s) * 0.95, 72.0), 2)


def _groups(keys, comps, xy, link_m):
    edges = list(cKDTree(xy).query_pairs(float(link_m))) if len(keys) > 1 else []; first = {}
    for i, c in enumerate(comps):
        if c in first: edges.append((first[c], i))
        else: first[c] = i
    uf = CL.UF(len(keys))
    for a, b in edges: uf.union(a, b)
    root = np.array([uf.find(i) for i in range(len(keys))]); keys = np.asarray(keys); mins = {r: keys[root == r].min() for r in set(root)}
    return [mins[r] for r in root]


def _need(p, n_min, prob):
    return next(N for N in range(n_min, 50000) if binom.sf(n_min - 1, N, p) >= prob)


def _status_schemas(root):
    fs = sorted(Path(root).glob('status-*.parquet')); groups = {}
    for f in fs:
        k = '|'.join(pq.read_schema(f).names); g = groups.setdefault(k, dict(columns=pq.read_schema(f).names, files=0, first=f.name, last=f.name)); g['files'] += 1; g['last'] = f.name
    return dict(root=str(root), status_files=len(fs), file_list_sha256=CO.digest([f.name for f in fs]), schemas=list(groups.values()))


# ------------------------------------------------------------------------------------------------------------------------ compute
def compute(paths, recipe, entries, log=print):
    pr = recipe['prep']; d3 = CO.load_json(paths['d3_recipe']); thr = d3['camera']; lvl = float(pr['level_limit_deg'])
    S_ = pd.read_parquet(paths['settings_plan.settings']); sset = set(S_.setting.astype(int)); role = dict(zip(S_.setting.astype(int), S_.role))
    cap = pd.read_parquet(paths['m6.captures'], columns=['capture', 'provider', 'split', 'setting', 'e', 'n', 'm6_component', 'm6_quarantined', 'captured_at', 'campaign_key'])
    RE = pd.read_parquet(paths['m6.records'], columns=['observation_id', 'capture', 'provider', 'provider_id', 'apple_sidecar_source', 'resolve', 'face', 'heading_rad', 'pitch_rad', 'roll_rad', 'fov_deg_recorded', 'crop_version', 'captured_at'])
    Vw = pd.read_parquet(paths['m6.views'], columns=['observation_id', 'source_capture_group', 'provider', 'provider_id', 'provider_view', 'image_type', 'camera_e', 'camera_n', 'split'])
    OP = pd.read_parquet(paths['m6.ordered_pairs']); prot = CO.load_json(paths['m6.protocols'])
    C = pd.read_parquet(paths['provider_screen.candidates']); te = CO.load_json(paths['native_te.results'])
    closure = EX.Closure(cap.capture, cap.m6_component, cap.e, cap.n, float(pr['exposure_link_radius_m']), CO.M6_MANIFEST[:12]); pos = cap.set_index('capture')
    ex_units = {e['name']: set(e['units']) for e in entries}; exp_units = set().union(*ex_units.values())
    def cunits(c): return closure.units(c, float(pos.at[c, 'e']), float(pos.at[c, 'n']))
    plan_units = set()
    for c_ in cap[cap.setting.isin(sset)].capture: plan_units |= cunits(c_)
    for r in C[['provider', 'capture_key', 'e', 'n']].itertuples(index=False):
        if pd.notna(r.e) and pd.notna(r.n): plan_units |= closure.units(f'{r.provider}:{r.capture_key}', float(r.e), float(r.n))

    # ============================================================================================= P1: provenance
    L = ds.dataset(str(paths['images_ledger'])).to_table(columns=['observation_id', 'provider_id', 'generation', 'fov_source', 'fov_variant', 'metadata_provenance', 'archive_resolution', 'coordinate_source', 'stored_width', 'metadata_json'], filter=ds.field('provider') == 'apple').to_pandas()
    L['provider_id'] = L.provider_id.astype(str); Lr = L.merge(RE[['observation_id', 'apple_sidecar_source', 'resolve', 'captured_at']], on='observation_id', how='inner'); Lr = Lr[Lr.captured_at.astype(str).str.startswith('2021')]
    gen = [dict(route=a, generation=g, fov_source=f, metadata_provenance=str(m), archive_resolution=ar, coordinate_source=cs, stored_width=int(w), views=int(n)) for (a, g, f, m, ar, cs, w), n in Lr.fillna({'metadata_provenance': 'none'}).groupby(['apple_sidecar_source', 'generation', 'fov_source', 'metadata_provenance', 'archive_resolution', 'coordinate_source', 'stored_width']).size().items()]
    per_gen = L.groupby('provider_id').generation.nunique(); shared = int((per_gen > 1).sum())
    mods = P.pinned(P.pinned_digests()); pb = mods['lookaround.proto.GroundMetadataTile_pb2']
    rr = C[(C.provider == 'apple') & (C.origin == 'a1_remote_metadata')].drop_duplicates('capture_key'); builds = {}; lens_sets = {}
    for r in rr.itertuples(index=False):
        cm = [pb.CameraMetadata.FromString(base64.b64decode(x)) for x in json.loads(r.raw_cameras_b64)]
        fl = {int(c.camera_number): achieved_fov(float(c.lens_projection.fov_s), float(c.lens_projection.fov_h), float(c.lens_projection.cy)) for c in cm}
        builds.setdefault(str(r.provider_id), []).append(dict(build=str(r.build_id), fov=fl)); lens_sets.setdefault(tuple(fl.get(f) for f in range(4)), set()).add(str(r.provider_id))
    fc = RE[(RE.provider == 'apple') & RE.provider_id.astype(str).isin(set(builds))].copy(); fc['provider_id'] = fc.provider_id.astype(str)
    fc['live_builds'] = fc.provider_id.map(lambda p: len(builds[p])); fc['expected_fov_live'] = [json.dumps(sorted({b['fov'].get(int(f)) for b in builds[p]})) for p, f in zip(fc.provider_id, fc.face)]
    fc['matches_live_build'] = [any(abs(float(b['fov'].get(int(f), np.nan)) - float(v)) < 0.006 for b in builds[p]) for p, f, v in zip(fc.provider_id, fc.face, fc.fov_deg_recorded)]
    known = sorted({v for k in lens_sets for v in k if v is not None}); fc['matches_any_known_lens_set'] = [any(abs(float(v) - kv) < 0.006 for kv in known) for v in fc.fov_deg_recorded]
    FC = fc[['observation_id', 'capture', 'provider_id', 'apple_sidecar_source', 'resolve', 'face', 'fov_deg_recorded', 'live_builds', 'expected_fov_live', 'matches_live_build', 'matches_any_known_lens_set']].sort_values('observation_id').reset_index(drop=True)
    fsum = {f'{a}|{r_}': dict(views=int(len(g)), captures=int(g.capture.nunique()), match_live_build=int(g.matches_live_build.sum()), match_known_lens_set=int(g.matches_any_known_lens_set.sum())) for (a, r_), g in FC.groupby(['apple_sidecar_source', 'resolve'])}
    I = pd.read_parquet(paths['native_sidecar_index']); nkeys = {}
    for a, g in I.groupby('archive'):
        import os
        fd = os.open(a, os.O_RDONLY)
        try:
            for r in g.itertuples(index=False):
                b = os.pread(fd, int(r.size), int(r.offset_data))
                if hashlib.sha256(b).hexdigest() != r.sha256: raise RuntimeError(f'native sidecar {r.member} differs from its index digest: refused')
                k = '|'.join(sorted(json.loads(b))); nkeys[k] = nkeys.get(k, 0) + 1
        finally: os.close(fd)
    akeys = {}
    for s in L[L.generation == 'acquisition_20260930'].metadata_json.dropna():
        k = '|'.join(sorted(json.loads(s))); akeys[k] = akeys.get(k, 0) + 1
    src = pr['producer_source']; diff = subprocess.run(['git', '-C', str(src['repository']), 'diff', src['commit'], '--', src['path']], capture_output=True, text=True, check=True).stdout
    hunks = [l.split('@@')[-1].strip() for l in diff.splitlines() if l.startswith('@@')]; added_defs = [l[1:].strip().split('(')[0] for l in diff.splitlines() if l.startswith('+def ') or l.startswith('+    ap.add_argument')]
    runs = dict(native=_status_schemas(pr['run_records']['native_status']), acquisition=_status_schemas(pr['run_records']['acquisition_status']))
    p1 = dict(schema='a13-p1-provenance-v1', question='do the native-sidecar (native_corpus) and archive-metadata-JSON (acquisition_20260930) Apple 2021 crops share one crop / face / rotation producer and pixel transform?',
              ledger_routes=gen, panoramas_in_both_generations=shared,
              producer=dict(script=src['path'], evidence=['both run roots hold reproject_fix.py run state (done_panos.txt, status/status-*.parquet, attempts.json) and corrected-apple-NNNNNN.tar output under apple/fov_capped',
                                                            'the Apple render (_apple_face_to_rect_p) is a level reprojection from the lens parameters (fov_s, fov_h, cy); the recorded orientation is not applied to the pixels'],
                            source_history=dict(first_commit=src['commit'], first_commit_date=src['commit_date'], committed_sha256=src['committed_sha256'], working_sha256=src['working_sha256'], working_mtime=src['working_mtime'], uncommitted_hunks=hunks, uncommitted_additions=added_defs,
                                                reading='the acquisition run (2026-09-30 19:09 .. 10-01 05:20) used the committed version plus an uncommitted change saved 2026-09-30 18:43 that adds worklist / tar-directory / Google-radius plumbing only; the July native run (2026-07-15 .. 07-18) predates the first commit, so its code state is not recorded'),
                            run_records=runs, run_record_reading='the native pass wrote status rows under several schemas (attempts / last_error / donor columns added during the pass): the producer was edited while the native corpus was being produced; the acquisition pass wrote one schema family (the latest)'),
              sidecar_schemas=dict(native_sidecars_read=int(sum(nkeys.values())), native_key_sets=nkeys, acquisition_key_sets=akeys, shared_key_set_families=sorted(set(nkeys) & set(akeys)), only_native=sorted(set(nkeys) - set(akeys)), only_acquisition=sorted(set(akeys) - set(nkeys)),
                                   reading='both runs wrote the same two main key-set families; the acquisition run also wrote a qc_flags family and a family without pano_orientation, i.e. its sidecar writer differs from the native one'),
              achieved_fov=dict(rule='recorded achieved FOV vs reproject_fix formula min(2 deg(fov_h/2 - cy) 0.95, deg(fov_s) 0.95, 72) on the live lens parameters of each live build (pinned parser, a1 remote records)', by_route=fsum, known_lens_set_fovs=known, lens_sets=len(lens_sets),
                                reading='every archive-route view and 16 / 23 native-route views equal the formula on their current lens set; the 7 other native views (2 captures) equal the same formula on the second Apple 2021 lens set, i.e. the July run read another metadata revision of those panoramas (their orientation also differs by one raw unit): consistent with one FOV formula, with differing provider inputs'),
              resolved=False,
              residual_uncertainty=['the render code state of the July 2026 native run is unrecorded (pre-commit; the status writer changed during that pass), so an identical pixel transform cannot be authenticated from records',
                                    'no panorama exists in both generations, so no stored-crop byte comparison is possible without new pixel reads',
                                    'only the achieved-FOV part of the transform can be recomputed from metadata; the equirectangular paste and perspective resampling cannot',
                                    'provider metadata revisions differ between the runs for at least 2 native panoramas (lens set, one raw orientation unit)'],
              conclusion='P1 is NOT resolved by existing records; no domain transfer is proposed. An independent validation of the archive route (T1b) is frozen below for review')
    # ============================================================================================= P3 first (its units are reserved from T1b / P4)
    days_t1 = set(te['per_face']['back']['capture_days']); a21 = lambda s: s.astype(str).str.startswith('apple|2021')
    bf = RE[(RE.provider == 'apple') & (RE.resolve == 'metadata') & RE.face.isin([0, 2]) & (RE.crop_version == 2)].copy()
    tilt = [RO.face_tilt(FACE_NAME[int(f)], p_, r_) for f, p_, r_ in zip(bf.face, bf.pitch_rad, bf.roll_rad)]
    bf['level'] = [abs(a) <= lvl and abs(b) <= lvl for a, b in tilt]; bf['t1_day'] = bf.captured_at.astype(str).str[:10].isin(days_t1)
    bf = bf[bf.level & bf.t1_day & np.isfinite(bf.heading_rad.astype(float)) & np.isfinite(bf.fov_deg_recorded.astype(float))]
    has_native = set(bf.capture[bf.apple_sidecar_source == 'native_archive_sidecar']); has_any = set(bf.capture)
    fitlist = {p: set(prot[p]['fit']) for p in ('represented', 'excluded_settings')}
    X = OP[OP.pair_id.isin(fitlist['represented'] | fitlist['excluded_settings']) & a21(OP.context_campaign) & a21(OP.target_campaign) & (OP.qualification == 'not_checked')].copy()
    X['in_represented_fit'] = X.pair_id.isin(fitlist['represented']); X['in_excluded_fit'] = X.pair_id.isin(fitlist['excluded_settings'])
    X['scope_native_only'] = X.context.isin(has_native) & X.target.isin(has_native); X['scope_archive_conditional'] = X.context.isin(has_any) & X.target.isin(has_any)
    X['unordered'] = [CO.digest(sorted([a, b])) for a, b in zip(X.context, X.target)]
    cu = {c: cunits(c) for c in set(X.context) | set(X.target)}
    X['meets_exposure'] = [bool((cu[a] | cu[b]) & exp_units) for a, b in zip(X.context, X.target)]
    X['component_key'] = ['|'.join(sorted({str(pos.at[a, 'm6_component']), str(pos.at[b, 'm6_component'])})) for a, b in zip(X.context, X.target)]
    X['split_context'] = X.context.map(pos.split); X['split_target'] = X.target.map(pos.split)
    X['roles_fit_only'] = X.split_context.isin(['train', 'val']) & X.split_target.isin(['train', 'val'])
    X['eligible_native_only'] = X.scope_native_only & ~X.meets_exposure & X.roles_fit_only; X['eligible_archive_conditional'] = X.scope_archive_conditional & ~X.meets_exposure & X.roles_fit_only
    p3c = pr['p3']; X['order'] = X.component_key.map(lambda k: _order(p3c['seed'], k)); X = X.sort_values(['order', 'unordered', 'pair_id']).reset_index(drop=True)
    sel = {}
    for scope in ('native_only', 'archive_conditional'):
        e = X[X[f'eligible_{scope}']]; taken, n = set(), 0
        for k, g in e.groupby('order', sort=True):   # whole components only
            u = set(g.unordered)
            if n + len(u) > int(p3c['max_unordered_pairs']): continue
            taken |= u; n += len(u)
        X[f'tranche_{scope}'] = X[f'eligible_{scope}'] & X.unordered.isin(taken); sel[scope] = taken
    p3_units = set()
    for a, b in zip(X[X.eligible_archive_conditional].context, X[X.eligible_archive_conditional].target): p3_units |= cu[a] | cu[b]
    p3_cols = ['pair_id', 'unordered', 'context', 'target', 'setting', 'dist_m', 'date_gap_days', 'context_campaign', 'target_campaign', 'context_component', 'target_component', 'component_key', 'split_context', 'split_target', 'in_represented_fit', 'in_excluded_fit', 'qualification',
               'scope_native_only', 'scope_archive_conditional', 'meets_exposure', 'roles_fit_only', 'eligible_native_only', 'eligible_archive_conditional', 'order', 'tranche_native_only', 'tranche_archive_conditional']
    P3 = X[p3_cols]; bfv = bf.groupby('capture').observation_id.apply(lambda s: sorted(s)).to_dict()
    def _p3_budget(scope):
        t = X[X[f'tranche_{scope}']]; caps_ = set(t.context) | set(t.target); views = sum(len(bfv.get(c, [])) for c in caps_)
        return dict(unordered_pairs=int(t.unordered.nunique()), ordered_pairs=int(len(t)), captures=len(caps_), components=int(t.component_key.nunique()), back_front_views=int(views), settings=int(t.setting.nunique()),
                    represented_fit=int(t.in_represented_fit.sum()), excluded_fit=int(t.in_excluded_fit.sum()), local_pixel_reads=int(views), cpu_seconds_forecast=round(views * float(p3c['seconds_per_view']), 1), feature_bytes_forecast=int(views * int(p3c['feature_bytes_per_view'])))
    p3 = dict(schema='a13-p3-proposal-v1', status='frozen candidate membership; NOT released; no pixel read',
              population='untested (not_checked) Apple 2021 x Apple 2021 cross-day ordered pairs of the accepted m6 fit lists (represented and / or excluded) whose both endpoints carry own-record back / front crop_version 2 views on the T1 days within the 3 deg level limit',
              scopes=dict(native_only=dict(rule='both endpoints have such a view on the native-sidecar route (today\'s qualification)', candidates=int(X.scope_native_only.sum()), eligible=int(X.eligible_native_only.sum()), tranche=_p3_budget('native_only')),
                          archive_conditional=dict(rule='both endpoints have such a view on either route; usable ONLY if P1 is resolved in favour of the archive route (accepted T1b or an accepted, evidenced extension)', candidates=int(X.scope_archive_conditional.sum()), eligible=int(X.eligible_archive_conditional.sum()), tranche=_p3_budget('archive_conditional'))),
              protection=dict(whole_components='pairs are taken by whole component key (the m6 final components of both endpoints), in seeded order sha256(seed | component key); a component exceeding the remaining cap is skipped, never split', roles='fit-list pairs only, both endpoints train / val; roles are recorded and never changed (append-only); no evaluation or held capture',
                              exposure='pairs whose endpoints meet any existing exposure unit are not eligible (a registration would refuse); the tranche registers its own entry before pixels; its units are reserved from T1b and the P4 cohort', check='the accepted d3 correspondence check with its unchanged minima; every failed or geometric-only result is preserved'),
              budgets=dict(max_unordered_pairs=int(p3c['max_unordered_pairs']), basis=f'{p3c["seconds_per_view"]} s / view and {p3c["feature_bytes_per_view"]} feature bytes / view (a12 T1 measurement)', network=0, gpu=0),
              yield_statement='no yield is forecast or claimed; observed class rates remain heuristics (A10-P1)')
    # ============================================================================================= P1 independent validation (T1b): archive route
    t1b = pr['t1b']; ar = RE[(RE.provider == 'apple') & (RE.apple_sidecar_source == 'archive_metadata_json') & (RE.resolve == 'metadata') & (RE.crop_version == 2) & RE.face.isin([0, 2]) & RE.captured_at.astype(str).str.startswith('2021')].copy()
    ar = ar[np.isfinite(ar.heading_rad.astype(float)) & np.isfinite(ar.pitch_rad.astype(float)) & np.isfinite(ar.roll_rad.astype(float)) & np.isfinite(ar.fov_deg_recorded.astype(float))]
    ar['fov_known'] = [any(abs(float(v) - kv) < 0.006 for kv in known) for v in ar.fov_deg_recorded]; ar = ar[ar.fov_known]
    capsA = sorted(set(ar.capture)); cA = pos.loc[capsA]
    why = {}
    for c_ in capsA:
        u = cunits(c_); w = []
        if str(cA.at[c_, 'split']) not in ('train', 'val'): w.append('role is not train / val')
        if bool(cA.at[c_, 'm6_quarantined']): w.append('m6 quarantine')
        if u & exp_units: w.append('shares a unit with an exposure entry')
        if u & plan_units: w.append('shares a unit with the 55-setting population')
        if u & p3_units: w.append('shares a unit with the reserved P3 candidates')
        why[c_] = '; '.join(w)
    TP = pd.DataFrame(dict(capture=capsA, e=cA.e.values, n=cA.n.values, comp=cA.m6_component.astype(str).values, split=cA.split.values)); TP['excluded_reasons'] = TP.capture.map(why); TP['fresh'] = TP.excluded_reasons == ''
    bs = float(t1b['block_m']); TP['block'] = [f'{int(math.floor(e / bs))}:{int(math.floor(n / bs))}' for e, n in zip(TP.e, TP.n)]   # allocation unit (dense pool: <= 15 m chaining would merge whole road networks)
    vf = ar.groupby('capture').face.apply(lambda s: sorted({int(x) for x in s})).to_dict()
    fr = TP[TP.fresh].reset_index(drop=True); pinst = []
    if len(fr) > 1:
        for a, b in cKDTree(fr[['e', 'n']].to_numpy(float)).query_pairs(float(t1b['pair_max_m'])):
            d = math.hypot(fr.e[a] - fr.e[b], fr.n[a] - fr.n[b])
            if d < float(t1b['pair_min_m']): continue
            for f in sorted(set(vf[fr.capture[a]]) & set(vf[fr.capture[b]])): pinst.append(dict(face=f, a=fr.capture[a], b=fr.capture[b], dist_m=d))
    PI = pd.DataFrame(pinst, columns=['face', 'a', 'b', 'dist_m']); TP['back_views'] = TP.capture.map(lambda c_: int(0 in vf.get(c_, ()))); TP['front_views'] = TP.capture.map(lambda c_: int(2 in vf.get(c_, ())))
    TP['order'] = TP.block.map(lambda b_: _order(t1b['seed'], b_)); TP = TP.sort_values(['order', 'capture']).reset_index(drop=True)
    ta_need = {f: _need(t1b['ta_yield'][FACE_NAME[f]], int(thr['absolute_azimuth']['min_pairs_per_face']), float(t1b['pass_probability'])) for f in (0, 2)}
    ta_total = _need(float(np.mean([t1b['ta_yield']['back'], t1b['ta_yield']['front']])), int(thr['absolute_azimuth']['min_pairs']), float(t1b['pass_probability']))
    te_need = {f: _need(t1b['te_yield'][FACE_NAME[f]], int(thr['tilt']['min_faces']), float(t1b['pass_probability'])) for f in (0, 2)}
    adj = {}
    for r in PI.itertuples(index=False): adj.setdefault(r.a, []).append((r.b, r.face)); adj.setdefault(r.b, []).append((r.a, r.face))
    chosen = {0: set(), 2: set()}; inst, views_ = {0: 0, 2: 0}, {0: 0, 2: 0}
    def face_met(f): return inst[f] >= ta_need[f] and views_[f] >= te_need[f]
    def met(): return face_met(0) and face_met(2) and inst[0] + inst[2] >= ta_total
    for _, gg in TP[TP.fresh].groupby('order', sort=True):   # whole blocks in seeded order; each face fills its own requirement (only the needed face is read)
        if met(): break
        for f in (0, 2):
            if face_met(f) and inst[0] + inst[2] >= ta_total: continue
            add = [c_ for c_ in gg.capture if f in vf.get(c_, ())]
            if len(chosen[0] | chosen[2] | set(add)) > int(t1b['max_captures']): continue
            for c_ in add:
                chosen[f].add(c_); views_[f] += 1
                for o, ff in adj.get(c_, ()):
                    if ff == f and o in chosen[f] and o != c_: inst[f] += 1
    took = sorted(chosen[0] | chosen[2]); TP['selected_back'] = TP.capture.isin(chosen[0]); TP['selected_front'] = TP.capture.isin(chosen[2])
    TB = ar[((ar.face == 0) & ar.capture.isin(chosen[0])) | ((ar.face == 2) & ar.capture.isin(chosen[2]))][['observation_id', 'capture', 'face', 'captured_at', 'heading_rad', 'pitch_rad', 'roll_rad', 'fov_deg_recorded', 'apple_sidecar_source', 'resolve', 'crop_version']].copy()
    lg = ds.dataset(str(paths['images_ledger'])).to_table(columns=['observation_id', 'pixel_sha256', 'payload_archive', 'payload_offset', 'payload_size'], filter=ds.field('observation_id').isin(TB.observation_id.tolist())).to_pandas()
    TB = TB.merge(lg, on='observation_id', how='left').merge(TP[['capture', 'block', 'split', 'order']], on='capture', how='left'); TB['face_name'] = TB.face.astype(int).map(FACE_NAME)
    TB = TB.merge(Vw[['observation_id', 'camera_e', 'camera_n']], on='observation_id', how='left').sort_values(['order', 'capture', 'face']).reset_index(drop=True)
    if TB.payload_archive.isna().any(): raise RuntimeError('a T1b view has no images-ledger payload: refused')
    t1b_units = sorted(closure.units_of(TB[['capture', 'camera_e', 'camera_n']].drop_duplicates('capture'), capture_col='capture', group_col='__none__')) if len(TB) else []
    if set(t1b_units) & (exp_units | p3_units): raise RuntimeError('T1b units meet an exposure entry or the P3 reserve: refused')
    days_b = sorted(set(TB.captured_at.astype(str).str[:10]))
    p1p = dict(schema='a13-p1-validation-proposal-v1', name='T1b_archive_route_back_front_TA_TE', status='PROPOSED; frozen before pixels; NOT released',
               purpose='an independent validation of the archive-metadata-JSON Apple 2021 crop route under the UNCHANGED d3 criteria (own TA + own TE per face), instead of any transfer from the native route',
               domain='Apple 2021, archive metadata JSON route, own record (resolve == metadata), crop_version 2, recorded FOV equal to the producer formula on a known Apple 2021 lens set; back / front; qualification would cover the tested days only',
               membership=dict(captures=int(TB.capture.nunique()), blocks=int(TB.block.nunique()), views=int(len(TB)), views_by_face={FACE_NAME[int(f)]: int(n) for f, n in TB.face.value_counts().items()},
                               roles=TB.drop_duplicates('capture').split.value_counts().astype(int).to_dict(), days=days_b, digest=CO.digest(dict(views=TB.observation_id.tolist(), pixels=TB.pixel_sha256.tolist(), blocks=sorted(set(TB.block)))), dependence_units=len(t1b_units), dependence_units_digest=CO.digest(t1b_units)),
               requirements=dict(ta_pair_instances_needed={FACE_NAME[f]: int(v) for f, v in ta_need.items()}, ta_total_instances_needed=int(ta_total), te_views_needed={FACE_NAME[f]: int(v) for f, v in te_need.items()},
                                 reached=dict(ta_pair_instances={FACE_NAME[f]: int(v) for f, v in inst.items()}, views={FACE_NAME[f]: int(v) for f, v in views_.items()}), requirements_met=bool(met()),
                                 shortfall={k: v for k, v in dict(**{f'ta_{FACE_NAME[f]}': ta_need[f] - inst[f] for f in (0, 2)}, ta_total=ta_total - inst[0] - inst[2], **{f'te_{FACE_NAME[f]}': te_need[f] - views_[f] for f in (0, 2)}).items() if v > 0},
                                 rule=f'smallest prefix of whole {t1b["block_m"]:.0f} m blocks (seeded order sha256(seed | block)) whose counts reach N with P(Binomial(N, p) >= minimum) >= {t1b["pass_probability"]}; p = the a1 admitted-match yield per face (TA) and the a12 T1 estimator-ok yield per face (TE); a resource forecast, not a threshold'),
               pool=dict(eligible_captures=int(len(TP)), fresh=int(TP.fresh.sum()), fresh_back_views=int(TP[TP.fresh].back_views.sum()), fresh_front_views=int(TP[TP.fresh].front_views.sum()), fresh_pair_instances={FACE_NAME[int(f)]: int(n) for f, n in PI.face.value_counts().items()}, excluded=TP[~TP.fresh].excluded_reasons.str.split('; ').explode().value_counts().astype(int).to_dict(),
                         route_face_counts=ar.groupby('face').size().rename(lambda f: FACE_NAME[int(f)]).astype(int).to_dict()),
               protection=dict(rule='each capture fresh by its own dependence units (capture, final component and every final component within 15 m) against every exposure entry (incl. T1), the 55-setting population and the reserved P3 candidates; train / val roles only; no quarantine; allocation by whole 250 m blocks', exposure='a fresh entry registered before the first pixel (native_te-style gate)'),
               tests=dict(TA='the a1 absolute-azimuth test on same-face 2..15 m pairs of the membership (west-positive H1 reading fixed by a1; d3 absolute_azimuth thresholds)', TE='the d3 tilt test (>= 100 estimator-ok faces; hypot of the median absolute pitch and roll residuals <= 1.0 deg; share within 3 deg >= 0.8)', qualification='per face: own fresh TA AND own fresh TE on this route; never pooled with native or a1 results'),
               resources=dict(local_pixel_reads=int(len(TB)), payload_bytes=int(TB.payload_size.sum()), cpu_seconds_forecast=round(len(TB) * float(t1b['seconds_per_view']), 1), feature_bytes_forecast=int(len(TB) * int(t1b['feature_bytes_per_view'])), matching='same-face pair matching on the bound features (CPU)', network=0, gpu=0),
               stops=['refuse before any pixel if the exposure history is not at its pin or a unit meets an entry', 'a decode mismatch is refused and counted, never replaced', 'one evaluation per face and test; no replacement draw; no threshold change'],
               build='execution would need a reviewed stage (native_te extended by the a1 TA scorer on this membership); not built in a13')
    # ============================================================================================= P2 dry run (no promotion)
    qual = LV.qualification_from(te); setv = RE[RE.capture.isin(set(cap[cap.setting.isin(sset)].capture)) & (RE.provider == 'apple')].copy()
    lab_now = LV.label(setv, qual, lvl); lab_ext = LV.label(setv, qual, lvl, dict(route='archive_metadata_json', accepted=True, review_sha256='HYPOTHETICAL-not-reviewed'))
    p2 = dict(schema='a13-p2-dry-run-v1', status='design_dry_run_not_promoted', qualification=qual, level_limit_deg=lvl, setting_apple_views=int(len(setv)),
              under_executed_record=dict(level_qualified=int((lab_now.label == 'level_qualified').sum()), refusals=lab_now[lab_now.label == 'refused'].reason.str.replace(r'\(.*\)', '', regex=True).value_counts().astype(int).to_dict()),
              under_hypothetical_archive_extension=dict(level_qualified=int((lab_ext.label == 'level_qualified').sum()), note='HYPOTHETICAL: no extension is accepted; this count only sizes P1'),
              statement='no label is written into any consumer; promotion would be a separate reviewed consumer-bridge version after P1')
    # ============================================================================================= P4 Google
    p4c = pr['p4']; gs = cap[(cap.provider == 'google') & cap.setting.isin(sset)].copy(); gs['plan_role'] = gs.setting.map(role)
    G1 = gs.merge(Vw[Vw.provider == 'google'].drop_duplicates('source_capture_group')[['source_capture_group', 'provider_id']].rename(columns=dict(source_capture_group='capture')), on='capture', how='left')
    G1 = G1[['capture', 'provider_id', 'setting', 'plan_role', 'split', 'captured_at', 'm6_component']].assign(scope='planned_setting_capture', request='exact-id provider metadata (orientation) refresh', max_attempts=int(p4c['max_attempts'])).sort_values(['setting', 'capture']).reset_index(drop=True)
    gv = Vw[Vw.provider == 'google']; gvf = gv.groupby('source_capture_group').provider_view.apply(lambda s: sorted(set(s))).to_dict(); gpid = gv.drop_duplicates('source_capture_group').set_index('source_capture_group').provider_id
    gc = cap[(cap.provider == 'google') & ~cap.setting.isin(sset) & cap.split.isin(['train', 'val']) & ~cap.m6_quarantined.astype(bool)].copy()
    t1b_set = set(t1b_units); ok = []
    for c_ in gc.capture:
        u = cunits(c_); ok.append(not (u & (exp_units | plan_units | p3_units | t1b_set)))
    gc = gc[np.array(ok, bool)].copy(); gc['group'] = _groups(gc.capture.values, gc.m6_component.astype(str).values, gc[['e', 'n']].to_numpy(float), float(p4c['group_link_m'])) if len(gc) else []
    gp = []
    if len(gc) > 1:
        xy = gc[['e', 'n']].to_numpy(float); cc = gc.capture.values
        for a, b in cKDTree(xy).query_pairs(float(p4c['pair_max_m'])):
            d = math.hypot(*(xy[a] - xy[b]))
            if d >= float(p4c['pair_min_m']) and set(gvf.get(cc[a], [])) & set(gvf.get(cc[b], [])): gp.append(gc.group.iloc[a])
    gc['paired'] = gc.group.isin(set(gp)); gc['order'] = gc.group.map(lambda g_: _order(p4c['seed'], g_)); gc = gc.sort_values(['order', 'capture'])
    rem = int(p4c['authorization_remaining_attempts']); cap_n = min(int(p4c['max_cohort_captures']), rem // int(p4c['max_attempts']) - len(G1)); took = []
    for _, gg in gc[gc.paired].groupby('order', sort=True):
        if len(took) + len(gg) > cap_n: continue
        took += list(gg.capture)
    G2 = gc[gc.capture.isin(set(took))][['capture', 'split', 'captured_at', 'm6_component', 'group', 'e', 'n']].copy(); G2['provider_id'] = G2.capture.map(gpid); G2['views'] = G2.capture.map(lambda c_: '|'.join(gvf.get(c_, [])))
    G2 = G2.assign(scope='fresh_validation_cohort', request='exact-id provider metadata (orientation) refresh', max_attempts=int(p4c['max_attempts'])).reset_index(drop=True)
    p4 = dict(schema='a13-p4-proposal-v1', status='designed; NO request is sent; execution needs review and a release',
              scope_a=dict(rule='every Google capture of the 55 planned settings', captures=int(len(G1)), by_role=G1.plan_role.value_counts().astype(int).to_dict()),
              cohort=dict(rule='Google m6 captures outside the planned settings, train / val, not quarantined, fresh against every exposure entry, the planned population, the P3 reserve and T1b; whole groups (final component + 15 m) holding a 2..15 m pair with a shared provider view; seeded group order', captures=int(len(G2)), groups=int(G2.group.nunique()), eligible_fresh=int(len(gc)), eligible_paired=int(gc.paired.sum())),
              requests=dict(endpoint='the accepted exact-id Google photometa refresh (exact_refresh stage, a5 pattern)', per_capture=1, max_attempts=int(p4c['max_attempts']), max_wire_bytes_per_attempt=int(p4c['max_bytes_per_attempt']), max_decoded_bytes_per_attempt=int(p4c['max_bytes_per_attempt']),
                            expected_attempts=int(len(G1) + len(G2)), worst_case_attempts=int(int(p4c['max_attempts']) * (len(G1) + len(G2))), authorization_remaining_attempts=rem, within_budget=bool(int(p4c['max_attempts']) * (len(G1) + len(G2)) <= rem)),
              validation_design=dict(TA='order-free absolute azimuth on same-view 2..15 m Google pairs of the cohort: provider heading + the producer face yaw vs the essential-matrix bearing (d3 absolute_azimuth thresholds)', TE='only if the producer applies no levelling and the refreshed record carries pitch / roll: the d3 tilt test per view direction; otherwise reported as not applicable',
                                     conventions='the Google face / yaw convention is fixed from the producer source (reproject_fix google path) before any pixel; never chosen from validation scores', pixels='corpus Google crops of the cohort (local), only after the refresh and a separate release'),
              statement='an exact-id refresh never re-identifies a panorama: an id mismatch or missing orientation is recorded as missing, not substituted')
    # ============================================================================================= P5 event hierarchy (specification)
    p5 = dict(schema='a13-p5-event-hierarchy-v1', status='PROPOSED specification; not applied; current campaign certification stays 0',
              levels=['provider (organisation)', 'contributor / creator block (accepted m5 / m6 conservative dependence block; NEVER split)', 'acquisition run / session (recorded run identifier with a documented producer contract, or a reviewed reconstruction)', 'capture event (one panorama / photograph at one time)', 'view (face / crop)'],
              rules=['a run / session is nested inside exactly one contributor block; a reconstruction never crosses or splits a block', 'effective support for uncertainty is counted at the contributor-block level unless a reviewed amendment states otherwise; run counts are reported beside it, never instead of it',
                     'dates, upload sequences, provider build ids or capture-day proxies never certify a run by themselves', 'a reconstructed run needs: capture timestamps with stated precision and time basis; a device / rig / operator association; geographic and time continuity under a stated rule over a complete (or bounded-gap) record; and evidence for its boundaries',
                     'conflicting or missing fields stay recorded as conflicting / missing; nothing is defaulted', 'the hierarchy is versioned (event_hierarchy_v1); any change is a new version with its own review; earlier roles and forbidden links are preserved'],
              current_evidence=dict(apple=dict(timestamps='ms (UTC epoch), recorded', device_association='missing (no vehicle / rig / run field)', continuity='provisional chains computable (a11: 2 s / 40 m rule)', verdict='reconstruction incomplete: no device association; stays inferred'),
                                    google=dict(timestamps='month', device_association='missing', verdict='no reconstruction possible'), mapillary=dict(timestamps='ms, device clock', device_association='make / model recorded; creator is a contributor', sequence='upload unit', verdict='sequence alone never certifies a run'),
                                    flickr_commons=dict(timestamps='EXIF local time, zone unrecorded', verdict='owner / attribution is a contributor, not a trip')),
              what_would_change_it=['a provider field recording a run / vehicle identifier with a documented contract', 'an own documented collection (operator log, device id, continuous timestamps)', 'a reviewed amendment that accepts a specific reconstruction rule with stated gaps and conservative block-level support'])
    summ = dict(p1=dict(resolved=False, panoramas_in_both_generations=shared, achieved_fov=fsum, sidecar_key_sets_only_acquisition=len(p1['sidecar_schemas']['only_acquisition']), t1b=p1p['membership'], t1b_requirements_reached=p1p['requirements']['reached'], t1b_requirements_met=p1p['requirements']['requirements_met'], t1b_shortfall=p1p['requirements']['shortfall']),
                p2=dict(under_executed_record=p2['under_executed_record']['level_qualified'], under_hypothetical_extension=p2['under_hypothetical_archive_extension']['level_qualified']),
                p3={k: dict(candidates=v['candidates'], eligible=v['eligible'], tranche=v['tranche']) for k, v in p3['scopes'].items()}, p4=dict(scope_a=p4['scope_a']['captures'], cohort=p4['cohort']['captures'], requests=p4['requests']),
                p5=p5['status'], exposure_entries=[e['name'] for e in entries], wording='the tilt statistic is the hypot of the median absolute pitch residual and the median absolute roll residual (not a median of per-image hypot values)')
    return dict(tables=dict(p1_fov_check=FC, t1b_pool=TP, t1b_membership=TB, p3_pairs=P3, p4_scope=G1, p4_cohort=G2), json=dict(p1_provenance=p1, p1_proposal=p1p, p2_dry_run=p2, p3_proposal=p3, p4_proposal=p4, p5_event_hierarchy=p5, summary=summ))
