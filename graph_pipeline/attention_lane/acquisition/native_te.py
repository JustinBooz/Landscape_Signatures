"""Stages `native_te_preflight` / `native_te` (a11; Codex a10 review: CPU build and synthetic certification released, T1 pixels NOT released). The fresh,
fixed-estimator tilt test (TE) of the native 2021 Apple rig, back (face 0) and front (face 2), on EXACTLY the frozen a10 T1 membership.

  * native_te_preflight (recipe stage 'preflight', pixels_released false). Authenticates every input:
      - the a10 gap_plan record frozen in generations/a10, its T1 membership and tranche outputs;
      - the reviewed membership digest and dependence-units digest;
      - the a1 r3 native_camera record (a1 generation), the m6 captures (closure), the d3 thresholds and the images ledger.
    It then recomputes the whole-component exposure units (capture, final m6 component, every final component within the link radius) and the test
    identity. It checks:
      - the exposure history: read-only, exactly at its pin, no T1 unit met by any entry;
      - resources: bulk free space, every archive present with each member inside its tar, the queried producer runtime;
      - the thresholds against d3.
    It writes the exact producer item list and a preflight record. No exposure is registered and no pixel is read.
  * native_te (stage 'run', pixels_released true). The execution recipe is made by the checked maker from the reviewed base and differs only in
    EXECUTION_FIELDS. Before any write the gate verifies:
      - the release flag;
      - the reviewed base;
      - the preflight record: this code, outputs per receipt, passed, same identity and units;
      - CUDA_VISIBLE_DEVICES == '' (no GPU);
      - the resources.
    Then, under the held history lock, it:
      - registers the fresh entry BEFORE the first pixel (an identical re-registration recovers; any overlap with another test refuses);
      - runs the accepted producer (encounter_data.camera.produce_features: bound decoder runtime, ledger-digest check with refusal, SIFT,
        vertical-vanishing tilt; resumable by verified shards);
      - reads features only through the bound reader;
      - scores TE per face with the accepted tilt_scores / tilt_supported and the unchanged d3 thresholds.
Outcome rules:
  * one evaluation per face;
  * views refused for a decode mismatch, or unreadable, are counted and never replaced (no replacement draw);
  * the a1 TE stays separate and is never pooled;
  * per-face qualification under the d3 anchor rule is the face's own a1 r3 TA support AND its own fresh T1 TE support, restricted to the tested
    native domain and the T1 capture days;
  * no automatic domain extension, no threshold change, no experiment role."""
import copy, fcntl, json, math, os, shutil, time
from pathlib import Path
import numpy as np, pandas as pd
from encounter_data import camera as CM
from . import common as CO, exposure as EX

CODE = {'acquisition/__init__.py': CO.HERE / '__init__.py', 'acquisition/common.py': CO.HERE / 'common.py', 'acquisition/exposure.py': CO.HERE / 'exposure.py', 'acquisition/native_te.py': CO.HERE / 'native_te.py',
        **{f'metadata_intake/{n}': CO.LANE / 'metadata_intake' / n for n in ('__init__.py', 'common.py')}, **{f'encounter_data/{n}': CO.LANE / 'encounter_data' / n for n in ('__init__.py', 'common.py', 'camera.py', 'effective.py')}}
PACKAGES = ('acquisition', 'metadata_intake', 'encounter_data')
S_PRE = CO.Stage('native_te_preflight', dict(preflight='preflight.json', items='items.parquet'), CODE, PACKAGES)
S_RUN = CO.Stage('native_te', dict(test_identity='test_identity.json', exposure='exposure.json', features_manifest='features_manifest.json', tilt='tilt.parquet', results='results.json'), CODE, PACKAGES)
EXECUTION_FIELDS = ('stage', 'pixels_released', 'reviewed_base', 'preflight_record')
FACE_NAME = {0: 'back', 2: 'front', 1: 'left', 3: 'right'}
COHORT = 't1_fresh_tilt_validation'


class PixelsNotReleased(RuntimeError): pass


# ------------------------------------------------------------------------------------------------------------------------ bounded history locking
_HELD = set()   # history lock files this process currently holds


class BoundedHistory(EX.History):
    """EX.History with a BOUNDED, non-re-entrant lock acquisition (Codex a11 progress finding: a synthetic observer reopening the history inside
    execute deadlocked on its own flock, which belongs to the open file description, not the process). A lock this process already holds refuses at
    once; a lock held elsewhere is retried non-blocking until timeout_s, then refuses. The accepted exposure module is unchanged."""
    def __init__(self, root, anchors=(), timeout_s=60.0, poll_s=0.2):
        super().__init__(root, anchors); self.timeout_s, self.poll_s, self._lkp = float(timeout_s), float(poll_s), None

    def __enter__(self):
        self.root.parent.mkdir(parents=True, exist_ok=True); p = str((self.root.parent / f'.{self.root.name}.lock').resolve())
        if p in _HELD: raise EX.HistoryRefused(f'exposure history lock {p} is already held by this process: re-entrant acquisition refused (it would wait on itself)')
        fh = open(p, 'w'); t0 = time.monotonic()
        while True:
            try: fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB); break
            except BlockingIOError:
                if time.monotonic() - t0 >= self.timeout_s: fh.close(); raise EX.HistoryRefused(f'exposure history lock {p} not acquired within {self.timeout_s:.0f} s (held by another process): refused')
                time.sleep(self.poll_s)
        self._lk, self._lkp = fh, p; _HELD.add(p); return self

    def __exit__(self, *a):
        if self._lkp: _HELD.discard(self._lkp); self._lkp = None
        super().__exit__(*a)


def open_history_bounded(cfg, timeout_s):
    """As EX.open_history (validated chain and anchors, extending the pinned state; never initializes) with the bounded lock."""
    H = BoundedHistory(cfg['root'], cfg.get('anchors', ()), timeout_s); H.__enter__()
    try:
        if not H.exists(): raise EX.HistoryRefused(f'exposure history {H.root} is missing although required: refused')
        H.load()
        if not H.has_prefix(cfg['expected']): raise EX.HistoryRefused(f'exposure history does not extend the recipe-pinned state ({cfg["expected"]["events"]} events): refused')
    except BaseException: H.__exit__(); raise
    return H


# ------------------------------------------------------------------------------------------------------------------------ authentication
def accepted_record(pin, name):
    """(paths, identity) of a stage record frozen in its accepted / submitted generation: bulk record == frozen copy; outputs == receipt == frozen copy."""
    g = Path(pin['generation']); mp = g / 'source_manifest.json'
    if CO.sha(mp) != pin['manifest_sha256']: raise RuntimeError(f'{name}: generation manifest {mp} differs from its pinned digest: refused')
    man = CO.load_json(mp)['files']; rel = pin['frozen_record']; rp = Path(pin['record'])
    if man.get(rel) is None or CO.sha(rp) != man[rel]: raise RuntimeError(f'{name}: stage record {rp} is not the record frozen in its generation ({rel}): refused')
    r = CO.load_json(rp)['receipt']
    if r['stage'] != pin['stage']: raise RuntimeError(f'{name}: record of stage {r["stage"]}, expected {pin["stage"]}: refused')
    paths, outs = {}, {}
    for k, e in r['outputs'].items():
        f = rp.parent / e['path']; h = CO.sha(f); fr = str(Path(rel).parent / e['path'])
        if h != e['sha256'] or (fr in man and man[fr] != h): raise RuntimeError(f'{name}: output {k} differs from its receipt / frozen copy: refused')
        paths[k] = f; outs[k] = h
    return paths, dict(record_sha256=man[rel], generation=str(g), generation_manifest_sha256=pin['manifest_sha256'], outputs=outs)


def authenticate(recipe):
    nt = recipe['native_te']; paths, ident = {}, {}
    p, i = accepted_record(nt['plan'], 'gap_plan'); paths['t1_membership'] = p['t1_membership']; paths['tranche'] = p['tranche']; ident['plan'] = i
    tr = CO.load_json(p['tranche'])['smallest_useful_next_tranche']
    for k in ('membership_digest', 'dependence_units_digest'):
        if tr[k] != nt['expected'][k]: raise RuntimeError(f'the plan\'s T1 {k} differs from the reviewed one: refused')
    p, i = accepted_record(nt['native_camera'], 'native_camera'); paths['a1_results'] = p['results']; ident['a1_native_camera'] = i
    p, i = CO.authenticate_m6({'captures': recipe['m6']['consume']['captures']}); paths['m6_captures'] = p['captures']; ident['m6'] = dict(manifest=CO.M6_MANIFEST, consumed=i)
    g = Path(recipe['d3']['generation']); man = CO.load_json(g / 'source_manifest.json')
    if CO.sha(g / 'source_manifest.json') != recipe['d3']['source_manifest_sha256'] or CO.sha(g / recipe['d3']['recipe']) != man['files'][recipe['d3']['recipe']]: raise RuntimeError('d3 recipe not attested: refused')
    paths['d3_recipe'] = g / recipe['d3']['recipe']; ident['d3_recipe'] = man['files'][recipe['d3']['recipe']]
    for k, path in CO.authenticate_files(nt['files']).items(): paths[k] = path; ident[k] = nt['files'][k]['sha256']
    return paths, ident


def membership(path, expected_digest, images_ledger):
    """The frozen T1 membership, its digest re-checked, with absolute archive paths (the images ledger's directory, as the a1 panel built them)."""
    T = pd.read_parquet(path)
    if CO.digest(dict(views=T.observation_id.tolist(), pixels=T.pixel_sha256.tolist(), groups=sorted(set(T.group)))) != expected_digest: raise RuntimeError('T1 membership digest differs from the reviewed one: refused')
    T = T.copy(); T['archive_path'] = [str(Path(images_ledger).parent / a) for a in T.payload_archive]; return T


def items_of(T):
    return [dict(key=str(r.observation_id), archive_path=str(r.archive_path), offset_data=int(r.payload_offset), size=int(r.payload_size), expected_pixel_sha256=str(r.pixel_sha256), fov_deg=float(r.fov_deg_recorded), face_name=str(r.face_name), pitch=float(r.pitch_rad), roll=float(r.roll_rad))
            for r in T.sort_values('observation_id').itertuples(index=False)]


def units_of(T, closure):
    """Whole-component exposure units of the T1 captures, exactly as the plan computed them (closure units at the view positions, no panel-group unit)."""
    return sorted(closure.units_of(T[['source_capture_group', 'camera_e', 'camera_n']].drop_duplicates('source_capture_group'), group_col='__none__'))


def closure_of(cap_path, link_radius_m):
    C = pd.read_parquet(cap_path, columns=['capture', 'm6_component', 'e', 'n'])
    return EX.Closure(C.capture, C.m6_component, C.e, C.n, float(link_radius_m), CO.M6_MANIFEST[:12]), dict(m6_manifest=CO.M6_MANIFEST, final_component='m6_component', link_radius_m=float(link_radius_m))


def test_identity(ident, nt, units, binding, tilt_cfg):
    return CO.digest(dict(plan=ident['plan'], membership=nt['expected']['membership_digest'], units=CO.digest(units), faces=nt['faces'], thresholds=tilt_cfg, code=CO.code_hashes(CODE), feature_binding=binding['sha256'], domain=nt['domain'], mode='fresh'))


def recipe_core(recipe):
    r = copy.deepcopy(recipe)
    for k in EXECUTION_FIELDS: r['native_te'].pop(k, None)
    return r


# ------------------------------------------------------------------------------------------------------------------------ checks
def resource_checks(T, res, disk_usage=shutil.disk_usage):
    """Bulk free space (floor + forecast) and every archive member inside an existing tar; nothing is read from the members."""
    free = disk_usage(res['bulk_root']).free; need = int(res['min_free_gib'] * 2 ** 30) + int(res['forecast_bytes']); bad = []
    for a, g in T.groupby('archive_path'):
        if not Path(a).is_file(): bad.append(f'{a}: missing'); continue
        if int((g.payload_offset.astype(np.int64) + g.payload_size.astype(np.int64)).max()) > Path(a).stat().st_size: bad.append(f'{a}: a member lies beyond the archive end')
    return dict(ok=bool(free >= need and not bad), bulk_free_bytes=int(free), required_bytes=need, archives=int(T.archive_path.nunique()), archive_problems=bad)


def history_extension(H, expected, tid):
    """The history must extend its pin by nothing except this test's own registration (resume); any other later event refuses."""
    if not H.has_prefix(expected): raise EX.HistoryRefused('exposure history does not extend the pinned state: refused')
    for ev in H.events[int(expected['events']):]:
        if not (ev['event'] == 'register' and ev['entry']['test_identity'] == tid): raise EX.HistoryRefused(f'exposure history holds a later event other than this test\'s own registration ({ev.get("name")}): the fresh pool may be stale: refused (re-plan)')


def entry_of(tid, T, units, cev, extra=None):
    caps = sorted(set(T.source_capture_group))
    return dict(schema='a11-exposure-entry-v1', name=f't1_native_te_{tid[:16]}', test_identity=tid, mode='fresh', reanalysis_of=None, new_pixel_reads=True, captures=caps, views=int(len(T)), units=list(units), cohorts={COHORT: caps}, closure=cev, **(extra or {}))


# ------------------------------------------------------------------------------------------------------------------------ scoring
def score(Tt, faces, cfg, verified):
    """Per-face TE under the unchanged d3 criteria on estimator-ok rows of verified views only (accepted tilt_scores / tilt_supported)."""
    ok = Tt[Tt.est_ok & Tt.observation_id.isin(verified)] if len(Tt) else Tt; out = {}
    for f in faces:
        t = ok[ok.face == f] if len(ok) else ok; te = CM.tilt_scores(t); te['supported'] = CM.tilt_supported(te, cfg)
        te['median_residual_hypot_deg'] = math.hypot(te['median_abs_pitch_residual_deg'], te['median_abs_roll_residual_deg']) if te.get('faces') else None; out[FACE_NAME[f]] = te
    return out


def qualify(te, a1, faces, domain, days):
    """d3 anchor rule per face: own a1 r3 TA support AND own fresh T1 TE support; the a1 TE is reported separately, never pooled."""
    out = {}
    for f in faces:
        n = FACE_NAME[f]; ta = bool(a1['per_face'][n]['ta_supported'])
        out[n] = dict(ta_supported_a1_r3=ta, ta_basis='a1 r3 reanalysis of the frozen a1 holdout (unchanged)', te_fresh_t1=te[n], te_a1_preserved=dict(faces=a1['per_face'][n]['tilt_faces'], median_residual_hypot_deg=a1['per_face'][n]['tilt_median_residual_deg'], share_within_3deg=a1['per_face'][n]['tilt_share_within_3deg'], supported=a1['per_face'][n]['tilt_supported'], statement='the failed a1 result, preserved separately; never pooled with T1'),
                      general_rotation_qualified_d3_anchor_rule=bool(ta and te[n]['supported']), domain=domain, capture_days=days)
    return out


# ------------------------------------------------------------------------------------------------------------------------ preflight / execution cores
def preflight(ctx, sd, rsha, inputs, log=print):
    sd.mkdir(parents=True, exist_ok=True); rec = S_PRE.complete(sd, rsha, inputs, log)
    if rec is not None: return rec
    H = BoundedHistory(ctx['history']['root'], ctx['history'].get('anchors', ()), ctx['lock_timeout_s']); H.__enter__()
    try:
        H.load(); st = H.state(); at_pin = st == dict(events=int(ctx['history']['expected']['events']), head=ctx['history']['expected']['head']); hits = sorted(e['name'] for e in H.entries() if set(e['units']) & set(ctx['units']))
    finally: H.__exit__()
    res = resource_checks(ctx['T'], ctx['resources'], ctx.get('disk_usage', shutil.disk_usage)); rt_ok = ctx['binding']['runtime'].get('python') == CM.PINNED_PYTHON
    checks = dict(history_at_pin=at_pin, history_state=st, units_met_by_entries=hits, resources=res, producer_runtime=ctx['binding']['runtime'], producer_runtime_pinned=rt_ok, thresholds_equal_d3=ctx['thresholds_equal_d3'], membership_digest=ctx['membership_digest'], units_digest=CO.digest(ctx['units']))
    passed = bool(at_pin and not hits and res['ok'] and rt_ok and ctx['thresholds_equal_d3'])
    pre = dict(schema='a11-native-te-preflight-v1', passed=passed, test_identity=ctx['tid'], entry_name=f't1_native_te_{ctx["tid"][:16]}', units=len(ctx['units']), views=int(len(ctx['T'])), captures=int(ctx['T'].source_capture_group.nunique()),
               views_by_face={FACE_NAME[int(f)]: int(n) for f, n in ctx['T'].face.value_counts().items()}, checks=checks, cuda_visible_devices_now=os.environ.get('CUDA_VISIBLE_DEVICES'), pixels_read=0, exposure_registered=False,
               statement='preflight only: no exposure is registered and no pixel is read; the run stage requires this record, the reviewed base recipe and the release flag')
    CO.save_json(sd / S_PRE.outputs['preflight'], pre); CO.save_parquet(pd.DataFrame(ctx['items']), sd / S_PRE.outputs['items'])
    rec = S_PRE.write(sd, rsha, inputs, dict(preflight=dict(passed=passed, test_identity=ctx['tid'], units_digest=CO.digest(ctx['units']))), log); log(f'native_te preflight: passed={passed}'); return rec


def execute(ctx, sd, rsha, inputs, log=print):
    """Register before pixels, produce, score; resumable. ctx: T, items, units, tid, cev, history (cfg with expected), cfg (d3 camera with 'tilt'), faces, a1,
    domain, days, workers, resources, binding, producer, lock_timeout_s, entry_extra. The history lock is held (bounded acquisition) from the
    registration check to the receipt; nothing inside may reopen it."""
    sd.mkdir(parents=True, exist_ok=True)
    res = resource_checks(ctx['T'], ctx['resources'], ctx.get('disk_usage', shutil.disk_usage))
    if not res['ok']: raise RuntimeError(f'resource check failed before registration: {res}: refused')
    H = open_history_bounded(ctx['history'], ctx['lock_timeout_s'])
    try:
        history_extension(H, ctx['history']['expected'], ctx['tid'])
        rec = S_RUN.complete(sd, rsha, inputs, log)
        if rec is not None: EX.require_registered(H, ctx['tid'], ctx['units']); return rec
        entry, how, hits = EX.register(H, entry_of(ctx['tid'], ctx['T'], ctx['units'], ctx['cev'], ctx.get('entry_extra')))   # BEFORE the first pixel
        CO.save_json(sd / S_RUN.outputs['test_identity'], dict(test_identity=ctx['tid'], mode='fresh', fresh_validation=True, faces=[FACE_NAME[f] for f in ctx['faces']], thresholds=ctx['cfg']['tilt'], domain=ctx['domain'], code=CO.code_hashes(CODE), feature_binding=ctx['binding']['sha256'], units_digest=CO.digest(ctx['units'])))
        CO.save_json(sd / S_RUN.outputs['exposure'], dict(entry, history=dict(root=str(H.root), state=H.state()), registration=how, prior_overlapping_entries=hits)); log(f'exposure {how}: {entry["name"]} ({len(entry["captures"])} captures, {len(entry["units"])} units)')
        res2 = resource_checks(ctx['T'], ctx['resources'], ctx.get('disk_usage', shutil.disk_usage))
        if not res2['ok']: raise RuntimeError(f'resource check failed before the first pixel: {res2}: refused (the registration stands; resume the same membership)')
        fdir = sd / 'features'; _, prod = ctx['producer'](ctx['items'], fdir, ctx['workers'], log)
        ids = {it['key']: CM.item_identity(it) for it in ctx['items']}
        F = CM.Features(fdir, set(ids), identities=ids, binding=ctx['binding'])
        verified = sorted(k for k in ids if k in F and F[k][3]); refused = sorted(set(ids) - set(verified))
        CO.save_json(sd / S_RUN.outputs['features_manifest'], dict(schema='a11-native-te-features-v1', features_dir=str(fdir), binding=ctx['binding'], shards={f.name: dict(npz=CO.sha(f), sidecar=CO.sha(CM.sidecar_path(f))) for f in sorted(fdir.glob('features_*.npz'))},
                                                                    produced=prod['produced'], reused=prod['reused'], views=len(ids), verified=len(verified), refused=refused, refusal_rule='a view whose bound decode differs from its ledger digest (or is unreadable) gets no features and no tilt; it is counted and never replaced'))
        T = ctx['T']; recs = T.assign(day=T.captured_at.astype(str).str[:10], face=T.face.astype(int), camera_cohort=COHORT, pitch=T.pitch_rad, roll=T.roll_rad, resolve='metadata')[['observation_id', 'day', 'face', 'camera_cohort', 'pitch', 'roll', 'resolve']]
        Tt = CM.tilt_table(F, recs); te = score(Tt, ctx['faces'], ctx['cfg'], set(verified))
        q = qualify(te, ctx['a1'], ctx['faces'], ctx['domain'], ctx['days'])
        out = dict(schema='a11-native-te-results-v1', test_identity=ctx['tid'], mode='fresh', fresh_validation=True, cohort=COHORT, views=len(ids), verified=len(verified), refused=len(refused), estimator_ok={n: int(v.get('faces', 0)) for n, v in te.items()},
                   per_face=q, faces_general_rotation_qualified_d3_anchor_rule=sorted(n for n, v in q.items() if v['general_rotation_qualified_d3_anchor_rule']), thresholds=ctx['cfg']['tilt'], thresholds_unchanged=True,
                   statement='one evaluation per face under the unchanged d3 criteria; the a1 TE is separate and never pooled; qualification only for the tested native domain and T1 capture days; no domain extension, no experiment role')
        CO.save_parquet(Tt, sd / S_RUN.outputs['tilt']); CO.save_json(sd / S_RUN.outputs['results'], out)
        rec = S_RUN.write(sd, rsha, inputs, dict(results=dict(verified=len(verified), refused=len(refused), estimator_ok=out['estimator_ok'], qualified=out['faces_general_rotation_qualified_d3_anchor_rule'])), log); log(json.dumps(rec['results'])); return rec
    finally: H.__exit__()


# ------------------------------------------------------------------------------------------------------------------------ release gate
def gate(recipe, tid, units):
    """Before any write: release, reviewed base (only EXECUTION_FIELDS differ), the reviewed preflight (this code, outputs per receipt, passed, same identity / units), no GPU."""
    nt = recipe['native_te']
    if nt.get('stage') != 'run' or nt.get('pixels_released') is not True: raise PixelsNotReleased('T1 pixels are not released (stage run + pixels_released true required): refused before any registration or pixel')
    rb = nt.get('reviewed_base') or {}
    if not rb.get('path') or CO.sha(rb['path']) != rb.get('sha256'): raise RuntimeError('the reviewed base recipe is missing or differs from its pin: refused')
    base = CO.load_json(rb['path'])
    if base['native_te'].get('pixels_released') is not False or base['native_te'].get('stage') != 'preflight': raise RuntimeError('the reviewed base must be the unreleased preflight recipe: refused')
    if recipe_core(base) != recipe_core(recipe):
        a, b = recipe_core(base), recipe_core(recipe); diff = sorted({k for k in set(a['native_te']) | set(b['native_te']) if a['native_te'].get(k) != b['native_te'].get(k)} | {k for k in set(a) | set(b) if k != 'native_te' and a.get(k) != b.get(k)})
        raise RuntimeError(f'the execution recipe differs from the reviewed base beyond the release fields: {diff}: refused')
    pr = nt.get('preflight_record') or {}
    if not pr.get('path') or CO.sha(pr['path']) != pr.get('sha256'): raise RuntimeError('the preflight record is missing or differs from its pin: refused')
    p = Path(pr['path']); r = CO.load_json(p)
    if r['receipt']['stage'] != S_PRE.name or r['receipt']['code'] != CO.code_hashes(CODE): raise RuntimeError('the preflight record was produced by another stage / code: refused (run a new preflight)')
    for k, e in r['receipt']['outputs'].items():
        if CO.sha(p.parent / e['path']) != e['sha256']: raise RuntimeError(f'preflight output {k} differs from its receipt: refused')
    if r['recipe_sha256'] != rb['sha256']: raise RuntimeError('the preflight was not made under the reviewed base recipe: refused')
    pre = CO.load_json(p.parent / r['receipt']['outputs']['preflight']['path'])
    if not pre['passed']: raise RuntimeError('the reviewed preflight did not pass: refused')
    if pre['test_identity'] != tid or pre['checks']['units_digest'] != CO.digest(units): raise RuntimeError('the live test identity / units differ from the reviewed preflight (code, runtime, inputs or membership drifted): refused')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '': raise RuntimeError('CUDA_VISIBLE_DEVICES must be set to the empty string (CPU only, no GPU): refused')
    return dict(reviewed_base=rb, preflight_record=pr)


# ------------------------------------------------------------------------------------------------------------------------ stage entry
def run(recipe, rsha, out, log=print, workers=None):
    CO.import_closure(CODE, PACKAGES); nt = recipe['native_te']; stage = nt.get('stage')
    if stage not in ('preflight', 'run'): raise RuntimeError(f'unknown native_te stage {stage}: refused')
    paths, ident = authenticate(recipe)
    T = membership(paths['t1_membership'], nt['expected']['membership_digest'], paths['images_ledger'])
    if sorted({int(f) for f in T.face}) != sorted(int(f) for f in nt['faces']): raise RuntimeError('T1 views are not exactly the registered faces: refused')
    closure, cev = closure_of(paths['m6_captures'], nt['exposure_link_radius_m']); units = units_of(T, closure)
    if CO.digest(units) != nt['expected']['dependence_units_digest']: raise RuntimeError('recomputed T1 dependence units differ from the reviewed plan: refused')
    d3cam = CO.load_json(paths['d3_recipe'])['camera']; eq = d3cam['tilt'] == nt['thresholds']
    if not eq: raise RuntimeError('recipe thresholds differ from the accepted d3 tilt thresholds: refused (thresholds unchanged)')
    binding = CM.feature_binding(); tid = test_identity(ident, nt, units, binding, d3cam['tilt']); items = items_of(T)
    a1 = CO.load_json(paths['a1_results'])['native_domain_qualification']; days = sorted(set(T.captured_at.astype(str).str[:10]))
    inputs = dict(identities=ident, test_identity=tid, units_digest=CO.digest(units), feature_binding=binding['sha256'], history_pin=recipe['exposure_history']['expected'])
    ctx = dict(T=T, items=items, units=units, tid=tid, cev=cev, history=recipe['exposure_history'], cfg=dict(tilt=d3cam['tilt']), faces=[int(f) for f in nt['faces']], a1=a1, domain=nt['domain'], days=days, workers=int(workers or nt['workers']),
               resources=nt['resources'], lock_timeout_s=float(nt['resources']['history_lock_timeout_s']), binding=binding, producer=CM.produce_features, membership_digest=nt['expected']['membership_digest'], thresholds_equal_d3=eq, entry_extra=dict(plan=ident['plan']['record_sha256'], membership_digest=nt['expected']['membership_digest']))
    if stage == 'preflight':
        if nt.get('pixels_released') is not False: raise RuntimeError('a preflight recipe must carry pixels_released false: refused')
        return preflight(ctx, Path(out) / S_PRE.name, rsha, inputs, log)
    rel = gate(recipe, tid, units); inputs['release'] = rel
    return execute(ctx, Path(out) / S_RUN.name, rsha, inputs, log)
