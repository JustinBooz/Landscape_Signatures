"""Stages `t1b_front_preflight` / `t1b_front` (a15; Codex a14 review: CPU adapter build, synthetic certification and metadata preflight released;
T1b pixels NOT released). The fresh validation of the Apple 2021 ARCHIVE-METADATA route, FRONT face only, on EXACTLY the frozen a14 registered
membership:
  * 668 front views read, 76 complete allocation groups, 1,098 reserved captures;
  * own fresh TA (order-free absolute azimuth) on the exact frozen list of 2,277 same-group 2..15 m front pairs;
  * own fresh TE (tilt);
  * the unchanged d3 criteria and the a1-fixed reading.

  * t1b_front_preflight (stage 'preflight', pixels_released false). Authenticates every input:
      - the a14 prep record frozen in generations/a14 (membership, proposal, closure / reservation table);
      - the reviewed digests (views, reserved captures, dependence units, pair list);
      - the a1 r3 native_camera record (the fixed reading), the m6 captures, d3, the images ledger and the cost evidence.
    It recomputes, from metadata only, the reservation's dependence units (every reserved capture, read or not), the exact pair list and the test
    identity. It checks:
      - the exposure history: read-only, exactly at its pin, no reservation unit met by any entry;
      - resources: bulk free space against floor + forecast; every archive present with each member inside its tar; the queried producer
        runtime; the CPU / RAM admission (bounded workers, the central RAM gate's need from measured peaks);
      - the thresholds against d3.
    It writes the producer items, the pair list, the reservation and a preflight record with a per-phase resource ledger. No exposure is
    registered and no pixel is read.
  * t1b_front (stage 'run', pixels_released true). The execution recipe differs from the reviewed base only in EXECUTION_FIELDS. The gate is the
    accepted native_te gate logic: release, reviewed base, preflight record (this code, outputs per receipt, passed, same identity / units / pairs),
    CUDA_VISIBLE_DEVICES == ''. Then, under the bounded history lock, it:
      - registers ONE fresh entry covering the ENTIRE reservation (all 1,098 captures' units) BEFORE the first pixel. An identical
        re-registration recovers; any overlap refuses;
      - runs the accepted bound producer (decode digest check with refusal, SIFT, tilt; resumable by verified shards);
      - reads features only through the bound reader. A feature record missing for a produced view, or a shard corrupted after production,
        refuses;
      - matches the exact pair list with the accepted matcher (effective support) in bounded CPU workers, into digest-bound resumable chunks. An
        incomplete chunk is recomputed; a corrupt chunk, or one bound to other features / pairs / matcher code, refuses;
      - scores TE and TA with the accepted functions.
Outcome rules:
  * one evaluation; refused or unreadable views are counted and never replaced;
  * failed pairs and failed criteria are preserved;
  * front qualification (d3 anchor rule) = own fresh TA under the a1-fixed reading AND own fresh TE, for the tested archive-route contract and its
    estimator-ok days only;
  * no pooling with any native result, no promotion, no domain extension (that needs a separate reviewed artifact)."""
import copy, json, math, os, shutil, time
from pathlib import Path
import numpy as np, pandas as pd
from encounter_data import camera as CM
from . import common as CO, exposure as EX, native_te as NT

CODE = {**{f'acquisition/{n}': CO.HERE / n for n in ('__init__.py', 'common.py', 'exposure.py', 'native_te.py', 't1b_front.py')},
        **{f'metadata_intake/{n}': CO.LANE / 'metadata_intake' / n for n in ('__init__.py', 'common.py')}, **{f'encounter_data/{n}': CO.LANE / 'encounter_data' / n for n in ('__init__.py', 'common.py', 'camera.py', 'effective.py')}}
PACKAGES = ('acquisition', 'metadata_intake', 'encounter_data')
S_PRE = CO.Stage('t1b_front_preflight', dict(preflight='preflight.json', items='items.parquet', pairs='pairs.parquet', reservation='reservation.parquet'), CODE, PACKAGES)
S_RUN = CO.Stage('t1b_front', dict(test_identity='test_identity.json', exposure='exposure.json', features_manifest='features_manifest.json', tilt='tilt.parquet', matches='matches.parquet', azimuth_observations='azimuth_observations.parquet', results='results.json'), CODE, PACKAGES)
EXECUTION_FIELDS = ('stage', 'pixels_released', 'reviewed_base', 'preflight_record')
FACE_NAME = NT.FACE_NAME
COHORT = 't1b_fresh_archive_front_validation'
MAX_ABS_CY = 0.5   # the a1 TA admission rule on the matcher's c_y (unchanged)


class PixelsNotReleased(RuntimeError): pass


# ------------------------------------------------------------------------------------------------------------------------ authentication
def authenticate(recipe):
    t = recipe['t1b_front']; paths, ident = {}, {}
    p, i = NT.accepted_record(t['prep'], 'prep_a14'); paths.update(membership=p['t1b_membership'], proposal=p['t1b_proposal'], closure_groups=p['closure_groups']); ident['prep'] = i
    p, i = NT.accepted_record(t['native_camera'], 'native_camera'); paths['a1_results'] = p['results']; ident['a1_native_camera'] = i
    p, i = CO.authenticate_m6({'captures': recipe['m6']['consume']['captures']}); paths['m6_captures'] = p['captures']; ident['m6'] = dict(manifest=CO.M6_MANIFEST, consumed=i)
    g = Path(recipe['d3']['generation']); man = CO.load_json(g / 'source_manifest.json')
    if CO.sha(g / 'source_manifest.json') != recipe['d3']['source_manifest_sha256'] or CO.sha(g / recipe['d3']['recipe']) != man['files'][recipe['d3']['recipe']]: raise RuntimeError('d3 recipe not attested: refused')
    paths['d3_recipe'] = g / recipe['d3']['recipe']; ident['d3_recipe'] = man['files'][recipe['d3']['recipe']]
    for k, path in CO.authenticate_files(t['files']).items(): paths[k] = path; ident[k] = t['files'][k]['sha256']
    return paths, ident


def membership(path, expected, images_ledger):
    """The frozen front membership: digest, view / capture / group counts and the single face re-checked; absolute archive paths."""
    T = pd.read_parquet(path)
    if CO.digest(dict(views=T.observation_id.tolist(), pixels=T.pixel_sha256.tolist(), groups=sorted(set(T.group)))) != expected['membership_digest']: raise RuntimeError('T1b membership digest differs from the reviewed one: refused')
    if (len(T), T.capture.nunique(), T.group.nunique()) != (expected['views'], expected['read_captures'], expected['groups']) or set(T.face.astype(int)) != {2}: raise RuntimeError('T1b membership counts / face differ from the reviewed proposal: refused')
    T = T.copy(); T['archive_path'] = [str(Path(images_ledger).parent / a) for a in T.payload_archive]; T['face_name'] = T.face.astype(int).map(FACE_NAME); T['source_capture_group'] = T.capture; return T


def reservation(closure_groups_path, T, expected):
    """The complete reservation: every capture of the reserved groups (role t1b), read or not."""
    G = pd.read_parquet(closure_groups_path, columns=['capture', 'provider', 'group', 'reserved_role']); R = G[G.reserved_role == 't1b'].copy()
    if CO.digest(sorted(R.capture)) != expected['reserved_captures_digest'] or len(R) != expected['reserved_captures']: raise RuntimeError('T1b reservation differs from the reviewed one: refused')
    if set(R.group) != set(T.group) or not set(T.capture) <= set(R.capture): raise RuntimeError('T1b membership is not inside its complete reserved groups: refused')
    full = G[G.group.isin(set(R.group))]
    if not (full.reserved_role == 't1b').all(): raise RuntimeError('a reserved group is not reserved whole for T1b: refused')
    R['read'] = R.capture.isin(set(T.capture)); return R.sort_values(['group', 'capture']).reset_index(drop=True)


def units_of(R, cap_path, closure):
    """Dependence units of the ENTIRE reservation at the m6 capture positions (read captures share them: view position == capture position)."""
    C = pd.read_parquet(cap_path, columns=['capture', 'e', 'n']).set_index('capture').loc[R.capture]
    return sorted(set().union(*[closure.units(c, float(e), float(n)) for c, e, n in zip(C.index, C.e, C.n)]))


def pairs_of(T, cap_path, rule):
    """The exact pair list: front views, both captures in one allocation group, capture distance in [min_m, max_m] (m6 positions), ordered by capture keys."""
    from scipy.spatial import cKDTree
    C = pd.read_parquet(cap_path, columns=['capture', 'e', 'n']).set_index('capture'); V = T.sort_values('capture').reset_index(drop=True); xy = C.loc[V.capture][['e', 'n']].to_numpy(float); rows = []
    for a, b in sorted(cKDTree(xy).query_pairs(float(rule['max_m']))):
        va, vb = V.iloc[a], V.iloc[b]; d = math.hypot(*(xy[b] - xy[a]))
        if d < float(rule['min_m']) or va.group != vb.group or int(va.face) != int(vb.face): continue
        rows.append(dict(view_a=va.observation_id, view_b=vb.observation_id, capture_a=va.capture, capture_b=vb.capture, face=int(va.face), face_name=FACE_NAME[int(va.face)], group=va.group, dist_m=d, phi_ab_deg=math.degrees(math.atan2(xy[b][0] - xy[a][0], xy[b][1] - xy[a][1])) % 360.0,
                         heading_a=float(va.heading_rad), heading_b=float(vb.heading_rad), dheading_deg=float(CM.wrap_deg(math.degrees(vb.heading_rad - va.heading_rad))), day_a=str(va.captured_at)[:10], day_b=str(vb.captured_at)[:10], fov_a=float(va.fov_deg_recorded), fov_b=float(vb.fov_deg_recorded)))
    P = pd.DataFrame(rows)
    if len(P): P.insert(0, 'pair_id', [CO.digest([a, b])[:20] for a, b in zip(P.view_a, P.view_b)])
    return P


def pairs_digest(P): return CO.digest(P[['pair_id', 'view_a', 'view_b']].values.tolist()) if len(P) else CO.digest([])


def test_identity(ident, t, units, pdig, binding):
    return CO.digest(dict(prep=ident['prep']['record_sha256'], membership=t['expected']['membership_digest'], reservation=t['expected']['reserved_captures_digest'], units=CO.digest(units), pairs=pdig, faces=t['faces'], thresholds=t['thresholds'], reading=t['reading'],
                          code=CO.code_hashes(CODE), feature_binding=binding['sha256'], domain=t['domain'], mode='fresh'))


def recipe_core(recipe):
    r = copy.deepcopy(recipe)
    for k in EXECUTION_FIELDS: r['t1b_front'].pop(k, None)
    return r


def resource_ledger(t, n_views, n_pairs):
    """Per-phase CPU / RAM / storage forecast from the recipe's measured cost evidence (never a threshold)."""
    c = t['resources']['cost']; w = int(t['workers']); mw = int(t['match_workers'])
    prod_s = n_views * float(c['producer_seconds_per_view']); match_cpu = n_pairs * float(c['match_seconds_per_pair_max']); match_wall = match_cpu / max(1, mw)
    ram = float(c['producer_peak_rss_gib']) * w + float(c['match_peak_rss_gib_per_worker']) * mw + float(c['driver_rss_gib'])
    return dict(producer=dict(views=n_views, workers=w, cpu_seconds=round(prod_s, 1), basis=c['producer_basis']), matching=dict(pairs=n_pairs, workers=mw, cpu_seconds=round(match_cpu, 1), wall_seconds=round(match_wall, 1), basis=c['match_basis']),
                scoring=dict(cpu_seconds=round(float(c['scoring_seconds']), 1)), ram_peak_gib_forecast=round(ram, 2), ram_gate_need_gib=int(t['resources']['ram_gate']['need_gib']), ram_gate_covers_forecast=bool(ram <= float(t['resources']['ram_gate']['need_gib'])),
                storage_bytes_forecast=int(t['resources']['forecast_bytes']), gpu=0, network=0)


# ------------------------------------------------------------------------------------------------------------------------ matching (exact pairs, bounded, resumable)
def match_binding(F, fdir, P):
    from encounter_data import effective as EF
    return dict(schema='a15-t1b-match-binding-v1', matcher=dict(version=EF.VERSION, camera_py=CO.sha(Path(CM.__file__)), effective_py=CO.sha(Path(EF.__file__))), features={f.name: CO.sha(f) for f in sorted(Path(fdir).glob('features_*.npz'))}, pairs=pairs_digest(P))


def _init(sub):
    import cv2
    cv2.setNumThreads(1); CM._init_feats(sub)


def match_pairs(P, F, fdir, cdir, workers, chunk, log=print, pool_factory=None):
    """Match the exact pair list in chunks of `chunk` pairs with `workers` CPU processes. A chunk is a parquet + binding sidecar written
    atomically, the sidecar last:
      * a parquet without sidecar is incomplete and recomputed;
      * a sidecar whose parquet is missing, whose digest differs, or which names other features / pairs / matcher code refuses.
    Returns the full match table in pair order."""
    import multiprocessing as mp
    cdir = Path(cdir); cdir.mkdir(parents=True, exist_ok=True); mb = match_binding(F, fdir, P); n_chunks = (len(P) + int(chunk) - 1) // int(chunk)
    extra = sorted(p.name for p in cdir.glob('chunk_*.json') if int(p.stem.split('_')[1]) >= n_chunks)
    if extra: raise RuntimeError(f'matching cache holds chunks beyond the pair list ({extra[:3]}): refused (changed input)')
    done, todo = {}, []
    for i in range(n_chunks):   # verify every cached chunk BEFORE any matching
        sub = P.iloc[i * int(chunk):(i + 1) * int(chunk)]; f = cdir / f'chunk_{i:04d}.parquet'; sc = f.with_suffix('.json'); ids = CO.digest(sub.pair_id.tolist())
        if sc.exists():
            s = CO.load_json(sc)
            if not f.exists(): raise RuntimeError(f'matching cache {f.name} is missing although its sidecar exists: refused')
            if s.get('binding') != mb or s.get('pair_ids') != ids: raise RuntimeError(f'matching cache {f.name} was made for other features / pairs / matcher code: refused (changed input)')
            if CO.sha(f) != s.get('sha256'): raise RuntimeError(f'matching cache {f.name} differs from its binding digest: refused (corrupt)')
            done[i] = pd.read_parquet(f); continue
        if f.exists(): f.unlink()   # incomplete (no sidecar): recomputed
        todo.append((i, sub, f, sc, ids))
    need = sorted({k for _, sub, *_ in todo for k in (*sub.view_a, *sub.view_b)}); miss = [k for k in need if k not in F]
    if miss: raise RuntimeError(f'{len(miss)} pair endpoints have no feature record: refused (missing features)')
    pool = None
    try:
        if todo and pool_factory is None:   # spawn: workers never inherit the parent's thread / OpenCV state (fork after cv2 use can deadlock)
            pool = mp.get_context('spawn').Pool(int(workers), initializer=_init, initargs=({k: F[k] for k in need},))
        for i, sub, f, sc, ids in todo:
            items = [(r.view_a, r.view_b, float(r.fov_a), float(r.fov_b)) for r in sub.itertuples(index=False)]; t1 = time.time()
            res = pool_factory(items, {k: F[k] for it in items for k in it[:2]}) if pool_factory is not None else pool.map(CM._match_pooled, items, chunksize=4)
            M = pd.concat([sub.reset_index(drop=True), pd.DataFrame(res)], axis=1); tmp = f.with_suffix('.parquet.tmp'); M.to_parquet(tmp, index=False); os.replace(tmp, f)
            st = sc.with_suffix('.json.tmp'); st.write_text(json.dumps(dict(schema='a15-t1b-match-chunk-v1', chunk=i, pair_ids=ids, n=len(sub), sha256=CO.sha(f), binding=mb, seconds=round(time.time() - t1, 2)))); os.replace(st, sc)
            done[i] = M; log(f'matching: chunk {i} ({len(sub)} pairs) in {time.time() - t1:.1f} s')
    finally:
        if pool is not None: pool.close(); pool.join()
    return (pd.concat([done[i] for i in range(n_chunks)], ignore_index=True) if n_chunks else pd.DataFrame()), mb


# ------------------------------------------------------------------------------------------------------------------------ scoring
def ta_front(M, reading, thr, faces):
    """Own TA per tested face under the a1-fixed reading: matcher ok, >= min_inliers effective inliers, |c_y| <= 0.5 (a1 rule); observations by the
    accepted azimuth_observations / azimuth_scores. A face is supported when, under the FIXED reading, its own per-face criteria hold (>= min_pairs_per_face
    observations, median and share), the fixed reading holds >= min_pairs observations of the tested faces, and the best reading is the fixed one."""
    Mok = M[M.ok & (M.n_inl >= thr['min_inliers']) & (np.abs(M.cy) <= MAX_ABS_CY)] if len(M) else M
    O = CM.azimuth_observations(Mok.rename(columns=dict(capture_a='pano_a', capture_b='pano_b')).assign(cohort=COHORT)) if len(Mok) else pd.DataFrame(columns=['pano', 'face', 'cohort', 'day', 'heading_rad', 'az_obs_deg', 'dist_m', 'n_inl'])
    TA = CM.azimuth_scores(O, thr) if len(O) else dict(readings={}, best=None, supported=False, pairs=0); fx = TA.get('readings', {}).get(reading, {}); out = {}
    for f in faces:
        n = FACE_NAME[f]; pf = fx.get('per_face', {}).get(n, {})
        ok = bool(fx.get('per_face_supported', {}).get(n) and fx.get('pairs', 0) >= thr['min_pairs'] and TA.get('best') == reading)
        out[n] = dict(observations=int(pf.get('pairs', 0)), median_abs_deg=pf.get('median_abs_deg'), share_within_10deg=pf.get('share_within_10deg'), fixed_reading_observations=int(fx.get('pairs', 0)), best_reading=TA.get('best'), best_equals_fixed=TA.get('best') == reading, supported=ok)
    return out, Mok, O, TA


def qualify(ta, te, faces, domain, est_ok):
    out = {}
    for f in faces:
        n = FACE_NAME[f]; e = est_ok[est_ok.face == f] if len(est_ok) else est_ok
        out[n] = dict(ta_fresh_t1b=ta[n], te_fresh_t1b=te[n], general_rotation_qualified_d3_anchor_rule=bool(ta[n]['supported'] and te[n].get('supported')), domain=domain,
                      capture_days=sorted(set(e.day.astype(str))) if len(e) else [], statement='own fresh TA AND own fresh TE of this face on the archive-route contract; never pooled with the native T1 result')
    return out


# ------------------------------------------------------------------------------------------------------------------------ preflight / execution cores
def preflight(ctx, sd, rsha, inputs, log=print):
    sd.mkdir(parents=True, exist_ok=True); rec = S_PRE.complete(sd, rsha, inputs, log)
    if rec is not None: return rec
    H = NT.BoundedHistory(ctx['history']['root'], ctx['history'].get('anchors', ()), ctx['lock_timeout_s']); H.__enter__()
    try:
        H.load(); st = H.state(); at_pin = st == dict(events=int(ctx['history']['expected']['events']), head=ctx['history']['expected']['head']); hits = sorted(e['name'] for e in H.entries() if set(e['units']) & set(ctx['units']))
    finally: H.__exit__()
    res = NT.resource_checks(ctx['T'], ctx['resources'], ctx.get('disk_usage', shutil.disk_usage)); rt_ok = ctx['binding']['runtime'].get('python') == CM.PINNED_PYTHON; led = ctx['resource_ledger']
    checks = dict(history_at_pin=at_pin, history_state=st, units_met_by_entries=hits, resources=res, producer_runtime=ctx['binding']['runtime'], producer_runtime_pinned=rt_ok, thresholds_equal_d3=ctx['thresholds_equal_d3'], reading_equals_a1=ctx['reading_equals_a1'],
                  membership_digest=ctx['expected']['membership_digest'], reservation_digest=ctx['expected']['reserved_captures_digest'], units_digest=CO.digest(ctx['units']), pairs_digest=ctx['pairs_digest'], pairs=int(len(ctx['P'])), resource_ledger=led)
    passed = bool(at_pin and not hits and res['ok'] and rt_ok and ctx['thresholds_equal_d3'] and ctx['reading_equals_a1'] and led['ram_gate_covers_forecast'] and len(ctx['P']) == ctx['expected']['pairs'])
    pre = dict(schema='a15-t1b-front-preflight-v1', passed=passed, test_identity=ctx['tid'], entry_name=f't1b_front_{ctx["tid"][:16]}', units=len(ctx['units']), views=int(len(ctx['T'])), read_captures=int(ctx['T'].capture.nunique()), reserved_captures=int(len(ctx['R'])), groups=int(ctx['R'].group.nunique()),
               pairs=int(len(ctx['P'])), checks=checks, cuda_visible_devices_now=os.environ.get('CUDA_VISIBLE_DEVICES'), pixels_read=0, exposure_registered=False,
               statement='preflight only: metadata, no exposure registered, no pixel read; the run stage requires this record, the reviewed base recipe and the release flag')
    CO.save_json(sd / S_PRE.outputs['preflight'], pre); CO.save_parquet(pd.DataFrame(ctx['items']), sd / S_PRE.outputs['items']); CO.save_parquet(ctx['P'], sd / S_PRE.outputs['pairs']); CO.save_parquet(ctx['R'], sd / S_PRE.outputs['reservation'])
    rec = S_PRE.write(sd, rsha, inputs, dict(preflight=dict(passed=passed, test_identity=ctx['tid'], units_digest=CO.digest(ctx['units']), pairs_digest=ctx['pairs_digest'])), log); log(f't1b_front preflight: passed={passed}'); return rec


def entry_of(ctx):
    read = sorted(set(ctx['T'].capture)); res = sorted(ctx['R'].capture)
    return dict(schema='a15-exposure-entry-v1', name=f't1b_front_{ctx["tid"][:16]}', test_identity=ctx['tid'], mode='fresh', reanalysis_of=None, new_pixel_reads=True, captures=res, views=int(len(ctx['T'])), units=list(ctx['units']),
                cohorts={COHORT: read, 'reserved_not_read': sorted(set(res) - set(read))}, closure=ctx['cev'], **(ctx.get('entry_extra') or {}))


def execute(ctx, sd, rsha, inputs, log=print):
    """Register the whole reservation before pixels, produce, match, score; resumable. The history lock is held (bounded) from the registration
    check to the receipt; nothing inside reopens it."""
    sd.mkdir(parents=True, exist_ok=True)
    res = NT.resource_checks(ctx['T'], ctx['resources'], ctx.get('disk_usage', shutil.disk_usage))
    if not res['ok']: raise RuntimeError(f'resource check failed before registration: {res}: refused')
    H = NT.open_history_bounded(ctx['history'], ctx['lock_timeout_s'])
    try:
        NT.history_extension(H, ctx['history']['expected'], ctx['tid'])
        rec = S_RUN.complete(sd, rsha, inputs, log)
        if rec is not None: EX.require_registered(H, ctx['tid'], ctx['units']); return rec
        entry, how, hits = EX.register(H, entry_of(ctx))   # the ENTIRE reservation, BEFORE the first pixel
        CO.save_json(sd / S_RUN.outputs['test_identity'], dict(test_identity=ctx['tid'], mode='fresh', fresh_validation=True, faces=[FACE_NAME[f] for f in ctx['faces']], thresholds=ctx['thresholds'], reading=ctx['reading'], domain=ctx['domain'], code=CO.code_hashes(CODE), feature_binding=ctx['binding']['sha256'],
                                                               units_digest=CO.digest(ctx['units']), pairs_digest=ctx['pairs_digest'], reservation_digest=ctx['expected']['reserved_captures_digest']))
        CO.save_json(sd / S_RUN.outputs['exposure'], dict(entry, history=dict(root=str(H.root), state=H.state()), registration=how, prior_overlapping_entries=hits)); log(f'exposure {how}: {entry["name"]} ({len(entry["captures"])} reserved captures, {len(entry["units"])} units)')
        res2 = NT.resource_checks(ctx['T'], ctx['resources'], ctx.get('disk_usage', shutil.disk_usage))
        if not res2['ok']: raise RuntimeError(f'resource check failed before the first pixel: {res2}: refused (the registration stands; resume the same membership)')
        t0 = time.time(); fdir = sd / 'features'; _, prod = ctx['producer'](ctx['items'], fdir, ctx['workers'], log); t_prod = time.time() - t0
        ids = {it['key']: CM.item_identity(it) for it in ctx['items']}
        F = CM.Features(fdir, set(ids), identities=ids, binding=ctx['binding'])
        missing = sorted(set(ids) - set(F.F))
        if missing: raise RuntimeError(f'{len(missing)} produced views have no feature record ({missing[0][:12]}...): refused (missing features)')
        verified = sorted(k for k in ids if F[k][3]); refused = sorted(set(ids) - set(verified))
        fm = dict(schema='a15-t1b-front-features-v1', features_dir=str(fdir), binding=ctx['binding'], shards={f.name: dict(npz=CO.sha(f), sidecar=CO.sha(CM.sidecar_path(f))) for f in sorted(fdir.glob('features_*.npz'))}, produced=prod['produced'], reused=prod['reused'], views=len(ids), verified=len(verified), refused=refused,
                  refusal_rule='a view whose bound decode differs from its ledger digest (or is unreadable) gets no geometry or tilt; it is counted and never replaced')
        CO.save_json(sd / S_RUN.outputs['features_manifest'], fm)
        t1 = time.time(); M, mb = match_pairs(ctx['P'], F, fdir, sd / 'matches_chunks', ctx['match_workers'], ctx['match_chunk'], log, ctx.get('pool_factory')); t_match = time.time() - t1
        T = ctx['T']; recs = T.assign(day=T.captured_at.astype(str).str[:10], face=T.face.astype(int), camera_cohort=COHORT, pitch=T.pitch_rad, roll=T.roll_rad, resolve=T.resolve)[['observation_id', 'day', 'face', 'camera_cohort', 'pitch', 'roll', 'resolve']]
        Tt = CM.tilt_table(F, recs); te = NT.score(Tt, ctx['faces'], dict(tilt=ctx['thresholds']['tilt']), set(verified))
        ta, Mok, O, TA = ta_front(M, ctx['reading'], ctx['thresholds']['absolute_azimuth'], ctx['faces'])
        win = (float(ctx['relative_yaw']['min_abs_dheading_deg']), float(ctx['relative_yaw']['max_abs_dheading_deg'])); turns = Mok[(np.abs(Mok.dheading_deg) >= win[0]) & (np.abs(Mok.dheading_deg) <= win[1])] if len(Mok) else Mok
        TB = CM.yaw_scores(turns, ctx['relative_yaw']) if len(turns) else dict(readings={}, best=None, supported=False, pairs=0)
        est = Tt[Tt.est_ok & Tt.observation_id.isin(verified)] if len(Tt) else Tt; q = qualify(ta, te, ctx['faces'], ctx['domain'], est)
        out = dict(schema='a15-t1b-front-results-v1', test_identity=ctx['tid'], mode='fresh', fresh_validation=True, cohort=COHORT, views=len(ids), verified=len(verified), refused=len(refused), reserved_captures=int(len(ctx['R'])),
                   matches=dict(pairs=int(len(M)), ok=int(M.ok.sum()) if len(M) else 0, admitted=int(len(Mok)), reasons=M.reason.str.split(':').str[0].value_counts().astype(int).to_dict() if len(M) else {}, binding_sha256=CO.digest(mb)),
                   per_face=q, faces_general_rotation_qualified_d3_anchor_rule=sorted(n for n, v in q.items() if v['general_rotation_qualified_d3_anchor_rule']), TA_all_readings=TA, TB_descriptive=dict(TB, statement='handedness is resolved by the absolute azimuth (d3 anchor rule); TB is descriptive here'),
                   thresholds=ctx['thresholds'], reading=ctx['reading'], thresholds_unchanged=True, seconds=dict(producer=round(t_prod, 1), matching=round(t_match, 1)),
                   statement='one evaluation under the unchanged d3 criteria and the a1-fixed reading; failures preserved; qualification only for the tested archive-route contract and its estimator-ok days; no pooling, no promotion, no domain extension')
        CO.save_parquet(Tt, sd / S_RUN.outputs['tilt']); CO.save_parquet(M, sd / S_RUN.outputs['matches']); CO.save_parquet(O, sd / S_RUN.outputs['azimuth_observations']); CO.save_json(sd / S_RUN.outputs['results'], out)
        rec = S_RUN.write(sd, rsha, inputs, dict(results=dict(verified=len(verified), refused=len(refused), matches=out['matches']['admitted'], qualified=out['faces_general_rotation_qualified_d3_anchor_rule'])), log); log(json.dumps(rec['results'])); return rec
    finally: H.__exit__()


# ------------------------------------------------------------------------------------------------------------------------ release gate
def gate(recipe, tid, units, pdig):
    t = recipe['t1b_front']
    if t.get('stage') != 'run' or t.get('pixels_released') is not True: raise PixelsNotReleased('T1b pixels are not released (stage run + pixels_released true required): refused before any registration or pixel')
    rb = t.get('reviewed_base') or {}
    if not rb.get('path') or CO.sha(rb['path']) != rb.get('sha256'): raise RuntimeError('the reviewed base recipe is missing or differs from its pin: refused')
    base = CO.load_json(rb['path'])
    if base['t1b_front'].get('pixels_released') is not False or base['t1b_front'].get('stage') != 'preflight': raise RuntimeError('the reviewed base must be the unreleased preflight recipe: refused')
    if recipe_core(base) != recipe_core(recipe): raise RuntimeError('the execution recipe differs from the reviewed base beyond the release fields: refused')
    pr = t.get('preflight_record') or {}
    if not pr.get('path') or CO.sha(pr['path']) != pr.get('sha256'): raise RuntimeError('the preflight record is missing or differs from its pin: refused')
    p = Path(pr['path']); r = CO.load_json(p)
    if r['receipt']['stage'] != S_PRE.name or r['receipt']['code'] != CO.code_hashes(CODE): raise RuntimeError('the preflight record was produced by another stage / code: refused (run a new preflight)')
    for k, e in r['receipt']['outputs'].items():
        if CO.sha(p.parent / e['path']) != e['sha256']: raise RuntimeError(f'preflight output {k} differs from its receipt: refused')
    if r['recipe_sha256'] != rb['sha256']: raise RuntimeError('the preflight was not made under the reviewed base recipe: refused')
    pre = CO.load_json(p.parent / r['receipt']['outputs']['preflight']['path'])
    if not pre['passed']: raise RuntimeError('the reviewed preflight did not pass: refused')
    if pre['test_identity'] != tid or pre['checks']['units_digest'] != CO.digest(units) or pre['checks']['pairs_digest'] != pdig: raise RuntimeError('the live test identity / units / pairs differ from the reviewed preflight: refused')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '': raise RuntimeError('CUDA_VISIBLE_DEVICES must be set to the empty string (CPU only, no GPU): refused')
    return dict(reviewed_base=rb, preflight_record=pr)


# ------------------------------------------------------------------------------------------------------------------------ stage entry
def run(recipe, rsha, out, log=print, workers=None):
    CO.import_closure(CODE, PACKAGES); t = recipe['t1b_front']; stage = t.get('stage')
    if stage not in ('preflight', 'run'): raise RuntimeError(f'unknown t1b_front stage {stage}: refused')
    paths, ident = authenticate(recipe); x = t['expected']
    T = membership(paths['membership'], x, paths['images_ledger']); R = reservation(paths['closure_groups'], T, x)
    closure, cev = NT.closure_of(paths['m6_captures'], t['exposure_link_radius_m']); units = units_of(R, paths['m6_captures'], closure)
    if CO.digest(units) != x['dependence_units_digest']: raise RuntimeError('recomputed reservation dependence units differ from the reviewed ones: refused')
    P = pairs_of(T, paths['m6_captures'], t['pair_rule']); pdig = pairs_digest(P)
    if pdig != x['pairs_digest'] or len(P) != x['pairs']: raise RuntimeError('recomputed pair list differs from the reviewed one: refused')
    d3cam = CO.load_json(paths['d3_recipe'])['camera']; eq = {k: d3cam[k] for k in ('absolute_azimuth', 'tilt')} == t['thresholds']
    if not eq: raise RuntimeError('recipe thresholds differ from the accepted d3 thresholds: refused (thresholds unchanged)')
    a1 = CO.load_json(paths['a1_results']); r_eq = a1['hypothesis']['reading'] == t['reading']
    if not r_eq: raise RuntimeError('recipe reading differs from the a1-fixed reading: refused')
    binding = CM.feature_binding(); tid = test_identity(ident, t, units, pdig, binding); items = NT.items_of(T)
    inputs = dict(identities=ident, test_identity=tid, units_digest=CO.digest(units), pairs_digest=pdig, feature_binding=binding['sha256'], history_pin=recipe['exposure_history']['expected'])
    ctx = dict(T=T, R=R, P=P, items=items, units=units, tid=tid, cev=cev, history=recipe['exposure_history'], thresholds=t['thresholds'], relative_yaw=d3cam['relative_yaw'], reading=t['reading'], faces=[int(f) for f in t['faces']], domain=t['domain'],
               workers=int(workers or t['workers']), match_workers=int(t['match_workers']), match_chunk=int(t['resources']['match_chunk']), resources=t['resources'], lock_timeout_s=float(t['resources']['history_lock_timeout_s']), binding=binding, producer=CM.produce_features,
               expected=x, pairs_digest=pdig, thresholds_equal_d3=eq, reading_equals_a1=r_eq, resource_ledger=resource_ledger(t, len(T), len(P)), entry_extra=dict(plan=ident['prep']['record_sha256'], membership_digest=x['membership_digest'], reservation_digest=x['reserved_captures_digest']))
    if stage == 'preflight':
        if t.get('pixels_released') is not False: raise RuntimeError('a preflight recipe must carry pixels_released false: refused')
        return preflight(ctx, Path(out) / S_PRE.name, rsha, inputs, log)
    rel = gate(recipe, tid, units, pdig); inputs['release'] = rel
    return execute(ctx, Path(out) / S_RUN.name, rsha, inputs, log)
