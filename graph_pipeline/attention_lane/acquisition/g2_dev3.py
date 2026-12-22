"""G2-DX2 executor, repaired (a32; Codex a31 review, A31-P1). Same stages (`g2dx2_preflight` / `g2dx2`), same recipe section `g2dx2`, same scope,
exposure rule, reading-selection-v2 thresholds, frozen secondary strata and resource caps as g2_dev2 (a31), which is preserved unchanged. Every
unchanged function is reused from g2_dev2.

A31-P1: g2_dev2's completed reuse authenticated the registered outputs and the exposure registration. It did NOT re-authenticate the feature
store that features_manifest.json references, so a completed run with a deleted shard returned success. Repair:
  * the run binds its retained evidence explicitly:
      - features_manifest.json records the exact file tree of the feature store (every shard, sidecar and quarantined / retired file, by
        sha256), the shard set, the feature / decoder binding, the verified and refused views;
      - matches_manifest.json, a new registered output, records the match binding, the exact chunk set (parquet and sidecar hashes, pair-id
        digests) and the file tree of the match cache;
  * completed reuse (`verify_completed`) re-authenticates all of it READ-ONLY before returning:
      - feature store: exact tree, NPZ / sidecar hashes, sidecar binding = the current feature / decoder binding, item identities = the frozen
        items, completeness (every view exactly once, no foreign key), the bound reader, and the recorded verified / refused views; the tilt
        table recomputed from the features equals the stored one;
      - match cache: binding recomputed from the authenticated features and the frozen pairs, the exact tree and chunk set, every sidecar's
        binding / pair ids / digest; the concatenated chunks equal the stored match table.
    Missing, corrupt, changed or unexpected evidence refuses. Completed reuse never calls the producer or the matcher, never quarantines,
    moves, rewrites or re-registers anything: completed evidence is never repaired;
  * the run directory's state is decided BEFORE any write (`evidence_state`), from the run record, the attempt log and the exposure history:
      - completed: the run record exists, with a completed attempt or an unfinished last attempt (a crash after the receipt);
      - interrupted: a registered entry with attempt evidence and no completed attempt. Only this state resumes, and the bound producer / matcher
        may then quarantine and reproduce damaged cache files as before;
      - fresh: nothing registered and nothing but a pre-registration attempt log;
      - everything else refuses: a completed attempt without its run record, a run record without attempt evidence, a registration without attempt
        evidence, outputs without a registration, or a malformed / foreign attempt log.
Development only, as in g2_dev2: no face is qualified; not held-out validation; not a verified independent campaign; no G2-V sizing."""
import io, json, math, os, signal
from pathlib import Path
import numpy as np, pandas as pd
from encounter_data import camera as CM
from . import common as CO, exposure as EX, exposure_dev_fresh as XF, dev_allocation_v2 as DA, native_te as NT, t1b_front as TB, google_ta as GT, g2_dev as GD, g2_dev2 as M2

CODE = {**M2.CODE, 'acquisition/g2_dev3.py': CO.HERE / 'g2_dev3.py'}
PACKAGES = M2.PACKAGES
PRE_OUTPUTS = M2.PRE_OUTPUTS
RUN_OUTPUTS = dict(M2.RUN_OUTPUTS, matches_manifest='matches_manifest.json')
S_PRE = CO.Stage(M2.S_PRE.name, PRE_OUTPUTS, CODE, PACKAGES)
S_RUN = CO.Stage(M2.S_RUN.name, RUN_OUTPUTS, CODE, PACKAGES)
EXECUTION_FIELDS, PHASE, ATTEMPTS = M2.EXECUTION_FIELDS, M2.PHASE, M2.ATTEMPTS
FEATURES_SCHEMA, MATCHES_SCHEMA = 'a32-g2dx2-features-v2', 'a32-g2dx2-matches-v1'
Refused, CapReached = M2.Refused, M2.CapReached
recipe_core, context, plan, Usage, log_attempt, te_input, diagnostics, inputs_of, membership_summary = M2.recipe_core, M2.context, M2.plan, M2.Usage, M2.log_attempt, M2.te_input, M2.diagnostics, M2.inputs_of, M2.membership_summary
COMPLETED_RULE = ('completed reuse re-authenticates, read-only, the run record, the exact exposure registration, the full feature store (exact file tree, NPZ / sidecar hashes, binding, item identities, '
                  'completeness, verified / refused views, recomputed tilt) and the match cache (binding, exact tree and chunk set, sidecars, recomputed match table); any missing, corrupt, changed or '
                  'unexpected evidence refuses; completed evidence is never repaired or reproduced')


def dev_entry(ctx, recipe):
    """As g2_dev2.dev_entry with this module's code identity (the code is part of the entry)."""
    al = ctx['allocation']; core = CO.digest(recipe_core(recipe))
    tid = CO.digest(dict(kind='g2dx2', allocation=al['identity'], captures=al['captures'], views=sorted(ctx['V'].observation_id), recipe_core=core, code=CO.code_hashes(CODE)))
    return dict(schema=EX.SCHEMA, name=f'g2dx2_devf_{tid[:16]}', test_identity=tid, mode=XF.MODE, role=XF.ROLE, rule=XF.RULE, allocation=dict(name=al['name'], identity=al['identity'], full_digest=DA.full_digest(al), register=ctx['allocation_state']),
                captures=list(al['captures']), units=list(al['units']), new_pixel_reads=int(len(ctx['V'])), reanalysis_of=None, recipe_sha256=core, source_identity=CO.digest(CO.code_hashes(CODE)),
                closure=dict(m6=CO.M6_MANIFEST, link_radius_m=float(ctx['g']['exposure_link_radius_m'])))


# ------------------------------------------------------------------------------------------------------------------------ evidence
def tree(d):
    """{relative path: sha256} of every file under d (None when d is not a directory)."""
    d = Path(d)
    return {str(p.relative_to(d)): CO.sha(p) for p in sorted(d.rglob('*')) if p.is_file()} if d.is_dir() else None


def tree_diff(have, want):
    have, want = have or {}, want or {}
    return dict(missing=sorted(set(want) - set(have)), unexpected=sorted(set(have) - set(want)), changed=sorted(k for k in set(have) & set(want) if have[k] != want[k]))


def same_frame(a, b):
    """Equal after the same parquet round trip (dtypes and missing values as stored)."""
    def rt(x):
        buf = io.BytesIO(); x.reset_index(drop=True).to_parquet(buf, index=False); buf.seek(0); return pd.read_parquet(buf)
    return list(a.columns) == list(b.columns) and len(a) == len(b) and rt(a).equals(rt(b))


def attempt_log(sd, entry):
    """The parsed attempt log; refuses a malformed or foreign log (read-only)."""
    f = Path(sd) / ATTEMPTS
    if not f.exists(): return []
    rows = []
    for i, l in enumerate(f.read_text().splitlines()):
        if not l.strip(): continue
        try: r = json.loads(l)
        except ValueError: raise Refused(f'attempt log line {i + 1} is not JSON: refused (malformed evidence)') from None
        if not isinstance(r, dict) or r.get('event') not in ('start', 'end') or (r['event'] == 'start' and r.get('test_identity') != entry['test_identity']): raise Refused(f'attempt log line {i + 1} is malformed or names another test: refused (foreign evidence)')
        rows.append(r)
    return rows


def evidence_state(H, sd, entry):
    """'completed' | 'interrupted' | 'fresh', decided before any write from the run record, the attempt log and the exposure history; else refuses."""
    sd = Path(sd); A = attempt_log(sd, entry); record = (sd / f'{S_RUN.name}.json').exists()
    registered = any(e.get('test_identity') == entry['test_identity'] or e.get('name') == entry['name'] for e in H.entries())
    completed = any(a['event'] == 'end' and a.get('status') == 'completed' for a in A); unfinished = bool(A) and A[-1]['event'] == 'start'
    others = [p for p in (sd.rglob('*') if sd.is_dir() else []) if p.is_file() and p.name != ATTEMPTS]
    if record:
        if not (completed or unfinished): raise Refused('a run record exists without a completed (or unfinished) attempt in the attempt log: refused (replaced or foreign evidence)')
        return 'completed'
    if completed: raise Refused('the attempt log records a completed run but its run record is missing: refused (completed evidence is never rebuilt)')
    if registered and not A: raise Refused('the development entry is registered but the run directory holds no attempt evidence: refused (evidence is never re-created)')
    if not registered and others: raise Refused(f'the run directory holds {len(others)} files but no entry is registered: refused (foreign evidence)')
    return 'interrupted' if registered else 'fresh'


def verify_completed(ctx, sd):
    """Re-authenticate, READ-ONLY, every piece of retained evidence a completed run references (A31-P1). Returns a summary; refuses otherwise."""
    sd = Path(sd); fdir, cdir = sd / 'features', sd / 'matches_chunks'
    def bad(m): raise Refused(f'completed G2-DX2 evidence: {m}: refused (completed evidence is never repaired or reproduced; a re-run needs review)')
    fm = CO.load_json(sd / RUN_OUTPUTS['features_manifest']); mm = CO.load_json(sd / RUN_OUTPUTS['matches_manifest'])
    if fm.get('schema') != FEATURES_SCHEMA or mm.get('schema') != MATCHES_SCHEMA: bad('the evidence manifests are of another schema')
    if fm.get('features_dir') != str(fdir) or mm.get('cache_dir') != str(cdir): bad('the evidence manifests name another feature store / match cache')
    if fm.get('binding') != ctx['binding']: bad('the recorded feature / decoder binding differs from the current one')
    d = tree_diff(tree(fdir), fm.get('tree'))
    if tree(fdir) is None or any(d.values()): bad(f'the feature store differs from its recorded tree (missing {d["missing"][:3]}, unexpected {d["unexpected"][:3]}, changed {d["changed"][:3]})')
    top = sorted(n for n in fm['tree'] if '/' not in n and n.startswith('features_') and n.endswith('.npz'))
    if sorted(fm.get('shards', {})) != top: bad('the recorded shard set differs from the shards of the recorded tree')
    ids = {it['key']: CM.item_identity(it) for it in ctx['items']}; seen = {}
    for name, e in sorted(fm['shards'].items()):
        npz = fdir / name; sc = CM.read_sidecar(npz)
        if sc is None or 'keys' not in sc or 'items' not in sc: bad(f'shard {name} has no readable binding sidecar')
        if CO.sha(npz) != e.get('npz') or CO.sha(CM.sidecar_path(npz)) != e.get('sidecar') or sc.get('sha256') != e.get('npz'): bad(f'shard {name} or its sidecar differs from the recorded digests')
        if sc.get('binding') != ctx['binding']: bad(f'shard {name} was produced under another feature / decoder binding')
        for k in map(str, sc['keys']):
            if k in seen: bad(f'view {k[:24]} is recorded in two shards')
            if k not in ids: bad(f'shard {name} holds a view outside the frozen items')
            if sc['items'].get(k) != ids[k]: bad(f'shard {name}: the recorded input identity of {k[:24]} differs from the frozen item')
            seen[k] = name
    if set(seen) != set(ids): bad(f'{len(set(ids) - set(seen))} frozen views have no feature record (incomplete store)')
    try: F = CM.Features(fdir, set(ids), identities=ids, binding=ctx['binding'], store=fm)
    except (RuntimeError, ValueError, OSError, KeyError) as ex: bad(f'the bound reader refuses the feature store ({ex})')
    if set(F.F) != set(ids): bad('the bound reader does not return every frozen view')
    verified = sorted(k for k in ids if F[k][3]); refused = sorted(set(ids) - set(verified))
    if fm.get('views') != len(ids) or fm.get('verified') != len(verified) or fm.get('refused') != refused: bad('the verified / refused views differ from the recorded ones')
    if not same_frame(te_input(ctx['V'], F, set(verified)), pd.read_parquet(sd / RUN_OUTPUTS['tilt'])): bad('the tilt table recomputed from the features differs from the stored one')
    mb = TB.match_binding(F, fdir, ctx['P'])
    if mm.get('binding') != mb: bad('the match binding recomputed from the authenticated features and the frozen pairs differs from the recorded one')
    d = tree_diff(tree(cdir), mm.get('tree'))
    if tree(cdir) is None or any(d.values()): bad(f'the match cache differs from its recorded tree (missing {d["missing"][:3]}, unexpected {d["unexpected"][:3]}, changed {d["changed"][:3]})')
    n, ch = (len(ctx['P']) + int(mm['chunk']) - 1) // int(mm['chunk']), int(mm['chunk'])
    if int(mm['chunk']) != int(ctx['match_chunk']) or sorted(mm.get('chunks', {})) != [f'chunk_{i:04d}.parquet' for i in range(n)]: bad('the recorded chunk set differs from the frozen pairs')
    parts = []
    for i in range(n):
        f = cdir / f'chunk_{i:04d}.parquet'; e = mm['chunks'][f.name]; s = CO.load_json(f.with_suffix('.json')); sub = ctx['P'].iloc[i * ch:(i + 1) * ch]
        if CO.sha(f) != e['parquet'] or CO.sha(f.with_suffix('.json')) != e['sidecar'] or s.get('sha256') != e['parquet']: bad(f'match chunk {f.name} or its sidecar differs from the recorded digests')
        if s.get('binding') != mb or s.get('pair_ids') != CO.digest(sub.pair_id.tolist()) or e.get('pair_ids') != s['pair_ids']: bad(f'match chunk {f.name} was made for other features / pairs / matcher code')
        parts.append(pd.read_parquet(f))
    M = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if not same_frame(M, pd.read_parquet(sd / RUN_OUTPUTS['matches'])): bad('the match table assembled from the cache differs from the stored one')
    return dict(shards=len(fm['shards']), feature_files=len(fm['tree']), views=len(ids), verified=len(verified), chunks=n, cache_files=len(mm['tree']))


# ------------------------------------------------------------------------------------------------------------------------ stages
def preflight(ctx, sd, rsha, inputs, log=print):
    """As g2_dev2.preflight (same frozen outputs), with this module's entry and the completed-reuse rule recorded."""
    rec = S_PRE.complete(sd, rsha, inputs, log)
    if rec is not None: return rec
    H = EX.History(ctx['history']['root'], ctx['history']['anchors']); H.__enter__()
    try:
        H.load()
        if H.state() != ctx['history']['expected']: raise EX.HistoryRefused('exposure history is not at its pinned state: refused (re-plan)')
        entry = dev_entry(ctx, ctx['recipe']); al = XF.check(H, entry, ctx['allocations'])
        if any(e.get('test_identity') == entry['test_identity'] for e in H.entries()): raise Refused('the G2-DX2 entry is already registered: refused (registration belongs to the reviewed release)')
        exposed = len(set(entry['units']) & set().union(*[set(e['units']) for e in H.entries()])); hstate = H.state()
    finally: H.__exit__()
    try: DA.guard(ctx['allocations'], 'validation', groups=al['groups']); vguard = 'NOT refused'
    except DA.AllocationRefused as ex: vguard = f'refused: {ex}'
    res = NT.resource_checks(ctx['T'], ctx['g']['resources']); pl = plan(ctx); ok = bool(res['ok'] and all(pl['caps_cover_forecast'].values()) and vguard.startswith('refused'))
    S, V, g = ctx['S'], ctx['V'], ctx['g']; strata = {}
    for t in g['tilt_strata_deg']:
        hi = set(S.capture[S[f'tilt_ge_{t}']]); strata[str(t)] = dict(ge=dict(captures=len(hi), views=int(V.capture.isin(hi).sum())), lt=dict(captures=int(len(S) - len(hi)), views=int((~V.capture.isin(hi)).sum())))
    pre = dict(schema='a32-g2dx2-preflight-v2', status='preflight: no pixel read, no image decode, nothing registered', **ctx['summary'], captures=int(V.capture.nunique()), groups=int(V.group.nunique()), views_by_face={str(int(f)): int((V.face_deg == f).sum()) for f in GT.FACES},
               pairs_by_face={str(int(f)): int((ctx['P'].face_a == f).sum()) for f in GT.FACES}, pair_distance_m=dict(min=float(ctx['P'].dist_m.min()) if len(ctx['P']) else None, max=float(ctx['P'].dist_m.max()) if len(ctx['P']) else None),
               queries='views and reading-free pairs from recorded metadata only (G2-D2 headings, m6 positions, union of both signs); no target, no pixel',
               provenance=dict(provenance_ok=int(len(V)), fov_deg=sorted(set(ctx['VP'].fov_deg)), crop_version=sorted(set(ctx['VP'].crop_version)), generations=sorted(set(ctx['VP'].generation)), blocks=int(ctx['VP'].block.nunique()), splits=sorted(set(ctx['VP'].split))),
               entry=dict(name=entry['name'], test_identity=entry['test_identity'], allocation=al['name'], captures=len(entry['captures']), units=len(entry['units']), new_pixel_reads=entry['new_pixel_reads'], previously_exposed_units=exposed), history=hstate, validation_guard=vguard,
               strata=dict(thresholds_deg=g['tilt_strata_deg'], frozen=strata, role='secondary analyses, frozen before pixels; never a selection'), selection=dict(te=g['te_selection'], ta=g['ta_selection'], rule='reading-selection-v2, unchanged; the fresh panel alone is the decision'),
               resources=res, plan=dict(forecast=pl['forecast'], caps=pl['caps'], total_bound=pl['total_bound'], caps_cover_forecast=pl['caps_cover_forecast']), feature_binding=ctx['binding']['sha256'], g2d2=ctx['ident']['g2d2'], passed=ok,
               evidence=dict(retained=['features_manifest.json: the feature store tree, shards, binding, verified / refused views', 'matches_manifest.json: the match binding, chunk set and cache tree'], completed_reuse=COMPLETED_RULE,
                             states='completed / interrupted / fresh decided before any write; anything else refuses (A31-P1 repair)'),
               statement='development only: no face is qualified; the fresh panel is not held-out validation and not a verified independent campaign')
    sd.mkdir(parents=True, exist_ok=True)
    CO.save_parquet(ctx['VP'], sd / S_PRE.outputs['items']); CO.save_parquet(ctx['P'], sd / S_PRE.outputs['pairs']); CO.save_parquet(S, sd / S_PRE.outputs['strata']); CO.save_json(sd / S_PRE.outputs['entry'], entry); CO.save_json(sd / S_PRE.outputs['plan'], pl); CO.save_json(sd / S_PRE.outputs['preflight'], pre)
    if not ok: raise Refused(f'preflight did not pass (resources {res["ok"]}, caps {pl["caps_cover_forecast"]}, validation guard {vguard[:40]}): refused')
    return S_PRE.write(sd, rsha, inputs, dict(preflight=dict(views=pre['views'], pairs=pre['pairs'], passed=pre['passed'])), log)


def gate(recipe, base, inputs, entry):
    """As g2_dev2.gate against this module's code and outputs (a g2_dev2 preflight record is not a release basis here)."""
    g = recipe['g2dx2']
    if g.get('stage') != 'run' or g.get('pixels_released') is not True: raise Refused('G2-DX2 pixels are not released (g2dx2.stage run + pixels_released true required): refused before any registration')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '': raise Refused('G2-DX2 runs CPU-only: CUDA_VISIBLE_DEVICES must be empty: refused')
    rb = g['reviewed_base']
    if recipe_core(base) != recipe_core(recipe) or base['g2dx2'].get('stage') != 'preflight' or base['g2dx2'].get('pixels_released') is not False: raise Refused('the execution recipe differs from the reviewed preflight-only base beyond the release fields: refused')
    rec = g.get('preflight_record') or {}; p = M2._pin(rec, 'reviewed preflight record'); r = CO.load_json(p); rc = r.get('receipt') or {}
    if rc.get('stage') != S_PRE.name or rc.get('code') != CO.code_hashes(CODE) or rc.get('recipe_sha256') != rb['sha256'] or r.get('recipe_sha256') != rb['sha256']: raise Refused('the preflight record was made by other code / under another recipe: refused')
    outs = rc.get('outputs') or {}
    if set(outs) != set(PRE_OUTPUTS) or any(outs[k].get('path') != v for k, v in PRE_OUTPUTS.items()): raise Refused('the preflight receipt does not name exactly the registered outputs: refused')
    for k, e in outs.items():
        f = p.parent / e['path']
        if not f.is_file() or f.stat().st_size != e.get('bytes') or CO.sha(f) != e.get('sha256'): raise Refused(f'preflight output {k} is missing or differs from its receipt: refused')
    if rc.get('inputs') != inputs: raise Refused('the preflight was made from other inputs (G2-D2 outcome, allocation, closure, m6, views, items, pairs, strata, binding, prior G2-DX or history pin): refused')
    pre = CO.load_json(p.parent / outs['preflight']['path']); pe = CO.load_json(p.parent / outs['entry']['path'])
    if not pre.get('passed') or pe != entry: raise Refused('the preflight did not pass or names another development entry: refused')
    return dict(reviewed_base=rb, preflight_record=rec)


def execute(ctx, sd, rsha, inputs, entry, log=print):
    g = ctx['g']; caps = g['resources']['caps']; res = NT.resource_checks(ctx['T'], g['resources'])
    if not res['ok']: raise Refused(f'resource check failed before registration: {res}: refused')
    H = NT.open_history_bounded(ctx['history'], ctx['lock_timeout_s'])
    try:
        NT.history_extension(H, ctx['history']['expected'], entry['test_identity'])
        state = evidence_state(H, sd, entry)   # BEFORE any write
        if state == 'completed':   # read-only: never produces, matches, moves, rewrites or registers
            rec = S_RUN.complete(sd, rsha, inputs, log)
            if rec is None: raise Refused('the run record does not authenticate as a completed run: refused')
            XF.exact_registration(H, entry); xo = CO.load_json(sd / S_RUN.outputs['exposure'])
            if {k: xo.get(k) for k in entry} != entry: raise Refused('the completed exposure output names another development entry: refused')
            v = verify_completed(ctx, sd); log(f'completed G2-DX2 evidence re-authenticated: {v}'); return rec
        sd.mkdir(parents=True, exist_ok=True); n = len([a for a in attempt_log(sd, entry) if a['event'] == 'start'])
        if n >= int(caps['max_attempts']): raise CapReached(f'{n} attempts already made (cap {caps["max_attempts"]}): refused (a new attempt needs review)')
        log_attempt(sd, dict(event='start', attempt=n + 1, at=CO.now(), test_identity=entry['test_identity'], state=state)); u = Usage(sd)
        def deadline(*a): raise CapReached(f'wall deadline of {caps["wall_seconds"]} s reached: stopped (resumable)')
        old = signal.signal(signal.SIGALRM, deadline); signal.alarm(int(math.ceil(caps['wall_seconds']))); status = 'failed'
        try:
            e, how, alname = XF.register(H, entry, ctx['allocations'])   # BEFORE the first pixel
            CO.save_json(sd / S_RUN.outputs['test_identity'], dict(test_identity=entry['test_identity'], role=XF.ROLE, code=CO.code_hashes(CODE), feature_binding=ctx['binding']['sha256'], pairs_digest=CO.digest(ctx['P'].pair_id.tolist())))
            CO.save_json(sd / S_RUN.outputs['exposure'], dict(e, history=dict(root=str(H.root), state=H.state()), registration=how)); log(f'fresh development entry {how}: {e["name"]} ({len(e["units"])} units of allocation {alname})')
            fdir = sd / 'features'; _, prod = ctx['producer'](ctx['items'], fdir, ctx['workers'], log); u1 = u.check(caps, 'production')
            ids = {it['key']: CM.item_identity(it) for it in ctx['items']}; shards = {f.name: dict(npz=CO.sha(f), sidecar=CO.sha(CM.sidecar_path(f))) for f in sorted(fdir.glob('features_*.npz'))}
            F = CM.Features(fdir, set(ids), identities=ids, binding=ctx['binding'], store=dict(binding=ctx['binding'], shards=shards))
            miss = sorted(set(ids) - set(F.F))
            if miss: raise Refused(f'{len(miss)} produced views have no feature record: refused (missing features)')
            verified = sorted(k for k in ids if F[k][3]); refused = sorted(set(ids) - set(verified))
            CO.save_json(sd / S_RUN.outputs['features_manifest'], dict(schema=FEATURES_SCHEMA, features_dir=str(fdir), binding=ctx['binding'], shards=shards, tree=tree(fdir), produced=prod['produced'], reused=prod['reused'], audit=prod.get('audit'), views=len(ids), verified=len(verified), refused=refused))
            cdir = sd / 'matches_chunks'; M, mb = TB.match_pairs(ctx['P'], F, fdir, cdir, ctx['match_workers'], ctx['match_chunk'], log, ctx.get('pool_factory')); u2 = u.check(caps, 'matching')
            chunks = {f.name: dict(parquet=CO.sha(f), sidecar=CO.sha(f.with_suffix('.json')), pair_ids=CO.load_json(f.with_suffix('.json'))['pair_ids']) for f in sorted(cdir.glob('chunk_*.parquet'))}
            CO.save_json(sd / S_RUN.outputs['matches_manifest'], dict(schema=MATCHES_SCHEMA, cache_dir=str(cdir), binding=mb, chunk=int(ctx['match_chunk']), chunks=chunks, tree=tree(cdir), pairs=int(len(ctx['P']))))
            Tt = te_input(ctx['V'], F, set(verified)); te = GD.te_tables(Tt, ctx['rec'], g['te_selection']); ta, Mok, O = GD.ta_tables(M, ctx['thr']['absolute_azimuth'], g['ta_selection'])
            y = GD.group_yields(ctx['V'], set(verified), Tt, ctx['groups'], ctx['meta_items'], O, ctx['P']); dg = diagnostics(ctx, Tt, M); u3 = u.check(caps, 'scoring')
            out = dict(schema='a32-g2dx2-results-v1', role=XF.ROLE, panel='fresh G2-D2 development panel (the decision)', test_identity=entry['test_identity'], views=len(ids), verified=len(verified), refused=len(refused), pairs=int(len(M)), admitted_pairs=int(len(Mok)), observations=int(len(O)),
                       te=te, ta=ta, group_yields=dict(faces={str(int(f)): v for f, v in y['faces'].items()}, meta=y['meta'], ta={str(int(f)): v for f, v in y['ta'].items()}), usage=dict(production=u1, matching=u2, scoring=u3), caps=caps, attempt=n + 1,
                       statement='development only: no face is qualified; not held-out validation; not a verified independent campaign; no G2-V sizing here')
            CO.save_parquet(Tt, sd / S_RUN.outputs['tilt']); CO.save_parquet(M, sd / S_RUN.outputs['matches']); CO.save_parquet(O, sd / S_RUN.outputs['observations']); CO.save_json(sd / S_RUN.outputs['diagnostics'], dg); CO.save_json(sd / S_RUN.outputs['results'], out)
            r = S_RUN.write(sd, rsha, inputs, dict(results=dict(verified=len(verified), te_selected=te['selected'], ta_selected=ta['selected'], admitted_pairs=int(len(Mok)))), log); status = 'completed'; return r
        except BaseException as ex: status = f'{type(ex).__name__}: {str(ex)[:200]}'; raise
        finally:
            signal.alarm(0); signal.signal(signal.SIGALRM, old); log_attempt(sd, dict(event='end', attempt=n + 1, at=CO.now(), status=status, usage=u.now()))
    finally: H.__exit__()


def run(recipe, rsha, out, log=print, workers=None, context_override=None):
    CO.import_closure(CODE, PACKAGES); g = recipe['g2dx2']
    if g.get('stage') not in ('preflight', 'run'): raise Refused(f'unknown g2dx2 stage {g.get("stage")!r}: refused')
    if g['stage'] == 'run':   # release fields and the reviewed base digest BEFORE the base or any input is read
        if g.get('pixels_released') is not True: raise Refused('G2-DX2 pixels are not released (g2dx2.stage run + pixels_released true required): refused before any registration')
        M2._pin(g.get('reviewed_base'), 'reviewed base recipe')
    ctx = context_override(recipe) if context_override else context(recipe, workers); inputs = inputs_of(ctx)
    if g['stage'] == 'preflight':
        if g.get('pixels_released') is not False: raise Refused('a preflight recipe must carry pixels_released false: refused')
        return preflight(ctx, Path(out) / S_PRE.name, rsha, inputs, log)
    base = CO.load_json(g['reviewed_base']['path']); entry = dev_entry(ctx, base); rel = gate(recipe, base, inputs, entry)
    return execute(ctx, Path(out) / S_RUN.name, rsha, dict(inputs, release=rel), entry, log)
