"""Stages `g2dx_preflight` / `g2dx`, version 2 (a22; the Codex a21 completed-reuse / identity binding applied to G2-DX). Supersedes the stage
functions of `g2_dev` (a21), which stays frozen unchanged because the reviewed prep_a21 receipt binds it. Reused unchanged from g2_dev:
  - the authenticated G2-D outcome and the context;
  - membership and items;
  - the TE / TA reading tables (reading-selection-v2, with the a19 statistics reported beside them);
  - the group yields and the resource ledger.
Development only: no face is qualified, and the worst-face reading choice is a development instrument.

What v2 changes:
  * Completed reuse is read-only on the exposure history. The exact development entry must already be registered and equal to the exposure output,
    else it refuses. (a21 called exposure_dev_v2.register, which would have REGISTERED a missing entry on reuse.)
  * The gate authenticates the preflight record before reading any of its fields:
      - the record digest, stage, code identity and base recipe;
      - the exact registered output set and paths;
      - every output's size and digest;
      - the receipt inputs equal to the live inputs (G2-D outcome, a14 groups, m6, items, pairs, feature binding, history pin).
    The base recipe digest is verified before the base is read.
  * History rule for development reads (`dev_history_extension`): after the recipe pin, the history may hold only registrations of validated
    development-only entries (exposure_dev_v2: they add no units), this test's own registration among them. Any fresh, validation or other event
    refuses, as before. This lets the two development executors run in either order without re-planning, and it never admits a change of the
    protected pool."""
import time
from pathlib import Path
import pandas as pd
from encounter_data import camera as CM
from . import common as CO, exposure as EX, exposure_dev_v2 as XD2, native_te as NT, t1b_front as TB, g2_sizing as GS, g2_dev as GD

CODE = {**GD.CODE, 'acquisition/g2_dev_v2.py': CO.HERE / 'g2_dev_v2.py'}
PACKAGES = GD.PACKAGES
PRE_OUTPUTS = dict(preflight='preflight.json', items='items.parquet', pairs='pairs.parquet', entry='entry.json')
S_PRE = CO.Stage('g2dx_preflight', PRE_OUTPUTS, CODE, PACKAGES)
S_RUN = CO.Stage('g2dx', dict(GD.S_RUN.outputs), CODE, PACKAGES)
EXECUTION_FIELDS = GD.EXECUTION_FIELDS
recipe_core, context, te_tables, ta_tables, group_yields, resource_ledger = GD.recipe_core, GD.context, GD.te_tables, GD.ta_tables, GD.group_yields, GD.resource_ledger


def dev_entry(V, closure, pos, t1b_name, recipe):
    caps = sorted(set(V.capture)); units = sorted(set().union(*[closure.units(c, float(pos.at[c, 'e']), float(pos.at[c, 'n'])) for c in caps]))
    core = CO.digest(recipe_core(recipe)); tid = CO.digest(dict(kind='g2dx', captures=caps, views=sorted(V.observation_id), recipe_core=core, code=CO.code_hashes(CODE)))
    return dict(schema=EX.SCHEMA, name=f'g2dx_dev2_{tid[:16]}', test_identity=tid, mode=XD2.MODE, role=XD2.ROLE, rule=XD2.RULE, reuses=[t1b_name], captures=caps, units=units, new_pixel_reads=int(len(V)), reanalysis_of=None,
                recipe_sha256=core, source_identity=CO.digest(CO.code_hashes(CODE)), closure=dict(m6=CO.M6_MANIFEST, link_radius_m=float(recipe['g2dx']['exposure_link_radius_m'])))


def dev_history_extension(H, expected, tid):
    """After the pin, only registrations of validated development-only entries (exposure_dev_v2), including this test's own; anything else refuses."""
    if not H.has_prefix(expected): raise EX.HistoryRefused('exposure history does not extend the pinned state: refused')
    for ev in H.events[int(expected['events']):]:
        e = ev.get('entry') if ev.get('event') == 'register' else None
        if e is None: raise EX.HistoryRefused(f'exposure history holds a later non-registration event ({ev.get("event")}): refused (re-plan)')
        if e.get('test_identity') == tid: continue
        try: XD2.validate(e)
        except EX.HistoryRefused: raise EX.HistoryRefused(f'exposure history holds a later registration that is not a development-only entry ({ev.get("name")}): the pool may have changed: refused (re-plan)') from None


def exact_registration(H, entry):
    reg = [e for e in H.entries() if e.get('test_identity') == entry['test_identity'] or e.get('name') == entry['name']]
    if len(reg) != 1 or EX.entry_digest(reg[0]) != EX.entry_digest(entry): raise EX.HistoryRefused('the completed run has no exact registration of its development entry: refused (reuse never registers)')
    return reg[0]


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
    pre = dict(schema='a22-g2dx-preflight-v2', status='preflight: no pixel read, nothing registered', views=int(len(ctx['V'])), captures=int(ctx['V'].capture.nunique()), groups=int(ctx['V'].group.nunique()), pairs=int(len(ctx['P'])), pairs_digest=CO.digest(ctx['P'].pair_id.tolist()),
               items_digest=CO.digest([CM.item_identity(it) for it in ctx['items']]), entry=dict(name=entry['name'], test_identity=entry['test_identity'], parents=parents, new_units=0, units=len(entry['units'])), resources=res, resource_ledger=resource_ledger(ctx['g'], len(ctx['V']), len(ctx['P'])),
               feature_binding=ctx['binding']['sha256'], g2d=ctx['ident']['g2d'], passed=bool(res['ok']), statement='development instrument only: no face is qualified by G2-DX')
    CO.save_parquet(ctx['V'], sd / S_PRE.outputs['items']); CO.save_parquet(ctx['P'], sd / S_PRE.outputs['pairs']); CO.save_json(sd / S_PRE.outputs['entry'], entry); CO.save_json(sd / S_PRE.outputs['preflight'], pre)
    return S_PRE.write(sd, rsha, inputs, dict(preflight=dict(views=pre['views'], pairs=pre['pairs'], passed=pre['passed'])), log)


def gate(recipe, base, inputs, entry, pdig, idig):
    g = recipe['g2dx']
    if g.get('stage') != 'run' or g.get('pixels_released') is not True: raise RuntimeError('G2-DX pixels are not released (g2dx.stage run + pixels_released true required): refused before any registration')
    import os
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '': raise RuntimeError('G2-DX runs CPU-only: CUDA_VISIBLE_DEVICES must be empty: refused')
    rb = g['reviewed_base']
    if recipe_core(base) != recipe_core(recipe) or base['g2dx'].get('stage') != 'preflight' or base['g2dx'].get('pixels_released') is not False: raise RuntimeError('the execution recipe differs from the reviewed preflight-only base beyond the release fields: refused')
    rec = g.get('preflight_record') or {}
    if not rec.get('path') or not Path(rec['path']).is_file() or CO.sha(rec['path']) != rec.get('sha256'): raise RuntimeError('the reviewed preflight record is missing or differs from its pin: refused')
    p = Path(rec['path']); r = CO.load_json(p); rc = r.get('receipt') or {}
    if rc.get('stage') != S_PRE.name or rc.get('code') != CO.code_hashes(CODE) or rc.get('recipe_sha256') != rb['sha256'] or r.get('recipe_sha256') != rb['sha256']: raise RuntimeError('the preflight record was made by other code / under another recipe: refused')
    outs = rc.get('outputs') or {}
    if set(outs) != set(PRE_OUTPUTS) or any(outs[k].get('path') != v for k, v in PRE_OUTPUTS.items()): raise RuntimeError('the preflight receipt does not name exactly the registered outputs: refused')
    for k, e in outs.items():
        f = p.parent / e['path']
        if not f.is_file() or f.stat().st_size != e.get('bytes') or CO.sha(f) != e.get('sha256'): raise RuntimeError(f'preflight output {k} is missing or differs from its receipt: refused')
    if rc.get('inputs') != inputs: raise RuntimeError('the preflight was made from other inputs (G2-D outcome, groups, m6, items, pairs, binding or history pin): refused')
    pre = CO.load_json(p.parent / outs['preflight']['path']); pe = CO.load_json(p.parent / outs['entry']['path'])
    if not pre.get('passed') or pe != entry or pre.get('pairs_digest') != pdig or pre.get('items_digest') != idig: raise RuntimeError('the preflight did not pass or names another entry / pair list / item list: refused')
    return dict(reviewed_base=rb, preflight_record=rec)


def execute(ctx, sd, rsha, inputs, entry, log=print):
    g = ctx['g']; res = NT.resource_checks(ctx['T'], g['resources'])
    if not res['ok']: raise RuntimeError(f'resource check failed before registration: {res}: refused')
    H = NT.open_history_bounded(ctx['history'], ctx['lock_timeout_s'])
    try:
        dev_history_extension(H, ctx['history']['expected'], entry['test_identity'])
        rec = S_RUN.complete(sd, rsha, inputs, log)
        if rec is not None:   # completed reuse: read-only, the exact registration must be present and equal to the exposure output
            e = exact_registration(H, entry); xo = CO.load_json(sd / S_RUN.outputs['exposure'])
            if {k: xo.get(k) for k in e} != e: raise EX.HistoryRefused('the completed exposure output names another development entry: refused')
            return rec
        sd.mkdir(parents=True, exist_ok=True)
        e, how, parents = XD2.register(H, entry)   # BEFORE the first pixel
        CO.save_json(sd / S_RUN.outputs['test_identity'], dict(test_identity=entry['test_identity'], role=XD2.ROLE, code=CO.code_hashes(CODE), feature_binding=ctx['binding']['sha256'], pairs_digest=CO.digest(ctx['P'].pair_id.tolist())))
        CO.save_json(sd / S_RUN.outputs['exposure'], dict(e, history=dict(root=str(H.root), state=H.state()), registration=how, parents=parents)); log(f'development entry {how}: {e["name"]} (0 new units)')
        fdir = sd / 'features'; t0 = time.time(); _, prod = ctx['producer'](ctx['items'], fdir, ctx['workers'], log); t_prod = time.time() - t0
        ids = {it['key']: CM.item_identity(it) for it in ctx['items']}; F = CM.Features(fdir, set(ids), identities=ids, binding=ctx['binding'])
        miss = sorted(set(ids) - set(F.F))
        if miss: raise RuntimeError(f'{len(miss)} produced views have no feature record: refused (missing features)')
        verified = sorted(k for k in ids if F[k][3]); refused = sorted(set(ids) - set(verified))
        CO.save_json(sd / S_RUN.outputs['features_manifest'], dict(schema='a22-g2dx-features-v2', features_dir=str(fdir), binding=ctx['binding'], shards={f.name: dict(npz=CO.sha(f), sidecar=CO.sha(CM.sidecar_path(f))) for f in sorted(fdir.glob('features_*.npz'))}, produced=prod['produced'], reused=prod['reused'], views=len(ids), verified=len(verified), refused=refused))
        t1 = time.time(); M, mb = TB.match_pairs(ctx['P'], F, fdir, sd / 'matches_chunks', ctx['match_workers'], ctx['match_chunk'], log, ctx.get('pool_factory')); t_match = time.time() - t1
        V = ctx['V']; Tt = pd.DataFrame([dict(observation_id=k, capture=c, face_deg=f, **F.tilt[k]) for k, c, f in zip(V.observation_id, V.capture, V.face_deg) if k in verified and k in F.tilt and F.tilt[k]['est_ok']]) if verified else pd.DataFrame(columns=['observation_id', 'capture', 'face_deg', 'est_pitch', 'est_roll'])
        te = te_tables(Tt, ctx['rec'], g['te_selection']); ta, Mok, O = ta_tables(M, ctx['thr']['absolute_azimuth'], g['ta_selection'])
        y = group_yields(V, set(verified), Tt, ctx['groups'], ctx['meta_items'], O, ctx['P'])
        Op = pd.read_parquet(g['g2v']['order_path']); cap = int(g['g2v']['cap_groups'])
        vp = GS.v_prefix_v2(Op, dict(faces=y['faces'], meta=y['meta'], ta=y['ta']), cap, ctx['thr']['absolute_azimuth'], int(ctx['thr']['tilt']['min_faces']))
        out = dict(schema='a22-g2dx-results-v2', role=XD2.ROLE, test_identity=entry['test_identity'], views=len(ids), verified=len(verified), refused=len(refused), pairs=int(len(M)), admitted_pairs=int(len(Mok)), observations=int(len(O)),
                   te=te, ta=ta, group_yields=dict(faces={str(int(f)): v for f, v in y['faces'].items()}, meta=y['meta'], ta={str(int(f)): v for f, v in y['ta'].items()}), g2v_prefix=vp, seconds=dict(producer=round(t_prod, 1), matching=round(t_match, 1)),
                   statement='development instrument only: no face is qualified; the selected readings (if any) and the prefix become predeclared inputs of a separately reviewed G2-V')
        CO.save_parquet(Tt, sd / S_RUN.outputs['tilt']); CO.save_parquet(M, sd / S_RUN.outputs['matches']); CO.save_parquet(O, sd / S_RUN.outputs['observations']); CO.save_json(sd / S_RUN.outputs['results'], out)
        return S_RUN.write(sd, rsha, inputs, dict(results=dict(verified=len(verified), te_selected=te['selected'], ta_selected=ta['selected'], prefix_groups=vp['groups'])), log)
    finally: H.__exit__()


def run(recipe, rsha, out, log=print, workers=None, context_override=None):
    CO.import_closure(CODE, PACKAGES); g = recipe['g2dx']
    if g.get('stage') not in ('preflight', 'run'): raise RuntimeError(f'unknown g2dx stage {g.get("stage")!r}: refused')
    if g['stage'] == 'run':   # release fields and the reviewed base digest BEFORE the base or any input is read
        if g.get('pixels_released') is not True: raise RuntimeError('G2-DX pixels are not released (g2dx.stage run + pixels_released true required): refused before any registration')
        rb = g.get('reviewed_base') or {}
        if not rb.get('path') or not Path(rb['path']).is_file() or CO.sha(rb['path']) != rb.get('sha256'): raise RuntimeError('the reviewed base recipe is missing or differs from its pin: refused')
    ctx = context_override(recipe) if context_override else context(recipe, workers)
    inputs = dict(g2d=ctx['ident']['g2d'], prep_a14=ctx['ident']['prep_a14'], m6=ctx['ident']['m6'], items=CO.digest([CM.item_identity(it) for it in ctx['items']]), pairs=CO.digest(ctx['P'].pair_id.tolist()), feature_binding=ctx['binding']['sha256'], history=ctx['history']['expected'])
    if g['stage'] == 'preflight':
        if g.get('pixels_released') is not False: raise RuntimeError('a preflight recipe must carry pixels_released false: refused')
        return preflight(ctx, Path(out) / S_PRE.name, rsha, inputs, log)
    H = EX.History(ctx['history']['root'], ctx['history']['anchors']); H.__enter__()
    try: H.load(); t1b = next(e['name'] for e in H.entries() if e['name'].startswith('t1b_front_'))
    finally: H.__exit__()
    base = CO.load_json(g['reviewed_base']['path']); entry = dev_entry(ctx['V'], ctx['closure'], ctx['pos'], t1b, base)
    rel = gate(recipe, base, inputs, entry, CO.digest(ctx['P'].pair_id.tolist()), CO.digest([CM.item_identity(it) for it in ctx['items']]))
    return execute(ctx, Path(out) / S_RUN.name, rsha, dict(inputs, release=rel), entry, log)
