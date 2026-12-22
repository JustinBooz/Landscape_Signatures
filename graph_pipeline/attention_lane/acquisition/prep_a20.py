"""Stage `prep_a20` (a20; Codex a19 review): CPU-only verification and re-planning after the bounded repairs. No pixel, no request, no GPU, no
exposure or authorization registration.

1. G2-D unchanged: the plan-only base recipe is byte-identical to its a19 frozen copy; its key list, digest and caps equal the a19 plan; the closed
   a1 ledger is still at its pinned final state.
2. A19-C1 sizing (g2_sizing):
   - the frozen G2-V cap recomputed with the exact binomial minimum, labelled as a working-model heuristic;
   - the yield table relabelled;
   - the max key list as a prefix of the same a19 frozen order;
   - the predeclared prefix rule v2 (cluster-aware, from per-group development outcomes).
3. A19-P1 (exposure_dev_v2): the development entry template for G2-DX. Its units, captures and parents are checked read-only against the live
   history (rule core); the run's recipe / source identity is bound at release, so no registration is possible here.
4. The concrete G2-DX / G2-P executor plan (structured), also in a20_g2_executor_plan.md."""
import json, time
from pathlib import Path
import pandas as pd
from . import common as CO, exposure as EX, exposure_dev_v2 as XD2, g2_plan as G2, g2_sizing as GS, prep_a14 as PA14, screen_budget as SB

STAGE = 'prep_a20'
OUTPUTS = dict(g2d_unchanged='g2d_unchanged.json', sizing='sizing_v2.json', g2v_keys_max='g2v_keys_max_v2.parquet', dev_entry='g2dx_entry_template_v2.json', executor_plan='executor_plan.json', summary='summary.json')
CODE = {**{f'acquisition/{n}': CO.HERE / n for n in ('__init__.py', 'common.py', 'exposure.py', 'exposure_dev_v2.py', 'g2_plan.py', 'g2_sizing.py', 'prep_a14.py', 'qual_scope.py', 'rotation.py', 'screen_budget.py', 'prep_a20.py')},
        **{f'metadata_intake/{n}': CO.LANE / 'metadata_intake' / n for n in ('__init__.py', 'common.py', 'closure.py', 'budget.py')}}
PACKAGES = ('acquisition', 'metadata_intake')
S = CO.Stage(STAGE, OUTPUTS, CODE, PACKAGES)


def authenticate(recipe):
    pr = recipe['prep20']; p, i = PA14.accepted_record(pr['prep_a19'], 'prep_a19'); ident = dict(prep_a19=i)
    g = Path(pr['g2d_recipe']['generation']); man = CO.load_json(g / 'source_manifest.json')['files']
    if CO.sha(g / 'source_manifest.json') != pr['g2d_recipe']['manifest_sha256'] or man.get(pr['g2d_recipe']['frozen_rel']) != CO.sha(pr['g2d_recipe']['path']): raise RuntimeError('the G2-D base recipe is not byte-identical to its a19 frozen copy: refused')
    ident['g2d_recipe'] = CO.sha(pr['g2d_recipe']['path']); d3g = Path(recipe['d3']['generation']); d3m = CO.load_json(d3g / 'source_manifest.json')
    if CO.sha(d3g / 'source_manifest.json') != recipe['d3']['source_manifest_sha256']: raise RuntimeError('d3 not attested: refused')
    p['d3_recipe'] = d3g / recipe['d3']['recipe']; ident['d3'] = d3m['files'][recipe['d3']['recipe']]; return p, ident


def run(recipe, rsha, out, log=print):
    sd = Path(out) / STAGE; sd.mkdir(parents=True, exist_ok=True); t0 = time.time(); CO.import_closure(CODE, PACKAGES)
    paths, ident = authenticate(recipe); entries, hstate = PA14.history_exact(recipe['exposure_history']); inputs = dict(identities=ident, exposure_history=hstate)
    rec = S.complete(sd, rsha, inputs, log)
    if rec is not None: return rec
    res = compute(paths, recipe, entries, log)
    for k, v in res['tables'].items(): CO.save_parquet(v, sd / OUTPUTS[k])
    for k, v in res['json'].items(): CO.save_json(sd / OUTPUTS[k], v)
    rec = S.write(sd, rsha, inputs, dict(summary=res['json']['summary'], seconds=round(time.time() - t0, 1)), log); log(json.dumps(res['json']['summary'], default=str)[:2000]); return rec


def compute(paths, recipe, entries, log=print):
    pr = recipe['prep20']; d3 = CO.load_json(paths['d3_recipe']); te, ta = d3['camera']['tilt'], d3['camera']['absolute_azimuth']; target, conf = int(te['min_faces']), float(pr['confidence'])
    plan19 = CO.load_json(paths['g2_plan']); O = pd.read_parquet(paths['g2v_order']); V19 = pd.read_parquet(paths['g2v_keys_max']); D = pd.read_parquet(paths['g2d_keys']).sort_values('order')
    # ---------------------------------------------------------------- 1. G2-D unchanged
    r = CO.load_json(pr['g2d_recipe']['path']); keys = ('g2d_pano_' + D.provider_id.astype(str)).tolist()
    checks = dict(recipe_byte_identical_to_a19_frozen=True, keys_n=len(D) == r['g2']['expected']['keys'] == plan19['phases']['G2_D']['keys']['n'], keys_digest=CO.digest(keys) == r['g2']['expected']['digest'],
                  caps=r['provider_screen']['caps'] == plan19['phases']['G2_D']['caps'], plan_only=(r['provider_screen']['network'] is False and r['g2']['stage'] == 'plan'), unregistered=not SB.files(r)[0].exists(), ledger_absent=not Path(r['provider_screen']['ledger']['path']).exists())
    p1 = r['g2']['prior_phases'][0]; p1r = CO.load_json(p1['recipe']['path'])
    if CO.sha(p1['recipe']['path']) != p1['recipe']['sha256']: raise RuntimeError('the P1 recipe differs from the G2-D pin: refused')
    with SB.ledger_for(p1r) as L: checks['p1_at_final_state'] = L.state() == p1['final_state']
    if not all(checks.values()): raise RuntimeError(f'G2-D is not the reviewed a19 scope: {checks}: refused')
    unchanged = dict(schema='a20-g2d-unchanged-v1', recipe=dict(path=pr['g2d_recipe']['path'], sha256=CO.sha(pr['g2d_recipe']['path'])), keys=dict(n=len(D), digest=CO.digest(keys)), caps=r['provider_screen']['caps'], p1_final_state=p1['final_state'], checks=checks,
                     statement='the G2-D scope (IDs, caps, authorization identity, prior phase pin) is exactly the reviewed a19 one: no change was needed by the a19 repairs')
    # ---------------------------------------------------------------- 2. sizing v2
    meta_low = float(plan19['phases']['G2_V']['order']['metadata_admission']['wilson_low']); cap19 = plan19['phases']['G2_V']['frozen_cap']
    cap = GS.frozen_cap_v2(O, float(cap19['p_floor']), meta_low, target, conf); yl = pr['yield_evidence']
    table = GS.sizing_table_v2(O, [(f'Apple T1b archive front ({yl["t1b"][0]} / {yl["t1b"][1]})', yl['t1b'][0] / yl['t1b'][1]), ('its Wilson 95 % lower bound', G2.wilson_low(*yl['t1b'])), (f'Apple native T1 back + front ({yl["t1"][0]} / {yl["t1"][1]})', yl['t1'][0] / yl['t1'][1]),
                                   ('its Wilson 95 % lower bound', G2.wilson_low(*yl['t1'])), ('optimistic 0.5', 0.5), ('pessimistic 0.12', 0.12)], meta_low, target, conf)
    if cap['groups'] > cap19['groups']: raise RuntimeError('the exact minimum lengthened the frozen cap: refused (an exact minimum can only shrink an overshooting search)')
    Vmax = V19[V19['rank'] < cap['groups']].reset_index(drop=True)
    sizing = dict(schema='a20-g2-sizing-v2', model=GS.WORKING_MODEL, frozen_cap_v2=cap, frozen_cap_a19=dict(groups=cap19['groups'], requests=cap19['requests'], needed_views=cap19['needed_views_by_face']), keys_max_v2=dict(n=int(len(Vmax)), digest=CO.digest(Vmax.capture.tolist()), prefix_of_a19_order=True),
                  table=table, prefix_rule=dict(function='g2_sizing.v_prefix_v2', supersedes='g2_plan.v_prefix (a19)', inputs='per dependence group: (estimator-ok, verified views) per face, (admitted records, keys), (TA observations, capture pairs) per face; G2-D / G2-DX only',
                                                bounds='per face min(Wilson on views, Wilson at the effective sample size n / deff); deff = between-group (cluster-robust) variance / binomial variance, floored at 1',
                                                needed='max(exact binomial minimum, deff-inflated normal requirement)', ta='per face min(Garwood on effective observations, normal cluster bound) of observations per capture pair', minima_unchanged=dict(te_min_faces=target, ta=ta)),
                  exact_minimum=dict(function='g2_sizing.views_needed_exact', a19_overshoot_at_floor=int(cap19['needed_views_by_face']['0']) - int(cap['needed_views_by_face']['0'])),
                  statement='every probability is conditional on the working model; whole-group acquisition is planned with the measured design effect, which itself comes from development groups (a heuristic transfer); no independent encounters are claimed from views; the d3 minima are unchanged')
    # ---------------------------------------------------------------- 3. development entry template + read-only rule core
    H = EX.History(recipe['exposure_history']['root'], recipe['exposure_history']['anchors']); H.__enter__()
    try:
        H.load(); E = {e['name']: e for e in H.entries()}; t1b = next(e for n, e in E.items() if n.startswith('t1b_front_'))
        e19 = CO.load_json(paths['g2dx_entry']); parents = XD2.check_units(H, e19['captures'], e19['units'], [t1b['name']])
    finally: H.__exit__()
    tmpl = dict(schema=EX.SCHEMA, name=e19['name'].replace('g2dx_dev_', 'g2dx_dev2_'), mode=XD2.MODE, role=XD2.ROLE, rule=XD2.RULE, reuses=sorted(parents), captures=sorted(e19['captures']), units=sorted(e19['units']), new_pixel_reads=None, reanalysis_of=None,
                recipe_sha256=None, source_identity=None, closure=e19['closure'])
    dev = dict(schema='a20-g2dx-entry-template-v1', template=tmpl, bound_at_release=['test_identity (views + recipe)', 'new_pixel_reads (verified views read)', 'recipe_sha256 (the G2-DX run recipe)', 'source_identity (digest of the run code hashes)'],
               rule_core=dict(parents=parents, new_units=0, captures=len(tmpl['captures']), units=len(tmpl['units'])), registration='none: exposure_dev_v2.register validates the complete entry (incl. recipe / source identity) and recovers only the exact canonical entry')
    plan = executor_plan(pr, D, plan19, cap)
    summ = dict(g2d_unchanged=all(checks.values()), frozen_cap=dict(a19=cap19['groups'], v2=cap['groups'], requests_v2=cap['requests']), keys_max_v2=int(len(Vmax)), dev_entry_new_units=0, model='heuristic working model (labelled)')
    return dict(tables=dict(g2v_keys_max=Vmax), json=dict(g2d_unchanged=unchanged, sizing=sizing, dev_entry=dev, executor_plan=plan, summary=summ))


def executor_plan(pr, D, plan19, cap):
    return dict(schema='a20-g2-executor-plan-v1', document='a20_g2_executor_plan.md', status='plan for review; not built; nothing released',
                g2dx=dict(module='acquisition/g2_dev.py', stages=['g2dx_preflight (metadata only, after the G2-D run)', 'g2dx (development pixels)'], views_max=int(plan19['phases']['G2_D']['keys']['producer_views']), captures_max=int(len(D)),
                          reuse=['encounter_data.camera.produce_features / Features (bound decoder runtime, verified shards)', 't1b_front.match_pairs (digest-bound resumable chunks)', 'google_ta.corresponding_pairs / observations / scores / face_tilt', 'g2_sizing.cluster_rate / cluster_count_rate', 'exposure_dev_v2.register'],
                          estimator_items='fov_deg 90; face_name front with pitch = roll = 0 as the estimator-enabling placeholder of the bound producer (its rec_pitch / rec_roll are never used); residuals from google_ta.face_tilt per TE reading',
                          outputs=['results.json (yields per face with group-level statistics, TE / TA reading tables, decisions)', 'tilt.parquet', 'pairs.parquet', 'matches.parquet', 'observations.parquet', 'features_manifest.json', 'exposure.json']),
                g2p=dict(module='acquisition/g2_parity.py', stages=['g2p_plan (tile lists from the G2-D source records; no request)', 'g2p_fetch (tile requests, own G2-P authorization)', 'g2p_compare (local)'], panoramas=int(plan19['phases']['G2_P']['n']), caps=plan19['phases']['G2_P']['caps']),
                gates=['G2-D run released and its report authenticated (g2_refresh.verify_sources)', 'review of g2dx_preflight / g2p_plan records before pixels or tiles', 'G2-V only after review of the G2-DX outcome and the v_prefix_v2 result'], cap_v2=dict(groups=cap['groups'], requests=cap['requests']))
