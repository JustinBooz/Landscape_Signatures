"""Stage `consumer_bridge` (m6 handoff: reviews/m6/handoff.md). The corrected metadata consumed through the ACCEPTED readiness path, on the protected
principal population.

Inputs, all authenticated BEFORE completed reuse (changed input refuses):
  * the accepted d3 cohort manifest: generation manifest -> data receipt -> cohorts record -> table digests (metadata_intake.authenticate.d3); the
    cohort manifest.json must name exactly those digests; the d3 recipe, the frozen camera-code snapshot and the d2 camera record are bound by the
    d3 generation manifest and receipt pins;
  * the m6 source-integration stage (M5-I3-corrected m5 revision): its stage record, receipt outputs and code identity;
  * the census compass snapshot (m5 evidence manifest);
  * the feature stores, through the ACCEPTED readers:
      - the r4 bundle through encounter_field.features.BundleFeatures, whose manifest is bound by biel_visual_graph EXPECTED; the bundle manifest
        and index digests are pinned in the recipe;
      - the later store through encounter_data.later_features.LaterBundle, against the identity of the d3 teacher stage record whose digest the
        d3 receipt pins.
Work:
  1. the consumption adapter, with closure before selection and pairs filtered without reallocation;
  2. the accepted leakage checks on the filtered lists;
  3. per protocol, the accepted principal selector (encounter_field.manifest.select_cohort), campaign gate and uncertainty rule
     (encounter_data.cohorts), then the bounded principal item path:
      - cache materialisation through MergedFeatures and ProvenancedCache;
      - items_from_pairs, which checks EVERY context view and expands every target view;
      - principal admission against the unchanged full-query whitelist;
      - the fit-internal split (encounter_field.fit.split_fit_items).
     The item path runs even when the selector reports a pair shortfall, so that actual admission is observed. The accepted d3 run had skipped it.
  4. the synthetic positive / negative controls (controls.py).
No fitting, selection or prediction evaluation; experiment authorization stays false."""
import json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from metadata_intake import common as MC, authenticate as AU
from source_integration import stage as SIS
from encounter_field import manifest as MF, features as FE, arms as A, fit as FT
from encounter_data import cohorts as CO, later_features as LF
from . import adapter as AD, controls as CT

STAGE = 'consumer_bridge'; HERE = Path(__file__).resolve().parent; LANE = HERE.parent
CODE = {f'consumer_bridge/{n}': HERE / n for n in ('__init__.py', 'adapter.py', 'controls.py', 'stage.py')}
CODE.update({k: Path(v) for k, v in SIS.CODE.items() if not k.startswith('scripts/')})
CODE.update({f'encounter_field/{n}': LANE / 'encounter_field' / n for n in ('__init__.py', 'common.py', 'manifest.py', 'features.py', 'arms.py', 'fit.py', 'metrics.py', 'model.py', 'synthetic.py')})
CODE.update({f'encounter_data/{n}': LANE / 'encounter_data' / n for n in ('__init__.py', 'common.py', 'cohorts.py', 'later_features.py')})
CODE.update({f'biel_visual_graph/{n}': LANE / 'biel_visual_graph' / n for n in ('archive.py', 'common.py')})
SOURCE_ROOT = HERE.parents[2]   # M6-I1: code paths from the tree this module was loaded from, never the fixed live repository path
CODE['scripts/consumer_bridge/run_consumer_bridge.py'] = SOURCE_ROOT / 'scripts/consumer_bridge/run_consumer_bridge.py'
PACKAGES = ('consumer_bridge', 'source_integration', 'metadata_intake', 'encounter_field', 'encounter_data', 'biel_visual_graph')
SEMANTIC = ('decisions', 'views', 'captures', 'pairs', 'ordered_pairs', 'protocols', 'manifest', 'items', 'controls', 'preflight', 'remaining')   # byte-stable across fresh, replayed and resumed runs
BOOKKEEPING = ('cache_index', 'cache_provenance')   # accepted cache bookkeeping with write times: bound by the receipt, compared semantically (record arrays, provenance mapping)
OUTPUTS = dict(decisions='adapter_decisions.parquet', views='manifest/views.parquet', captures='manifest/captures.parquet', pairs='manifest/pairs.parquet', ordered_pairs='manifest/ordered_pairs.parquet', protocols='manifest/protocols.json',
               manifest='manifest/manifest.json', items='principal_items.parquet', controls='synthetic_controls.json', cache_index='cache/cache_index.json', cache_provenance='cache/provenance.json', preflight='preflight.json', remaining='remaining_items.json')
PROTOCOLS = ('represented', 'excluded_settings')


def sha(p): return MC.sha_file(p)
def code_hashes(): return {k: sha(p) for k, p in CODE.items()}


def import_closure(modules=None):
    """{package/relative file: sha256} of every loaded module of the local packages; refuses one outside the registered code identity of this tree."""
    mods = sys.modules if modules is None else modules; out = {}; root = LANE.resolve(); known = {Path(p).resolve(): k for k, p in CODE.items()}
    for name, m in list(mods.items()):
        if name.split('.')[0] not in PACKAGES or getattr(m, '__file__', None) is None: continue
        f = Path(m.__file__).resolve()
        if f not in known or not str(f).startswith(str(root)): raise RuntimeError(f'loaded local module {name} ({f}) is not in the registered code identity of this tree: refused')
        out[known[f]] = sha(f)
    return dict(sorted(out.items()))


# ------------------------------------------------------------------------------------------------------------------------ authentication
def authenticate(recipe, log=print):
    paths, ident = {}, {}
    d3paths, d3 = AU.d3(dict(inputs=dict(d3=recipe['d3']))); paths.update({f'd3_{k}': v for k, v in d3paths.items()}); ident['d3'] = d3
    G3 = Path(recipe['d3']['generation']); g3 = MC.load_json(G3 / 'source_manifest.json')
    for k in ('recipe', 'camera_code'):
        rel = recipe['d3'][k]
        if g3['files'].get(rel) is None or sha(G3 / rel) != g3['files'][rel]: raise RuntimeError(f'd3 {k} differs from the d3 generation manifest: refused')
        paths[f'd3_{k}'] = G3 / rel; ident[f'd3_{k}'] = g3['files'][rel]
    drec = MC.load_json(G3 / 'data_receipt.json')
    if sha(G3 / 'data_receipt.json') != d3['data_receipt_sha256']: raise RuntimeError('d3 data receipt differs: refused')
    cm = Path(recipe['d3']['cohorts_root']) / 'manifest' / 'manifest.json'; cmj = MC.load_json(cm)
    if cmj['files'] != {k: d3['tables'][k] for k in ('views', 'captures', 'pairs', 'ordered_pairs')} or cmj['protocols_sha256'] != d3['tables']['protocols']: raise RuntimeError('d3 cohort manifest.json names other table digests than the authenticated receipt: refused')
    paths['d3_manifest_dir'] = cm.parent; ident['d3_cohort_manifest_json'] = sha(cm)
    qp = Path(recipe['d3']['qualify_record'])
    if sha(qp) != drec['stages']['qualify']['_sha256']: raise RuntimeError('d3 qualify record differs from the d3 receipt pin: refused')
    paths['d3_qualify'] = qp; ident['d3_qualify'] = drec['stages']['qualify']['_sha256']
    qo = MC.load_json(qp)['receipt']['outputs']['anchor_azimuth_observations']; ap = qp.parent / qo['path']
    if sha(ap) != qo['sha256']: raise RuntimeError('d3 anchor azimuth observations differ from the qualify receipt: refused')
    paths['d3_anchor_observations'] = ap; ident['d3_anchor_observations'] = qo['sha256']
    p = Path(recipe['d2']['d2_camera_json'])
    if sha(p) != d3['pins']['camera_receipt']: raise RuntimeError('d2 camera record differs from the accepted d3 pin: refused')
    paths['d2_camera_json'] = p; ident['d2_camera_json'] = d3['pins']['camera_receipt']
    tp = Path(recipe['d3']['bulk_out']) / 'teacher' / 'teacher.json'
    if sha(tp) != drec['stages']['teacher']['_sha256']: raise RuntimeError('d3 teacher stage record differs from the d3 receipt pin: refused')
    tea = MC.load_json(tp); auth = dict(outputs={k: e['sha256'] for k, e in tea['receipt']['outputs'].items()}); paths['teacher_root'] = tp.parent; ident['later_store'] = LF.expected_identity(tea, auth)
    for k in ('bundle_manifest', 'bundle_index'):
        if sha(recipe['r4_bundle'][k]['path']) != recipe['r4_bundle'][k]['sha256']: raise RuntimeError(f'r4 {k} differs from its pinned digest: refused')
        ident[f'r4_{k}'] = recipe['r4_bundle'][k]['sha256']
    si = recipe['source_integration']; sd = Path(si['stage_dir']); rec = MC.load_json(sd / f'{SIS.STAGE}.json'); r = rec['receipt']
    if sha(sd / f'{SIS.STAGE}.json') != si['stage_record_sha256'] or r['recipe_sha256'] != si['recipe_sha256']: raise RuntimeError('source-integration stage record / recipe differ from the pins: refused')
    if r['code'] != SIS.code_hashes(): raise RuntimeError('source-integration stage ran under another code identity than the imported modules: refused')
    for k in ('records', 'closure'):
        if sha(sd / r['outputs'][k]['path']) != r['outputs'][k]['sha256']: raise RuntimeError(f'source-integration output {k} differs from its receipt: refused')
        paths[f'si_{k}'] = sd / r['outputs'][k]['path']
    ident['source_integration'] = dict(stage_record_sha256=si['stage_record_sha256'], recipe_sha256=si['recipe_sha256'], outputs={k: r['outputs'][k]['sha256'] for k in ('records', 'closure')})
    ev = recipe['evidence']; mp = Path(ev['manifest'])
    if sha(mp) != ev['manifest_sha256']: raise RuntimeError('evidence manifest differs: refused')
    man = MC.load_json(mp)
    if sha(mp.parent / ev['census']) != man['files'][ev['census']]: raise RuntimeError('census snapshot differs from the evidence manifest: refused')
    paths['census'] = mp.parent / ev['census']; ident['census'] = man['files'][ev['census']]
    return paths, ident


# ------------------------------------------------------------------------------------------------------------------------ receipt / reuse
def _receipt(rsha, inputs, outs, root, extra):
    if set(outs) != set(OUTPUTS) or any(Path(p).resolve() != (Path(root) / OUTPUTS[k]).resolve() for k, p in outs.items()): raise RuntimeError('outputs differ from the registered outputs: refused')
    return dict(stage=STAGE, written=MC.now(), recipe_sha256=rsha, code=code_hashes(), inputs=inputs, outputs={k: dict(path=OUTPUTS[k], sha256=sha(p), bytes=Path(p).stat().st_size) for k, p in outs.items()}, **extra)


def complete(sd, rsha, inputs, log=print):
    p = Path(sd) / f'{STAGE}.json'
    if not p.exists(): return None
    r = MC.load_json(p).get('receipt') or {}
    if r.get('recipe_sha256') != rsha: raise RuntimeError('completed under another recipe: refused')
    if r.get('inputs') != inputs: raise RuntimeError('completed from other input identities: refused')
    if r.get('code') != code_hashes(): raise RuntimeError('completed under another code identity: refused')
    if set(r.get('outputs', {})) != set(OUTPUTS) or any(e.get('path') != OUTPUTS[k] for k, e in r['outputs'].items()): raise RuntimeError('receipt outputs differ from the registered outputs: refused')
    for k, e in r['outputs'].items():
        q = Path(sd) / e['path']
        if not q.exists() or sha(q) != e['sha256']: raise RuntimeError(f'output {k} is missing or differs from its receipt: refused')
    idx = MC.load_json(Path(sd) / OUTPUTS['cache_index'])
    for c, ent in idx['records'].items():
        q = Path(sd) / 'cache' / c[:2] / f'{c}.npz'
        if not q.exists() or sha(q) != ent['sha256']: raise RuntimeError(f'cache record {c} is missing or differs from the cache index: refused')
    log(f'{STAGE}: complete (authenticated reuse: {len(r["outputs"])} outputs, {len(idx["records"])} cache records)'); return MC.load_json(p)


# ------------------------------------------------------------------------------------------------------------------------ helpers
def write_manifest(md, W, C, P, O, prot, base):
    md.mkdir(parents=True, exist_ok=True)
    for n, df in (('views', W), ('captures', C), ('pairs', P), ('ordered_pairs', O)): MC.save_parquet(df, md / f'{n}.parquet')
    MC.save_json(md / 'protocols.json', prot)
    ident = dict(schema='m6-consumption-manifest-v1', adapter=AD.VERSION, r4_offset=base['ident']['r4_offset'], d3_manifest_sha256=base['ident'].get('manifest_sha256'), files={n: sha(md / f'{n}.parquet') for n in ('views', 'captures', 'pairs', 'ordered_pairs')}, protocols_sha256=sha(md / 'protocols.json'))
    ident['manifest_sha256'] = MC.digest(dict(files=ident['files'], protocols=ident['protocols_sha256'])); MC.save_json(md / 'manifest.json', ident); return ident


def bind_final_components(items, comp_of):
    """M6-P2: the accepted split groups by `group` and checks `context_component` / `target_component`. Rebind both to the FINAL dependence closure
    (m6 = m5 primary components): components become the final ones, and groups become the union of legacy groups joined through any shared final
    component. The legacy values stay on every item. Settings and outer roles are untouched."""
    out = [dict(it, legacy_group=it['group'], legacy_context_component=it['context_component'], legacy_target_component=it['target_component'], context_component=str(comp_of[it['context']]), target_component=str(comp_of[it['target']])) for it in items]
    keys = sorted({('g', int(it['legacy_group'])) for it in out} | {('c', it['context_component']) for it in out} | {('c', it['target_component']) for it in out}, key=str); kid = {k: i for i, k in enumerate(keys)}; par = list(range(len(keys)))
    def find(i):
        while par[i] != i: par[i] = par[par[i]]; i = par[i]
        return i
    for it in out:
        a = find(kid[('g', int(it['legacy_group']))])
        for c in (it['context_component'], it['target_component']):
            b = find(kid[('c', c)])
            if a != b: par[max(a, b)] = min(a, b); a = min(a, b)
    root_min = {}
    for k in keys: r = find(kid[k]); root_min[r] = min(root_min.get(r, kid[k]), kid[k])
    for it in out: it['group'] = int(root_min[find(kid[('g', int(it['legacy_group']))])])
    return out


def verify_final_split(tr, va, comp_of):
    """Refuse a fit-internal split whose training and validation items share a final dependence component (M6-P2)."""
    comps = lambda L: {str(comp_of[it['context']]) for it in L} | {str(comp_of[it['target']]) for it in L}; shared = comps(tr) & comps(va)
    if shared: raise RuntimeError(f'fit-internal split crosses {len(shared)} final dependence components: refused')
    return dict(final_components_train=len(comps(tr)), final_components_val=len(comps(va)), shared_final_components=0)


def admission_counts(rows, yaw_labels):
    vc = lambda key: pd.Series([x[key] for x in rows], dtype=object).value_counts().astype(int).to_dict() if rows else {}
    return dict(items=len(rows), admitted=sum(1 for x in rows if x['admitted']), observation_admissible=sum(1 for x in rows if x.get('observation_admissible')), query_admissible=sum(1 for x in rows if x.get('query_admissible')),
                by_item_qualification=vc('item_qualification'), by_query_qualification=vc('query_qualification'), by_query_sources=vc('query_sources'), rejection_reasons=pd.Series([x['admission_reason'] for x in rows if not x['admitted']], dtype=object).value_counts().astype(int).to_dict() if rows else {},
                yaw_only_capability_items=sum(1 for x in rows if x.get('observation_admissible') and x['relative_query'] == 'metadata' and all(s in yaw_labels for s in str(x['query_sources']).split('|')) and not x.get('query_admissible')))


# ------------------------------------------------------------------------------------------------------------------------ stage
def run(recipe, rsha, out, log=print):
    out = Path(out); sd = out / STAGE; sd.mkdir(parents=True, exist_ok=True); t0 = time.time()
    import_closure(); paths, ident = authenticate(recipe, log); inputs = dict(identities=ident)
    rec = complete(sd, rsha, inputs, log)
    if rec is not None: return rec
    d3r = MC.load_json(paths['d3_recipe']); co = d3r['cohorts']; caps_cfg = d3r['camera']['capabilities']; full_query = list(caps_cfg['full_query']); yaw_labels = set(caps_cfg.get('yaw_only', [])) | set(AD.YAW_ONLY)
    K = SIS.accepted_reading_constants(paths['d3_camera_code']); cam = MC.load_json(paths['d2_camera_json']); sname, oname = cam['convention']['resolved_reading'].split(' | '); sign, offsets = K['SIGNS'][sname], K['OFFSETS'][oname]
    base = MF.load(paths['d3_manifest_dir']); V3, C3, P3, O3, prot3 = base['views'], base['captures'], base['pairs'], base['ordered'], base['protocols']
    R = pd.read_parquet(paths['si_records']); Q = pd.read_parquet(paths['si_closure'])
    cen = pd.read_parquet(paths['census']); compass = {str(i): float(a) for i, a in zip(cen.id, cen.compass_angle) if pd.notna(a)}
    R = R[R.in_d3_views]
    if set(R.observation_id) != set(V3.observation_id) or R.observation_id.duplicated().any(): raise RuntimeError('m6 records do not cover the d3 views one to one: refused')
    anc = MC.load_json(paths['d3_qualify'])['anchor_convention']
    if not anc.get('same_reading_as_later'): raise RuntimeError('the d3 anchor test resolved another reading than the later captures: refused')
    W, D = AD.adapt_views(V3, R, compass, full_query, sign, offsets, cam['convention']['holdout'].get('per_face_supported'), anc['readings'][cam['convention']['resolved_reading']]['per_face_supported'])
    if set(Q.capture) != set(C3.capture): raise RuntimeError('closure captures differ from the d3 captures: refused')
    quar = set(Q.capture[Q.quarantined]); comp_of = dict(zip(Q.capture, Q.component)); C6 = C3.merge(Q[['capture', 'quarantined', 'component', 'quarantine_reason']].rename(columns=dict(quarantined='m6_quarantined', component='m6_component', quarantine_reason='m6_quarantine_reason')), on='capture', how='left')
    if C6.m6_quarantined.isna().any() or (C6.split.values != C3.split.values).any(): raise RuntimeError('captures lost or roles changed by the closure join: refused')
    prot6, removed = AD.filter_protocols(prot3, O3, quar); leak = MF.leakage_checks(O3, C6, W, prot6)
    md = sd / 'manifest'; mident = write_manifest(md, W, C6, P3, O3, prot6, base); M = MF.load(md); MC.save_parquet(D, sd / OUTPUTS['decisions'])
    log(f'consumption manifest: {len(W)} views ({D.m6_heading_source.value_counts().to_dict()}); {len(quar)} quarantined captures; principal lists ' + json.dumps({k: v for k, v in removed.items() if 'principal' in k}))
    r4 = FE.BundleFeatures(); later = LF.LaterBundle(paths['teacher_root'], ident['later_store']); off = int(M['ident']['r4_offset'])
    stores = {LF.R4_DATASET: ident['r4_bundle_manifest'], LF.DATASET: later.identity['manifest_sha256']}
    reader = LF.MergedFeatures(r4, later, off); cache = LF.ProvenancedCache(FE.TokenCache(sd / 'cache'), M['views'], off, stores)
    cfg = dict(seed=co['seed'], minimum=co['minimums'], admission_rules=dict(principal=['established_corresponding_view'], diagnostic=['*']), qualified_query_sources=full_query)
    res, item_rows, execution = {}, [], {}   # execution: invocation-specific bookkeeping (stage record only, never a registered semantic output; M6-I2)
    for p in PROTOCOLS:
        fit, ev, caps, r = MF.select_cohort(M, p, cfg, 'principal', log)
        st = {k: r[k] for k in ('status', 'shortfall', 'fit_pairs', 'eval_pairs', 'fit_settings', 'eval_settings', 'qualification_eval', 'qualification_fit')}; st['captures'] = len(caps); st['selector_status'] = r['status']
        st['proxy_campaign_counts'] = dict(fit=r['fit_campaigns'], eval=r['eval_campaigns'], note='provider x day proxies: diagnostics only')
        pf6 = O3[O3.pair_id.isin(set(prot6[p]['principal_fit']))]; pe6 = O3[O3.pair_id.isin(set(prot6[p]['principal_eval']))]; fs, es = set(int(x) for x in pf6.setting), set(int(x) for x in pe6.setting)
        st['protected_survivors'] = dict(principal_fit=removed[f'{p}.principal_fit'], principal_eval=removed[f'{p}.principal_eval'], fit_settings=sorted(fs), eval_settings=sorted(es))
        st['setting_role_compatibility'] = dict(ok=bool(es) and (es <= fs if p == 'represented' else not (es & fs)), rule='represented: every evaluation setting is fitted; excluded_settings: no evaluation setting is fitted', eval_settings_not_fitted=sorted(es - fs), eval_settings_fitted=sorted(es & fs))
        gate = CO.campaign_gate(fit, ev, M['captures'], co); st['campaign_gate'] = gate; st['inferential_support'] = CO.inferential_support(st, gate, co)
        if caps:
            vw = M['views'][M['views'].source_capture_group.isin(caps)]; written, verified = cache.materialise(caps, M['views'], reader, log); execution[p] = dict(cache_written=written, cache_verified=verified)
            st['features'] = dict(captures=len(caps), view_rows=int(len(vw)), r4_rows=int((vw.bundle_row < off).sum()), later_rows=int((vw.bundle_row >= off).sum()), observation_ids_sha256=MC.digest(sorted(vw.observation_id)), view_cell_digests_sha256=MC.digest({c: [str(x) for x in cache.read(c)['al_sha256']] for c in sorted(caps)}))
            fi = A.admit(A.items_from_pairs(fit, cache, fit.pair_id.tolist(), full_query), 'principal', cfg['admission_rules']); ei = A.admit(A.items_from_pairs(ev, cache, ev.pair_id.tolist(), full_query), 'principal', cfg['admission_rules'])
        else: st['features'] = dict(captures=0, view_rows=0, r4_rows=0, later_rows=0); execution[p] = dict(cache_written=0, cache_verified=0); fi, ei = [], []
        st['admission'] = dict(fit=admission_counts(fi, yaw_labels), eval=admission_counts(ei, yaw_labels)); adm = bind_final_components([x for x in fi if x['admitted']], comp_of)
        try:
            tr, va, srec = FT.split_fit_items(adm, 0.2, co['seed'], forbidden=set(r['eval_target_captures']), preserve_settings=sorted(set(int(x) for x in ev.setting)) if p == 'represented' else []); fin = verify_final_split(tr, va, comp_of)
            st['split'] = dict(status='ok', train_items=srec['train_items'], val_items=srec['val_items'], viable=bool(srec['train_items'] > 0), final_components=fin, note='the accepted split on items bound to the final dependence components ran without a leakage refusal' + ('' if srec['train_items'] else '; it holds no admitted item'))
        except Exception as ex: st['split'] = dict(status='failed', error=str(ex))
        sf = dict(st['shortfall'] or {})
        if 'eval_campaigns' in sf: sf['eval_campaigns_proxy'] = sf.pop('eval_campaigns')
        for k, w in (('admitted_fit_items', 'fit'), ('admitted_eval_items', 'eval')):
            need = int(co['minimums'].get(k, 1))
            if st['admission'][w]['admitted'] < need: sf[k] = dict(required=need, available=st['admission'][w]['admitted'])
        if not gate['every_eval_capture_verified'] and gate['eval']['captures']: sf['verified_campaign_evidence_eval_captures'] = dict(required=gate['eval']['captures'], available=gate['eval']['verified_captures'])
        if gate['counted_verified_campaigns'] < gate['required_verified_eval_campaigns']: sf['verified_independent_eval_campaigns'] = dict(required=gate['required_verified_eval_campaigns'], available=gate['counted_verified_campaigns'])
        if st['split']['status'] != 'ok': sf['fit_internal_split'] = dict(required='ok', available=st['split']['status'])
        st['shortfall'] = sf; st['status'] = 'ok' if not sf and gate['met'] else 'not_evaluable'; st['verified_inputs'] = bool(st['status'] == 'ok')
        for role, rows in (('fit', fi), ('eval', ei)):
            for x in rows: item_rows.append(dict(protocol=p, role=role, **{k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in x.items()}))
        res[p] = st
    cache_ok = {c: cache.verify(c)['record_sha256'] for c in cache.prov['records']}
    controls = CT.run_controls(str(sd))
    if not controls['passed']: raise RuntimeError(f'synthetic controls failed: {controls["expectations"]}: refused')
    I = pd.DataFrame(item_rows, columns=['protocol', 'role', 'pair_id', 'context', 'target', 'target_view', 'target_observation', 'setting', 'group', 'item_qualification', 'relative_query', 'query_sources', 'query_qualification', 'admitted', 'observation_admissible', 'query_admissible', 'admission_reason', 'admission_stratum', 'item_key']) if not item_rows else pd.DataFrame(item_rows)
    MC.save_parquet(I, sd / OUTPUTS['items']); MC.save_json(sd / OUTPUTS['controls'], controls)
    adapter_counts = D.groupby(['m6_heading_source', 'evidence_class', 'validation_state']).size().astype(int).reset_index(name='views').to_dict('records')
    principal_views = M['views'][M['views'].source_capture_group.isin(set().union(*[set(O3.loc[O3.pair_id.isin(prot3[p]['principal_fit'] + prot3[p]['principal_eval']), 'context']) | set(O3.loc[O3.pair_id.isin(prot3[p]['principal_fit'] + prot3[p]['principal_eval']), 'target']) for p in PROTOCOLS]))]
    pv_dec = D[D.observation_id.isin(set(principal_views.observation_id))].groupby(['m6_heading_source', 'validation_state']).size().astype(int).to_dict()
    pf = dict(schema='m6-consumer-preflight-v1', recipe_sha256=rsha, adapter=AD.VERSION, qualified_query_sources=full_query, yaw_only_labels=sorted(yaw_labels), adapter_counts=adapter_counts, principal_view_decisions={'|'.join(k): v for k, v in pv_dec.items()},
              quarantined_captures=len(quar), removed=removed, leakage_checks=leak, protocols=res, cache_provenance=dict(schema=LF.ProvenancedCache.SCHEMA, stores=stores, offset=off, records=len(cache_ok)),
              synthetic_controls=dict(passed=controls['passed'], expectations=controls['expectations']),
              qualified_recapture_data_ready=bool(all(s['status'] == 'ok' and s['verified_inputs'] and s['campaign_gate']['met'] for s in res.values())), inferential_claims_supported=bool(all(s['inferential_support']['met'] for s in res.values()) and all(s['status'] == 'ok' for s in res.values())),
              experiment_authorized=False, statement='bounded principal integration check through the accepted selector / readers / items / admission / split; no fitting, selection or prediction evaluation; zero admitted items is a possible and honest result')
    MC.save_json(sd / OUTPUTS['preflight'], pf)
    AO = pd.read_parquet(paths['d3_anchor_observations']); anchor_scope = dict(endpoint_observations=int(len(AO)), matches=int(len(AO) // 2), captures=int(AO.pano.nunique()), capture_face_keys=int(len(set(zip(AO.pano, AO.face)))), per_face_supported=anc['readings'][cam['convention']['resolved_reading']]['per_face_supported'])
    rem = remaining(res, removed, D, quar, recipe, anchor_scope)
    MC.save_json(sd / OUTPUTS['remaining'], rem)
    outs = {k: sd / v for k, v in OUTPUTS.items()}
    rec = dict(stage=STAGE, written=MC.now(), recipe_sha256=rsha, consumption_manifest=mident, protocols={p: dict(status=s['status'], shortfall=s['shortfall'], features=s['features'], admission={w: {k: s['admission'][w][k] for k in ('items', 'admitted', 'observation_admissible', 'query_admissible', 'yaw_only_capability_items')} for w in ('fit', 'eval')},
                                                                                                         split=s['split'], setting_role_compatibility=s['setting_role_compatibility'], campaign_gate_met=s['campaign_gate']['met'], inferential_met=s['inferential_support']['met']) for p, s in res.items()},
               controls_passed=controls['passed'], experiment_authorized=False, seconds=round(time.time() - t0, 1),
               execution=dict(cache_operations=execution, note='invocation-specific bookkeeping; resumed runs differ here only, never in the semantic outputs'))
    ic = import_closure(); unloaded = sorted(k for k in CODE if not k.startswith('scripts/') and k not in ic)
    rec['receipt'] = _receipt(rsha, inputs, outs, sd, dict(import_closure=ic, bound_but_not_loaded=unloaded)); MC.save_json(sd / f'{STAGE}.json', rec)
    log(json.dumps(rec['protocols'], default=str)[:4000]); return rec


def r4_scope(D, sc):
    """The 2021 / r4 convention statement from the authenticated d3 anchor test and the per-view decisions (M6-C1 with its precision correction)."""
    a = D[D.m6_heading_source == AD.APPLE_R4_ANCHOR_YAW_SUPPORTED]; direct = int((a.direct_azimuth_evidence == 'd3_anchor_test').sum()); f = sc['per_face_supported']
    ns = int((D.m6_heading_source == AD.APPLE_R4_FACE_SUPPORTED_NOT_INSPECTED).sum()); nf = int((D.m6_heading_source == AD.APPLE_R4_FACE_FAILED).sum())
    return (f'the INSPECTED d3 anchor cohort on 2021 captures ({sc["endpoint_observations"]} endpoint azimuth observations from {sc["matches"]} same-face matches; {sc["captures"]} captures; {sc["capture_face_keys"]} capture-face keys) '
            f'supports the west-positive H1 reading for {", ".join(k for k, v in f.items() if v)} and rejects the H2 offsets there; {", ".join(k for k, v in f.items() if not v)} unsupported. '
            f'{len(a)} accepted qualified_yaw anchor views keep their yaw-only state ({direct} with a direct retained match observation, {len(a) - direct} by the accepted cohort / face rule); '
            f'{ns} further 2021 back / front views carry face-rule support without individual inspection and {nf} left / right views a failed face convention. Yaw only: no full-query or level-camera claim (tilt map not supported).')


def remaining(res, removed, D, quar, recipe, anchor_scope):
    """Classified remaining items: local integration closed by m6, and what is still open (semantics / empirical validation / support / missing data)."""
    adm = {p: s['admission'] for p, s in res.items()}; tot = lambda w, k: sum(a[w][k] for a in adm.values())
    items = [dict(id='consumer_bridge', category='local_integration', state='closed', detail=f'corrected metadata consumed through the accepted selector, readers, items, admission and split; principal items fit {tot("fit", "items")} / eval {tot("eval", "items")}; admitted fit {tot("fit", "admitted")} / eval {tot("eval", "admitted")}'),
             dict(id='recovered_own_headings', category='local_integration', state='closed', detail=f'{int((D.evidence_class == "apple_recorded_heading").sum())} Apple views consume their own recorded heading in one clockwise-azimuth frame with their validation state; donor poses cleared from {int((D.m6_heading_source == AD.CLEARED_DONOR).sum())} views'),
             dict(id='closure_before_selection', category='local_integration', state='closed', detail=f'{len(quar)} quarantined captures removed from every list before selection: {removed}'),
             dict(id='level_camera_geometry', category='empirical_validation', state='open', detail='no view carries the accepted full-query (level) label: the tilt map failed on the inspected holdout and the yaw-supported faces stay yaw-only'),
             dict(id='donor_crop_geometry', category='source_semantics_uncertainty', state='open', detail='donor crops were rendered from donor metadata; an own source-capture heading (when recovered) does not establish their geometry or gravity; exact native donor endpoints have no separate own pose in the traced sources (reviews/m5/camera/principal_pose_audit, scoped absence)'),
             dict(id='google_cross_capture_relation', category='source_semantics_uncertainty', state='open', detail='Google endpoint sidecars preserve panorama-local face / FOV but no authenticated relation to a partner capture (reviews/m5/validation_scope/principal_google_pose_audit); an absolute heading is one possible input, not a universal requirement'),
             dict(id='r4_convention_transfer', category='empirical_validation', state='partly supported (yaw only; back / front)', detail=r4_scope(D, anchor_scope)),
             dict(id='principal_support', category='support_shortfall', state='open', detail={p: s['shortfall'] for p, s in res.items()}),
             dict(id='genuine_campaign_independence', category='actual_missing_source_data', state='open', detail='no verified trip / campaign identity for any evaluation capture; contributor / sequence / date blocks are dependence groupings only')]
    return dict(schema='m6-remaining-items-v1', anchor_scope=anchor_scope, items=items, statement='local consumer integration is closed; this does not claim that all local sources are exhausted')
