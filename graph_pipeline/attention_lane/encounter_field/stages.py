"""Stage orchestration, revision r4 (r2 findings F1, F2, F3, F5 closed in r3; r3 residuals F1a, F5a, F5b, F5c closed here with arms.py / fit.py / features.py).

  preflight                  distinct readiness states derived from the executable checks (inputs, manifest, budgets, models, cohorts, cache verification, admission, split feasibility); launches nothing
  manifest                   recipe input digests enforced, manifest.build + later-Apple missing inputs                                     -> <out>/manifest/
  cohort <protocol> <kind>   manifest.select_cohort; cache materialised and verified; ADMISSION lists (items, item qualification, relative query)   -> <out>/runs/<protocol>__<kind>/
  split <protocol> <kind>    the ONE fit-internal split by protected group with represented settings preserved (fit.split_fit_items), a bound stage   -> runs/.../split/
                             whose persisted lists are re-verified by content (fit.verify_split) at EVERY use (F5a)
  prior / inliers / fit / predict / references / evaluate / panorama  every entry re-verifying cohort tables, admission, split, cache and upstream artefacts
Bindings digest the code (own files + reused dependencies), the recipe, the manifest, the cohort tables, the admission and split digests and the stage
arguments; complete markers record artefact identities and are re-verified on reuse; scoring-support masks are consumed only from the support stage's
completion inventory in agreement with its declared state (F5b); preflight fails closed when the feature trust root cannot be loaded (F5c)."""
import json, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from .common import REPO, BULK, code_hashes, sha_file, digest, save_json, load_json, save_npz, owned, now, runtime, Binding, deterministic, file_identity
from . import manifest as MF, features as FE, arms as A, model as MD, fit as FT, evaluate as EV, metrics as ME

KINDS = ('principal', 'diagnostic')


def load_recipe(path): path = Path(path); return load_json(path), sha_file(path)
def run_dir(out, protocol, kind): return Path(out) / 'runs' / f'{protocol}__{kind}'
def fit_name(arm, budget): return f'{arm}_b{budget}'


def model_cfg(cfg, budget):
    m = dict(cfg['model']); k = m['k_slots']
    if budget % k: raise ValueError(f'budget {budget} is not a multiple of k_slots {k}')
    m['d_z'] = budget // k; MD.check_budget(m); return dict(cfg, model=m)


def check_recipe_budgets(cfg):
    caps = {b: model_cfg(cfg, b)['model']['k_slots'] * min(cfg['model']['d_model'], b // cfg['model']['k_slots']) for b in cfg['budgets']}
    if len(set(caps.values())) != len(caps): raise ValueError(f'budgets with equal effective capacity: {caps}')
    if cfg['decision']['reference_budget'] not in cfg['budgets'] or cfg['decision']['reference_budget'] != max(cfg['budgets']): raise ValueError('the reference budget must be the largest prespecified budget')
    return caps


# -------------------------------------------------------------------------------------------------------------------------- inputs / manifest
def verify_inputs(cfg):
    ident = MF.inputs_identity(); bad = {}
    for k, exp in cfg['inputs'].items():
        cur = ident.get(k, {})
        if not cur.get('exists'): bad[k] = 'missing'
        elif exp is None: bad[k] = 'recipe has no digest for this input'
        elif cur['sha256'] != exp: bad[k] = f'digest {cur["sha256"][:12]} differs from recipe {exp[:12]}'
    if bad: raise RuntimeError(f'input authentication failed: {bad}')
    return ident


def _manifest_binding(cfg, rsha, out): return Binding(Path(out) / 'manifest', digest(dict(code=code_hashes(), recipe=rsha, rules=cfg['manifest'], inputs=cfg['inputs'])), dict(stage='manifest'))


def manifest_stage(cfg, rsha, out, log):
    verify_inputs(cfg); d = Path(out) / 'manifest'; m = cfg['manifest']; b = _manifest_binding(cfg, rsha, out).check()
    if b.complete(): log('manifest: complete (verified)'); return MF.load(d)['ident']
    with owned(d):
        ident = MF.build(d, r_max=m['r_max_m'], r_set=m['r_set_m'], seed=m['seed'], held_out_fraction=m['held_out_fraction'], target_fraction=m.get('target_fraction', 0.3), principal=tuple(m['principal_qualification']), log=log); MF.later_apple_missing_inputs(d, log)
        b.mark_complete(artifacts=['manifest.json', 'protocols.json', 'views.parquet', 'captures.parquet', 'pairs.parquet', 'ordered_pairs.parquet', 'later_apple_missing_inputs.json', 'later_apple_missing_inputs.parquet'], extra=dict(manifest_sha256=ident['manifest_sha256']))
    return ident


def _manifest(cfg, rsha, out):
    b = _manifest_binding(cfg, rsha, out).check(write=False)
    if not b.complete(): raise RuntimeError('manifest stage is not complete for this recipe / code')
    return MF.load(Path(out) / 'manifest')


def _manifest_ident(cfg, rsha, out):
    b = _manifest_binding(cfg, rsha, out).check(write=False)
    if not b.complete(): raise RuntimeError('manifest stage is not complete for this recipe / code')
    return load_json(Path(out) / 'manifest' / 'manifest.json')['manifest_sha256']


# -------------------------------------------------------------------------------------------------------------------------- cohort, admission, split
def cohort_binding(cfg, rsha, protocol, kind, manifest_sha, folder): return Binding(folder, digest(dict(code=code_hashes(), recipe=rsha, manifest=manifest_sha, protocol=protocol, kind=kind, cohort=cfg['cohort'])), dict(stage='cohort', protocol=protocol, kind=kind))


def _admission_counts(rows):
    vc = lambda k: pd.Series([r[k] for r in rows]).value_counts().to_dict() if rows else {}
    return dict(items=len(rows), admitted=sum(1 for r in rows if r['admitted']), by_item_qualification=vc('item_qualification'), by_relative_query=vc('relative_query'), by_query_qualification=vc('query_qualification'), by_query_sources=vc('query_sources'), by_stratum=vc('admission_stratum'),
                observation_admissible=sum(1 for r in rows if r.get('observation_admissible')), query_admissible=sum(1 for r in rows if r.get('query_admissible')))


def write_admission(d, fit, ev, cache, kind, cfg):
    """The cohort's ONE admission list: items of the fit and evaluation pairs with their own qualification and admission; written as parquet tables."""
    rules = cfg['cohort'].get('admission_rules') or A.ADMISSION_RULES; qs = cfg['cohort'].get('qualified_query_sources', []); fi = A.admit(A.items_from_pairs(fit, cache, fit.pair_id.tolist(), qs), kind, rules) if len(fit) else []; ei = A.admit(A.items_from_pairs(ev, cache, ev.pair_id.tolist(), qs), kind, rules) if len(ev) else []
    for name, rows in (('admission_fit', fi), ('admission_eval', ei)): (pd.DataFrame(rows) if rows else pd.DataFrame(columns=EV.ITEM_COLS + ['admitted', 'admission_reason', 'admission_stratum', 'item_qualification', 'relative_query', 'query_sources', 'query_qualification'])).to_parquet(d / f'{name}.parquet', index=False)
    return dict(fit=_admission_counts(fi), eval=_admission_counts(ei), rules=dict(observation=rules[kind], query='qualified' if kind == 'principal' else 'any'), qualified_query_sources=list(qs))


def admission_preview(fit, ev, cache, kind, cfg):
    rules = cfg['cohort'].get('admission_rules') or A.ADMISSION_RULES; qs = cfg['cohort'].get('qualified_query_sources', []); fi = A.admit(A.items_from_pairs(fit, cache, fit.pair_id.tolist(), qs), kind, rules) if len(fit) else []; ei = A.admit(A.items_from_pairs(ev, cache, ev.pair_id.tolist(), qs), kind, rules) if len(ev) else []
    return dict(fit=_admission_counts(fi), eval=_admission_counts(ei)), [it for it in fi if it['admitted']]


def cohort_stage(cfg, rsha, out, protocol, kind, log):
    if kind not in KINDS: raise ValueError(f'kind must be one of {KINDS}')
    M = _manifest(cfg, rsha, out); fit, ev, caps, rec = MF.select_cohort(M, protocol, cfg['cohort'], kind, log); d = run_dir(out, protocol, kind); rec['manifest_sha256'] = M['ident']['manifest_sha256']
    b = cohort_binding(cfg, rsha, protocol, kind, M['ident']['manifest_sha256'], d).check()
    if b.complete(): log(f'cohort {protocol}/{kind}: complete (verified)'); return load_json(d / 'cohort.json')
    with owned(d):
        fit.to_parquet(d / 'fit_pairs.parquet', index=False); ev.to_parquet(d / 'eval_pairs.parquet', index=False); M['captures'][M['captures'].capture.isin(caps)].to_parquet(d / 'captures.parquet', index=False); tables = ['fit_pairs', 'eval_pairs', 'captures']
        if rec['status'] == 'ok':
            cache = FE.TokenCache(Path(out) / 'cache'); V = M['views']; t0 = time.time(); written, verified = cache.materialise(caps, V, FE.BundleFeatures(), log); rec.update(cache_written=written, cache_verified=verified, cache_seconds=round(time.time() - t0, 1), cache_digests=cache.digest(caps))
            rec['admission'] = write_admission(d, fit, ev, cache, kind, cfg); tables += ['admission_fit', 'admission_eval']; mins = cfg['cohort'].get('minimum', {}) if kind == 'principal' else {}
            short = {k: dict(required=v, available=rec['admission'][w]['admitted']) for k, v, w in (('admitted_fit_items', mins.get('admitted_fit_items', 1), 'fit'), ('admitted_eval_items', mins.get('admitted_eval_items', 1), 'eval')) if rec['admission'][w]['admitted'] < v}
            if short: rec['status'] = 'not_evaluable'; rec['shortfall'] = dict(rec['shortfall'], **short)
        else: rec.update(cache_written=0, cache_verified=0, cache_digests={}, admission=None)
        rec['cache_digest'] = digest(rec['cache_digests']); rec['tables'] = {n: sha_file(d / f'{n}.parquet') for n in tables}; rec['written'] = now(); save_json(d / 'cohort.json', rec)
        b.mark_complete(artifacts=['cohort.json'] + [f'{n}.parquet' for n in tables], extra=dict(status=rec['status']))
    adm = rec.get('admission') or {}; log(f'cohort {protocol}/{kind}: {rec["status"]}; {rec["fit_pairs"]} fit pairs / {rec["eval_pairs"]} eval pairs, {rec["captures"]} captures; admitted items fit {adm.get("fit", {}).get("admitted")} eval {adm.get("eval", {}).get("admitted")}'); return rec


def _cohort(cfg, rsha, out, protocol, kind, verify_cache=True):
    d = run_dir(out, protocol, kind)
    if not (d / 'cohort.json').exists(): raise RuntimeError(f'cohort {protocol}/{kind} was never built')
    rec = load_json(d / 'cohort.json'); M_ident = rec['manifest_sha256'] if rec.get('synthetic') else _manifest_ident(cfg, rsha, out); b = cohort_binding(cfg, rsha, protocol, kind, M_ident, d).check(write=False)
    if not b.complete(): raise RuntimeError(f'cohort {protocol}/{kind} is not complete for this recipe / code')
    if rec['manifest_sha256'] != M_ident: raise RuntimeError('cohort was built from another manifest')
    for n, h in rec['tables'].items():
        if sha_file(d / f'{n}.parquet') != h: raise RuntimeError(f'cohort table {n} differs from its recorded digest: refused')
    if rec['status'] != 'ok': raise RuntimeError(f'cohort {protocol}/{kind} is not evaluable: {rec["shortfall"]}')
    cache = FE.TokenCache(Path(out) / 'cache'); caps = sorted(rec['cache_digests'])
    if verify_cache:
        mode = cfg.get('cache_verify', 'full'); todo = caps if mode == 'full' else sorted(np.random.default_rng(0).choice(caps, min(len(caps), max(8, len(caps) // 20)), replace=False).tolist())
        for c in todo:
            if cache.verify(c) != rec['cache_digests'][c]: raise RuntimeError(f'cache record {c} differs from the cohort\'s recorded digest: refused')
    return d, rec, pd.read_parquet(d / 'fit_pairs.parquet'), pd.read_parquet(d / 'eval_pairs.parquet'), cache


def _items(d, which):
    """Admitted items of the cohort's bound admission table (item dicts)."""
    df = pd.read_parquet(d / f'admission_{which}.parquet'); rows = [dict(r) for r in df[df.admitted].to_dict('records')] if len(df) else []
    for r in rows:
        v = r.get('corr_view_context'); r['corr_view_context'] = None if v is None or (isinstance(v, float) and v != v) else v
    return rows


def stage_binding(cfg, rsha, out, protocol, kind, rec, **args): return digest(dict(code=code_hashes(), recipe=rsha, cohort=rec['cache_digest'], tables=rec['tables'], protocol=protocol, kind=kind, **args))


def _split_binding(cfg, rsha, out, protocol, kind, rec, d): fc = cfg['fit']; return Binding(d / 'split', stage_binding(cfg, rsha, out, protocol, kind, rec, stage='split', val_fraction=fc['val_fraction'], seed=fc['seed']), dict(stage='split'))


def _split_context(cfg, rsha, out, protocol, kind, rec, d, ev):
    items = _items(d, 'fit'); preserve = sorted(set(int(x) for x in ev.setting)) if protocol == 'represented' else []; return items, set(rec['eval_target_captures']), preserve


def split_stage(cfg, rsha, out, protocol, kind, log):
    """The one fit-internal split of the admitted fit items (group-wise, represented evaluation settings preserved): a bound stage (split/split.json with
    its completion inventory). Its lists are re-verified by content at every later use (fit.verify_split); a completed stage is returned only after
    that verification."""
    d, rec, fit, ev, cache = _cohort(cfg, rsha, out, protocol, kind); fc = cfg['fit']; b = _split_binding(cfg, rsha, out, protocol, kind, rec, d).check(); p = d / 'split' / 'split.json'
    if b.complete(): return _split(cfg, rsha, out, protocol, kind, rec, d)[2]
    items, forbidden, preserve = _split_context(cfg, rsha, out, protocol, kind, rec, d, ev)
    with owned(d / 'split'):
        tr, va, srec = FT.split_fit_items(items, fc['val_fraction'], fc['seed'], forbidden=forbidden, preserve_settings=preserve)
        srec.update(binding=b.digest, protocol=protocol, kind=kind, split_sha256=FT.split_digest(srec['train_keys'], srec['val_keys']), written=now()); save_json(p, srec); b.mark_complete(artifacts=['split.json'], extra=dict(split_sha256=srec['split_sha256']))
    log(f'split {protocol}/{kind}: {srec["train_items"]} train / {srec["val_items"]} validation items, {srec["val_groups"]} validation groups, preserved settings {srec["preserved_settings"]}'); return _split(cfg, rsha, out, protocol, kind, rec, d)[2]


def _split(cfg, rsha, out, protocol, kind, rec, d):
    """(train items, val items, split record) of the bound split stage, authenticated by content on EVERY call: completion inventory (file identity),
    then fit.verify_split (partition, disjointness, forbidden, preservation, re-derived digest). The record's split_sha256 is the re-derived digest."""
    b = _split_binding(cfg, rsha, out, protocol, kind, rec, d)
    if not (d / 'split' / 'COMPLETE.json').exists(): split_stage(cfg, rsha, out, protocol, kind, lambda m: None)   # the one bound split, computed on first use
    b.check(write=False)
    if not b.complete(): raise RuntimeError('split stage is not complete (artefact missing or changed): refused')
    s = load_json(d / 'split' / 'split.json'); ev = pd.read_parquet(d / 'eval_pairs.parquet'); items, forbidden, preserve = _split_context(cfg, rsha, out, protocol, kind, rec, d, ev)
    tr, va, dg = FT.verify_split(s, items, forbidden=forbidden, preserve_settings=preserve); s = dict(s, split_sha256=dg); return tr, va, s


# -------------------------------------------------------------------------------------------------------------------------- prior / fit
def prior_stage(cfg, rsha, out, protocol, kind, log):
    d, rec, fit, ev, cache = _cohort(cfg, rsha, out, protocol, kind); p = d / 'prior.npz'; bd = stage_binding(cfg, rsha, out, protocol, kind, rec, stage='prior')
    if p.exists():
        r = load_json(d / 'prior.json')
        if r['binding'] != bd or sha_file(p) != r['prior_sha256']: raise RuntimeError('prior.npz belongs to another binding or differs from its digest: refused')
        return A.PositionalPrior.from_arrays(np.load(p))
    with owned(d / 'prior_lock'):
        pr = A.PositionalPrior().fit(cache, sorted(set(fit.target))); save_npz(p, **pr.arrays()); save_json(d / 'prior.json', dict(fit_target_captures=len(set(fit.target)), providers={k: int(v.sum()) for k, v in pr.count.items()}, binding=bd, prior_sha256=sha_file(p)))
    log(f'prior {protocol}/{kind}: {len(set(fit.target))} fit target captures'); return pr


def fit_stage(cfg, rsha, out, protocol, kind, arm, budget, log, stop_after_steps=None):
    d, rec, fit, ev, cache = _cohort(cfg, rsha, out, protocol, kind); tr, va, s = _split(cfg, rsha, out, protocol, kind, rec, d); f = d / 'fits' / fit_name(arm, budget); c2 = model_cfg(cfg, budget)
    b = Binding(f, stage_binding(cfg, rsha, out, protocol, kind, rec, stage='fit', arm=arm, budget=budget, fit=c2['fit'], model=c2['model'], split=s['split_sha256']), dict(stage='fit', arm=arm, budget=budget)).check()
    if b.complete():
        r = load_json(f / 'fit_stats.json')
        if r.get('train_item_keys_sha256') != FT.keys_digest(tr) or r.get('val_item_keys_sha256') != FT.keys_digest(va) or r.get('split_sha256') != s['split_sha256']: raise RuntimeError(f'fit {fit_name(arm, budget)}: the recorded optimiser membership differs from the current split lists: refused')
        log(f'fit {arm} b{budget}: complete (verified)'); return r
    with owned(f):
        r = FT.train(c2, arm, tr, va, cache, f, log, stop_after_steps=stop_after_steps, split_sha256=s['split_sha256'])
        if r.get('stopped'): return r
        r['export_reload_max_abs'] = FT.export_reload_parity(f, tr, cache, c2['fit']['tokens_per_view'], c2['fit']['seed']); r['represented_settings_preserved'] = s['preserved_settings_in_train']; save_json(f / 'fit_stats.json', r); b.mark_complete(artifacts=['final.pt', 'fit_stats.json', 'export_fixture.npz'], extra=dict(steps=r['steps']))
    return r


def _fit_folder(cfg, rsha, out, protocol, kind, rec, arm, budget, d):
    _, _, s = _split(cfg, rsha, out, protocol, kind, rec, d); f = d / 'fits' / fit_name(arm, budget); c2 = model_cfg(cfg, budget)
    b = Binding(f, stage_binding(cfg, rsha, out, protocol, kind, rec, stage='fit', arm=arm, budget=budget, fit=c2['fit'], model=c2['model'], split=s['split_sha256']), dict(stage='fit', arm=arm, budget=budget)).check(write=False)
    if not b.complete(): raise RuntimeError(f'fit {fit_name(arm, budget)} is not complete (or its artefacts are missing / changed)')
    r = load_json(f / 'fit_stats.json'); tr, va, _ = _split(cfg, rsha, out, protocol, kind, rec, d)
    if r.get('train_item_keys_sha256') != FT.keys_digest(tr) or r.get('val_item_keys_sha256') != FT.keys_digest(va): raise RuntimeError(f'fit {fit_name(arm, budget)}: the recorded optimiser membership differs from the current split lists: refused')
    return f


# -------------------------------------------------------------------------------------------------------------------------- predict / references
PRED_ARTIFACTS = ['predictions.npz', 'items.parquet', 'predict.json']


def predict_stage(cfg, rsha, out, protocol, kind, arm, budget, log, intervention=None):
    d, rec, fit, ev, cache = _cohort(cfg, rsha, out, protocol, kind); f = _fit_folder(cfg, rsha, out, protocol, kind, rec, arm, budget, d); name = fit_name(arm, budget) + (f'@{intervention}' if intervention else ''); p = d / 'predictions' / name
    b = Binding(p, stage_binding(cfg, rsha, out, protocol, kind, rec, stage='predict', fit=sha_file(f / 'final.pt'), intervention=intervention, seed=cfg['evaluate']['seed'], tokens=cfg['fit']['tokens_per_view']), dict(stage='predict', arm=arm, budget=budget, intervention=intervention)).check()
    if b.complete(): log(f'predict {name}: complete (verified)'); return p
    with owned(p):
        model, _ = FT.load_final(f); items = _items(d, 'eval'); donors = None; arts = list(PRED_ARTIFACTS)
        if intervention == 'wrong_place':
            C = pd.read_parquet(d / 'captures.parquet'); pooled = A.pooled_vectors(cache, sorted(set(fit.context) | set(fit.target) | set(ev.context))); donors, drec = A.select_donors(ev, C, rec['fit_captures'], pooled, cfg['evaluate']['seed'], cfg['evaluate'].get('donor_rules')); save_json(p / 'donors.json', drec); arts.append('donors.json')
        EV.predict(model, items, cache, cfg['fit']['tokens_per_view'], cfg['evaluate']['seed'], cfg['evaluate']['batch'], p, intervention=intervention, donors=donors, log=log); b.mark_complete(artifacts=arts)
    return p


def reference_stage(cfg, rsha, out, protocol, kind, which, log):
    d, rec, fit, ev, cache = _cohort(cfg, rsha, out, protocol, kind); p = d / 'predictions' / which; pr = prior_stage(cfg, rsha, out, protocol, kind, log)
    b = Binding(p, stage_binding(cfg, rsha, out, protocol, kind, rec, stage=which, prior=sha_file(d / 'prior.npz'), tol=cfg['evaluate']['copy_tol_deg'], copy_rules=cfg['evaluate'].get('copy_rules') if which == 'qualified_copy' else None), dict(stage=which)).check()
    if b.complete(): return p
    with owned(p): EV.predict_reference(which, _items(d, 'eval'), cache, pr, p, cfg['evaluate']['copy_tol_deg'], log, copy_rules=cfg['evaluate'].get('copy_rules')); b.mark_complete(artifacts=PRED_ARTIFACTS)
    return p


# -------------------------------------------------------------------------------------------------------------------------- qualified geometry (scoring support)
def inlier_binding(cfg, rsha, out, protocol, kind, rec, d): return Binding(d / 'inliers', stage_binding(cfg, rsha, out, protocol, kind, rec, stage='inliers'), dict(stage='inliers'))


SUPPORT_ARTIFACTS = ('inliers.json', 'inlier_cells.npz'); STAGE_FILES = ('binding.json', 'COMPLETE.json', 'run.lock')


def inlier_stage(cfg, rsha, out, protocol, kind, log):
    """Principal cohorts: re-match every established evaluation pair's corresponding views; store the target view's inlier-supported cells per admitted item,
    with the SIFT shard digests and the correspondence code digest. Without usable geometry an explicit unavailable record. Recovery contract: an
    incomplete stage folder is cleared of its own stale artefacts before the stage writes (logged); any other file refuses the stage."""
    d, rec, fit, ev, cache = _cohort(cfg, rsha, out, protocol, kind); p = d / 'inliers'; b = inlier_binding(cfg, rsha, out, protocol, kind, rec, d).check()
    if b.complete(): _inlier_support(cfg, rsha, out, protocol, kind, rec, d); return load_json(p / 'inliers.json')
    with owned(p):
        stale = [q.name for q in p.iterdir() if q.name not in STAGE_FILES]
        for name in stale:
            if name not in SUPPORT_ARTIFACTS: raise RuntimeError(f'support stage folder holds an unexpected file {name}: refused (remove it deliberately)')
            (p / name).unlink(); log(f'inliers {protocol}/{kind}: removed stale incomplete artefact {name} before rebuilding')
        from . import qualify_geometry as QG
        vp = Path(out) / 'manifest' / 'views.parquet'; V = pd.read_parquet(vp, columns=['observation_id', 'native_global_index']).set_index('observation_id') if vp.exists() else None; items = _items(d, 'eval'); cells = {}; recs = {}; shards = {}
        for it in items:
            if it['item_qualification'] != 'established_corresponding_view' or it.get('corr_view_context') is None: continue
            if V is None: recs[it['item_key']] = dict(status='unavailable', reason='no manifest views (synthetic cohort)'); continue
            gc, gt = V.native_global_index.get(it['corr_view_context']), V.native_global_index.get(it['target_observation'])
            if gc is None or gt is None or pd.isna(gc) or pd.isna(gt): recs[it['item_key']] = dict(status='unavailable', reason='native index unknown'); continue
            cc, ct, r = QG.inlier_cells(int(gc), int(gt)); shards.update(r.pop('shards', {})); recs[it['item_key']] = r
            if ct is not None: cells[it['item_key']] = ct
        if cells: save_npz(p / 'inlier_cells.npz', **cells)
        save_json(p / 'inliers.json', dict(status='available' if cells else 'unavailable', items_considered=len(recs), items_with_cells=len(cells), cell_item_keys=sorted(cells), records=recs, feature_shards_sha256=shards, written=now())); b.mark_complete(artifacts=['inliers.json'] + (['inlier_cells.npz'] if cells else []))
    return load_json(p / 'inliers.json')


def _inlier_support(cfg, rsha, out, protocol, kind, rec, d):
    """(cells or None, identity) of the bound support stage. 'not_run' when never run. A complete stage is consumed ONLY through its completion inventory:
    the folder may hold nothing beyond the listed artefacts and the stage files; the declared state, the inventory and the mask / item identities must
    agree (available <=> inlier_cells.npz listed, keys == the declared cell item keys == the geometric records); any disagreement refuses."""
    p = d / 'inliers'
    if not (p / 'COMPLETE.json').exists(): return None, dict(status='not_run')
    b = inlier_binding(cfg, rsha, out, protocol, kind, rec, d).check(write=False)
    if not b.complete(): raise RuntimeError('inlier stage artefacts changed or missing: refused')
    listed = set(load_json(p / 'COMPLETE.json')['artifacts']); extra = sorted(q.name for q in p.iterdir() if q.name not in listed and q.name not in STAGE_FILES)
    if extra: raise RuntimeError(f'support stage folder holds files outside its completion inventory {extra}: refused (an unavailable stage consumes no leftover masks)')
    inf = load_json(p / 'inliers.json'); declared = sorted(inf.get('cell_item_keys', [])); geometric = sorted(k for k, r in inf['records'].items() if r.get('status') == 'geometric')
    ident = dict(status=inf['status'], inliers_json=file_identity(p / 'inliers.json')['sha256'], inlier_cells=file_identity(p / 'inlier_cells.npz')['sha256'] if 'inlier_cells.npz' in listed else None, items_with_cells=int(inf.get('items_with_cells', 0)))
    if inf['status'] == 'unavailable':
        if 'inlier_cells.npz' in listed or declared or inf.get('items_with_cells', 0): raise RuntimeError('support stage declares unavailable but lists masks: refused')
        return None, ident
    if inf['status'] != 'available' or 'inlier_cells.npz' not in listed: raise RuntimeError(f'support stage state {inf["status"]} disagrees with its inventory: refused')
    with np.load(p / 'inlier_cells.npz', allow_pickle=False) as z: cells = {k: z[k] for k in z.files}
    if sorted(cells) != declared or declared != geometric or len(cells) != inf.get('items_with_cells'): raise RuntimeError('support masks disagree with the declared cell items / geometric records: refused')
    admitted = {it['item_key'] for it in _items(d, 'eval')}
    if not set(cells) <= admitted: raise RuntimeError('support masks name items outside the admitted evaluation list: refused')
    return cells, ident


# -------------------------------------------------------------------------------------------------------------------------- evaluate
def evaluate_stage(cfg, rsha, out, protocol, kind, log):
    d, rec, fit, ev, cache = _cohort(cfg, rsha, out, protocol, kind); e = d / 'evaluation'; preds, fits = {}, {}; _, _, s = _split(cfg, rsha, out, protocol, kind, rec, d)
    for q in sorted((d / 'predictions').glob('*')) if (d / 'predictions').exists() else []:
        arm_b, _, iv = q.name.partition('@'); arm, _, bud = arm_b.rpartition('_b')
        if arm in EV.LEARNED and bud.isdigit():
            f = _fit_folder(cfg, rsha, out, protocol, kind, rec, arm, int(bud), d); bb = Binding(q, stage_binding(cfg, rsha, out, protocol, kind, rec, stage='predict', fit=sha_file(f / 'final.pt'), intervention=iv or None, seed=cfg['evaluate']['seed'], tokens=cfg['fit']['tokens_per_view']), {})
            if bb.complete(): preds[q.name] = q; fits.setdefault(fit_name(arm, int(bud)), load_json(f / 'fit_stats.json'))
        elif q.name in EV.REFERENCES:
            bb = Binding(q, stage_binding(cfg, rsha, out, protocol, kind, rec, stage=q.name, prior=sha_file(d / 'prior.npz'), tol=cfg['evaluate']['copy_tol_deg'], copy_rules=cfg['evaluate'].get('copy_rules') if q.name == 'qualified_copy' else None), {})
            if bb.complete(): preds[q.name] = q
    cells, inl_ident = _inlier_support(cfg, rsha, out, protocol, kind, rec, d)
    b = Binding(e, stage_binding(cfg, rsha, out, protocol, kind, rec, stage='evaluate', predictions={k: file_identity(v / 'predictions.npz')['sha256'] for k, v in preds.items()}, inliers=inl_ident, decision=cfg['decision'], budgets=cfg['budgets'], split=s['split_sha256']), dict(stage='evaluate')).check()
    if b.complete(): return load_json(e / 'evaluation.json')
    with owned(e):
        stats = {str(b_): fits[fit_name('spatial', b_)] for b_ in cfg['budgets'] if fit_name('spatial', b_) in fits}; sel, srec = EV.select_budget(stats, cfg['decision'], cfg['budgets']); names = {}
        for k, q in preds.items():
            arm_b, _, iv = k.partition('@'); arm, _, bud = arm_b.rpartition('_b')
            if arm in EV.LEARNED and sel is not None and (int(bud) == sel or (arm == 'prior' and int(bud) == cfg['decision']['reference_budget'])): names[arm + (f'@{iv}' if iv else '')] = q
            else: names[k] = q
        cov = load_json(preds[f'spatial_b{sel}@wrong_place'] / 'predict.json').get('donor_coverage') if sel is not None and f'spatial_b{sel}@wrong_place' in preds else None
        summary = EV.summarise(names, cache, e, log, inlier_cells=cells); dec = EV.decide(summary, cfg['decision'], cohort_kind=kind, selection=srec, donor_coverage=cov)
        rec_out = dict(protocol=protocol, kind=kind, bounded_cohort=rec['bounded'], cohort={k: rec.get(k) for k in ('fit_pairs', 'eval_pairs', 'fit_settings', 'eval_settings', 'fit_campaigns', 'eval_campaigns', 'qualification_eval', 'qualification_fit', 'admission')}, split=dict(split_sha256=s['split_sha256'], train_items=s['train_items'], val_items=s['val_items'], preserved_settings_in_train=s['preserved_settings_in_train']),
                       budget_selection=srec, selected_budget=sel, fit_stats={k: dict(steps=v['steps'], fit_val_primary=v['fit_val_primary'], final_loss=v['final_loss'], first_loss=v.get('first_loss'), parameters=v['parameters'], export_reload_max_abs=v.get('export_reload_max_abs'), train_items=v['train_items'], represented_settings_preserved=v.get('represented_settings_preserved')) for k, v in fits.items()},
                       arms=list(names), wrong_place_donor_coverage=cov, inlier_support=inl_ident, decision=dec, summary_sha256=sha_file(e / 'summary.json'), written=now(), statement=('DIAGNOSTIC cohort: engineering numbers only' if kind != 'principal' else 'principal cohort') + ('; bounded' if rec['bounded'] else '; full protocol population'))
        save_json(e / 'evaluation.json', rec_out); b.mark_complete(artifacts=['evaluation.json', 'summary.json'] + [f'scores_{n}.parquet' for n in names])
    return rec_out


# -------------------------------------------------------------------------------------------------------------------------- panorama diagnostic
def panorama_stage(cfg, rsha, out, protocol, kind, log, arm='spatial', budget=None):
    d, rec, fit, ev, cache = _cohort(cfg, rsha, out, protocol, kind); pr = prior_stage(cfg, rsha, out, protocol, kind, log); caps = rec['eval_target_captures'][:cfg['panorama']['max_captures']]
    budgets = [b_ for b_ in cfg['budgets'] if (d / 'fits' / fit_name(arm, b_) / 'COMPLETE.json').exists()]; budget = budget or (min(budgets) if budgets else None)
    f = _fit_folder(cfg, rsha, out, protocol, kind, rec, arm, budget, d) if budget is not None else None; p = d / 'panorama'
    b = Binding(p, stage_binding(cfg, rsha, out, protocol, kind, rec, stage='panorama', caps=caps, fit=sha_file(f / 'final.pt') if f else None, pano=cfg['panorama']), dict(stage='panorama')).check()
    if b.complete(): return load_json(p / 'panorama.json')
    with owned(p):
        items = A.panorama_items(cache, caps, cfg['panorama']['max_context']); out_rec = dict(items=len(items), captures=len(caps), learned=dict(arm=arm, budget=budget, fit_sha256=sha_file(f / 'final.pt') if f else None), by_kind_count={}); arts = ['panorama.json']
        if len(items):
            df = pd.DataFrame(items); out_rec['by_kind_count'] = {f'{k}:{n}': int(v) for (k, n), v in df.groupby(['kind', 'n_context']).size().items()}; preds_e = []
            for it in items: r = cache.read(it['target']); pe, _ = A.edge_copy_predict(r, it['target_view'], it['context_views'], pr); preds_e.append(pe)
            EV._save_reference(items, preds_e, ['edge_copy'] * len(items), p / 'edge_copy', 'edge_copy'); EV._save_reference(items, [pr.predict(str(cache.read(it['target'])['provider'][it['target_view']]))[0] for it in items], ['positional_mean'] * len(items), p / 'positional_mean', 'positional_mean'); names = ['edge_copy', 'positional_mean']
            if f is not None: model, _ = FT.load_final(f); EV.predict(model, items, cache, cfg['fit']['tokens_per_view'], cfg['evaluate']['seed'], cfg['evaluate']['batch'], p / 'learned', log=log, allow_same_capture=True); names.append('learned')
            arts += [f'{n}/{a}' for n in names for a in PRED_ARTIFACTS]; res = {}
            for name in names:
                for excl in (False, True):
                    sc = EV.score_folder(p / name, cache, overlap_exclude=excl); sc['key'] = sc.kind + ':' + sc.n_context.astype(str)
                    res[f'{name}:overlap_excluded={excl}'] = {k: dict(n=int(len(g)), primary_band=float(g.primary_band.mean()), pooled_content=float(g.pooled_content.mean()), detail_cos=float(g.detail_cos.mean())) for k, g in sc.groupby('key')}
            out_rec['results'] = res; out_rec['matched_comparison'] = {n: dict(adjacent_1=res[f'{n}:overlap_excluded=True'].get('adjacent:1'), opposing_only_1=res[f'{n}:overlap_excluded=True'].get('opposing_only:1')) for n in names}
        save_json(p / 'panorama.json', out_rec); b.mark_complete(artifacts=arts)
    return out_rec


# -------------------------------------------------------------------------------------------------------------------------- preflight
def preflight(cfg, rsha, out, log=print):
    """Readiness derived from the executable checks (no launch): per cohort the pair status, the cache state (absent / partial / present / verified against the
    manifest views and trusted shards / verification_failed), the admission counts and the split feasibility when the cache is verified. engineering_ready
    requires the code, inputs, budgets, runnable models, a complete manifest and NO blocker; experiment_ready additionally requires every requested protocol's
    principal cohort evaluable with verified inputs. ready_to_materialize (cohort evaluable, cache absent) is distinct from verified_inputs."""
    out = Path(out); rep = dict(written=now(), recipe_sha256=rsha, runtime=runtime(), states={}, blockers=[], would_launch='nothing: preflight only')
    try: rep['code'] = code_hashes(); rep['states']['code_available'] = True
    except Exception as ex: rep['states']['code_available'] = False; rep['blockers'].append(str(ex))
    try: rep['inputs'] = verify_inputs(cfg); rep['states']['inputs_verified'] = True
    except Exception as ex: rep['states']['inputs_verified'] = False; rep['blockers'].append(str(ex)); rep['inputs'] = MF.inputs_identity()
    try: rep['budgets'] = check_recipe_budgets(cfg); rep['states']['budgets_attainable'] = True
    except Exception as ex: rep['states']['budgets_attainable'] = False; rep['blockers'].append(str(ex))
    rep['models'] = {}; model_ok = True
    for bud in cfg['budgets']:
        try:
            c2 = model_cfg(cfg, bud); deterministic(0); mdl = MD.build(c2['model'], 'spatial'); x = dict(X=torch.randn(2, 8, c2['model']['d_feat']), pos=torch.rand(2, 8, 2), heading=torch.full((2, 8), float('nan')), hfov=torch.full((2, 8), float('nan')), provider=torch.ones(2, 8, dtype=torch.long), mask=torch.ones(2, 8, dtype=torch.bool))
            q = dict(pos=torch.rand(2, 5, 2), heading=torch.zeros(2, 5), hfov=torch.full((2, 5), 64.0), provider=torch.ones(2, 5, dtype=torch.long)); y = mdl(x, q); MD.feature_loss(y, torch.nn.functional.normalize(torch.randn_like(y), dim=-1), torch.ones(2, 5, dtype=torch.bool)).backward()
            rep['models'][str(bud)] = dict(mdl.parameter_counts(), id_free=MD.id_free(mdl)[0])
        except Exception as ex: model_ok = False; rep['blockers'].append(f'budget {bud}: {type(ex).__name__}: {ex}')
    rep['states']['models_runnable'] = model_ok; rep['states']['manifest_complete'] = False; rep['cohorts'] = {}; principal = {}
    try:
        M = _manifest(cfg, rsha, out); rep['states']['manifest_complete'] = True; ident = M['ident']; rep['manifest'] = dict(sha256=ident['manifest_sha256'], counts=ident['counts'], read_boundary=ident['views']['read_boundary'])
        if (out / 'manifest' / 'later_apple_missing_inputs.json').exists():
            la = load_json(out / 'manifest' / 'later_apple_missing_inputs.json'); rep['missing_inputs'] = dict(later_apple=dict(cached_crops=la['cached_crops'], cached_panoramas=la['cached_panoramas'], with_features=la['in_images_ledger'], by_anchor_distance=la['by_anchor_distance'], required_step='decode + one frozen teacher pass into a separate versioned dataset (not authorized here)'))
        cache = FE.TokenCache(out / 'cache'); trusted = None
        try:
            trusted = FE.BundleFeatures().trusted
            if not trusted: raise RuntimeError('the bundle manifest lists no trusted shard digests')
            rep['states']['trust_root_loaded'] = True; rep['trust_root'] = dict(trusted_shards=len(trusted))
        except Exception as ex: trusted = None; rep['states']['trust_root_loaded'] = False; rep['blockers'].append(f'trusted feature manifest cannot be loaded: {type(ex).__name__}: {ex}')   # F5c: fail closed, never verify a cache against itself
        for protocol in cfg['protocols']:
            for kind in KINDS:
                key = f'{protocol}__{kind}'
                try:
                    fit, ev, caps, r = MF.select_cohort(M, protocol, cfg['cohort'], kind, lambda s: None); state = {k: r[k] for k in ('status', 'shortfall', 'fit_pairs', 'eval_pairs', 'fit_settings', 'eval_settings', 'fit_campaigns', 'eval_campaigns', 'qualification_eval', 'verdict_capability')}; state['captures'] = len(caps)
                    present = [c for c in caps if cache.has(c)]; state['cache'] = dict(present=len(present), verified=0, state='absent' if not present else ('partial' if len(present) < len(caps) else 'present')); state['verified_inputs'] = False
                    if r['status'] == 'ok' and caps and len(present) == len(caps) and trusted is None: state['cache'].update(state='trust_root_unavailable', failures=['the trusted feature manifest could not be loaded: verification refused'])
                    elif r['status'] == 'ok' and caps and len(present) == len(caps):
                        ok, bad = 0, []
                        for c in caps:
                            try: cache.verify(c, M['views'][M['views'].source_capture_group == c] if 'provider_view' in M['views'] else None, trusted); ok += 1
                            except Exception as ex: bad.append(f'{c[:12]}: {ex}')
                        state['cache'].update(verified=ok, state='verified' if ok == len(caps) else 'verification_failed', failures=bad[:5])
                        if ok == len(caps):
                            adm, fit_items = admission_preview(fit, ev, cache, kind, cfg); state['admission'] = adm
                            try: tr, va, srec = FT.split_fit_items(fit_items, cfg['fit']['val_fraction'], cfg['fit']['seed'], forbidden=set(r['eval_target_captures']), preserve_settings=sorted(set(int(x) for x in ev.setting)) if protocol == 'represented' else []); state['split'] = dict(status='ok', train_items=srec['train_items'], val_items=srec['val_items'], preserved_settings_in_train=srec['preserved_settings_in_train'])
                            except Exception as ex: state['split'] = dict(status='failed', error=str(ex))
                            mins = cfg['cohort'].get('minimum', {}) if kind == 'principal' else {}
                            state['verified_inputs'] = bool(state['split']['status'] == 'ok' and adm['fit']['admitted'] >= mins.get('admitted_fit_items', 1) and adm['eval']['admitted'] >= mins.get('admitted_eval_items', 1))
                    state['ready_to_materialize'] = bool(r['status'] == 'ok' and state['cache']['state'] == 'absent'); rep['cohorts'][key] = state
                    if kind == 'principal': principal[protocol] = state
                except Exception as ex: rep['cohorts'][key] = dict(status='error', error=f'{type(ex).__name__}: {ex}'); rep['blockers'].append(f'cohort {key}: {type(ex).__name__}: {ex}')
    except Exception as ex: rep['blockers'].append(f'manifest: {type(ex).__name__}: {ex}')
    rep['states']['qualified_coverage'] = {p: s.get('status') for p, s in principal.items()}; rep['states']['verified_inputs'] = {p: bool(s.get('verified_inputs')) for p, s in principal.items()}
    base_ok = bool(rep['states']['code_available'] and rep['states']['inputs_verified'] and rep['states']['budgets_attainable'] and rep['states']['models_runnable'] and rep['states']['manifest_complete'] and not rep['blockers'])
    rep['states']['engineering_ready'] = base_ok
    rep['states']['experiment_ready'] = bool(base_ok and principal and set(principal) == set(cfg['protocols']) and all(s.get('status') == 'ok' and s.get('verified_inputs') for s in principal.values()))
    rep['measured'] = cfg.get('measured') or 'no measured timings in the recipe: runtime is unforecast'; save_json(out / 'preflight.json', rep); log(json.dumps(dict(states=rep['states'], blockers=rep['blockers']), default=str)); return rep
