"""Stages of the 2026-10-16 engineering generation (CLI `scripts/biel_field/biel_field.py`): codes, diagnose, readout-fit, readout-evaluate,
readout-reproduce, readout-export. Revision r3 (Codex reviews 2026-10-16, r1 and r2):
  * every stage that samples or trains establishes the deterministic runtime and records it (reproduce is saved-array arithmetic);
  * the code support comes from the cache manifest (the route that produced the codes);
  * a readout run is described by a CANONICAL binding record (`run_binding_inputs`: cache name and content identity, support, protocol, stop
    share, seed, folds identity, every row-set hash, registry identity, effective specs including the epoch override and seed, pair settings and
    the supported-pair artefact digest, code hashes) whose digest is `run_binding`; fit refuses a differing record before anything is written,
    and evaluate / reproduce / export RECOMPUTE the record from the artefacts on disk (row files, pair file, cache, heads) and compare every
    hash, the split / capture separation of the row sets, the fold membership of the scored rows and each head's spec and binding;
  * one run lock (`run.lock`) is held by fit, evaluate, reproduce and export for the whole stage; heads keep their own writer lock; export
    publishes atomically. No stage requests an outer-test row."""
import fcntl, json, os, time
from pathlib import Path
import numpy as np, torch
from .common import save_json, load_json, sha_array, sha_file, digest, code_hashes, now, mem
from .model import BielField
from . import codes as CD, readout as RO
from .targets import supported_pairs, unpack_bits

REGISTRY = Path('/home/jubooz/landscape_signatures/config/biel_field_readout_registry_20261016.json')
RUN_LOCK = 'run.lock'


def _campaign_model(campaign, run):
    p = Path(campaign) / 'fits' / run / 'field_model.pt'; ck = torch.load(p, map_location='cpu', weights_only=False); return p, ck


def build_field(ck, dims, device):
    m = BielField(ck['cfg'], dims['n_cells'], dims['vocab_size'], dims['d_scene3'], dims['d_local3']).to(device); m.load_state_dict(ck['state']); m.eval()
    for q in m.parameters(): q.requires_grad_(False)
    return m


def decoder_from_cache(man, device):
    """The frozen decoder (whole BielField, parameters frozen) of the model a cache was built from, verified by hash; its route support must equal the cache's."""
    p = Path(man['model']['path']); ck = torch.load(p, map_location='cpu', weights_only=False)
    if sha_file(p) != man['model']['sha256'] or ck['binding'] != man['model']['binding']: raise ValueError('cache model changed since the cache was built')
    m = build_field(ck, man['dims'], device)
    if CD.support_of(m) != man.get('code_support'): raise ValueError(f"cache support {man.get('code_support')} differs from the model route {CD.support_of(m)}")
    return m, ck


def _lock(folder, name=RUN_LOCK):
    """Exclusive, non-blocking ownership of a folder for the duration of a stage (the handle must be kept alive by the caller)."""
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True); f = (folder / name).open('w')
    try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError: f.close(); raise SystemExit(f'another worker owns {folder} ({name})')
    return f


def cache_stage16(a, out, log):
    from .train import RealData, deterministic
    deterministic(); device = torch.device(a.device); p, ck = _campaign_model(a.campaign, a.run); data = RealData(device, log, a.workers, a.depth, 32)
    try:
        model = build_field(ck, dict(n_cells=data.n_cells, vocab_size=data.vocab_size, d_scene3=data.d_scene3, d_local3=data.d_local3), device)
        tr, va = np.asarray(data.tr), np.asarray(data.va); rec = {}
        if a.train_rows: g = np.random.default_rng(a.seed); tr = np.sort(g.choice(tr, min(a.train_rows, len(tr)), replace=False)); rec['bounded_train_rows'] = int(len(tr))
        if a.val_rows: g = np.random.default_rng(a.seed + 1); va = np.sort(g.choice(va, min(a.val_rows, len(va)), replace=False)); rec['bounded_val_rows'] = int(len(va))
        name = a.name or (a.run + ('_bounded' if (a.train_rows or a.val_rows) else '')); folder = out / 'cache' / name; lock = _lock(folder)
        man = CD.build_cache(model, data, tr, va, folder, device, log, a.chunk_rows, CD.model_identity(p, ck, model), 'biel_field_engineering_20261016_r3', a.estimate_only, a.max_chunks)
    finally: data.close()
    man['cohort'] = rec | dict(seed=a.seed, campaign=str(a.campaign), run=a.run); man['read_ledger'] = data.contract.ledger_record(); man['outer_test_rows_read'] = 0; man['runtime'] = RO.runtime_identity(device); save_json(folder / 'manifest.json', man); lock.close(); return 0


def diagnose_stage(a, out, log):
    from .train import deterministic
    deterministic(); device = torch.device(a.device); C = CD.Cache(out / 'cache' / a.name).load(); model, ck = decoder_from_cache(C['manifest'], device)
    rec = CD.diagnose(C, model, device, a.sample_rows, a.seed, log); rec.update(cache=a.name, cache_content_sha256=C['content_sha256'], model=C['manifest']['model'], code_support=C['manifest']['code_support'], written=now(), code=code_hashes(), runtime=RO.runtime_identity(device)); save_json(out / 'cache' / a.name / 'diagnostics.json', rec)
    log('diagnostics: ' + json.dumps(dict(z_std=rec['per_dim_std']['mean'], effective_rank=rec['effective_rank'], amplification=rec['decoder_sensitivity']['random']['amplification_mean'], retrieval=rec['retention_retrieval']['content_agreement'], support=rec['code_support']))); return 0


def heads_from_registry(names, registry):
    """Effective specs: the registry's shared_defaults merged explicitly under each head entry (review R2)."""
    reg = load_json(registry); shared = reg.get('shared_defaults', {}); by = {h['name']: dict(shared, **h) for h in reg['heads']}; miss = [n for n in names if n not in by]
    if miss: raise ValueError(f'heads not in the registry: {miss}')
    return [RO.spec_defaults(by[n]) for n in names], reg


# ============================================================================================================== canonical run binding
def _folds(campaign, protocol):
    if protocol == 'readout_only': return None, None
    p = Path(campaign) / 'development_folds.npz'; return dict(np.load(p)), sha_file(p)


def _separation_checks(C, protocol, fit, stop, scored, folds):
    """Row sets disjoint; captures of fit and stop disjoint; captures of the train side and the scored set disjoint (readout_only: scored are the
    frozen validation rows and the train side the frozen training rows); fold protocols: scored rows = the held fold inside the cache."""
    cap = C['capture']; split = C['split']
    if np.intersect1d(fit, stop).size or np.intersect1d(fit, scored).size or np.intersect1d(stop, scored).size: raise SystemExit('RUN REFUSED: fit / stop / scored rows overlap')
    if np.intersect1d(cap[fit], cap[stop]).size: raise SystemExit('RUN REFUSED: a capture spans fit and stop rows')
    train_side = np.concatenate([fit, stop])
    if protocol == 'readout_only':
        if (split[scored] != 1).any() or (split[train_side] != 0).any(): raise SystemExit('RUN REFUSED: readout_only scored rows must be the frozen validation rows and the train side frozen training rows')
    else:
        if np.intersect1d(cap[train_side], cap[scored]).size: raise SystemExit('RUN REFUSED: a capture spans the train side and the scored fold')
        kind, k = protocol.split(':'); kind = kind.replace('_fold', ''); fr = folds['rows']; ids = folds[kind]; held = fr[ids == int(k)]; inside = np.intersect1d(held, C['rows'][split == 0])
        if not np.array_equal(np.sort(C['rows'][scored]), inside): raise SystemExit(f'RUN REFUSED: scored rows are not the held {kind} fold {k} inside the cache')
        if np.intersect1d(C['rows'][train_side], held).size: raise SystemExit('RUN REFUSED: held-fold rows inside the train side')


def _binding_inputs(a, C, pr, specs, folds_sha, pairs_cfg, pairs_sha):
    return dict(cache=a.cache, cache_content=C['content_sha256'], support=C['manifest']['code_support'], protocol=a.protocol, stop_share=float(a.stop_share), seed=int(a.seed), folds_sha256=folds_sha,
                fit_rows_sha256=pr['fit_rows_sha256'], stop_rows_sha256=pr['stop_rows_sha256'], scored_rows_sha256=pr['scored_rows_sha256'], sizes=pr['sizes'], registry=str(a.registry), registry_sha256=sha_file(a.registry),
                effective_specs={s['name']: s for s in specs}, pairs_cfg=pairs_cfg, supported_pairs_sha256=pairs_sha, code=code_hashes())


def readout_fit_stage(a, out, log):
    from .train import deterministic
    deterministic(); device = torch.device(a.device); C = CD.Cache(out / 'cache' / a.cache).load(); model, ck = decoder_from_cache(C['manifest'], device)
    folds, folds_sha = _folds(a.campaign, a.protocol); pr = RO.resolve_protocol(C, a.protocol, folds, a.stop_share, a.seed); _separation_checks(C, a.protocol, pr['fit'], pr['stop'], pr['scored'], folds)
    specs, reg = heads_from_registry(a.heads.split(','), a.registry); specs = [dict(s, epochs=int(a.epochs or s['epochs'])) for s in specs]   # the epoch override is part of the effective spec
    pairs_cfg = dict(M=int(a.pairs), min_count=int(a.pair_min_count)); V = int(C['manifest']['V']); pairs, counts, prec = supported_pairs(unpack_bits(C['presence'][pr['fit']], V), pairs_cfg['M'], pairs_cfg['min_count']); pairs_sha = sha_array(pairs)
    inputs = _binding_inputs(a, C, pr, specs, folds_sha, pairs_cfg, pairs_sha); rb = digest(inputs); run = out / 'readout' / a.out_name; run.mkdir(parents=True, exist_ok=True); lock = _lock(run)
    existing = load_json(run / 'protocol.json') if (run / 'protocol.json').exists() else None
    if existing is not None and (existing.get('run_binding') != rb or existing.get('run_binding_inputs') != inputs): raise SystemExit(f'RUN REFUSED: {run} was resolved under another cache / protocol / registry / spec / code binding; choose a new --out-name')
    if existing is None:
        np.save(run / 'supported_pairs.npy', pairs); np.savez(run / 'protocol_rows.npz', fit=C['rows'][pr['fit']], stop=C['rows'][pr['stop']], scored=C['rows'][pr['scored']])
        save_json(run / 'protocol.json', dict({k: v for k, v in pr.items() if k not in ('fit', 'stop', 'scored', 'train_side')}, run_binding=rb, run_binding_inputs=inputs, cache=a.cache, cache_content_sha256=C['content_sha256'], code_support=C['manifest']['code_support'], cache_model=C['manifest']['model'], folds_sha256=folds_sha,
                                                registry=str(a.registry), registry_sha256=inputs['registry_sha256'], heads=[s['name'] for s in specs], effective_specs=inputs['effective_specs'], supported_pairs=prec, supported_pairs_sha256=pairs_sha, pairs_cfg=pairs_cfg, runtime=RO.runtime_identity(device), code=code_hashes(), written=now()))
    rc = 0
    for spec in specs:
        folder = run / 'heads' / spec['name']; hb = RO.head_binding(spec, C, pr['fit'], pr['stop'])
        if (folder / 'status.json').exists() and load_json(folder / 'status.json').get('status') == 'head_complete':
            if load_json(folder / 'status.json').get('binding') != hb: raise SystemExit(f"HEAD REFUSED: complete head {spec['name']} was fitted under another binding")
            log(f"skip {spec['name']} (complete, binding verified)"); continue
        res = RO.fit_head(spec, C, pr['fit'], pr['stop'], model, folder, device, log, a.checkpoint_seconds, a.stop_after_batches)
        if res is None: rc = 75; break
    lock.close(); return rc


def verify_run(run, C, campaign, device, log=print):
    """Recompute the canonical binding record from the artefacts on disk and compare it with the recorded one; check every row-set hash, the
    separation of the row sets, the fold membership, the pair artefact, each head's effective spec and binding. Returns (prot, idx, heads)."""
    run = Path(run); prot = load_json(run / 'protocol.json'); inp = prot.get('run_binding_inputs')
    if not inp or digest(inp) != prot.get('run_binding'): raise SystemExit('RUN REFUSED: run binding record missing or its digest differs from run_binding')
    if inp['cache'] != prot.get('cache') or inp['cache_content'] != C['content_sha256'] or inp['support'] != C['manifest']['code_support'] or prot.get('cache_content_sha256') != C['content_sha256'] or prot.get('code_support') != C['manifest']['code_support']: raise SystemExit('RUN REFUSED: the cache content or support differs from the run binding')
    rows = dict(np.load(run / 'protocol_rows.npz')); idx = {}
    for k in ('fit', 'stop', 'scored'):
        if sha_array(rows[k]) != inp[f'{k}_rows_sha256'] or sha_array(rows[k]) != prot.get(f'{k}_rows_sha256'): raise SystemExit(f'RUN REFUSED: {k} rows differ from the bound row-set hash')
        idx[k] = np.searchsorted(C['rows'], rows[k])
        if idx[k].max() >= len(C['rows']) if len(idx[k]) else False: raise SystemExit(f'RUN REFUSED: {k} rows outside the cache')
        if not np.array_equal(C['rows'][idx[k]], rows[k]): raise SystemExit(f'RUN REFUSED: {k} rows not in the cache')
        if len(rows[k]) != inp['sizes'][k]: raise SystemExit(f'RUN REFUSED: {k} size differs')
    folds, folds_sha = _folds(campaign, inp['protocol'])
    if folds_sha != inp['folds_sha256']: raise SystemExit('RUN REFUSED: development folds identity differs')
    _separation_checks(C, inp['protocol'], idx['fit'], idx['stop'], idx['scored'], folds)
    pairs = np.load(run / 'supported_pairs.npy')
    if sha_array(pairs) != inp['supported_pairs_sha256']: raise SystemExit('RUN REFUSED: supported-pair artefact differs from the bound digest')
    if inp['code'] != code_hashes(): log('note: the package code changed since the run was resolved; bindings are compared on the recorded hashes, heads must still match the recorded specs')
    heads = {}
    for name in prot['heads']:
        folder = run / 'heads' / name
        if not ((folder / 'head.pt').exists() and (folder / 'status.json').exists() and load_json(folder / 'status.json').get('status') == 'head_complete'): continue
        spec = RO.spec_defaults(inp['effective_specs'][name]); ck = torch.load(folder / 'head.pt', map_location='cpu', weights_only=False)
        if ck['spec'] != spec: raise SystemExit(f'HEAD REFUSED: {name} spec differs from the bound effective spec')
        if ck.get('support') != inp['support'] or ck.get('cache_content') != C['content_sha256']: raise SystemExit(f'HEAD REFUSED: {name} support or cache content differs')
        hb = ck['binding']
        if load_json(folder / 'status.json').get('binding') != hb: raise SystemExit(f'HEAD REFUSED: {name} status binding differs from head.pt')
        if inp['code'] == code_hashes() and hb != RO.head_binding(spec, C, idx['fit'], idx['stop']): raise SystemExit(f'HEAD REFUSED: {name} binding does not recompute from the current cache and rows')
        heads[name], _ = RO.load_head(folder, int(C['manifest']['d_z']), device, hb)
    if not heads: raise ValueError('no complete, binding-verified heads')
    return prot, idx, heads, pairs


def readout_evaluate_stage(a, out, log):
    from .train import deterministic
    deterministic(); device = torch.device(a.device); run = out / 'readout' / a.out_name; lock = _lock(run); prot0 = load_json(run / 'protocol.json'); C = CD.Cache(out / 'cache' / prot0['cache']).load(); model, ck = decoder_from_cache(C['manifest'], device)
    prot, idx, heads, pairs = verify_run(run, C, a.campaign, device, log)
    g = np.random.default_rng(a.seed + 7); sc = idx['scored'] if not a.rows else np.sort(g.choice(idx['scored'], min(a.rows, len(idx['scored'])), replace=False)); train_side = np.concatenate([idx['fit'], idx['stop']]); bank = train_side if not a.bank_rows else np.sort(g.choice(train_side, min(a.bank_rows, len(train_side)), replace=False))
    P = RO.evaluate_heads(heads, C, sc, bank, model, device, pairs, log, a.samples, 2000, None, 128); ev = run / 'evaluation'; ev.mkdir(exist_ok=True); tmp = ev / 'predictions.npz.tmp'
    with open(tmp, 'wb') as f: np.savez(f, **P); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, ev / 'predictions.npz')
    providers = None
    try: providers = list(load_json(Path(a.campaign) / 'inventory.json')['providers'].keys())
    except Exception: pass
    S = RO.scores(P, list(heads), providers); R = RO.reproduce(ev / 'predictions.npz')
    S.update(protocol=prot, scored_rows=int(len(sc)), scored_rows_sha256=sha_array(C['rows'][sc]), scored_is_full_protocol_set=bool(a.rows is None or a.rows >= len(idx['scored'])), bank_rows=int(len(bank)), bank_rows_sha256=sha_array(C['rows'][bank]), cache_model=C['manifest']['model'], cache_content_sha256=C['content_sha256'], code_support=C['manifest']['code_support'], head_bindings={n: load_json(run / 'heads' / n / 'status.json')['binding'] for n in heads}, code=code_hashes(), runtime=RO.runtime_identity(device), outer_test_rows_read=0, reproduce=R, rss=mem(), written=now(),
             claims='engineering measurements of read-out heads on fixed codes; no geographic field, landscape pattern or human validity is claimed')
    save_json(ev / 'scores.json', S); save_json(ev / 'reproduce.json', R); log('readout scores: ' + json.dumps({n: round(S['heads'][n]['es_image']['mean'], 4) for n in heads} | dict(nearest_teacher=round(S['references']['nearest_captures_teacher']['es_image']['mean'], 4), support=C['manifest']['code_support']))); lock.close(); return 0


def readout_reproduce_stage(a, out, log):
    run = out / 'readout' / a.out_name; lock = _lock(run); ev = run / 'evaluation'; R = RO.reproduce(ev / 'predictions.npz'); S = load_json(ev / 'scores.json'); agree = {}
    for n, rec in R['heads'].items():
        agree[n] = dict(es_image=bool(abs(rec['es_image_wmean'] - S['heads'][n]['es_image']['mean']) < 1e-6), es_bands=bool(abs(rec['es_bands_wmean'] - S['heads'][n]['es_bands']['mean']) < 1e-6), rank0_weighted=bool(abs(rec['rank0_share_weighted'] - S['heads'][n]['calibration']['share_rank0']) < 1e-6))
        if 'es_image_recomputed_from_samples' in rec: agree[n]['from_saved_samples'] = bool(rec['es_image_recomputed_from_samples']['max_abs_difference_to_saved'] < 5e-3); agree[n]['rank0_from_saved_samples'] = bool(abs(rec['rank0_share_recomputed'] - rec['rank0_share_saved_first_rows']) <= 3.0 / 2000 + 1e-9)   # float16 saved samples: a distance tie can flip a few rows' rank (campaign 2, 06:37: 1 of 2,048); within 3 rows
    save_json(ev / 'reproduce.json', dict(R, agreement=agree)); ok = all(all(v.values()) for v in agree.values()); log(f'readout reproduce: {"agree" if ok else "DISAGREE"} ' + json.dumps(agree)); lock.close(); return 0 if ok else 1


def readout_export_stage(a, out, log):
    from .export import export_readout
    return export_readout(a, out, log)
