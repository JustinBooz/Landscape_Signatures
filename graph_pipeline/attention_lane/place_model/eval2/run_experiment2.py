#!/usr/bin/env python3
"""Experiment 2 driver (registration v2/place_representation_experiment2_registration_20260930.md): partitions with audit ->
compared conditions trained with inner-validation selection -> every registered test on the untouched outer test with
per-observation values and paired block bootstraps -> receipts. Resumable per condition. The first pilot's code and receipts
are not touched.
Usage: run_experiment2.py --root <generation> --tokens <shared cache> --out <dir> [--city biel] [--seed 20260930]
       [--conditions full,content_nuisance,...] [--holdouts apple,google,mapillary_expansion] [--epochs 25] [--device cuda]
"""
import argparse, json, os, sys, time, hashlib, pickle
from pathlib import Path
import numpy as np, pandas as pd, torch
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[0].parent))
import dataset as D, train as TR
from patterns import relational_summary
from eval2 import VERSION
from eval2 import splits as SP, train2 as T2, depth as DP, relations as RL, probes as PR, dictionary as DC, sensitivity as SE, persistence as PE, boot as BT

CONDITIONS = {'full': dict(mode='full'), 'content_nuisance': dict(mode='content_nuisance'), 'content_only': dict(mode='content_only'), 'geometry_only': dict(mode='geometry_only'),
              'nuisance_only': dict(mode='nuisance_only'), 'untrained': dict(mode='full', untrained=True), 'scrambled_train': dict(mode='full', scramble='within_image'),
              'relations_reassigned': dict(mode='full', scramble='relations'), 'attention_reassigned': dict(mode='full', scramble='attention'),
              'full_noprovider': dict(mode='full_noprovider')}   # provider identity removed from the camera input (2026-10-02)
RELATIONS = ('depth', 'occlusion', 'touch')


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p, d): Path(p).parent.mkdir(parents=True, exist_ok=True); tmp = str(p) + '.tmp'; Path(tmp).write_text(json.dumps(d, indent=1, default=lambda x: x.tolist() if hasattr(x, 'tolist') else (None if isinstance(x, float) and not np.isfinite(x) else str(x)))); os.replace(tmp, p)
def jsonable(d): return json.loads(json.dumps(d, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x)))


def evaluate_condition(name, model, vocab, T, c, part, sets, device, out, seed, log, masks, means, feats, table, blocks_te, atom_probe_feats):
    """Every registered test for one trained condition on the outer test; per-observation arrays saved for the bootstrap."""
    tr, va, te = sets['train'], sets['val'], sets['test']; t0 = time.time(); res = dict(condition=name)
    enc = {k: T2.encode_all(model, T, sets[k], vocab, device) for k in ('train', 'val', 'test')}
    # Q1 heads under the fixed schedule
    pw = T2.predict_withheld(model, T, te, vocab, device, masks); res['withheld_heads'] = dict(pos_acc=float(np.nanmean(pw['pos_acc'])), pos_dist=float(np.nanmean(pw['pos_dist'])))
    # Q2 depth from the heads and from the image code alone, against baselines
    heads_depth = DP.score_depth_predictions(pw['logd_pred'], T, te, means, seed=seed, mask=masks); code_pred = DP.image_code_probe(enc['train']['image'], enc['test']['image'], T, tr, te, means)   # heads: withheld cells only (F43 (1)); code probe: every valid cell (it never sees cells)
    code_depth = DP.score_depth_predictions(code_pred, T, te, means, seed=seed)
    res['depth'] = {}
    for label, sc in (('heads', heads_depth), ('image_code', code_depth)):
        res['depth'][label] = dict(deviation_r2=BT.r2_from_sums(sc['sse_dev'], sc['sst_dev'], blocks_te, seed=seed), scalefree_r2=BT.r2_from_sums(sc['sse_scalefree'], sc['sst_scalefree'], blocks_te, seed=seed),
                                   ordering=BT.block_bootstrap(sc['ordering'], blocks_te, seed=seed), mae_metric=BT.block_bootstrap(sc['mae_metric'], blocks_te, seed=seed))
    res['depth']['unknown_auc_heads'] = DP.unknown_auc(pw['unknown_score'], T, te)
    # Q3 withheld relationship prediction from this condition's pooled part latents
    pf = RL.pair_feature_sets(feats, table, latents=enc_parts_for(enc, sets)); res['relations'] = {}
    for rel in RELATIONS:
        r = PR.relation_probe(pf['full'], table[rel] if rel != 'depth' else table['depth'], pf['both'], part['rows'], part['images'], rel, seed=seed); res['relations'][rel] = {k: v for k, v in r.items() if k not in ('per_image_correct', 'pairs')}
        if r.get('supported'): np.save(out / 'predictions' / f'{name}_relation_{rel}_per_image.npy', r['per_image_correct']); np.savez_compressed(out / 'predictions' / f'{name}_relation_{rel}_pairs.npz', **r['pairs']); res['relations'][rel]['balanced_accuracy_boot'] = BT.balanced_accuracy_boot(r['pairs']['label'], r['pairs']['pred'], part['blocks_all'][r['pairs']['image']], seed=seed)
    # Q4 perturbations, Q7 persistence
    pd_ = SE.perturbation_distances(model, T, te, vocab, device, seed=seed); res['perturbation'] = {k: (float(np.median(v)) if isinstance(v, np.ndarray) else v) for k, v in pd_.items()}
    res['persistence'] = PE.within_sequence_smoothness(enc['test']['image'], c['caps'][te], c['kind'][te], part['blocks_all'][te], c['easting'][te], c['northing'][te], seed=seed)
    np.savez_compressed(out / 'predictions' / f'{name}.npz', global_index=T['global_index'][te], pos_acc=pw['pos_acc'], pos_dist=pw['pos_dist'], logd_pred=pw['logd_pred'].astype(np.float16), code_pred=code_pred.astype(np.float16),
                        **{f'heads_{k}': v for k, v in heads_depth.items()}, **{f'code_{k}': v for k, v in code_depth.items()}, **{k: v for k, v in pd_.items() if isinstance(v, np.ndarray)}, image=enc['test']['image'].astype(np.float32))
    res['seconds'] = time.time() - t0; return res, enc


def enc_parts_for(enc, sets):
    """Pooled part latents for every image in registration order (train, val, test concatenated in index order)."""
    n = max(int(sets[k].max()) for k in sets) + 1; d = enc['test']['parts'].shape[-1]; P = np.zeros((n, 8, d), np.float32)
    for k in ('train', 'val', 'test'): P[sets[k]] = enc[k]['parts']
    return P


def _mem():
    """Host memory of this process from /proc: resident and anonymous, in GB (stage stamps; F48 2026-10-01)."""
    try:
        d = {l.split(':')[0]: int(l.split()[1]) for l in open('/proc/self/status') if l.startswith(('VmRSS', 'RssAnon'))}; return f"rss {d.get('VmRSS', 0) / 1048576:.1f} GB anon {d.get('RssAnon', 0) / 1048576:.1f} GB"
    except Exception: return 'rss n/a'


def run_refits(rdir, run_name, results, T, sets, cfg, means, masks, blocks_te, device, a, log):
    """Matched-exposure head refit (registration §2 'matched budget'): frozen encoders, heads re-fitted on every inner-train cell;
    shared by the in-line stage (--refit-heads) and the post-hoc stage (--refit-only, F49)."""
    from eval2 import refit as RF
    from eval2.model2 import PlaceEncoder2
    refit = {}
    for name in results:
        rp2 = rdir / f'{name}_refit.json'
        if rp2.exists(): refit[name] = json.loads(rp2.read_text()); continue
        if not (rdir / f'{name}_model.pt').exists(): continue
        ck = torch.load(rdir / f'{name}_model.pt', map_location=device, weights_only=False); vocab = TR.VocabMap(T['atom_ids_raw'][sets['train']], T['e_cell'][sets['train']])
        model = PlaceEncoder2(vocab.size - 1, mode=ck['mode'], d=cfg['d'], n_layers=cfg['layers'], n_heads=cfg['heads'], use_ranges=cfg['use_ranges'], range_centres=tuple(cfg['range_centres']), **(cfg.get('arch') or {})).to(device); model.load_state_dict(ck['state']); model.eval()
        rec2 = RF.refit_heads(model, T, sets['train'], sets['val'], vocab, device, epochs=a.refit_epochs, seed=a.seed, log=log)
        pw = T2.predict_withheld(model, T, sets['test'], vocab, device, masks); sc = DP.score_depth_predictions(pw['logd_pred'], T, sets['test'], means, seed=a.seed, mask=masks)
        r2 = dict(condition=name, refit=rec2, pos_acc=float(np.nanmean(pw['pos_acc'])), pos_dist=float(np.nanmean(pw['pos_dist'])), depth=dict(deviation_r2=BT.r2_from_sums(sc['sse_dev'], sc['sst_dev'], blocks_te, seed=a.seed), scalefree_r2=BT.r2_from_sums(sc['sse_scalefree'], sc['sst_scalefree'], blocks_te, seed=a.seed), ordering=BT.block_bootstrap(sc['ordering'], blocks_te, seed=a.seed), mae_metric=BT.block_bootstrap(sc['mae_metric'], blocks_te, seed=a.seed)))
        np.savez_compressed(rdir / 'predictions' / f'{name}_refit.npz', pos_acc=pw['pos_acc'], pos_dist=pw['pos_dist'], **{f'heads_{k}': v for k, v in sc.items()}); save(rp2, jsonable(r2)); refit[name] = r2; log(f'{run_name} {name} refit: pos_acc {r2["pos_acc"]:.3f} depth dev-R² {r2["depth"]["deviation_r2"]["estimate"]}')
    if 'full' in refit:
        pf2 = np.load(rdir / 'predictions' / 'full_refit.npz'); pr = {}
        for name in refit:
            if name == 'full': continue
            po = np.load(rdir / 'predictions' / f'{name}_refit.npz'); pr[name] = dict(pos_acc_full_minus=BT.paired_difference(pf2['pos_acc'], po['pos_acc'], blocks_te, seed=a.seed), depth_deviation_r2_heads_full_minus=BT.paired_r2_difference(pf2['heads_sse_dev'], pf2['heads_sst_dev'], po['heads_sse_dev'], po['heads_sst_dev'], blocks_te, seed=a.seed), mae_metric_full_minus=BT.paired_difference(pf2['heads_mae_metric'], po['heads_mae_metric'], blocks_te, seed=a.seed))
        save(rdir / 'paired_differences_refit.json', jsonable(pr))


def resume_check(prev, binding, accept_code_change=None, accept_unbound=False):
    """Hard incompatibilities between an existing run binding and the current one (directive 2026-10-01 10:49, item 1): identities
    (rows), token generation (dir, manifest, dictionary), configuration, seed, grid, version, verification sha; a code change is
    hard unless accepted with a recorded reason; a binding without tokens_identity is hard unless --accept-unbound."""
    hard = []
    for key in ('version', 'grid', 'seed', 'cfg', 'rows_file', 'verification_sha256'):
        if key not in prev and accept_unbound: continue          # a key the older binding never recorded is not a change (accepted explicitly for pre-binding runs)
        if prev.get(key) != binding.get(key): hard.append(f'{key}: {str(prev.get(key))[:60]} -> {str(binding.get(key))[:60]}')
    pt = prev.get('tokens_identity'); nt = binding.get('tokens_identity') or {}
    if pt is None:
        if not accept_unbound: hard.append('previous binding has no tokens_identity (a run written before bindings; pass --accept-unbound to resume it)')
    else:
        for key in ('dir', 'manifest_sha256', 'dictionary', 'rows_sha256', 'n_rows'):
            if pt.get(key) != nt.get(key): hard.append(f'tokens_identity.{key}: {str(pt.get(key))[:40]} -> {str(nt.get(key))[:40]}')
    code_changed = sorted(k for k, v in (binding.get('code') or {}).items() if (prev.get('code') or {}).get(k) != v) if prev.get('code') else []
    if code_changed and not accept_code_change: hard.append(f'code changed: {code_changed} (pass --accept-code-change "<reason>" to resume; the reason is recorded)')
    return hard, code_changed


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--root', required=True); ap.add_argument('--tokens', required=True); ap.add_argument('--out', required=True); ap.add_argument('--city', default='biel')
    ap.add_argument('--seed', type=int, default=20260930); ap.add_argument('--conditions', default=','.join(k for k in CONDITIONS if k != 'full_noprovider')); ap.add_argument('--holdouts', default='apple,google,mapillary_expansion'); ap.add_argument('--epochs', type=int, default=25)
    ap.add_argument('--device', default='cpu'); ap.add_argument('--rows-file', default=None, help='global_index list: the population is restricted to these rows (identical observations across arms)'); ap.add_argument('--accept-code-change', default=None, help='resume although the evaluation code changed; the reason is recorded in the binding'); ap.add_argument('--accept-unbound', action='store_true', help='resume a run written before bindings existed'); ap.add_argument('--arch', default=None, help='opt-in architecture flags, comma list: content_skip, pool_heads=K'); ap.add_argument('--loss-opts', default=None, help='opt-in objective changes, comma list: retain_content, balanced_presence, retain_cells=N, order_only_metric_weight=0'); ap.add_argument('--loss-weights', default=None, help='per-loss weights, name=value comma list'); ap.add_argument('--stop-rule', default=None, choices=['v2'], help='v2: validation under fixed masks, lowest-loss checkpoint, stop after --patience epochs without a --min-delta improvement (F51)'); ap.add_argument('--patience', type=int, default=8); ap.add_argument('--min-delta', type=float, default=1e-3); ap.add_argument('--local-particularity', action='store_true', help='Goal 13 priority 3: per-block profiles, reproducibility, distinctiveness, residuals (registration Addendum 9)'); ap.add_argument('--stage-probes', action='store_true', help='content accessibility by encoder stage + spatial-transition probes on finished runs'); ap.add_argument('--grad-audit', action='store_true', help='per-objective gradient shares on the shared encoder'); ap.add_argument('--provider-code', action='store_true', help='provider read-outs from the scene code (no pattern layer needed)'); ap.add_argument('--skip-dictionaries', action='store_true', help='skip the slow descriptor / retention dictionaries stage (≈ 140 min of CPU on 30,000 rows); the pattern layer and refits still run'); ap.add_argument('--refit-only', action='store_true', help='post-hoc matched-exposure head refits on finished runs (F49)'); ap.add_argument('--skip-main', action='store_true', help='run only the listed hold-outs (the main run is produced by another process on another card)'); ap.add_argument('--provider-signal', action='store_true', help='provider predictability and pattern survival across providers on finished runs (item 3)'); ap.add_argument('--holdout-conditions', default='full,content_nuisance', help='conditions trained in the provider hold-outs (item 3: add geometry_only,nuisance_only)'); ap.add_argument('--bottleneck', action='store_true', help='information-loss probes across representations on finished runs (item 5)'); ap.add_argument('--patterns-groups', action='store_true', help='independent-group pattern replication on finished runs (item 2)'); ap.add_argument('--relations-only', action='store_true', help='re-score the withheld-relation probes on finished runs with record identities and both accuracies'); ap.add_argument('--patterns-only', action='store_true', help='run the recurring-pattern stage on finished runs (saved partition + full model)'); ap.add_argument('--d', type=int, default=64); ap.add_argument('--population', default='city'); ap.add_argument('--max-rows', type=int, default=None, help='engineering smoke only: subsample rows'); ap.add_argument('--refit-heads', action='store_true'); ap.add_argument('--refit-epochs', type=int, default=3); ap.add_argument('--reevaluate', action='store_true', help='re-score conditions from their saved models when the receipt is absent')
    a = ap.parse_args(); out = Path(a.out); (out / 'predictions').mkdir(parents=True, exist_ok=True); log = lambda m: print(f'[exp2 {time.strftime("%m-%d %H:%M:%S")}] {m}', flush=True)
    device = torch.device(a.device); torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    ver = json.loads((Path(a.root) / 'verify_complete.json').read_text()); assert ver['complete'], 'generation not verified'
    city_filter = None
    if a.city:
        cand = pd.read_parquet(Path(a.root) / 'candidates.parquet'); city_filter = set(cand.loc[cand.city == a.city, 'global_index'].astype(int))
    c = D.load_memmap_cache(a.tokens, city_filter) if (Path(a.tokens) / 'memmap_manifest.json').exists() else D.load_cache(a.tokens, city_filter)   # memory-mapped native datasets (arm D)
    if a.rows_file:   # identical observations across arms (contract §5): restrict the population to a saved global_index list
        keep_rows = np.isin(c['global_index'], np.loadtxt(a.rows_file, dtype=np.int64)); assert '_memmap_rows' not in c or keep_rows.all(), 'rows-file restriction on a memmapped dataset: pass the rows as the city filter instead'; c = {k: (v[keep_rows] if not isinstance(v, np.memmap) else v) for k, v in c.items()}; log(f'rows restricted by {a.rows_file}: {int(keep_rows.sum())} of {len(keep_rows)}')
    import model as M
    if 'grid' in c: M.set_grid(int(np.asarray(c['grid']).ravel()[0])); log(f'cell grid {M.GRID} x {M.GRID} from the token dataset')
    else: M.set_grid(8)
    if a.max_rows and len(c['global_index']) > a.max_rows: keep = np.sort(np.random.default_rng(a.seed).choice(len(c['global_index']), a.max_rows, replace=False)); c = {k: v[keep] for k, v in c.items()}
    rel = TR.relation_tables(a.root); T = TR.build_tensors(c, rel); caps, kind = TR.sequence_ids(c); c['caps'], c['kind'] = caps, kind; n = len(c['global_index'])
    log(f'population {a.population} city {a.city}: {n} images')
    cfg = dict(T2.DEFAULT_CFG, epochs=a.epochs, seed=a.seed, d=a.d)
    if a.loss_opts: cfg['loss_opts'] = {k: (int(v) if v.isdigit() else True) for k, v in (x.split('=') if '=' in x else (x, '') for x in a.loss_opts.split(','))}   # S2: e.g. retain_content,balanced_presence,retain_cells=2048
    if a.arch: cfg['arch'] = {x.split('=')[0]: (int(x.split('=')[1]) if '=' in x else True) for x in a.arch.split(',') if x}   # e.g. content_skip,pool_heads=4   # opt-in architecture flags (S2b: content_skip); every construction site builds the encoder from cfg['arch']
    if a.loss_weights: cfg['loss_weights'] = {k: float(v) for k, v in (x.split('=') for x in a.loss_weights.split(','))}
    if a.stop_rule: cfg.update(stop_rule=a.stop_rule, patience=a.patience, min_delta=a.min_delta)   # F51: noise-free validation + explicit patience / min improvement; absent = the legacy rule and an unchanged binding
    tok_dir = Path(a.tokens); tok_manifest = tok_dir / 'memmap_manifest.json'
    tokens_identity = dict(dir=str(tok_dir), manifest_sha256=sha(tok_manifest) if tok_manifest.exists() else None, n_files=len(list(tok_dir.glob('*.npz'))) + len(list(tok_dir.glob('*.npy'))), dictionary=(json.loads(tok_manifest.read_text()).get('dictionary_sha256') if tok_manifest.exists() else None), rows_sha256=hashlib.sha256(np.ascontiguousarray(np.sort(np.asarray(c['global_index'], np.int64))).tobytes()).hexdigest(), n_rows=int(n))
    binding = dict(version=VERSION, grid=int(M.GRID), root=str(a.root), tokens=str(a.tokens), tokens_identity=tokens_identity, rows_file=str(a.rows_file) if a.rows_file else None, verification_sha256=sha(Path(a.root) / 'verify_complete.json'), city=a.city, n_images=int(n), seed=a.seed, cfg=cfg,
                   code={p.name: sha(p) for p in sorted(HERE.glob('*.py'))}, parent_code={p.name: sha(p) for p in sorted(HERE.parent.glob('*.py'))}, registration='v2/place_representation_experiment2_registration_20260930.md')
    # resume compatibility (directive 2026-10-01 10:49, item 1): an existing binding must match on identities, token generation,
    # dictionary, configuration, seed and grid; a code change is refused unless accepted explicitly with a recorded reason
    bpath = out / 'binding.json'
    if bpath.exists():
        prev = json.loads(bpath.read_text()); hard, code_changed = resume_check(prev, binding, a.accept_code_change, a.accept_unbound)
        if hard: raise SystemExit('RESUME REFUSED: the existing results in this directory were produced under a different binding:\n  ' + '\n  '.join(hard))
        if code_changed: binding['code_changes'] = (prev.get('code_changes') or []) + [dict(files=code_changed, reason=a.accept_code_change, at=time.strftime('%Y-%m-%dT%H:%M:%S'))]
        binding['resumed_from'] = (prev.get('resumed_from') or []) + [prev.get('written', '?')]
    binding['written'] = time.strftime('%Y-%m-%dT%H:%M:%S'); save(out / 'binding.json', binding)
    pixel_sha = SP.load_pixel_sha(a.root, c['global_index'])
    holdouts = [h for h in a.holdouts.split(',') if h] ; runs = ([] if a.skip_main else [('main', None)]) + [(f'holdout_{h}', h) for h in holdouts]   # --skip-main: a second process runs the hold-outs on another card while the main run trains (2026-10-01 13:19)
    for run_name, prov in runs:
        rdir = out / run_name; (rdir / 'predictions').mkdir(parents=True, exist_ok=True)
        if (rdir / 'summary.json').exists() and a.relations_only:
            # directive 2026-10-01 item 4: relation records with their identity (image, a, b) and both accuracies, for the cross-arm contrast on identical records
            if not (rdir / 'full_model.pt').exists(): log(f'{run_name}: no full model; skipped'); continue
            part_df = pd.read_parquet(rdir / 'partition.parquet'); sets = {k: np.flatnonzero((part_df.split == k).to_numpy() & ~(part_df.test_buffered.to_numpy() if k == 'test' else False)) for k in ('train', 'val', 'test')}
            feats = RL.part_features(T, np.arange(n), atom_cols=None); red = PR.reduce_content(feats['vec'][sets['train']], [feats['vec']], d=64, seed=a.seed); feats['reduced'] = red[1]; table = RL.directed_table(T, np.arange(n))
            from eval2.model2 import PlaceEncoder2
            for cond in ('full', 'content_nuisance'):
                if not (rdir / f'{cond}_model.pt').exists(): continue
                ck = torch.load(rdir / f'{cond}_model.pt', map_location=device, weights_only=False); vocab_f = TR.VocabMap(T['atom_ids_raw'][sets['train']], T['e_cell'][sets['train']]); assert np.array_equal(vocab_f.atoms, np.asarray(ck['vocab_atoms']))
                model_f = PlaceEncoder2(vocab_f.size - 1, mode=ck['mode'], d=cfg['d'], n_layers=cfg['layers'], n_heads=cfg['heads'], use_ranges=cfg['use_ranges'], range_centres=tuple(cfg['range_centres']), **(cfg.get('arch') or {})).to(device); model_f.load_state_dict(ck['state']); model_f.eval()
                enc_f = {k: T2.encode_all(model_f, T, sets[k], vocab_f, device) for k in ('train', 'val', 'test')}; pf_ = RL.pair_feature_sets(feats, table, latents=enc_parts_for(enc_f, sets)); X = pf_['full']; both = pf_['both']   # identical to the main path's relation features
                rel_out = {}
                for rel in RELATIONS:
                    r = PR.relation_probe(X, table[rel], both, sets, np.arange(n), rel, seed=a.seed)   # labels from the directed table, as in the main path (the F-level slip: T has no rel_* keys)
                    if r.get('supported'): np.savez_compressed(rdir / 'predictions' / f'{cond}_relation_{rel}_pairs.npz', **r['pairs']); rel_out[rel] = dict(balanced_accuracy=r['balanced_accuracy'], ordinary_accuracy=r['ordinary_accuracy'], n_test=r['n_test'], majority_accuracy=r['majority_accuracy'])
                rp_ = rdir / f'{cond}.json'
                if rp_.exists(): res_ = json.loads(rp_.read_text()); res_['relations_v2'] = rel_out; save(rp_, res_)
                log(f'{run_name} {cond}: relation records re-scored with identities: ' + ', '.join(f"{k} bal {v['balanced_accuracy']:.3f} acc {v['ordinary_accuracy']:.3f}" for k, v in rel_out.items()))
            continue
        if (rdir / 'summary.json').exists() and a.patterns_groups:
            if (rdir / 'patterns_groups_v2.json').exists() or not (rdir / 'full_model.pt').exists(): log(f'{run_name}: patterns_groups_v2 present or no full model; skipped'); continue
            part_df = pd.read_parquet(rdir / 'partition.parquet'); sets = {k: np.flatnonzero((part_df.split == k).to_numpy() & ~(part_df.test_buffered.to_numpy() if k == 'test' else False)) for k in ('train', 'val', 'test')}; blocks_all = part_df.block.to_numpy()
            feats = RL.part_features(T, np.arange(n), atom_cols=None); red = PR.reduce_content(feats['vec'][sets['train']], [feats['vec']], d=64, seed=a.seed); feats['reduced'] = red[1]; table = RL.directed_table(T, np.arange(n))
            from eval2 import patterns_groups as PG
            from eval2.model2 import PlaceEncoder2
            ck = torch.load(rdir / 'full_model.pt', map_location=device, weights_only=False); vocab_f = TR.VocabMap(T['atom_ids_raw'][sets['train']], T['e_cell'][sets['train']]); assert np.array_equal(vocab_f.atoms, np.asarray(ck['vocab_atoms']))
            model_f = PlaceEncoder2(vocab_f.size - 1, mode=ck['mode'], d=cfg['d'], n_layers=cfg['layers'], n_heads=cfg['heads'], use_ranges=cfg['use_ranges'], range_centres=tuple(cfg['range_centres']), **(cfg.get('arch') or {})).to(device); model_f.load_state_dict(ck['state']); model_f.eval()
            enc_f = {k: T2.encode_all(model_f, T, sets[k], vocab_f, device) for k in ('train', 'val', 'test')}
            pg = PG.run(model_f, T, sets, feats, table, enc_f, vocab_f, device, blocks_all, seed=a.seed, log=log); save(rdir / 'patterns_groups_v2.json', jsonable(pg)); (rdir / 'patterns_groups.json').unlink(missing_ok=True)   # the uncorrected version is removed, never kept beside the rerun; log(f"{run_name}: patterns_groups: recurrence supported on every seed = {pg['rule_recurrence_supported_on_every_seed']} ({pg['seconds']:.0f}s)"); continue
        if (rdir / 'summary.json').exists() and a.bottleneck:
            if (rdir / 'bottleneck.json').exists() or not (rdir / 'full_model.pt').exists(): log(f'{run_name}: bottleneck present or no full model; skipped'); continue
            part_df = pd.read_parquet(rdir / 'partition.parquet'); sets = {k: np.flatnonzero((part_df.split == k).to_numpy() & ~(part_df.test_buffered.to_numpy() if k == 'test' else False)) for k in ('train', 'val', 'test')}; blocks_all = part_df.block.to_numpy()
            feats = RL.part_features(T, np.arange(n), atom_cols=None); red = PR.reduce_content(feats['vec'][sets['train']], [feats['vec']], d=64, seed=a.seed); feats['reduced'] = red[1]; table = RL.directed_table(T, np.arange(n))
            from eval2 import bottleneck as BN
            from eval2.model2 import PlaceEncoder2
            ck = torch.load(rdir / 'full_model.pt', map_location=device, weights_only=False); vocab_f = TR.VocabMap(T['atom_ids_raw'][sets['train']], T['e_cell'][sets['train']]); assert np.array_equal(vocab_f.atoms, np.asarray(ck['vocab_atoms']))
            model_f = PlaceEncoder2(vocab_f.size - 1, mode=ck['mode'], d=cfg['d'], n_layers=cfg['layers'], n_heads=cfg['heads'], use_ranges=cfg['use_ranges'], range_centres=tuple(cfg['range_centres']), **(cfg.get('arch') or {})).to(device); model_f.load_state_dict(ck['state']); model_f.eval()
            enc_f = {k: T2.encode_all(model_f, T, sets[k], vocab_f, device) for k in ('train', 'val', 'test')}; pat_params = None
            if (rdir / 'patterns_sae.pt').exists() and (rdir / 'patterns.json').exists():
                pp = torch.load(rdir / 'patterns_sae.pt', map_location=device, weights_only=False); pj = json.loads((rdir / 'patterns.json').read_text()); pat_params = dict(p={k: (v.to(device) if hasattr(v, 'to') else v) for k, v in pp.items()}, mu=np.array(pj['params']['mu'], np.float32), sd=np.array(pj['params']['sd'], np.float32))
            bn = BN.run(model_f, T, sets, feats, table, enc_f, vocab_f, device, blocks_all, pat_params=pat_params, seed=a.seed, log=log); save(rdir / 'bottleneck.json', jsonable(bn)); log(f"{run_name}: bottleneck probes written ({bn['seconds']:.0f}s)"); continue
        if (rdir / 'summary.json').exists() and a.provider_signal:
            if (rdir / 'provider_signal.json').exists() or not (rdir / 'full_model.pt').exists() or not (rdir / 'patterns_sae.pt').exists(): log(f'{run_name}: provider_signal present, or no full model / pattern layer; skipped'); continue
            part_df = pd.read_parquet(rdir / 'partition.parquet'); sets = {k: np.flatnonzero((part_df.split == k).to_numpy() & ~(part_df.test_buffered.to_numpy() if k == 'test' else False)) for k in ('train', 'val', 'test')}; blocks_all = part_df.block.to_numpy()
            feats = RL.part_features(T, np.arange(n), atom_cols=None); red = PR.reduce_content(feats['vec'][sets['train']], [feats['vec']], d=64, seed=a.seed); feats['reduced'] = red[1]; table = RL.directed_table(T, np.arange(n))
            from eval2 import provider_signal as PS
            from eval2.model2 import PlaceEncoder2
            ck = torch.load(rdir / 'full_model.pt', map_location=device, weights_only=False); vocab_f = TR.VocabMap(T['atom_ids_raw'][sets['train']], T['e_cell'][sets['train']]); assert np.array_equal(vocab_f.atoms, np.asarray(ck['vocab_atoms']))
            model_f = PlaceEncoder2(vocab_f.size - 1, mode=ck['mode'], d=cfg['d'], n_layers=cfg['layers'], n_heads=cfg['heads'], use_ranges=cfg['use_ranges'], range_centres=tuple(cfg['range_centres']), **(cfg.get('arch') or {})).to(device); model_f.load_state_dict(ck['state']); model_f.eval()
            enc_f = {k: T2.encode_all(model_f, T, sets[k], vocab_f, device) for k in ('train', 'val', 'test')}
            pp = torch.load(rdir / 'patterns_sae.pt', map_location=device, weights_only=False); pj = json.loads((rdir / 'patterns.json').read_text()); pat_params = dict(p={k: (v.to(device) if hasattr(v, 'to') else v) for k, v in pp.items()}, mu=np.array(pj['params']['mu'], np.float32), sd=np.array(pj['params']['sd'], np.float32))
            ps = PS.run(T, sets, feats, table, enc_f, c, blocks_all, pat_params, device, seed=a.seed, log=log); save(rdir / 'provider_signal.json', jsonable(ps)); log(f"{run_name}: provider signal: predictability {json.dumps({k: (round(v['balanced_accuracy'], 3) if isinstance(v, dict) else round(v, 3)) for k, v in ps['predictability'].items()})}; survival {json.dumps({k: v for k, v in ps['survival'].items() if isinstance(v, (int, float))})}"); continue
        if (rdir / 'summary.json').exists() and a.refit_only:
            # F49 (2026-10-02): matched-exposure head refits on a finished run whose driver lacked --refit-heads; identical artifacts to the in-line stage
            summ = json.loads((rdir / 'summary.json').read_text())
            if summ.get('skipped'): log(f'{run_name}: skipped run; no refits'); continue
            if (rdir / 'paired_differences_refit.json').exists(): log(f'{run_name}: refits present; skipped'); continue
            part_df = pd.read_parquet(rdir / 'partition.parquet'); sets = {k: np.flatnonzero((part_df.split == k).to_numpy() & ~(part_df.test_buffered.to_numpy() if k == 'test' else False)) for k in ('train', 'val', 'test')}; blocks_te = part_df.block.to_numpy()[sets['test']]
            means, _ = DP.cell_means(T['logd'], T['e_cell'], sets['train'])
            if (rdir / 'masks.npz').exists(): masks = np.load(rdir / 'masks.npz')['masks']
            else: masks = T2.fixed_masks(T, sets['test'], seed=a.seed); np.savez_compressed(rdir / 'masks.npz', masks=masks, test_rows_global_index=T['global_index'][sets['test']], seed=a.seed, grid=M.GRID)
            results = {n_: None for n_ in summ.get('conditions', []) if (rdir / f'{n_}_model.pt').exists()}
            run_refits(rdir, run_name, results, T, sets, cfg, means, masks, blocks_te, device, a, log); continue
        if (rdir / 'summary.json').exists() and a.local_particularity:
            # Goal 13 priority 3 (registration Addendum 9): local particularity per 500 m block, three profile types, all rows and outer test
            if json.loads((rdir / 'summary.json').read_text()).get('skipped') or (rdir / 'local_particularity.json').exists() or not (rdir / 'patterns_sae.pt').exists(): log(f'{run_name}: local particularity skipped (present, skipped run, or no pattern layer)'); continue
            part_df = pd.read_parquet(rdir / 'partition.parquet'); sets = {k: np.flatnonzero((part_df.split == k).to_numpy() & ~(part_df.test_buffered.to_numpy() if k == 'test' else False)) for k in ('train', 'val', 'test')}; blocks_all = part_df.block.to_numpy()
            assert np.array_equal(part_df.global_index.to_numpy(), np.asarray(T['global_index'])), 'partition row order differs from the tensors'
            feats = RL.part_features(T, np.arange(n), atom_cols=None); red = PR.reduce_content(feats['vec'][sets['train']], [feats['vec']], d=64, seed=a.seed); feats['reduced'] = red[1]; table = RL.directed_table(T, np.arange(n))
            from eval2 import local_particularity as LP
            from eval2.model2 import PlaceEncoder2
            ck = torch.load(rdir / 'full_model.pt', map_location=device, weights_only=False); vocab_f = TR.VocabMap(T['atom_ids_raw'][sets['train']], T['e_cell'][sets['train']]); assert np.array_equal(vocab_f.atoms, np.asarray(ck['vocab_atoms']))
            model_f = PlaceEncoder2(vocab_f.size - 1, mode=ck['mode'], d=cfg['d'], n_layers=cfg['layers'], n_heads=cfg['heads'], use_ranges=cfg['use_ranges'], range_centres=tuple(cfg['range_centres']), **(cfg.get('arch') or {})).to(device); model_f.load_state_dict(ck['state']); model_f.eval()
            pp = torch.load(rdir / 'patterns_sae.pt', map_location=device, weights_only=False); pj = json.loads((rdir / 'patterns.json').read_text()); pat = dict(p={k: (v.to(device) if hasattr(v, 'to') else v) for k, v in pp.items()}, mu=np.array(pj['params']['mu'], np.float32), sd=np.array(pj['params']['sd'], np.float32))
            idx_all = np.arange(n); log(f'{run_name}: local particularity: encoding {n} views (observed, then arrangement-reassigned)')
            prof_obs, resid, codes = LP.view_profiles(model_f, T, idx_all, sets, feats, table, vocab_f, device, pat)
            prof_arr, resid_arr, _ = LP.view_profiles(model_f, T, idx_all, sets, feats, table, vocab_f, device, pat, scramble='within_image')
            prof_con = LP.content_profile(T, np.load(rdir / 'pinned_atoms_top512.npy'))
            profiles = dict(pattern=prof_obs, pattern_arrangement_reassigned=prof_arr, content=prof_con); caps = np.asarray(c['caps'])
            res = dict(all_rows=LP.run(profiles, blocks_all, caps, seed=a.seed, log=log), outer_test=LP.run(profiles, blocks_all, caps, rows=sets['test'], seed=a.seed, min_views=10, min_units=4, log=log))
            fin = np.isfinite(resid); thr = float(np.nanpercentile(resid, 99)); top = np.flatnonzero(fin & (resid >= thr))
            res['residual'] = dict(median=float(np.nanmedian(resid)), p99=thr, median_arrangement_reassigned=float(np.nanmedian(resid_arr)), top1pct=[dict(global_index=int(T['global_index'][i]), block=str(blocks_all[i]), residual=float(resid[i]), source=str(c['source'][i])) for i in top[np.argsort(-resid[top])]],
                                   block_median={str(b): float(np.nanmedian(resid[blocks_all == b])) for b in np.unique(blocks_all)})
            save(rdir / 'local_particularity.json', jsonable(res))
            np.savez_compressed(rdir / 'local_particularity_views.npz', global_index=np.asarray(T['global_index']), block=blocks_all.astype(str), capture=caps, split=part_df.split.to_numpy().astype(str), residual=resid, residual_arrangement_reassigned=resid_arr,
                                pattern=prof_obs.astype(np.float16), pattern_arrangement_reassigned=prof_arr.astype(np.float16), content=prof_con.astype(np.float16), scene_code=codes.astype(np.float16))
            log(f"{run_name}: local particularity written ({res['all_rows']['seconds'] + res['outer_test']['seconds']:.0f} s of statistics)"); continue
        if (rdir / 'summary.json').exists() and (a.stage_probes or a.grad_audit or a.provider_code):
            # review 2026-10-02 (registration Addendum 4): stage-wise content / transition probes, per-objective gradient shares, provider read-outs from the scene code
            if json.loads((rdir / 'summary.json').read_text()).get('skipped'): continue
            part_df = pd.read_parquet(rdir / 'partition.parquet'); sets = {k: np.flatnonzero((part_df.split == k).to_numpy() & ~(part_df.test_buffered.to_numpy() if k == 'test' else False)) for k in ('train', 'val', 'test')}; blocks_all = part_df.block.to_numpy()
            from eval2.model2 import PlaceEncoder2
            for cond in ('full', 'full_noprovider'):
                if not (rdir / f'{cond}_model.pt').exists(): continue
                sfx = '' if cond == 'full' else f'_{cond}'
                ck = torch.load(rdir / f'{cond}_model.pt', map_location=device, weights_only=False); vocab_f = TR.VocabMap(T['atom_ids_raw'][sets['train']], T['e_cell'][sets['train']]); assert np.array_equal(vocab_f.atoms, np.asarray(ck['vocab_atoms']))
                mk = lambda: PlaceEncoder2(vocab_f.size - 1, mode=ck['mode'], d=cfg['d'], n_layers=cfg['layers'], n_heads=cfg['heads'], use_ranges=cfg['use_ranges'], range_centres=tuple(cfg['range_centres']), **(cfg.get('arch') or {})).to(device)
                model_f = mk(); model_f.load_state_dict(ck['state']); model_f.eval()
                if a.stage_probes and not (rdir / f'stage_probes{sfx}.json').exists():
                    from eval2 import stage_probes as SPR
                    log(f'{run_name} {cond}: stage probes'); sp = SPR.run(model_f, T, sets, vocab_f, device, seed=a.seed, log=log); save(rdir / f'stage_probes{sfx}.json', jsonable(sp)); log(f"{run_name} {cond}: stage probes written ({sp['seconds']:.0f}s)")
                if a.grad_audit and not (rdir / f'grad_audit{sfx}.json').exists():
                    from eval2 import grad_audit as GA
                    torch.manual_seed(a.seed); fresh = mk(); model_f.loss_opts = fresh.loss_opts = dict(cfg.get('loss_opts') or {}); log(f'{run_name} {cond}: gradient audit'); ga = GA.run(model_f, fresh, T, sets, vocab_f, cfg, device, ck['mode'], seed=a.seed, log=log); save(rdir / f'grad_audit{sfx}.json', jsonable(ga)); del fresh
                if a.provider_code and not (rdir / f'provider_code{sfx}.json').exists():
                    from eval2 import provider_signal as PS
                    enc_f = {k: T2.encode_all(model_f, T, sets[k], vocab_f, device) for k in ('train', 'test')}; pc = PS.code_only(enc_f, c, sets, blocks_all, seed=a.seed); save(rdir / f'provider_code{sfx}.json', jsonable(pc))
                    log(f"{run_name} {cond}: provider from scene code bal {pc['scene_code']['balanced_accuracy']:.3f} (majority {pc['majority_rate']:.3f}); cross-provider code cosine {(pc['cross_provider_code_cosine'] or {}).get('estimate', float('nan')):.3f} within {pc['within_provider_split_cosine']}")
                del model_f
            continue
        if (rdir / 'summary.json').exists() and not a.patterns_only: log(f'{run_name}: done'); continue
        if (rdir / 'summary.json').exists() and a.patterns_only:
            # pattern stage on a finished run: the saved partition (never re-made), the saved full model, the same seed
            if (rdir / 'patterns.json').exists() or not (rdir / 'full_model.pt').exists(): log(f'{run_name}: patterns present or no full model; skipped'); continue
            part_df = pd.read_parquet(rdir / 'partition.parquet'); sets = {k: np.flatnonzero((part_df.split == k).to_numpy() & ~(part_df.test_buffered.to_numpy() if k == 'test' else False)) for k in ('train', 'val', 'test')}; blocks_all = part_df.block.to_numpy()
            feats = RL.part_features(T, np.arange(n), atom_cols=None); red = PR.reduce_content(feats['vec'][sets['train']], [feats['vec']], d=64, seed=a.seed); feats['reduced'] = red[1]; table = RL.directed_table(T, np.arange(n))
            from eval2 import patterns2 as PT
            from eval2.model2 import PlaceEncoder2
            ck = torch.load(rdir / 'full_model.pt', map_location=device, weights_only=False); vocab_f = TR.VocabMap(T['atom_ids_raw'][sets['train']], T['e_cell'][sets['train']]); assert np.array_equal(vocab_f.atoms, np.asarray(ck['vocab_atoms'])), 'vocabulary differs from the saved model'
            model_f = PlaceEncoder2(vocab_f.size - 1, mode=ck['mode'], d=cfg['d'], n_layers=cfg['layers'], n_heads=cfg['heads'], use_ranges=cfg['use_ranges'], range_centres=tuple(cfg['range_centres']), **(cfg.get('arch') or {})).to(device); model_f.load_state_dict(ck['state']); model_f.eval()
            enc_f = {k: T2.encode_all(model_f, T, sets[k], vocab_f, device) for k in ('train', 'val', 'test')}
            pat, pp = PT.run(model_f, T, sets, feats, table, enc_f, vocab_f, device, c, blocks_all, seed=a.seed, log=log)
            save(rdir / 'patterns.json', PT.jsonable(pat)); torch.save({k: (v.detach().cpu() if hasattr(v, 'detach') else v) for k, v in pp.items()}, rdir / 'patterns_sae.pt')
            log(f"{run_name}: patterns m {pat['m']} k {pat['k']}: FVU val {pat['fvu']['inner_val']:.3f} test {pat['fvu']['outer_test']:.3f}; per pair {pat['overlap']['patterns_per_active_pair']:.2f}; depend on both {pat['content_arrangement']['share_depend_on_both']}; stability {pat['stability']['matched_cosine']:.3f} vs null {pat['stability']['null_mean']:.3f}; {pat['seconds']:.0f}s"); continue
        part_df = SP.make_partition(c, a.seed, provider_holdout=prov, pixel_sha=pixel_sha); audit = SP.audit_partition(part_df, pixel_sha); part_df.to_parquet(rdir / 'partition.parquet'); save(rdir / 'partition_audit.json', audit)
        sets = {k: np.flatnonzero((part_df.split == k).to_numpy() & ~(part_df.test_buffered.to_numpy() if k == 'test' else False)) for k in ('train', 'val', 'test')}
        if prov and len(sets['test']) < 500: log(f'{run_name}: only {len(sets["test"])} test rows; skipped'); save(rdir / 'summary.json', dict(skipped=True, reason='fewer than 500 test rows')); continue
        part_sha = hashlib.sha256(pd.util.hash_pandas_object(part_df[[c_ for c_ in ('global_index', 'image_uid', 'split', 'block', 'test_buffered', 'dup_excluded') if c_ in part_df.columns]].sort_values('global_index'), index=False).values.tobytes()).hexdigest(); save(rdir / 'partition_binding.json', dict(partition_sha256=part_sha, tokens_identity=tokens_identity, seed=a.seed, grid=int(M.GRID)))
        blocks_all = part_df.block.to_numpy(); blocks_te = blocks_all[sets['test']]; log(f'{run_name}: train {len(sets["train"])} val {len(sets["val"])} test {len(sets["test"])} (buffered {audit["test_buffered_rows"]}); audit {json.dumps(audit["test_vs_fit"])[:300]}')
        means, cnt = DP.cell_means(T['logd'], T['e_cell'], sets['train']); masks = T2.fixed_masks(T, sets['test'], seed=a.seed)
        log(f'{run_name}: stage masks + means [{_mem()}]')
        # pinned atom vocabulary for content features (inner train only) and part evidence
        counts_ = np.zeros(32768, np.int64)
        for s_ in range(0, len(sets['train']), 1024): tr_ = sets['train'][s_:s_ + 1024]; ids_ = np.asarray(T['atom_ids_raw'][tr_]); e_ = T['e_cell'][tr_]; flat_ = ids_[e_]; flat_ = flat_[flat_ >= 0]; counts_ += np.bincount(flat_, minlength=32768)[:32768]   # F48: chunked (the whole train block at 1,089 x 32 int64 is 5 GB)
        top = np.argsort(-counts_)[:512]; atom_cols = np.full(32768, -1); atom_cols[top] = np.arange(512)
        log(f'{run_name}: stage pinned vocabulary [{_mem()}]')
        feats = RL.part_features(T, np.arange(n), atom_cols=None); log(f'{run_name}: stage part features [{_mem()}]'); red = PR.reduce_content(feats['vec'][sets['train']], [feats['vec']], d=64, seed=a.seed); feats['reduced'] = red[1]; log(f'{run_name}: stage content reduction [{_mem()}]')
        table = RL.directed_table(T, np.arange(n)); part = dict(rows=sets, images=np.arange(n), blocks_all=blocks_all); log(f'{run_name}: stage directed table [{_mem()}]')
        np.save(rdir / 'pinned_atoms_top512.npy', top)
        # invariance tests on 32 test images (exact)
        rng = np.random.default_rng(a.seed); sample = sets['test'][:32]; perm = rng.permutation(8)
        f2, t2 = RL.renumber({k: v[sample] for k, v in feats.items()}, {k: (v[sample] if isinstance(v, np.ndarray) and v.ndim == 2 else v) for k, v in table.items()}, perm)
        keys0 = [RL.canonical_key({k: v[sample] for k, v in feats.items()}, {k: (v[sample] if isinstance(v, np.ndarray) and v.ndim == 2 else v) for k, v in table.items()}, i) for i in range(len(sample))]
        keys1 = [RL.canonical_key(f2, t2, i) for i in range(len(sample))]
        T_re, sample_re = RL.reorder_tokens_subset(T, sample, rng.permutation(M.N_CELLS)); f3 = RL.part_features(T_re, sample_re); t3 = RL.directed_table(T_re, sample_re); keys2 = [RL.canonical_key(f3, t3, i) for i in range(len(sample))]   # F48: rows materialised for the 32 sampled images only
        invariance = dict(renumbering_identical=bool(keys0 == keys1), row_reorder_identical=bool(keys0 == keys2), n=int(len(sample)))
        log(f'{run_name}: stage invariance [{_mem()}]')
        # baselines that need no encoder
        base = dict(invariance=invariance, depth_baselines={}, relations_features={}, positional_audit=None, dictionary_certification=DC.certify(seed=a.seed))
        for kind_ in ('cell_mean', 'image_median'):
            sc = DP.score_depth_predictions(DP.baseline_predictions(T, sets['test'], means, kind_), T, sets['test'], means, seed=a.seed)
            base['depth_baselines'][kind_] = dict(deviation_r2=BT.r2_from_sums(sc['sse_dev'], sc['sst_dev'], blocks_te, seed=a.seed), scalefree_r2=BT.r2_from_sums(sc['sse_scalefree'], sc['sst_scalefree'], blocks_te, seed=a.seed), ordering=float(np.nanmean(sc['ordering'])), mae_metric=float(np.nanmean(sc['mae_metric'])))
        pf = RL.pair_feature_sets(feats, table)
        for fname in ('content', 'geometry'):
            base['relations_features'][fname] = {}
            for relname in RELATIONS:
                r = PR.relation_probe(pf[fname], table[relname], pf['both'], sets, np.arange(n), relname, seed=a.seed); base['relations_features'][fname][relname] = {k: v for k, v in r.items() if k not in ('per_image_correct', 'pairs')}
                if r.get('supported'): np.save(rdir / 'predictions' / f'features_{fname}_relation_{relname}_per_image.npy', r['per_image_correct']); np.savez_compressed(rdir / 'predictions' / f'features_{fname}_relation_{relname}_pairs.npz', **r['pairs']); base['relations_features'][fname][relname]['balanced_accuracy_boot'] = BT.balanced_accuracy_boot(r['pairs']['label'], r['pairs']['pred'], blocks_all[r['pairs']['image']], seed=a.seed)
        log(f'{run_name}: stage baselines + certification [{_mem()}]')
        if prov is None: base['positional_audit'] = PR.positional_audit(T, sets, seed=a.seed)
        log(f'{run_name}: stage positional audit [{_mem()}]')
        save(rdir / 'baselines.json', jsonable(base)); log(f'{run_name}: baselines done; invariance {invariance}; certification pass {base["dictionary_certification"]["pass"]}')
        conds = [x for x in a.conditions.split(',') if x] if prov is None else [x for x in a.holdout_conditions.split(',') if x]
        results = {}; encodings = {}
        for name in conds:
            rp = rdir / f'{name}.json'
            if rp.exists(): results[name] = json.loads(rp.read_text()); log(f'{run_name} {name}: done'); continue
            spec = CONDITIONS[name]; t0 = time.time(); mp_ = rdir / f'{name}_model.pt'
            if a.reevaluate and mp_.exists():
                from eval2.model2 import PlaceEncoder2
                ck = torch.load(mp_, map_location=device, weights_only=False); vocab = TR.VocabMap(T['atom_ids_raw'][sets['train']], T['e_cell'][sets['train']]); assert np.array_equal(vocab.atoms, np.asarray(ck['vocab_atoms'])), 'saved model was trained on a different inner-train vocabulary'
                model = PlaceEncoder2(vocab.size - 1, mode=ck['mode'], d=cfg['d'], n_layers=cfg['layers'], n_heads=cfg['heads'], use_ranges=cfg['use_ranges'], range_centres=tuple(cfg['range_centres']), **(cfg.get('arch') or {})).to(device); model.load_state_dict(ck['state']); model.eval(); rec = dict(reused_saved_model=True, curves=[]); log(f'{run_name} {name}: re-evaluating the saved model')
            else:
                model, vocab, rec = T2.train_condition(T, sets['train'], sets['val'], cfg, device, mode=spec['mode'], scramble=spec.get('scramble'), untrained=spec.get('untrained', False), log=log, prefix=f'{run_name} {name} ')
                torch.save(dict(state={k: v.cpu() for k, v in model.state_dict().items()}, vocab_atoms=vocab.atoms, cfg=cfg, mode=spec['mode'], binding=dict(partition_sha256=part_sha, tokens_identity=tokens_identity, seed=a.seed, grid=int(M.GRID), code=binding['code'], version=VERSION)), mp_)
            res, enc = evaluate_condition(name, model, vocab, T, c, part, sets, device, rdir, a.seed, log, masks, means, feats, table, blocks_te, None)
            res['train'] = {k: v for k, v in rec.items() if k != 'curves'}; res['train_curves'] = rec['curves']; res['binding'] = dict(partition_sha256=part_sha, tokens_identity=tokens_identity, cfg=cfg, seed=a.seed, grid=int(M.GRID), code=binding['code'], version=VERSION); save(rp, jsonable(res)); results[name] = res; encodings[name] = enc
            log(f'{run_name} {name}: pos_acc {res["withheld_heads"]["pos_acc"]:.3f} depth dev-R² heads {res["depth"]["heads"]["deviation_r2"]["estimate"]} code {res["depth"]["image_code"]["deviation_r2"]["estimate"]} {time.time() - t0:.0f}s')
        # dictionaries on the full model's code (certified fitters), stability of pair-latent patterns
        dicts = {}
        if (rdir / 'dictionaries.json').exists(): dicts = json.loads((rdir / 'dictionaries.json').read_text()); log(f'{run_name}: dictionaries reused (resume)')
        elif 'full' in results and 'full' not in encodings and (rdir / 'full_model.pt').exists():   # resumed run: re-encode from the saved model
            ck = torch.load(rdir / 'full_model.pt', map_location=device, weights_only=False); vocab = TR.VocabMap(T['atom_ids_raw'][sets['train']], T['e_cell'][sets['train']])
            assert np.array_equal(vocab.atoms, np.asarray(ck['vocab_atoms'])), 'vocabulary differs from the saved model'
            from eval2.model2 import PlaceEncoder2
            model = PlaceEncoder2(vocab.size - 1, mode=ck['mode'], d=cfg['d'], n_layers=cfg['layers'], n_heads=cfg['heads'], use_ranges=cfg['use_ranges'], range_centres=tuple(cfg['range_centres']), **(cfg.get('arch') or {})).to(device); model.load_state_dict(ck['state']); model.eval()
            encodings['full'] = {k: T2.encode_all(model, T, sets[k], vocab, device) for k in ('train', 'val', 'test')}
        if 'full' in encodings and not (rdir / 'dictionaries.json').exists() and not a.skip_dictionaries:
            Ztr, Zva, Zte = encodings['full']['train']['image'], encodings['full']['val']['image'], encodings['full']['test']['image']
            for kind_ in ('pca', 'sparse'):
                curve, resid = DC.retention_curve(kind_, (8, 16, 32), Ztr, Zva, Zte, seed=a.seed); dicts[kind_] = curve
                for K, (Wtr, Wte, Rtr, Rte) in resid.items():
                    for label, (Atr, Ate) in (('mixture_only', (Wtr, Wte)), ('residual_only', (Rtr, Rte))):
                        sc = DP.score_depth_predictions(DP.image_code_probe(Atr, Ate, T, sets['train'], sets['test'], means), T, sets['test'], means, seed=a.seed)
                        dicts[kind_][K][f'depth_deviation_r2_{label}'] = BT.r2_from_sums(sc['sse_dev'], sc['sst_dev'], blocks_te, seed=a.seed)['estimate']
            P = enc_parts_for(encodings['full'], sets); pfull = RL.pair_feature_sets(feats, table, latents=P)['full']; both = RL.pair_feature_sets(feats, table)['both']
            trp = sets['train']; half = np.random.default_rng(a.seed).permutation(len(trp)); h1, h2 = trp[half[: len(half) // 2]], trp[half[len(half) // 2:]]
            X1 = pfull[h1][both[h1]]; X2 = pfull[h2][both[h2]]; sub = lambda X: X[np.random.default_rng(a.seed).choice(len(X), min(len(X), 5000), replace=False)]
            dicts['pair_latent_stability'] = {kind_: DC.stability(kind_, 16, sub(X1), sub(X2), seed=a.seed) for kind_ in ('pca', 'sparse')}
            dicts['descriptor_compression'] = dict(note='experiment-1 relational-summary reconstruction, kept only as a property of the undirected descriptor', pca=DC.retention_curve('pca', (8, 16), relational_summary(T, c)[sets['train']], relational_summary(T, c)[sets['val']], relational_summary(T, c)[sets['test']], seed=a.seed)[0])
        save(rdir / 'dictionaries.json', jsonable(dicts))
        # recurring relational patterns on the full model's pair latents (directive 2026-09-30 23:37, priorities 3 / 4; resumable)
        if (rdir / 'patterns.json').exists(): log(f'{run_name}: patterns reused (resume)')
        elif 'full' in results and (rdir / 'full_model.pt').exists():
            from eval2 import patterns2 as PT
            from eval2.model2 import PlaceEncoder2
            ck = torch.load(rdir / 'full_model.pt', map_location=device, weights_only=False); vocab_f = TR.VocabMap(T['atom_ids_raw'][sets['train']], T['e_cell'][sets['train']]); assert np.array_equal(vocab_f.atoms, np.asarray(ck['vocab_atoms'])), 'vocabulary differs from the saved model'
            model_f = PlaceEncoder2(vocab_f.size - 1, mode=ck['mode'], d=cfg['d'], n_layers=cfg['layers'], n_heads=cfg['heads'], use_ranges=cfg['use_ranges'], range_centres=tuple(cfg['range_centres']), **(cfg.get('arch') or {})).to(device); model_f.load_state_dict(ck['state']); model_f.eval()
            if 'full' not in encodings: encodings['full'] = {k: T2.encode_all(model_f, T, sets[k], vocab_f, device) for k in ('train', 'val', 'test')}
            pat, pp = PT.run(model_f, T, sets, feats, table, encodings['full'], vocab_f, device, c, blocks_all, seed=a.seed, log=log)
            save(rdir / 'patterns.json', PT.jsonable(pat)); torch.save({k: (v.detach().cpu() if hasattr(v, 'detach') else v) for k, v in pp.items()}, rdir / 'patterns_sae.pt')
            log(f"{run_name}: patterns m {pat['m']} k {pat['k']}: FVU val {pat['fvu']['inner_val']:.3f} test {pat['fvu']['outer_test']:.3f}; per pair {pat['overlap']['patterns_per_active_pair']:.2f}; depend on both {pat['content_arrangement']['share_depend_on_both']}; stability {pat['stability']['matched_cosine']:.3f} vs null {pat['stability']['null_mean']:.3f}; {pat['seconds']:.0f}s")
        if (rdir / 'paired_differences.json').exists(): pairs = json.loads((rdir / 'paired_differences.json').read_text()); log(f'{run_name}: paired differences reused (resume)')
        else:
            # paired differences against the full model on identical rows
            pairs = {}
            if 'full' in results:
                pf_ = np.load(rdir / 'predictions' / 'full.npz')
                for name in results:
                    if name == 'full' or (rdir / 'predictions' / f'{name}.npz').exists() is False: continue
                    po = np.load(rdir / 'predictions' / f'{name}.npz'); d = {}
                    d['pos_acc_full_minus'] = BT.paired_difference(pf_['pos_acc'], po['pos_acc'], blocks_te, seed=a.seed)
                    d['mae_metric_heads_full_minus'] = BT.paired_difference(pf_['heads_mae_metric'], po['heads_mae_metric'], blocks_te, seed=a.seed)
                    d['depth_deviation_r2_heads_full_minus'] = BT.paired_r2_difference(pf_['heads_sse_dev'], pf_['heads_sst_dev'], po['heads_sse_dev'], po['heads_sst_dev'], blocks_te, seed=a.seed)
                    d['depth_deviation_r2_code_full_minus'] = BT.paired_r2_difference(pf_['code_sse_dev'], pf_['code_sst_dev'], po['code_sse_dev'], po['code_sst_dev'], blocks_te, seed=a.seed)
                    for relname in RELATIONS:
                        fa = rdir / 'predictions' / f'full_relation_{relname}_pairs.npz'; fb = rdir / 'predictions' / f'{name}_relation_{relname}_pairs.npz'
                        if fa.exists() and fb.exists():
                            A = np.load(fa); B = np.load(fb)
                            if len(A['label']) == len(B['label']) and np.array_equal(A['image'], B['image']): d[f'relation_{relname}_balanced_accuracy_full_minus'] = BT.paired_balanced_accuracy_difference(A['label'], A['pred'], B['pred'], blocks_all[A['image']], seed=a.seed)
                    for relname in RELATIONS:
                        fa = rdir / 'predictions' / f'full_relation_{relname}_pairs.npz'
                        for fname in ('content', 'geometry'):
                            fb = rdir / 'predictions' / f'features_{fname}_relation_{relname}_pairs.npz'
                            if fa.exists() and fb.exists() and name == 'content_nuisance':
                                A = np.load(fa); B = np.load(fb)
                                if len(A['label']) == len(B['label']) and np.array_equal(A['image'], B['image']): pairs[f'full_minus_features_{fname}_relation_{relname}_balanced_accuracy'] = BT.paired_balanced_accuracy_difference(A['label'], A['pred'], B['pred'], blocks_all[A['image']], seed=a.seed)
                    for pert in ('arrangement_reassignment', 'content_replacement', 'geometry_replacement'):
                        d[f'{pert}_full_minus'] = BT.paired_difference(pf_[pert], po[pert], blocks_te, seed=a.seed)
                    pairs[name] = d
        save(rdir / 'paired_differences.json', jsonable(pairs))
        # matched-exposure head refit (registration §2 'matched budget'): frozen encoders, heads re-fitted on every inner-train cell
        if a.refit_heads: run_refits(rdir, run_name, results, T, sets, cfg, means, masks, blocks_te, device, a, log)
        save(rdir / 'summary.json', dict(version=VERSION, run=run_name, provider_holdout=prov, conditions=list(results), rows=dict(train=int(len(sets['train'])), val=int(len(sets['val'])), test=int(len(sets['test']))), written=time.strftime('%Y-%m-%dT%H:%M:%S')))
        log(f'{run_name}: complete')
    log('experiment 2 complete')


if __name__ == '__main__': main()
