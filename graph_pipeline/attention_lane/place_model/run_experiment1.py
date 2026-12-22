#!/usr/bin/env python3
"""Experiment 1 driver (v2/place_representation_experiment1_registration_20260930.md): token cache -> tensors -> 500 m folds ->
variants x folds x seeds -> registered tests -> receipts. Resumable per (variant, fold, seed). Engineering runs on the pilot
generation are labelled `population=pilot` and are never a city result.
Usage: run_experiment1.py --root <generation> --out <dir> [--city zurich|biel] [--folds 0,1,2,3,4] [--seeds 20260930,...]
       [--variants full,no_ranges,...] [--epochs N] [--device cpu|cuda]
"""
import argparse, json, os, sys, time, resource, pickle
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).parent))
import dataset as D, train as TR, evaluate as EV, patterns as PT
from model import PlaceEncoder
VERSION = 'place_experiment1_v1_20260930'
VARIANTS = {'full': {}, 'no_ranges': dict(use_ranges=False), 'ranges_1p5_20': dict(range_centres=[1.5, 20.0]), 'ranges_3_45': dict(range_centres=[3.0, 45.0]),
            'composition_only': dict(composition_only=True), 'no_attention': dict(use_attention=False), 'scrambled_train': dict(scramble_train='within_image'),
            'relations_reassigned': dict(scramble_train='relations'), 'attention_reassigned': dict(scramble_train='attention')}


def scramble_training_rows(T, tr, kind, seed):
    """Training-time controls. within_image: permute positions + geometry among an image's cells (content-geometry reassignment).
    relations: permute the qualified pair labels among the eligible pairs of an image (denominators unchanged). attention: permute
    the directed teacher attention among an image's ordered pairs."""
    Tt = dict(T); rng = np.random.default_rng(seed)
    if kind == 'within_image':
        keys = ('cell_index', 'pos', 'logd', 'disp', 'valid_share', 'tier', 'normal', 'horizon', 'part_labels')
        for k in keys: Tt[k] = T[k].copy()
        for i in tr:
            cells = np.flatnonzero(T['e_cell'][i]); perm = cells[rng.permutation(len(cells))]
            for k in keys: Tt[k][i, cells] = T[k][i, perm]
    elif kind == 'relations':
        for k in ('rel_depth', 'rel_occl', 'rel_touch'): Tt[k] = T[k].copy()
        for i in tr:
            for k in ('rel_depth', 'rel_occl', 'rel_touch'):
                el = np.flatnonzero(T[k][i] >= 0)
                if len(el) > 1: Tt[k][i, el] = T[k][i, el[rng.permutation(len(el))]]
    elif kind == 'attention':
        Tt['pair_attention'] = T['pair_attention'].copy()
        for i in tr:
            el = np.flatnonzero(np.isfinite(T['pair_attention'][i]))
            if len(el) > 1: Tt['pair_attention'][i, el] = T['pair_attention'][i, el[rng.permutation(len(el))]]
    return Tt


def sha_file(p):
    import hashlib; return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, d):
    Path(p).parent.mkdir(parents=True, exist_ok=True); tmp = str(p) + '.tmp'; Path(tmp).write_text(json.dumps(d, indent=1, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x))); os.replace(tmp, p)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--root', required=True); ap.add_argument('--out', required=True); ap.add_argument('--city', default=None); ap.add_argument('--folds', default='0,1,2,3,4'); ap.add_argument('--seeds', default='20260930,20260931,20260932')
    ap.add_argument('--variants', default=','.join(VARIANTS)); ap.add_argument('--epochs', type=int, default=40); ap.add_argument('--device', default='cpu'); ap.add_argument('--block-m', type=int, default=500); ap.add_argument('--d', type=int, default=64); ap.add_argument('--K', type=int, default=16); ap.add_argument('--population', default='pilot'); ap.add_argument('--frozen-from', default=None, help='experiment directory whose trained models are applied unchanged (cross-city transfer); no training'); ap.add_argument('--provider-holdout', action='store_true', help='also train the full model with each provider holding >= 20 %% of the rows held out, testing on that provider')
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); log = lambda m: (print(f'[exp1 {time.strftime("%m-%d %H:%M:%S")}] {m}', flush=True))
    device = torch.device(a.device); torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    cache = Path(os.environ.get('SG_PLACE_TOKENS') or (out / 'tokens' if (out / 'tokens' / 'tokens_complete.json').exists() else out.parent / f'tokens_{Path(a.root).name}'))   # one token cache per generation, shared by every run on it
    rec_tokens = D.build(a.root, cache, log=log); log(f'token cache {cache} ({rec_tokens["shards"]} shards)')
    city_filter = None
    if a.city:
        cand = pd.read_parquet(Path(a.root) / 'candidates.parquet'); city_filter = set(cand.loc[cand.city == a.city, 'global_index'].astype(int))
    c = D.load_cache(cache, city_filter); rel = TR.relation_tables(a.root); T = TR.build_tensors(c, rel)
    caps, kind = TR.sequence_ids(c); groups = TR.blocks(c['easting'], c['northing'], a.block_m); n = len(c['global_index']); log(f'population {a.population} city {a.city}: {n} images, {len(np.unique(groups))} block groups of {a.block_m} m (Amendment 1: blocks, with a 15 m same-sequence validation buffer), {len(np.unique(caps))} captures ({int((kind == "sequence").sum())} rows with sequence ids)')
    folds_all = {int(s): TR.make_folds(groups, 5, int(s)) for s in a.seeds.split(',')}
    RS = PT.relational_summary(T, c); log(f'relational summaries {RS.shape}')
    binding = dict(root=str(a.root), verification_sha256=sha_file(Path(a.root) / 'verify_complete.json'), tokens=rec_tokens, population=a.population, city=a.city, n_images=int(n), groups=int(len(np.unique(groups))), grouping='blocks_with_15m_sequence_buffer (registration Amendment 1, 2026-09-30)', block_m=a.block_m, version=VERSION, code={p.name: sha_file(p) for p in sorted(Path(__file__).parent.glob('*.py'))})
    save(out / 'binding.json', binding)
    # measured-summary recurrence baseline (no model), once per seed / fold
    results = out / 'results'; results.mkdir(exist_ok=True)
    for variant in a.variants.split(','):
        vcfg = VARIANTS[variant]
        for seed in [int(s) for s in a.seeds.split(',')]:
            folds = folds_all[seed]
            for f in [int(x) for x in a.folds.split(',')]:
                rp = results / f'{variant}_s{seed}_f{f}.json'
                if rp.exists() and json.loads(rp.read_text()).get('complete'): log(f'{variant} s{seed} f{f}: done'); continue
                cfg = dict(TR.DEFAULT_CFG, **{k: v for k, v in vcfg.items() if k != 'scramble_train'}, epochs=a.epochs, seed=seed, d=a.d)
                tr = np.flatnonzero(folds != f); va = np.flatnonzero(folds == f); t0 = time.time()
                va, n_buffered = TR.buffer_validation(va, tr, c['easting'], c['northing'], caps, kind); log(f'{variant} s{seed} f{f}: {len(va)} validation rows after excluding {n_buffered} with a same-sequence training neighbour within 15 m')
                Tt = scramble_training_rows(T, tr, vcfg['scramble_train'], seed) if vcfg.get('scramble_train') else T
                frozen_dicts = None
                if a.frozen_from:
                    ckp = Path(a.frozen_from) / 'results' / f'{variant}_s{seed}_f{f}_model.pt'
                    if not ckp.exists(): log(f'{variant} s{seed} f{f}: no source model at {ckp.name}; skipped'); continue
                    ck = torch.load(ckp, map_location=device, weights_only=False); dp = ckp.with_name(f'{variant}_s{seed}_f{f}_dictionaries.pkl'); frozen_dicts = pickle.loads(dp.read_bytes()) if dp.exists() else None
                    vocab = TR.VocabMap(np.zeros((1, 1, 1), np.int64) - 1, np.zeros((1, 1, 1), bool)); vocab.atoms = np.asarray(ck['vocab_atoms']); vocab.lut = np.zeros(32769, np.int64); vocab.lut[vocab.atoms] = np.arange(1, len(vocab.atoms) + 1)
                    model = PlaceEncoder(len(vocab.atoms), d=ck['cfg']['d'], n_layers=ck['cfg']['layers'], n_heads=ck['cfg']['heads'], use_ranges=ck['cfg']['use_ranges'], range_centres=tuple(ck['cfg']['range_centres']), composition_only=ck['cfg']['composition_only']).to(device); model.load_state_dict(ck['state']); model.eval()
                    rec = dict(best_val=None, best_epoch=None, epochs_run=0, curves=[], seconds=0.0, peak_memory_gb=None, vocab_size=len(vocab.atoms), params=int(sum(p.numel() for p in model.parameters())), frozen_from=str(a.frozen_from))
                else:
                    model, vocab, rec = TR.train_fold(Tt, tr, va, cfg, device, log=log, prefix=f'{variant} s{seed} f{f} ')
                    torch.save(dict(state={k: v.cpu() for k, v in model.state_dict().items()}, vocab_atoms=vocab.atoms, cfg=cfg), results / f'{variant}_s{seed}_f{f}_model.pt')
                enc_va = TR.encode(model, T, va, vocab, device); enc_tr = TR.encode(model, T, tr, vocab, device); gva = groups[va]
                tests = dict(arrangement_sensitivity=EV.sensitivity(model, T, va, vocab, device, gva, 'within_image'), content_sensitivity=EV.sensitivity(model, T, va, vocab, device, gva, 'content'),
                             invariance=EV.invariance(model, T, va, vocab, device), observed_vs_typical=EV.observed_vs_typical(model, T, va, vocab, device),
                             local_retention=EV.local_retention(enc_tr['image'], enc_va['image'], T, tr, va, relational=RS), compression=EV.compression(enc_tr['image'], enc_va['image'], T, tr, va),
                             recurrence=EV.recurrence(T, c, tr, va, gva, enc_tr['image'], enc_va['image'], K=a.K, seed=seed, S=RS, frozen=frozen_dicts),
                             cross_capture_persistence=EV.cross_capture_persistence(enc_va['image'], caps[va], kind[va], groups[va]))
                dicts = tests['recurrence'].pop('dictionaries')
                if not a.frozen_from: (results / f'{variant}_s{seed}_f{f}_dictionaries.pkl').write_bytes(pickle.dumps(dicts))
                np.savez_compressed(results / f'{variant}_s{seed}_f{f}_latents.npz', global_index=c['global_index'][va], image=enc_va['image'], parts=enc_va['parts'].astype(np.float16), exists=enc_va['exists'])
                save(rp, dict(complete=True, variant=variant, seed=seed, fold=f, cfg=cfg, train=rec, tests=tests, n_train=int(len(tr)), n_val=int(len(va)), n_val_buffered=int(n_buffered), grouping='blocks_with_15m_sequence_buffer', val_groups=int(len(np.unique(gva))), seconds=time.time() - t0, population=a.population, city=a.city))
                log(f'{variant} s{seed} f{f}: val {rec["best_val"] if rec["best_val"] is None else round(rec["best_val"], 3)} @ epoch {rec["best_epoch"]}; arrangement {tests["arrangement_sensitivity"]["share_above_inter_median"]:.2f} content {tests["content_sensitivity"]["share_above_inter_median"]:.2f} typical-gap pos {tests["observed_vs_typical"]["gap"]["pos_acc"]:.3f} retention logd {tests["local_retention"]["logd_grid"]:.3f} recurrence {tests["recurrence"]["relational"]["held_out_r2"]:.3f}/{tests["recurrence"]["composition_only"]["held_out_r2"]:.3f} {time.time() - t0:.0f}s')
    if a.provider_holdout:
        src = np.asarray(c['source'], dtype=object); seed = int(a.seeds.split(',')[0]); cfg = dict(TR.DEFAULT_CFG, epochs=a.epochs, seed=seed, d=a.d)
        for prov in sorted(set(src)):
            te = np.flatnonzero(src == prov); trn = np.flatnonzero(src != prov); rp = results / f'provider_holdout_{prov}.json'
            if len(te) < 0.2 * n or rp.exists(): continue
            t0 = time.time(); model, vocab, rec = TR.train_fold(T, trn, te, cfg, device, log=log, prefix=f'holdout {prov} '); enc_te = TR.encode(model, T, te, vocab, device); enc_tr = TR.encode(model, T, trn, vocab, device)
            tests = dict(arrangement_sensitivity=EV.sensitivity(model, T, te, vocab, device, groups[te], 'within_image'), observed_vs_typical=EV.observed_vs_typical(model, T, te, vocab, device), local_retention=EV.local_retention(enc_tr['image'], enc_te['image'], T, trn, te, relational=RS))
            save(rp, dict(complete=True, variant=f'provider_holdout_{prov}', provider=prov, seed=seed, fold=None, n_train=int(len(trn)), n_test=int(len(te)), train=rec, tests=tests, seconds=time.time() - t0)); log(f'provider holdout {prov}: pos gap {tests["observed_vs_typical"]["gap"]["pos_acc"]:.3f} retention logd {tests["local_retention"]["logd_grid"]:.3f}')
    summarize(out)


def summarize(out):
    out = Path(out); rows = [json.loads(p.read_text()) for p in sorted((out / 'results').glob('*.json'))]
    summ = {}
    for r in rows:
        if r.get('fold') is None: continue                                  # provider hold-outs carry a different test set; reported by the reader, not averaged here
        v = summ.setdefault(r['variant'], dict(runs=0, arrangement=[], arrangement_ratio=[], content=[], content_ratio=[], invariance=[], gap_pos=[], gap_logd=[], retention_logd=[], retention_bands=[], recurrence=[], recurrence_comp=[], rec_explained=[], best_val=[], seconds=[], params=r['train']['params'], epochs=[]))
        t = r['tests']; v['runs'] += 1; v['arrangement'].append(t['arrangement_sensitivity']['share_above_inter_median']); v['arrangement_ratio'].append(t['arrangement_sensitivity']['median_ratio']); v['content'].append(t['content_sensitivity']['share_above_inter_median']); v['content_ratio'].append(t['content_sensitivity']['median_ratio']); v['invariance'].append(t['invariance']['max_abs_change'])
        v['gap_pos'].append(t['observed_vs_typical']['gap']['pos_acc']); v['gap_logd'].append(t['observed_vs_typical']['gap']['logd_mae']); v['retention_logd'].append(t['local_retention']['logd_grid']); v['retention_bands'].append(t['local_retention']['band_shares'])
        v['recurrence'].append(t['recurrence']['relational']['held_out_r2']); v['recurrence_comp'].append(t['recurrence']['composition_only']['held_out_r2']); v['rec_explained'].append(t['recurrence']['relational_expression_explained_by_composition_r2']); v['best_val'].append(r['train']['best_val']); v['seconds'].append(r['train']['seconds']); v['epochs'].append(r['train']['epochs_run'])
    table = {k: {kk: (float(np.mean(vv)) if isinstance(vv, list) and len(vv) and isinstance(vv[0], (int, float)) else vv) for kk, vv in v.items()} for k, v in summ.items()}
    save(out / 'summary.json', dict(version=VERSION, variants=table, runs=len(rows), written=time.strftime('%Y-%m-%dT%H:%M:%S'))); print(json.dumps(table, indent=1)[:4000])


if __name__ == '__main__': main()
