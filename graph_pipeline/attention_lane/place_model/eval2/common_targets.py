"""Common yardstick (a) across arms (contract §5, registered 2026-10-01 03:52): for each finished arm run, the image-code ridge
probe from the arm's scene code to the 8 x 8 depth targets of the same photographs (targets from the 8 x 8 token cache by
global_index; deviation from the inner-train per-cell mean of the 8 x 8 grid; scored on the identical outer-test rows with the
block bootstrap), plus paired differences between arms on the shared test rows. Grid-free by construction: every arm's code is
probed against the same targets. Usage:
  python -m eval2.common_targets --root <generation> --tokens8 <8x8 tokens dir> --rows-file <rows> --out <json>
                                 --arm A=<run dir>:<tokens dir> --arm B=<run dir>:<tokens dir> [...]
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[0].parent))
import dataset as D, train as TR, model as M
from eval2 import depth as DP, boot as BT
from eval2.model2 import PlaceEncoder2
from eval2.train2 import encode_all


def arm_codes(run, tokens, root, rows_file, device, seed):
    """Scene codes of the arm's full model for every row (its own grid), with the run's saved partition."""
    rdir = Path(run) / 'main'; cfg = json.loads((Path(run) / 'binding.json').read_text())['cfg']
    rows = np.loadtxt(rows_file, dtype=np.int64)
    if (Path(tokens) / 'memmap_manifest.json').exists():   # memory-mapped native dataset (arm D): the rows file is the city filter, as in the runner
        c = D.load_memmap_cache(tokens, set(int(g) for g in rows)); assert np.isin(c['global_index'], rows).all()
    else:
        c = D.load_cache(tokens, None); keep = np.isin(c['global_index'], rows); c = {k: v[keep] for k, v in c.items()}
    M.set_grid(int(np.asarray(c['grid']).ravel()[0]) if 'grid' in c else 8)
    rel = TR.relation_tables(root); T = TR.build_tensors(c, rel); n = len(c['global_index'])
    part = pd.read_parquet(rdir / 'partition.parquet').set_index('global_index').loc[c['global_index']]; split = part.split.to_numpy(); buffered = part.test_buffered.to_numpy(); blocks = part.block.to_numpy()
    sets = dict(train=np.flatnonzero(split == 'train'), val=np.flatnonzero(split == 'val'), test=np.flatnonzero((split == 'test') & ~buffered))
    ck = torch.load(rdir / 'full_model.pt', map_location=device, weights_only=False); vocab = TR.VocabMap(T['atom_ids_raw'][sets['train']], T['e_cell'][sets['train']]); assert np.array_equal(vocab.atoms, np.asarray(ck['vocab_atoms']))
    m = PlaceEncoder2(vocab.size - 1, mode=ck['mode'], d=cfg['d'], n_layers=cfg['layers'], n_heads=cfg['heads'], use_ranges=cfg['use_ranges'], range_centres=tuple(cfg['range_centres']), **(cfg.get('arch') or {})).to(device); m.load_state_dict(ck['state']); m.eval()
    enc = {k: encode_all(m, T, sets[k], vocab, device)['image'] for k in sets}; M.set_grid(8)
    return dict(global_index=c['global_index'], sets=sets, blocks=blocks, codes=enc, grid=int(np.asarray(c['grid']).ravel()[0]) if 'grid' in c else 8)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--root', required=True); ap.add_argument('--tokens8', required=True); ap.add_argument('--rows-file', required=True); ap.add_argument('--out', required=True); ap.add_argument('--arm', action='append', required=True); ap.add_argument('--native-store', default=None, help='native token shards (biel_crops*.npz) for the 33 x 33 patch-depth common targets'); ap.add_argument('--device', default='cpu'); ap.add_argument('--seed', type=int, default=20260930); a = ap.parse_args()
    device = torch.device(a.device); rows = np.loadtxt(a.rows_file, dtype=np.int64)
    # 8 x 8 targets for the identical rows
    c8 = D.load_cache(a.tokens8, set(int(g) for g in rows)); order = {int(g): i for i, g in enumerate(c8['global_index'])}
    T8 = dict(logd=c8['logd'].astype(np.float32), e_cell=c8['e_cell'], tier=c8['tier'])
    arms = {}
    for spec in a.arm:
        name, rest = spec.split('=', 1); run, tokens = rest.split(':', 1); arms[name] = arm_codes(run, tokens, a.root, a.rows_file, device, a.seed); print(f'arm {name}: grid {arms[name]["grid"]}, test {len(arms[name]["sets"]["test"])}', flush=True)
    # fine-scale common targets (directive 2026-10-01 item 4): the 33 x 33 patch log-depths of the same photographs from the native
    # store (cell_depth / cell_valid >= 0.5), as a second target set beside the 8 x 8 cells; coarse targets alone cannot show what fine patches add
    fine = None
    if a.native_store:
        import glob as _glob
        gi_order = {int(g): i for i, g in enumerate(rows)}; D33 = np.full((len(rows), 33 * 33), np.nan, np.float32); E33 = np.zeros((len(rows), 33 * 33), bool)
        for sp in sorted(_glob.glob(str(Path(a.native_store) / 'biel_crops*.npz'))):
            if sp.endswith('.tmp.npz'): continue
            with np.load(sp) as zf: g_ = zf['global_index']; dep = zf['cell_depth'].reshape(len(g_), -1); val = zf['cell_valid'].reshape(len(g_), -1); sup = zf['support33']
            for i, g in enumerate(g_):
                j = gi_order.get(int(g))
                if j is None: continue
                fin = np.isfinite(dep[i]) & (dep[i] > 0) & (val[i] >= 0.5); D33[j] = np.where(fin, np.log(np.where(fin, dep[i], 1.0)), np.nan); E33[j] = sup[i] >= 128
        fine = dict(logd=D33, e_cell=E33, tier=np.zeros_like(E33, dtype=np.int8)); print(f'fine targets: {int(np.isfinite(D33).any(1).sum())} rows with patch depth', flush=True)
    # shared test rows (all arms use the same seed and rows -> identical partitions; verified here) and per-arm probes
    names = list(arms); tests = {nm: set(int(g) for g in arms[nm]['global_index'][arms[nm]['sets']['test']]) for nm in names}
    te_g = set.intersection(*tests.values()); dropped = {nm: sorted(tests[nm] - te_g) for nm in names}   # a scorable test row can differ by a few rows between grids (an image with exterior cells at one grid and none at the other, 2026-10-01 09:30); the contrast uses the intersection and records the rest
    for nm in names:
        A = arms[nm]; keep = np.array([int(g) in te_g for g in A['global_index'][A['sets']['test']]]); A['sets']['test'] = A['sets']['test'][keep]; A['codes']['test'] = A['codes']['test'][keep]
    out = dict(rows=int(len(rows)), shared_test_rows=len(te_g), test_rows_dropped_per_arm={nm: dropped[nm] for nm in names}, arms={}, paired={})
    per_image = {}
    for nm, A in arms.items():
        tr8 = np.array([order[int(g)] for g in A['global_index'][A['sets']['train']]]); te8 = np.array([order[int(g)] for g in A['global_index'][A['sets']['test']]])
        means, _ = DP.cell_means(T8['logd'], T8['e_cell'], tr8); pred = DP.image_code_probe(A['codes']['train'], A['codes']['test'], T8, tr8, te8, means)
        sc = DP.score_depth_predictions(pred, T8, te8, means, seed=a.seed); blocks_te = A['blocks'][A['sets']['test']]
        r2 = BT.r2_from_sums(sc['sse_dev'], sc['sst_dev'], blocks_te, seed=a.seed); sf = BT.r2_from_sums(sc['sse_scalefree'], sc['sst_scalefree'], blocks_te, seed=a.seed)
        out['arms'][nm] = dict(grid=A['grid'], image_code_depth_deviation_r2_on_8x8_targets=r2, scalefree_r2=sf, ordering=float(np.nanmean(sc['ordering'])), mae_metric=float(np.nanmean(sc['mae_metric'])))
        per_image[nm] = dict(sse=sc['sse_dev'], sst=sc['sst_dev'], blocks=blocks_te, gi=A['global_index'][A['sets']['test']])
        if fine is not None:
            tr33 = np.array([gi_order[int(g)] for g in A['global_index'][A['sets']['train']]]); te33 = np.array([gi_order[int(g)] for g in A['global_index'][A['sets']['test']]])
            m33, _ = DP.cell_means(fine['logd'], fine['e_cell'], tr33); p33 = DP.image_code_probe(A['codes']['train'], A['codes']['test'], fine, tr33, te33, m33); s33 = DP.score_depth_predictions(p33, fine, te33, m33, seed=a.seed)
            out['arms'][nm]['image_code_depth_deviation_r2_on_33x33_targets'] = BT.r2_from_sums(s33['sse_dev'], s33['sst_dev'], blocks_te, seed=a.seed); out['arms'][nm]['ordering_33x33'] = float(np.nanmean(s33['ordering'])); per_image[nm]['sse33'] = s33['sse_dev']; per_image[nm]['sst33'] = s33['sst_dev']
    for ref, nm in [(names[i], names[j]) for i in range(len(names)) for j in range(i + 1, len(names))]:   # every ordered pair, later minus earlier (review 2026-10-02: direct C - B and D - C)
        o = np.argsort(per_image[nm]['gi']); r = np.argsort(per_image[ref]['gi']); assert np.array_equal(per_image[nm]['gi'][o], per_image[ref]['gi'][r])
        out['paired'][f'{nm}_minus_{ref}'] = BT.paired_r2_difference(per_image[nm]['sse'][o], per_image[nm]['sst'][o], per_image[ref]['sse'][r], per_image[ref]['sst'][r], per_image[ref]['blocks'][r], seed=a.seed)
        if 'sse33' in per_image[nm]: out['paired'][f'{nm}_minus_{ref}_33x33'] = BT.paired_r2_difference(per_image[nm]['sse33'][o], per_image[nm]['sst33'][o], per_image[ref]['sse33'][r], per_image[ref]['sst33'][r], per_image[ref]['blocks'][r], seed=a.seed)
    Path(a.out).write_text(json.dumps(out, indent=1, default=float)); print(json.dumps(out, default=float)[:1500])


if __name__ == '__main__': main()
