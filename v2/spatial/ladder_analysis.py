#!/usr/bin/env python
"""ladder_analysis.py — per-level instruments for the radius ladder (spec F, 2026-09-03).

Per level file (embed/<enc>_c<cycle>_L<k>_r<R>*.npz): variance structure, coherence with viewpoint separation, place-level
partial relation to the image embeddings (shuffle null), cross-level kNN@10 / CKA, and SATURATION: the level's
scene-to-scene variance relative to the finest level and the median embedding distance in separation bins — where a
level's distances go flat across all separations inside the tile, the ladder has reached a regional constant.
Shared (grid-node) levels are expanded to scenes through node_of_scene before every measure.
"""
import glob, json, math, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, str(Path(__file__).resolve().parent))
from spike_analysis import stdz, pca_stats, knn_overlap, cka, partial_spearman, MMAP, NROW, NDIM

ROOT = Path(__file__).resolve().parent; EMB = ROOT / 'embed'; PILOT = ROOT / 'pilot' / 'out'

def load_level(f):
    z = np.load(f); m = json.loads(str(z['meta'])); up = z['upcast']
    if m['shared']:
        sid = z['scene_id']; X = up[z['node_of_scene']]; nodes = len(up)
    else:
        sid = z['scene_id']; X = up; nodes = None
    return dict(name=Path(f).stem, sid=sid, X=X.astype(np.float32), meta=m, n_nodes=nodes)

def main():
    pat = sys.argv[1] if len(sys.argv) > 1 else 'utonia_c2024_L*'
    files = sorted(glob.glob(str(EMB / f'{pat}.npz')), key=lambda f: json.loads(str(np.load(f)['meta']))['level'])
    if not files: print('no ladder files'); return
    sc = pd.read_parquet(PILOT / 'scenes.parquet').set_index('scene_id'); fr = pd.read_parquet(PILOT / 'frames.parquet')
    emb = np.memmap(MMAP, dtype=np.float16, mode='r', shape=(NROW, NDIM)); rng = np.random.default_rng(0)
    L = [load_level(f) for f in files]
    common = L[0]['sid']
    for l in L[1:]: common = np.intersect1d(common, l['sid'])
    for l in L:
        idx = {s: i for i, s in enumerate(l['sid'])}; l['X'] = l['X'][[idx[s] for s in common]]; l['sid'] = common
    xy = sc.loc[common, ['x', 'y']].to_numpy(); n = len(common)
    a = rng.integers(0, n, 200000); b = rng.integers(0, n, 200000); k = a != b; a, b = a[k], b[k]
    sep = np.hypot(*(xy[a] - xy[b]).T)
    s2i = {int(s): i for i, s in enumerate(common)}
    ff = fr[fr.scene_id.map(lambda s: int(s) in s2i)].copy(); ff['ri'] = ff.scene_id.map(lambda s: s2i[int(s)])
    E = np.asarray(emb[ff.global_index.to_numpy()], dtype=np.float32); E /= np.linalg.norm(E, axis=1, keepdims=True)
    fx = ff.lv95_easting.to_numpy(); fy = ff.lv95_northing.to_numpy(); ri = ff.ri.to_numpy()
    na = rng.integers(0, len(ff), 200000); nb = rng.integers(0, len(ff), 200000); k2 = ri[na] != ri[nb]; na, nb = na[k2], nb[k2]
    fsep = np.hypot(fx[na] - fx[nb], fy[na] - fy[nb]); de = 1 - (E[na] * E[nb]).sum(1)
    var0 = None; lines = []; H = lines.append
    H(f'# Radius ladder — {pat} ({n} common scenes)\n')
    H('| level | R m | voxel m | source | targets | enc s | var / var(L0) | PC1 | PCs@90% | coherence ρ(sep) [null] | image partial ρ [null] | d(0–50 m) | d(50–200) | d(200–1000) |')
    H('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    perm = rng.permutation(n)
    for l in L:
        Xr = l['X']; var = float(Xr.var(0).sum()); var0 = var0 or var
        X = stdz(Xr); d = np.linalg.norm(X[a] - X[b], axis=1); dn = np.linalg.norm(X[perm][a] - X[perm][b], axis=1)
        rho, rho0 = spearmanr(sep, d).statistic, spearmanr(sep, dn).statistic
        dg = np.linalg.norm(X[ri[na]] - X[ri[nb]], axis=1); dgn = np.linalg.norm(X[perm][ri[na]] - X[perm][ri[nb]], axis=1)
        p_img, p_null = partial_spearman(dg, de, fsep), partial_spearman(dgn, de, fsep)
        # raw-scale distances (not standardized) relative to the finest level's global median — the saturation readout
        draw = np.linalg.norm(Xr[a] - Xr[b], axis=1); ref = L[0]['_dref'] if '_dref' in L[0] else None
        if ref is None: L[0]['_dref'] = ref = float(np.median(np.linalg.norm(L[0]['X'][a] - L[0]['X'][b], axis=1)))
        bins = [(0, 50), (50, 200), (200, 1000)]; dsum = [float(np.median(draw[(sep >= lo) & (sep < hi)]) / ref) for lo, hi in bins]
        ps = pca_stats(X); m = l['meta']
        H(f"| L{m['level']} | {int(m['R'])} | {m['voxel_median']:.2f} | {m['source']} | {m['n_targets']}{' nodes' if m['shared'] else ''} | {m['enc_s_median']:.2f} | {var/var0:.3f} | {ps['pc1']:.2f} | {ps['n90']} | {rho:+.3f} [{rho0:+.3f}] | {p_img:+.3f} [{p_null:+.3f}] | {dsum[0]:.2f} | {dsum[1]:.2f} | {dsum[2]:.2f} |")
    H('\n## Cross-level agreement (kNN@10 / CKA), adjacent levels and against L1 (R=100)\n')
    H('| A | B | kNN@10 | CKA |'); H('|---|---|---|---|')
    for i in range(len(L) - 1):
        H(f"| L{L[i]['meta']['level']} | L{L[i+1]['meta']['level']} | {knn_overlap(stdz(L[i]['X']), stdz(L[i+1]['X'])):.3f} | {cka(stdz(L[i]['X']), stdz(L[i+1]['X'])):.3f} |")
    ref = next((l for l in L if l['meta']['level'] == 1), L[0])
    for l in L:
        if l is ref: continue
        H(f"| L{ref['meta']['level']} | L{l['meta']['level']} | {knn_overlap(stdz(ref['X']), stdz(l['X'])):.3f} | {cka(stdz(ref['X']), stdz(l['X'])):.3f} |")
    H('\nReading rule: a level whose d(0–50)≈d(50–200)≈d(200–1000) and var/var(L0) → 0 has saturated into a regional constant inside this tile; '
      'the last level before that is the measured reach of "place" at this site. Nothing here is a finding about Switzerland.')
    out = ROOT / f'LADDER_NOTES_{pat.replace("*", "").strip("_")}.md'; out.write_text('\n'.join(lines) + '\n'); print('\n'.join(lines)); print('wrote', out)

if __name__ == '__main__':
    main()
