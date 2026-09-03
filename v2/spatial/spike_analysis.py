#!/usr/bin/env python
"""spike_analysis.py — stage-0 measurands for the frozen-encoder spatial leg (design §2A), on the pilot tile.

Reads every embed/<encoder>_c<cycle>_r<R>_s<scale>.npz and reports, per file and across files:
  1. structure of the frozen embedding: PCA spectrum (PCs for 90 %), participation ratio, kNN self-consistency;
  2. spatial coherence: embedding distance vs viewpoint separation (nugget curve + Spearman + shuffle null);
  3. place-level relation to the image leg: full-scene embedding distance vs DINOv3-7B distance of frames at those
     scenes, partial Spearman given geographic separation, shuffle null — no heading, no view window;
  4. cross-encoder / cross-scale / cross-cycle agreement: kNN-overlap@10 and linear CKA between embeddings of
     the same scenes; 2018 vs 2024 = survey stability of a place descriptor;
  5. cost: encoder seconds/scene, voxels/scene, GPU memory → national GPU-hours.
Everything is a measurement on one tile; nothing is a finding about Switzerland.
"""
import glob, json, math, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata

ROOT = Path(__file__).resolve().parent; EMB = ROOT / 'embed'; PILOT = ROOT / 'pilot' / 'out'
MMAP = '/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_7b/embeddings_normed.mmap'; NROW, NDIM = 16576564, 4096

def load(f):
    z = np.load(f); m = json.loads(str(z['meta']))
    lv = [z[f'level{l}'] for l in range(len(m['level_dims']))]
    return dict(sid=z['scene_id'], n_in=z['n_in'], n_vox=z['n_vox'], upcast=z['upcast'], levels=lv, meta=m, name=Path(f).stem)

def stdz(X): X = X - X.mean(0); return X / (X.std(0) + 1e-6)
def pca_stats(X):
    Xc = X - X.mean(0); s = np.linalg.svd(Xc, compute_uv=False); ev = s ** 2 / (s ** 2).sum()
    return dict(pc1=float(ev[0]), pc3=float(ev[:3].sum()), n90=int((np.cumsum(ev) < 0.9).sum() + 1), pr=float((ev.sum() ** 2) / (ev ** 2).sum()))
def knn(X, k=10):
    from sklearn.neighbors import NearestNeighbors
    return NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X, return_distance=False)[:, 1:]
def knn_overlap(A, B, k=10):
    a, b = knn(A, k), knn(B, k); return float(np.mean([len(set(a[i]) & set(b[i])) / k for i in range(len(a))]))
def cka(A, B):
    A = A - A.mean(0); B = B - B.mean(0); hsic = np.linalg.norm(A.T @ B, 'fro') ** 2
    return float(hsic / (np.linalg.norm(A.T @ A, 'fro') * np.linalg.norm(B.T @ B, 'fro')))
def partial_spearman(u, v, w):
    ru, rv, rw = (rankdata(t) for t in (u, v, w)); ru -= ru.mean(); rv -= rv.mean(); rw -= rw.mean()
    ru = ru - rw * (ru @ rw) / (rw @ rw); rv = rv - rw * (rv @ rw) / (rw @ rw)
    return float(ru @ rv / math.sqrt((ru @ ru) * (rv @ rv)))

def main():
    files = [f for f in sorted(glob.glob(str(EMB / '*.npz'))) if not any(t in f for t in ('_amptest', '_5090test', '_w'))]
    files = [f for f in files if len(np.load(f)['scene_id']) >= 100]
    if not files: print('no embeddings yet'); return
    sc = pd.read_parquet(PILOT / 'scenes.parquet').set_index('scene_id')
    fr = pd.read_parquet(PILOT / 'frames.parquet')
    emb = np.memmap(MMAP, dtype=np.float16, mode='r', shape=(NROW, NDIM))
    rng = np.random.default_rng(0)
    runs = {}; lines = []; H = lines.append
    H('# Spatial-leg spike — frozen 3-D encoders on the Montreux tile\n')
    H('| run | scenes | voxel m | vox/scene | enc s/scene | GPU GB | dim | PC1 | PCs@90% | PR | coherence ρ(sep) [null] | image partial ρ [null] |')
    H('|---|---|---|---|---|---|---|---|---|---|---|---|')
    for f in files:
        r = load(f); m = r['meta']; X = stdz(r['upcast']); runs[r['name']] = r
        xy = sc.loc[r['sid'], ['x', 'y']].to_numpy()
        # coherence
        n = len(X); a = rng.integers(0, n, 200000); b = rng.integers(0, n, 200000); k = a != b; a, b = a[k], b[k]
        sep = np.hypot(*(xy[a] - xy[b]).T); d = np.linalg.norm(X[a] - X[b], axis=1)
        perm = rng.permutation(n); dn = np.linalg.norm(X[perm][a] - X[perm][b], axis=1)
        rho_sep = spearmanr(sep, d).statistic; rho_null = spearmanr(sep, dn).statistic
        # image leg, place level: frames whose scene has an embedding
        s2i = {int(s): i for i, s in enumerate(r['sid'])}
        ff = fr[fr.scene_id.map(lambda s: int(s) in s2i)].copy(); ff['ri'] = ff.scene_id.map(lambda s: s2i[int(s)])
        E = np.asarray(emb[ff.global_index.to_numpy()], dtype=np.float32); E /= np.linalg.norm(E, axis=1, keepdims=True)
        fx = ff.lv95_easting.to_numpy(); fy = ff.lv95_northing.to_numpy(); ri = ff.ri.to_numpy()
        na = rng.integers(0, len(ff), 200000); nb = rng.integers(0, len(ff), 200000); k2 = ri[na] != ri[nb]; na, nb = na[k2], nb[k2]
        fsep = np.hypot(fx[na] - fx[nb], fy[na] - fy[nb]); de = 1 - (E[na] * E[nb]).sum(1); dg = np.linalg.norm(X[ri[na]] - X[ri[nb]], axis=1)
        p_img = partial_spearman(dg, de, fsep); dgn = np.linalg.norm(X[perm][ri[na]] - X[perm][ri[nb]], axis=1); p_null = partial_spearman(dgn, de, fsep)
        ps = pca_stats(X)
        H(f"| {r['name']} | {n} | {m['voxel_m']:.3f} | {int(np.median(r['n_vox']))} | {m['enc_s_median']:.2f} | {m['max_mem_gb']:.1f} | {X.shape[1]} | {ps['pc1']:.2f} | {ps['n90']} | {ps['pr']:.0f} | {rho_sep:+.3f} [{rho_null:+.3f}] | {p_img:+.3f} [{p_null:+.3f}] |")
        r['stats'] = dict(rho_sep=rho_sep, p_img=p_img, ps=ps)
    # agreement between runs sharing scenes
    names = list(runs); H('\n## Agreement between runs (same scenes): kNN-overlap@10 / linear CKA on the upcast embedding\n')
    H('| A | B | common | kNN@10 | CKA |'); H('|---|---|---|---|---|')
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            A, B = runs[names[i]], runs[names[j]]; common = np.intersect1d(A['sid'], B['sid'])
            if len(common) < 100: continue
            ia = {s: k for k, s in enumerate(A['sid'])}; ib = {s: k for k, s in enumerate(B['sid'])}
            XA = stdz(A['upcast'][[ia[s] for s in common]]); XB = stdz(B['upcast'][[ib[s] for s in common]])
            H(f"| {names[i]} | {names[j]} | {len(common)} | {knn_overlap(XA, XB):.3f} | {cka(XA, XB):.3f} |")
    # pooling comparison within a run: level means vs upcast
    H('\n## Pooling: per-level mean vs upcast (kNN@10 agreement with upcast; PCs@90%)\n')
    for nm, r in runs.items():
        parts = [f"L{l}(d{r['levels'][l].shape[1]}) {knn_overlap(stdz(r['levels'][l]), stdz(r['upcast'])):.2f}/{pca_stats(stdz(r['levels'][l]))['n90']}" for l in range(len(r['levels']))]
        H(f"- {nm}: " + ' · '.join(parts))
    # cost
    H('\n## Cost\n')
    for nm, r in runs.items():
        m = r['meta']; H(f"- {nm}: {m['enc_s_median']:.2f} s/scene (p90 {m['enc_s_p90']:.2f}), {m['max_mem_gb']:.1f} GB → 7,571,599 scenes ≈ {7571599*m['enc_s_median']/3600:,.0f} GPU-hours on this GPU")
    (ROOT / 'SPIKE_NOTES.md').write_text('\n'.join(lines) + '\n'); print('\n'.join(lines))

if __name__ == '__main__':
    main()
