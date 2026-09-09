#!/usr/bin/env python
"""field_analysis.py — measurements on the spatial FIELD (windows) before it is registered (2026-09-03).

1. Window-vs-disc: scene reads at r = 100 m from the windows vs the disc-encoded embeddings of the same scenes
   (embed/utonia_c2024_r100_s0.05.npz): per-scene cosine, kNN@10 overlap, CKA; and the same as a function of the scene's
   offset from its window centre (edge effect) and of the clipped fraction.
2. The reads through the spike's instruments: variance structure, coherence with separation, place-level image relation
   with shuffle null — for each pooling radius.
3. Field smoothness: cell-to-cell feature distance vs cell distance (the field's own coherence), and how many cells per km².
4. Class pools: are the four element-family embeddings distinct (between-group vs within-group distance), and does the
   vegetation pool relate to the vegetation return share (sanity).
Measurements only; nothing is a finding about Switzerland.
"""
import glob, json, math, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, str(Path(__file__).resolve().parent))
from spike_analysis import stdz, pca_stats, knn_overlap, cka, partial_spearman, MMAP, NROW, NDIM

ROOT = Path(__file__).resolve().parent; FIELD = ROOT / 'field'; EMB = ROOT / 'embed'; PILOT = ROOT / 'pilot' / 'out'

def main():
    pat = sys.argv[1] if len(sys.argv) > 1 else 'utonia_c2024_W1_r100*'
    files = sorted(glob.glob(str(FIELD / f'{pat}.npz')))
    if not files: print('no field files'); return
    z = np.load(files[0]); m = json.loads(str(z['meta'])); tile = m['tile']; sfx = '' if tile == '2559-1142' else '_' + tile
    sc = pd.read_parquet(PILOT / f'scenes{sfx}.parquet').set_index('scene_id'); fr = pd.read_parquet(PILOT / f'frames{sfx}.parquet')
    lines = []; H = lines.append; H(f"# Field analysis — {Path(files[0]).stem}\n")
    H(f"windows {m['n_windows']}, cells {m['n_cells']}, scene reads {m['n_scene_reads']}, class reads {m['n_class_reads']}, voxel {m['voxel']:.2f} m, enc {m['enc_s_median']:.2f} s/window, {m['max_mem_gb']:.1f} GB\n")
    sid = z['scene_id'] if 'scene_id' in z else None
    reads = pd.DataFrame(dict(scene_id=z['scene_scene_id'], r=z['scene_r'], offset=z['scene_offset'], clipped=z['scene_clipped'], n=z['scene_n']))
    F = z['scene_feat'].astype(np.float32)
    rng = np.random.default_rng(0)
    emb = np.memmap(MMAP, dtype=np.float16, mode='r', shape=(NROW, NDIM))
    # ---- 1. window vs disc at r = 100
    disc = EMB / 'utonia_c2024_r100_s0.05.npz'
    if disc.exists() and tile == '2559-1142':
        d = np.load(disc); di = {int(s): i for i, s in enumerate(d['scene_id'])}
        sel = reads.index[(reads.r == 100.0) & reads.scene_id.map(lambda s: int(s) in di)].to_numpy()
        A = F[sel]; B = d['upcast'][[di[int(s)] for s in reads.scene_id.iloc[sel]]].astype(np.float32)
        cos = (A * B).sum(1) / np.linalg.norm(A, axis=1) / np.linalg.norm(B, axis=1)
        H('## 1. Window-pooled (r = 100 m) vs disc-encoded (R = 100 m), same scenes\n')
        H(f"- n = {len(sel)}; cosine median {np.median(cos):.4f} (p10 {np.percentile(cos,10):.4f}); kNN@10 overlap {knn_overlap(stdz(A), stdz(B)):.3f}; CKA {cka(stdz(A), stdz(B)):.3f}")
        off = reads.offset.iloc[sel].to_numpy(); clp = reads.clipped.iloc[sel].to_numpy()
        for lo, hi in ((0, 25), (25, 50), (50, 75)):
            k = (off >= lo) & (off < hi)
            if k.sum() > 20: H(f"- offset {lo}–{hi} m from window centre: n {k.sum()}, cosine median {np.median(cos[k]):.4f}, clipped median {np.median(clp[k]):.2f}")
        H('')
    # ---- 2. instruments per pooling radius
    H('## 2. Scene reads through the spike instruments\n')
    H('| r | scenes | PC1 | PCs@90% | coherence ρ(sep) [null] | image partial ρ [null] |'); H('|---|---|---|---|---|---|')
    for r in sorted(reads.r.unique()):
        sel = reads.index[reads.r == r].to_numpy(); X = stdz(F[sel]); ids = reads.scene_id.iloc[sel].to_numpy(); xy = sc.loc[ids, ['x', 'y']].to_numpy(); n = len(X)
        a = rng.integers(0, n, 150000); b = rng.integers(0, n, 150000); k = a != b; a, b = a[k], b[k]
        sep = np.hypot(*(xy[a] - xy[b]).T); dd = np.linalg.norm(X[a] - X[b], axis=1); perm = rng.permutation(n); dn = np.linalg.norm(X[perm][a] - X[perm][b], axis=1)
        s2i = {int(s): i for i, s in enumerate(ids)}; ff = fr[fr.scene_id.map(lambda s: int(s) in s2i)].copy(); ff['ri'] = ff.scene_id.map(lambda s: s2i[int(s)])
        E = np.asarray(emb[ff.global_index.to_numpy()], dtype=np.float32); E /= np.linalg.norm(E, axis=1, keepdims=True)
        fx, fy, ri = ff.lv95_easting.to_numpy(), ff.lv95_northing.to_numpy(), ff.ri.to_numpy()
        na = rng.integers(0, len(ff), 150000); nb = rng.integers(0, len(ff), 150000); k2 = ri[na] != ri[nb]; na, nb = na[k2], nb[k2]
        fsep = np.hypot(fx[na] - fx[nb], fy[na] - fy[nb]); de = 1 - (E[na] * E[nb]).sum(1)
        dg = np.linalg.norm(X[ri[na]] - X[ri[nb]], axis=1); dgn = np.linalg.norm(X[perm][ri[na]] - X[perm][ri[nb]], axis=1)
        ps = pca_stats(X)
        H(f"| {r:g} | {n} | {ps['pc1']:.2f} | {ps['n90']} | {spearmanr(sep, dd).statistic:+.3f} [{spearmanr(sep, dn).statistic:+.3f}] | {partial_spearman(dg, de, fsep):+.3f} [{partial_spearman(dgn, de, fsep):+.3f}] |")
    # ---- 3. field smoothness
    C = z['cell_feat'].astype(np.float32); cx, cy = z['cell_x'], z['cell_y']; Cs = stdz(C); n = len(C)
    a = rng.integers(0, n, 100000); b = rng.integers(0, n, 100000); k = a != b; a, b = a[k], b[k]
    sep = np.hypot(cx[a] - cx[b], cy[a] - cy[b]); dd = np.linalg.norm(Cs[a] - Cs[b], axis=1); gmed = np.median(dd)
    H('\n## 3. Field (cells)\n')
    H(f"- {n} cells ({n / ((cx.max()-cx.min()) * (cy.max()-cy.min()) / 1e6):.0f} per km² of bbox); cell distance vs separation ρ = {spearmanr(sep, dd).statistic:+.3f}; "
      + ' · '.join(f"d({lo}–{hi} m)/global {np.median(dd[(sep>=lo)&(sep<hi)])/gmed:.2f}" for lo, hi in ((0, 30), (30, 60), (60, 120), (120, 250), (250, 600)) if ((sep>=lo)&(sep<hi)).sum() > 50))
    # ---- 4. class pools
    if 'class_feat' in z:
        G = z['class_feat'].astype(np.float32); grp = z['class_group']; Gs = stdz(G)
        H('\n## 4. Class pools (element-family form embeddings, r = %g m)\n' % m['class_radius'])
        H('| group | n | within-group median dist | to other groups median dist |'); H('|---|---|---|---|')
        for g in np.unique(grp):
            I = np.flatnonzero(grp == g); O = np.flatnonzero(grp != g)
            kk = min(20000, len(I), len(O)); a = rng.choice(I, kk); b = rng.choice(I, kk); c = rng.choice(O, kk)
            H(f"| {g} | {len(I)} | {np.median(np.linalg.norm(Gs[a]-Gs[b],axis=1)):.2f} | {np.median(np.linalg.norm(Gs[a]-Gs[c],axis=1)):.2f} |")
    out = ROOT / f'FIELD_NOTES_{Path(files[0]).stem}.md'; out.write_text('\n'.join(lines) + '\n'); print('\n'.join(lines)); print('wrote', out)

if __name__ == '__main__':
    main()
