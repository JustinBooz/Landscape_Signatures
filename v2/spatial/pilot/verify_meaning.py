#!/usr/bin/env python
"""verify_meaning.py — is the geometry record spatially meaningful, or noise?

Two tests, both on the pilot tile only (instrument shakeout, no findings about Switzerland):

A. SPATIAL COHERENCE (viewpoint nugget / variogram). Record distance between scene pairs as a function of their
   geographic separation. If nearby viewpoints have similar records and distant ones do not, the record measures
   a place; if record distance is flat in separation, it measures noise. Reported against the within-scene floor
   (none available — scenes are unique coordinates) and against a shuffled-record null.

B. GEOMETRY vs IMAGE (the registered first empirical question, in miniature). For frames with a recovered heading,
   slice the north-anchored record to the frame's own view window and compare pairwise geometry distance with
   pairwise DINOv3-7B embedding distance:
     - Spearman rho over frame pairs,
     - PARTIAL Spearman controlling for geographic separation (nearby frames look alike whatever the geometry —
       this is the control that decides whether geometry adds anything beyond proximity),
     - a heading-shuffle null (records re-assigned to frames at random) and a rotation null (record rotated by a
       random azimuth, keeping everything else) — the second isolates whether the DIRECTION of the geometry matters.
"""
import json, math, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

OUT = Path(__file__).resolve().parent / 'out'
MMAP = '/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_7b/embeddings_normed.mmap'
NROW, NDIM = 16576564, 4096
NAZ, NEL, K = 72, 16, 8
ENC_LO, ENC_HI = -2.0, 18.0

def dec(u):
    return ENC_LO + u.astype(np.float32) / 65535 * (ENC_HI - ENC_LO)

def pdist_sub(X, idx_a, idx_b):
    d = X[idx_a] - X[idx_b]
    return np.sqrt((d * d).sum(1))

def main():
    rng = np.random.default_rng(0)
    C = np.load(OUT / 'record_compact.npz')
    sid = C['scene_id']; N = len(sid); x = C['x']; y = C['y']
    vis = dec(C['sketch_vis_K8_u16'][:, -1]).astype(np.float32)      # (N, NAZ, NEL, K) log2 m, 2024 cycle
    vis = np.where(np.isfinite(vis), vis, ENC_HI)
    sky = C['sky'][:, -1].astype(np.float32); cx = C['depth_complexity'][:, -1].astype(np.float32)
    F = np.concatenate([vis.reshape(N, -1), sky.reshape(N, -1), np.log1p(cx).reshape(N, -1)], 1)
    F = (F - F.mean(0)) / (F.std(0) + 1e-6)
    print(f'record feature {F.shape}', flush=True)

    # ---------------- A. spatial coherence
    npair = 400000
    a = rng.integers(0, N, npair); b = rng.integers(0, N, npair); m = a != b; a, b = a[m], b[m]
    sep = np.sqrt((x[a] - x[b]) ** 2 + (y[a] - y[b]) ** 2)
    dr = pdist_sub(F, a, b)
    perm = rng.permutation(N); dnull = pdist_sub(F[perm], a, b)   # identical pair set, records reshuffled in space
    edges = [0, 2, 5, 10, 25, 50, 100, 200, 400, 800, 1600]
    rows = []
    for i in range(len(edges) - 1):
        s = (sep >= edges[i]) & (sep < edges[i + 1])
        if s.sum() < 30: continue
        rows.append((edges[i], edges[i + 1], int(s.sum()), float(np.median(dr[s])), float(np.median(dnull[s]))))
    glob = float(np.median(dr))
    print('\n=== A. Record distance vs viewpoint separation (median; %d pairs)' % len(sep))
    print('  separation (m)      n      record distance   / global   shuffled null')
    for e0, e1, n, d_, dn in rows:
        print('  %5d-%-6d %8d   %12.2f   %7.2f   %10.2f' % (e0, e1, n, d_, d_ / glob, dn))
    rho_sep = spearmanr(sep, dr).statistic
    print('  Spearman(separation, record distance) = %+.3f   [null %+.3f]' % (rho_sep, spearmanr(sep, dnull).statistic))

    # ---------------- B. geometry vs image
    fr = pd.read_parquet(OUT / 'frames.parquet')
    fr = fr[fr.heading_deg.notna()].copy()
    sid2i = {int(s): i for i, s in enumerate(sid)}
    fr['ri'] = fr.scene_id.map(lambda s: sid2i.get(int(s), -1)); fr = fr[fr.ri >= 0]
    fov = fr.fov.fillna(90).clip(30, 180).to_numpy()
    print(f'\n{len(fr)} frames with heading and a record; fov median {np.median(fov):.0f}', flush=True)
    emb = np.memmap(MMAP, dtype=np.float16, mode='r', shape=(NROW, NDIM))
    gi = fr.global_index.to_numpy()
    E = np.asarray(emb[gi], dtype=np.float32)
    nrm = np.linalg.norm(E, axis=1); print('embedding norms: median %.3f, min %.3f' % (np.median(nrm), nrm.min()))
    E = E / np.maximum(nrm[:, None], 1e-6)

    def window_feature(rot=None, full=False):
        """record sliced to each frame's own view window (north-anchored bins rotated into the frame's heading).
        rot: scalar (same rotation for every frame) or an array (independent per frame). full=True ignores heading
        and uses all 72 azimuth bins — the control that asks whether VIEW DIRECTION matters at all."""
        head = fr.heading_deg.to_numpy().astype(float)
        if rot is not None:
            head = (head + np.asarray(rot)) % 360
        nb = NAZ if full else 18                       # 90 deg of azimuth at 5 deg bins, centred on the heading
        out = np.zeros((len(fr), nb * NEL * (K + 2)), np.float32)
        ri = fr.ri.to_numpy()
        for j in range(len(fr)):
            r = ri[j]
            sel = np.arange(NAZ) if full else (int(round((head[j] - 45) / 5)) + np.arange(nb)) % NAZ
            v = vis[r][sel]; s_ = sky[r][sel][..., None]; c_ = np.log1p(cx[r][sel])[..., None]
            out[j] = np.concatenate([v, s_, c_], -1).reshape(-1)
        return (out - out.mean(0)) / (out.std(0) + 1e-6)

    npair = 300000
    a = rng.integers(0, len(fr), npair); b = rng.integers(0, len(fr), npair); m = a != b; a, b = a[m], b[m]
    xg = fr.lv95_easting.to_numpy(); yg = fr.lv95_northing.to_numpy()
    sep = np.sqrt((xg[a] - xg[b]) ** 2 + (yg[a] - yg[b]) ** 2)
    de = 1.0 - (E[a] * E[b]).sum(1)

    def partial(u, v, w):
        from scipy.stats import rankdata
        ru, rv, rw = (rankdata(t) for t in (u, v, w))
        ru = ru - ru.mean(); rv = rv - rv.mean(); rw = rw - rw.mean()
        ru = ru - rw * (ru @ rw) / (rw @ rw); rv = rv - rw * (rv @ rw) / (rw @ rw)
        return float(ru @ rv / math.sqrt((ru @ ru) * (rv @ rv)))

    def score(G, tag):
        d = pdist_sub(G, a, b)
        r1 = float(spearmanr(d, de).statistic); r2 = partial(d, de, sep)
        print('  %-52s rho %+.3f   partial(|separation) %+.3f' % (tag, r1, r2)); return r1, r2

    print('\n=== B. Geometry record vs DINOv3-7B image embedding (%d frame pairs, %d frames)' % (len(a), len(fr)))
    print('  %-52s rho %+.3f   partial(|separation) %+.3f' % ('geographic separation alone (the thing to beat)',
          float(spearmanr(sep, de).statistic), 0.0))
    res_b = {}
    res_b['window_true'] = score(window_feature(), 'geometry in the frame\'s OWN 90 deg view window')
    res_b['full360'] = score(window_feature(full=True), 'geometry, FULL 360 deg (view direction ignored)')
    res_b['rot180'] = score(window_feature(rot=180), 'window rotated +180 deg for EVERY frame (place kept)')
    res_b['rot90'] = score(window_feature(rot=90), 'window rotated +90 deg for every frame')
    rnd = [rng.uniform(0, 360, len(fr)) for _ in range(3)]
    rr = [score(window_feature(rot=r), 'window rotated INDEPENDENTLY per frame (null)') for r in rnd]
    res_b['rot_random'] = (float(np.mean([v[0] for v in rr])), float(np.mean([v[1] for v in rr])))
    perm = rng.permutation(len(fr))
    res_b['shuffle'] = score(window_feature()[perm], 'records reshuffled between frames (null)')
    far = sep > 100
    dW = pdist_sub(window_feature(), a, b)
    print('  pairs > 100 m apart (%d): window %+.3f | separation %+.3f | partial %+.3f' % (
        far.sum(), spearmanr(dW[far], de[far]).statistic, spearmanr(sep[far], de[far]).statistic, partial(dW[far], de[far], sep[far])))
    print('\n  Reading: the window must beat BOTH the separation-only baseline and the per-frame random-rotation null;')
    print('  a fixed global rotation is NOT a null (it keeps every frame\'s place, only re-labels direction).')

    json.dump({'coherence': rows, 'coherence_global_median': glob, 'rho_sep_record': float(rho_sep),
               'n_frames': int(len(fr)), 'rho_sep_emb': float(spearmanr(sep, de).statistic),
               'geometry_vs_image': {k: list(v) for k, v in res_b.items()}},
              open(OUT / 'verify_meaning.json', 'w'), indent=1)
    print('\nwrote', OUT / 'verify_meaning.json')

if __name__ == '__main__':
    main()
