#!/usr/bin/env python
"""Numbers behind the repair known-answer tests (CPU, synthetic; no Biel row read), for the closure table:
F2 duplicated / unequal / dispersed views under subsampling (and the reviewed estimator on the same construction), F3 interval coverage
(node-iid vs spatial block bootstrap) on dependent synthetic nodes. Writes v2_data/biel_field_multiscale_20261018_r2/certify/known_answer_evidence.json."""
import sys, json, numpy as np, torch
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane'); sys.path.insert(0, '/home/jubooz/landscape_signatures/scripts/biel_field_ms_r2')
torch.set_num_threads(4)
import test_biel_field_ms_r2 as TT
from biel_field_ms_r2 import reference as RF, scores as SC, blocks as BL, common as C
out = {}
(t1, i1, q1), (t4, i4, q4) = TT._dup_table(1024, 1), TT._dup_table(1024, 4)
s1 = np.array([float(RF.score_reference(t1, i1, q1, ('k', 1024), cap=32, seed=s, spaces=('bands',))['es_bands'][0]) for s in range(200)])
s4 = np.array([float(RF.score_reference(t4, i4, q4, ('k', 1024), cap=32, seed=s, spaces=('bands',))['es_bands'][0]) for s in range(200)])
# the reviewed (view-level) correction on the same draws, for comparison: pair / (1 - sum w^2) over views
def reviewed(t, idx, q, seed):
    g = np.random.default_rng(seed); sets, _ = RF.neighbour_captures(idx, t.coords[q], ('k', 1024), t.capture[q]); a = np.sort(g.choice(sets[0], 32, replace=False)); rr, w = idx.capture_rows(a); w = w / w.sum()
    X = torch.from_numpy(t.bands(rr)); W = torch.from_numpy(w.astype(np.float32)); y = torch.from_numpy(t.bands(q)); D = torch.cdist(X, X); pv = (W[:, None] * W[None] * D).sum(); pu = pv / (1 - (W ** 2).sum())
    return float((torch.cdist(y, X)[0] * W).sum() - 0.5 * pu)
r1 = np.array([reviewed(t1, i1, q1, s) for s in range(200)]); r4 = np.array([reviewed(t4, i4, q4, s) for s in range(200)])
out['F2_duplicated_views'] = dict(full_law_score=1.0, repaired=dict(one_view_mean=float(s1.mean()), four_views_mean=float(s4.mean()), max_abs_difference_same_draws=float(np.abs(s4 - s1).max())),
                                  reviewed_estimator=dict(one_view_mean=float(r1.mean()), four_views_mean=float(r4.mean()), mean_shift=float(r4.mean() - r1.mean())), draws=200, captures=1024, cap=32)
for disp in (0.0, 1.5):
    t, idx, q = TT._dup_table(400, 0, dispersed=disp, seed=3, unequal=True); full = float(RF.score_reference(t, idx, q, ('k', 400), cap=400, spaces=('bands',))['es_bands'][0])
    sub = np.array([float(RF.score_reference(t, idx, q, ('k', 400), cap=24, seed=s, spaces=('bands',))['es_bands'][0]) for s in range(300)])
    out[f'F2_unequal_views_dispersion_{disp}'] = dict(full_law_score=full, subsampled_mean=float(sub.mean()), subsampled_sd=float(sub.std()), draws=300, cap=24, captures=400)
from scipy.ndimage import gaussian_filter
fp = dict(e_min=0.0, n_min=0.0, width_m=15000.0); g = np.random.default_rng(50); xs = np.arange(125.0, 15000.0, 250.0); XX, YY = np.meshgrid(xs, xs, indexing='ij'); xy = np.stack([XX.ravel(), YY.ravel()], 1)
for sigma in (1.5, 4.0):
    ci = cb = wh = 0; n = 120
    for i in range(n):
        f = gaussian_filter(g.normal(size=XX.shape), sigma=sigma, mode='wrap'); v = (f / f.std()).ravel(); lo, hi = BL.iid_bootstrap_mean(v, B=200, seed=i); ci += lo <= 0 <= hi
        r = BL.block_bootstrap_mean(v, xy, 100.0, fp, B=200, seed=i)
        if r['interval'] is None: wh += 1
        else: cb += r['interval'][0] <= 0 <= r['interval'][1]
    out[f'F3_coverage_sigma_{sigma}_cells'] = dict(field='Gaussian-smoothed noise on a 250 m lattice, smoothing sigma in lattice cells', realisations=n, nominal=0.95, node_iid_coverage=ci / n, block_bootstrap_given=n - wh, block_bootstrap_coverage_when_given=(cb / (n - wh)) if n > wh else None, withheld=wh)
out['written'] = C.now(); C.save_json('/home/jubooz/landscape_signatures/v2_data/biel_field_multiscale_20261018_r2/certify/known_answer_evidence.json', out); print(json.dumps(out, indent=1))
