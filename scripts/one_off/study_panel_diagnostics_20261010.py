#!/usr/bin/env python3
"""Site-level diagnostics for the proposed study panel (user 2026-10-10: objective "Both" = optimize the pairwise design, report
site-level coverage and D-efficiency as diagnostics). Read-only on the proposal; nothing is re-selected here.

Coverage: mean, over a national reference sample of supported captures (all sources, 1,024 m window inside Switzerland; seeded), of the distance to the nearest panel
image on the leading 512 scene axes (the screening space; 96.4 % of scene variance). Lower is better.
Site-level information, rows = the 15 locations (pair places use their before/after mean profile and place geography/metadata):
  environment  X = [1, ten 1,024 m fields as national percentiles]  (missing field -> national median percentile 0.5)
  geography    X = [1, 8 geographic coordinates]
  model        X = [1, leading 8 scene axes]
  log det(X'X / 15) for the proposal, against RANDOM feasible panels drawn as in the selector (same eligibility and separation).
Pairwise criterion of the random panels is in proposal.json. Output: diagnostics.json beside the proposal.
"""
import json, os, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import study_panel_selector_20261010 as S

REF_N = 200000; RANDOM = 300


def main():
    t0 = time.time(); rng = np.random.default_rng(S.SEED + 1)
    prop = json.loads((S.OUT / 'proposal.json').read_text())
    nat = S.load_national(); t = nat['t']; ids = np.asarray(t['capture_id']); order = np.argsort(ids)
    def row(cid): return order[np.searchsorted(ids[order], cid)]
    basis = dict(np.load(S.NAT / 'geo_basis.npz')); inst = S.instrument()
    fin = json.loads((S.REL / 'production/final.json').read_text())
    with np.load(fin['models'][fin['primary']]['axes']['axes']) as a: V = a['scene_V']
    T = S.temporal_bundles(nat, inst, basis, V[2048:, :].T); tp = {r['pair_id']: r for r in T}
    s16 = t['s512']; envz = nat['envz']; geo = np.asarray(t['geo8'])

    def site_rows(single_rows, pair_recs):
        s = [np.asarray(s16[r], np.float64) for r in single_rows] + [0.5 * (p['score_before'][:512] + p['score_after'][:512]) for p in pair_recs]
        e = [envz[r] for r in single_rows] + [p['envz'] for p in pair_recs]
        g = [geo[r] for r in single_rows] + [p['geo'] for p in pair_recs]
        img = [np.asarray(s16[r], np.float64) for r in single_rows] + [p[k][:512] for p in pair_recs for k in ('score_before', 'score_after')]
        return np.array(s), np.nan_to_num(np.array(e, np.float64), nan=0.5), np.array(g, np.float64), np.array(img)

    def info(X):
        X = np.c_[np.ones(len(X)), X]; s, v = np.linalg.slogdet(X.T @ X / len(X)); return float(v) if s > 0 else -np.inf

    ref = rng.choice(np.flatnonzero(nat['border'] >= 1024.0), REF_N, replace=False); ref.sort(); R = np.asarray(s16[ref], np.float32)   # Swiss windows only

    from scipy.spatial.distance import cdist
    def coverage(img):
        return float(np.mean(np.concatenate([cdist(R[a:a + 20000], img.astype(np.float32)).min(1) for a in range(0, len(R), 20000)])))

    def stats(single_rows, pair_recs):
        s, e, g, img = site_rows(single_rows, pair_recs)
        return dict(coverage=coverage(img), info_environment=info(e), info_geography=info(g), info_model=info(s[:, :8]))

    prop_rows = [row(x['capture_id']) for x in prop['singles']]; prop_pairs = [tp[p['pair_id']] for p in prop['pairs']]
    mine = stats(prop_rows, prop_pairs)
    elig = np.flatnonzero(nat['elig']); C = dict(n=len(elig), xy=np.c_[np.asarray(t['e'])[elig], np.asarray(t['n'])[elig]])
    for r in T: r['xy'] = np.array([r['e'], r['n']])
    rnd = []
    for k in range(RANDOM):
        p = S.random_panel(C, T, rng); rnd.append(stats([elig[i] for i in p.singles], [T[j] for j in p.pairs]))
    out = dict(proposal=mine, random=dict(n=RANDOM, **{k: dict(median=float(np.median([r[k] for r in rnd])), p05=float(np.percentile([r[k] for r in rnd], 5)),
                                                                p95=float(np.percentile([r[k] for r in rnd], 95))) for k in mine}),
               proposal_percentile={k: float(np.mean([r[k] < mine[k] for r in rnd])) for k in mine},
               notes=dict(coverage='lower is better; percentile = share of random panels with lower coverage distance than the proposal',
                          information='higher is better; percentile = share of random panels with lower log det', reference_captures=REF_N,
                          missing_environment='national median percentile 0.5 substituted for this diagnostic only'),
               seconds=time.time() - t0, finished=time.strftime('%Y-%m-%d %H:%M:%S'))
    (S.OUT / 'diagnostics.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(dict(proposal=mine, percentile=out['proposal_percentile']), indent=1))


if __name__ == '__main__':
    main()
