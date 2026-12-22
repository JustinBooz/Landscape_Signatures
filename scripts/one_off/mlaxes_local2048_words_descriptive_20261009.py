#!/usr/bin/env python3
"""Descriptive words for every frozen axis of the local 2048 release (user 2026-10-09 09:5x: "I need words with axes").

NOT the registered characterization (per-term ridge-logistic heads with nuisance adjustment, calibration-selected poles and
FDR confirmation on the language test block; that runs separately for a leading subset of axes because it costs hours per
axis here). This is the project's earlier descriptive term method applied to the new axes: for each axis, captioned views in
the top and bottom weighted deciles of the view score, term presence rate there against the overall rate (lift), with the
capture-mass weights, the caption population (association-eligible, non-test captions), the vocabulary and the view scores
the stage itself uses (naming.inventory / terms_for / scores_for / weights). Terms are verbatim measured caption phrases.
No test-block rows are read. Output: release/words_descriptive_20261009/{words_by_axis.json, words_top_axes.md}."""
import os, sys, json, time, math
from dataclasses import replace
from pathlib import Path
import numpy as np, pandas as pd
from scipy import sparse
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'graph_pipeline'), str(ROOT / 'scripts/one_off')]
OUT = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007'); COLD = Path('/media/jubooz/Data_1/mlaxes_local2048_release_20261007')
DECILE = 0.10; MIN_SUPPORT = 30; TOP_TERMS = 12; TOP_AXES_MD = 64


def log(m): print(f'[{time.strftime("%H:%M:%S")}] words: {m}', flush=True)


def main():
    from explanatory_axes.multilevel import config as C, fit as F, naming as N
    from explanatory_axes.multilevel.store import Store, atomic_json
    from explanatory_axes.multilevel.certification import load_certifications
    from mlaxes_local2048_scope_20261007 import install
    load_certifications(); install()
    gen = replace(C.generation('mlaxes_20261002'), out=OUT, cold=COLD / 'cold', root_cap_bytes=600 << 30); store = Store(gen)
    scores = json.loads((OUT / 'release' / 'scores.json').read_text())
    t0 = time.time(); index, _ = N.inventory(store, F.trials_root(store) / '_language_inputs')
    dev = N.terms_for(index[index.association_eligible & (index.capture_track != 3)]).reset_index(drop=True)
    log(f'{len(dev)} caption rows (eligible, non-test) in {time.time()-t0:.0f} s; loading view scores for them')
    t1 = time.time(); Z = np.asarray(N.scores_for(dev, scores), np.float32); log(f'scores {Z.shape} in {time.time()-t1:.0f} s')
    w = np.asarray(N.weights(dev), float); w = w / w.sum()
    vocab = sorted({(str(l), str(t)) for l, ts in zip(dev.lang.astype(str), dev.terms) for t in ts}); tix = {v: j for j, v in enumerate(vocab)}
    ii, jj = [], []
    for i, (l, ts) in enumerate(zip(dev.lang.astype(str), dev.terms)):
        for t in set(map(str, ts)):
            ii.append(i); jj.append(tix[(l, t)])
    P = sparse.csr_matrix((np.ones(len(ii), np.float32), (ii, jj)), shape=(len(dev), len(vocab)))
    counts_all = np.asarray(P.sum(0)).ravel(); rate_all = np.asarray(P.T @ w).ravel()
    log(f'vocabulary {len(vocab)} (lang, term) pairs; presence matrix {P.shape} nnz {P.nnz}')
    with np.load(json.loads((OUT / 'production' / 'final.json').read_text())['models'][scores['model']]['axes']['axes']) as a:
        var = np.asarray(a['scene_variance'], float); share = var / var.sum()
    out = {}
    def pole(mask, label):
        wm = w[mask]; wm = wm / wm.sum(); rate = np.asarray(P[mask].T @ wm).ravel(); n = np.asarray(P[mask].sum(0)).ravel()
        ok = (n >= MIN_SUPPORT) & (rate_all > 0)
        lift = np.where(ok, rate / np.maximum(rate_all, 1e-12), 0.)
        se = np.where(ok, np.sqrt(np.maximum(1. / np.maximum(n, 1) + 1. / np.maximum(counts_all, 1), 1e-12)), np.inf)   # log-lift s.e. (Poisson approximation)
        zs = np.where(ok, np.log(np.maximum(lift, 1e-12)) / se, 0.)
        order = np.argsort(-lift)
        return [dict(term=vocab[j][1], lang=vocab[j][0], lift=round(float(lift[j]), 2), rate_in_pole=round(float(rate[j]), 4), rate_overall=round(float(rate_all[j]), 4),
                     captions_in_pole=int(n[j]), captions_overall=int(counts_all[j]), z=round(float(zs[j]), 1)) for j in order[:TOP_TERMS] if ok[j] and lift[j] > 1]
    order_w = None
    for axis in range(Z.shape[1]):
        z = Z[:, axis]; o = np.argsort(z); cw = np.cumsum(w[o])
        lo = o[cw <= DECILE]; hi = o[cw >= 1 - DECILE]
        if len(lo) < MIN_SUPPORT or len(hi) < MIN_SUPPORT or z.std() <= 0:
            out[str(axis)] = dict(status='degenerate'); continue
        out[str(axis)] = dict(variance_share=round(float(share[axis]), 5), high=pole(hi, 'high'), low=pole(lo, 'low'),
                              captions_high=int(len(hi)), captions_low=int(len(lo)))
        if axis % 200 == 0: log(f'axis {axis}: top high {[t["term"] for t in out[str(axis)]["high"][:4]]} | top low {[t["term"] for t in out[str(axis)]["low"][:4]]}')
    d = OUT / 'release' / 'words_descriptive_20261009'; d.mkdir(parents=True, exist_ok=True)
    meta = dict(model=scores['model'], method='descriptive term lift in the top/bottom weighted deciles of each axis view score; equal capture mass; '
                'caption population, vocabulary, weights and view scores identical to the characterize stage (naming.inventory/terms_for/scores_for/weights); '
                'no nuisance adjustment, no selection, no test block; verbatim measured caption phrases', decile=DECILE, min_support=MIN_SUPPORT,
                captions=int(len(dev)), vocabulary=len(vocab), axes=int(Z.shape[1]), time=time.strftime('%Y-%m-%d %H:%M:%S'),
                caveat='DESCRIPTIVE. The registered confirmatory characterization (nuisance-adjusted ridge-logistic heads, FDR on the language test block) runs separately for the leading axes.')
    atomic_json(d / 'words_by_axis.json', dict(meta=meta, axes=out))
    lines = [f"# Descriptive words per axis (top {TOP_AXES_MD} axes by scene variance; all {Z.shape[1]} in words_by_axis.json)", '',
             f"*{meta['method']}*", '', f"*Caveat: {meta['caveat']}*", '', '| axis | var. share | HIGH pole: term (lift, n) | LOW pole: term (lift, n) |', '|---|---|---|---|']
    for axis in range(min(TOP_AXES_MD, Z.shape[1])):
        r = out[str(axis)]
        if r.get('status'): lines.append(f'| {axis} | | degenerate | |'); continue
        hi = ' · '.join(f"{t['term']} ({t['lift']}, {t['captions_in_pole']})" for t in r['high'][:8]); lo = ' · '.join(f"{t['term']} ({t['lift']}, {t['captions_in_pole']})" for t in r['low'][:8])
        lines.append(f"| {axis} | {r['variance_share']:.3f} | {hi} | {lo} |")
    (d / 'words_top_axes.md').write_text('\n'.join(lines) + '\n'); log(f'written to {d} ({(time.time()-t0)/60:.1f} min)')


if __name__ == '__main__': main()
