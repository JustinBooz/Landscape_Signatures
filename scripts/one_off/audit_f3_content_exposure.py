#!/usr/bin/env python3
"""Measure residual tunnel/night response on fixed F3 held-out axis poles."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / 'graph_pipeline'
BASE = Path(os.environ['F3_LANDSCAPE_BASE'])
PANEL = BASE / 'iso/common_panel'
CONTEXT = GP / 'outputs_v2_vitl_iso/f3_landscape_anchor_20260924/semantic_counterexamples/corpus_context'
OUT = PANEL / 'exposure_audit'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    fit = json.loads((BASE / 'iso/complete.json').read_text())
    panel = json.loads((PANEL / 'complete.json').read_text())
    context = json.loads((CONTEXT / 'complete.json').read_text())
    assert fit['complete'] and panel['complete'] and context['complete']
    assert panel['fit_receipt_sha256'] == sha(BASE / 'iso/complete.json')
    assert sha(PANEL / 'pool.parquet') == panel['products']['pool.parquet']
    assert sha(PANEL / 'iso.npy') == panel['products']['iso.npy']
    assert sha(CONTEXT / 'scores.npy') == context['scores_sha256']
    pool = pd.read_parquet(PANEL / 'pool.parquet')
    assert 'landscape_fit_eligible' in pool.columns and pool.image_uid.is_unique
    scores = np.load(PANEL / 'iso.npy', mmap_mode='r')
    exposure = np.load(CONTEXT / 'scores.npy', mmap_mode='r')[pool.native_7b_row.to_numpy(np.int64)]
    tunnel, night = exposure[:, 0], exposure[:, 1]
    report = json.loads((BASE / 'iso/discovery_report.json').read_text())
    k = int(report['K'])
    fit_rows = pool.fold.isin([0, 1]).to_numpy() & pool.landscape_fit_eligible.to_numpy(bool)
    test_rows = pool.fold.isin([2, 3]).to_numpy() & pool.landscape_fit_eligible.to_numpy(bool)
    assert np.isfinite(scores[fit_rows, :k]).all() and np.isfinite(scores[test_rows, :k]).all()
    all_test = int(test_rows.sum())
    tcut = float(json.loads((BASE / 'prepared.json').read_text())['threshold'])
    bands = [(f'tunnel_{tcut/2:.3f}_to_{tcut:.3f}', (tunnel >= tcut/2) & (tunnel < tcut)),
             ('tunnel_0.04_to_0.05', (tunnel >= .04) & (tunnel < .05)),
             ('tunnel_0.05_to_0.08', (tunnel >= .05) & (tunnel < .08)),
             ('night_0.03_to_0.05', (night >= .03) & (night < .05))]
    data = []
    for axis in range(k):
        lo, hi = np.quantile(scores[fit_rows, axis], [.1, .9])
        for pole, mask in [('negative', test_rows & (scores[:, axis] <= lo)),
                           ('positive', test_rows & (scores[:, axis] >= hi))]:
            for name, flag in bands:
                base = float((flag & test_rows).sum() / all_test)
                share = float((flag & mask).sum() / mask.sum()) if mask.sum() else float('nan')
                data.append(dict(axis_0based=axis, pole=pole, exposure=name,
                                 test_count=int(mask.sum()), exposed_count=int((flag & mask).sum()),
                                 test_exposure_rate=base, pole_exposure_rate=share,
                                 enrichment=share/base if base > 0 else float('nan'),
                                 score_cutoff=float(lo if pole == 'negative' else hi)))
    OUT.mkdir(exist_ok=True)
    table = pd.DataFrame(data)
    table.to_csv(OUT / 'pole_exposure.csv', index=False)
    photo_path = PANEL / 'photographs/selection.parquet'
    if photo_path.exists():
        sel = pd.read_parquet(photo_path)
        assert len(sel) == k * 20
        joined = sel.merge(pool[['image_uid', 'native_7b_row', 'landscape_fit_eligible']],
                           on='image_uid', validate='many_to_one')
        es = np.load(CONTEXT / 'scores.npy', mmap_mode='r')[joined.native_7b_row.to_numpy(np.int64)]
        joined['tunnel_mass'] = es[:, 0]
        joined['night_mass'] = es[:, 1]
        joined.to_parquet(OUT / 'selected_photos.parquet', index=False)
        joined.to_csv(OUT / 'selected_photos.csv', index=False)
    products = {p.name: sha(p) for p in OUT.iterdir() if p.is_file() and p.name != 'complete.json'}
    receipt = dict(complete=True, axes=k, test_eligible=all_test, tunnel_cutoff=tcut,
                   products=products, inputs={str(p):sha(p) for p in
                   [BASE/'iso/complete.json', PANEL/'complete.json',
                    CONTEXT/'complete.json', Path(__file__)]},
                   scope='Post-fit response-band associations, not photograph labels or axis meanings.')
    (OUT / 'complete.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(table.sort_values('enrichment', ascending=False).head(16).to_string(index=False))


if __name__ == '__main__':
    main()
