#!/usr/bin/env python3
"""Post-hoc threshold-free region-evidence audit on frozen cell labels."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'graph_pipeline/outputs_v2_vitl_tunnel_filtered_20260924/exterior_region_atom_diagnostic/part_challenge'
OUT = BASE / 'rank_audit'
INPUT = BASE / 'cells.parquet'
LABELS = ROOT / 'v2/exterior_region_part_challenge_labels_20260924.json'
FIELDS = ('landscape_consistent', 'capture_consistent', 'mixed',
          'tunnel_associated', 'weak_or_uncertain',
          'stl_gain_given_source', 'source_gain_given_stl',
          'stl_transfer_mean', 'place_repeatability_gap')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2) + '\n')
    os.replace(tmp, path)


def auc(y, value):
    valid = np.isfinite(value)
    assert len(y) == len(value)
    assert np.unique(y[valid]).tolist() == [0, 1]
    return float(roc_auc_score(y[valid], value[valid]))


def battery():
    assert auc(np.array([0, 0, 1, 1]), np.array([0., 1., 2., 3.])) == 1.
    assert auc(np.array([0, 1, 0, 1]), np.array([1., 1., 1., 1.])) == .5
    OUT.mkdir(exist_ok=True)
    atomic_json(OUT / 'battery.json', dict(complete=True, checks=2,
        inputs={str(Path(__file__)): sha(Path(__file__))}))
    print('rank audit battery PASS 2')


def run():
    cert = json.loads((OUT / 'battery.json').read_text())
    assert cert['complete'] and cert['inputs'][str(Path(__file__))] == sha(Path(__file__))
    x = pd.read_parquet(INPUT)
    assert len(x) == 1152 and x.review_id.nunique() == 18
    assert set(x.truth.unique()) == {'E', 'C', 'U'}
    labels = json.loads(LABELS.read_text())['labels']
    for rid, grid in labels.items():
        q = x[x.review_id == int(rid)].sort_values('region')
        assert len(q) == 64 and ''.join(q.truth) == ''.join(grid)
    data = x[x.truth.isin(['E', 'C'])].copy()
    assert len(data) == 1104 and int((data.truth == 'E').sum()) == 785
    mixed = [int(rid) for rid, q in data.groupby('review_id') if q.truth.nunique() == 2]
    assert len(mixed) == 7
    rows = []
    for field in FIELDS:
        whole = auc((data.truth == 'E').to_numpy(np.int8), data[field].to_numpy(np.float64))
        per = []
        for rid in mixed:
            q = data[data.review_id == rid]
            per.append(dict(review_id=rid, source=str(q.source.iloc[0]),
                exterior_cells=int((q.truth == 'E').sum()),
                nuisance_cells=int((q.truth == 'C').sum()),
                auc_exterior=auc((q.truth == 'E').to_numpy(np.int8),
                                 q[field].to_numpy(np.float64))))
        values = np.array([p['auc_exterior'] for p in per], np.float64)
        rng = np.random.default_rng(20260925)
        # Resample whole photographs, not correlated cells.
        draws = values[rng.integers(0, len(values), size=(10000, len(values)))].mean(axis=1)
        rows.append(dict(field=field, pooled_cell_auc_exterior=whole,
            mixed_photos=len(per), mean_within_photo_auc_exterior=float(values.mean()),
            median_within_photo_auc_exterior=float(np.median(values)),
            min_within_photo_auc_exterior=float(values.min()),
            bootstrap_photo_mean_95=[float(v) for v in np.quantile(draws, [.025, .975])],
            per_photo=per))
    report = dict(complete=True, selected_photos=18, mixed_photos=7,
        labeled_exterior_cells=785, labeled_nuisance_cells=319, uncertain_cells=48,
        fields=rows,
        inputs={str(p): sha(p) for p in (Path(__file__), INPUT, LABELS)},
        scope='Post-hoc selected-photo ranking diagnostic; no cutoff, fitting, population accuracy or corpus mask.')
    atomic_json(OUT / 'complete.json', report)
    for f in rows:
        print(f['field'], 'pooled', round(f['pooled_cell_auc_exterior'], 3),
              'within-photo', round(f['mean_within_photo_auc_exterior'], 3),
              f['bootstrap_photo_mean_95'])


if __name__ == '__main__':
    import sys
    assert len(sys.argv) == 2 and sys.argv[1] in ('battery', 'run')
    {'battery': battery, 'run': run}[sys.argv[1]]()
