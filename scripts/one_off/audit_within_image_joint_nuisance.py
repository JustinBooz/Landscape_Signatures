#!/usr/bin/env python3
"""Exploratory, post-label joint atom-role audit; never certifies a mask."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'graph_pipeline/outputs_v2_vitl_regionfirst_f3_intact_20260925/within_image_atom_validation'
SOURCE = BASE / 'rank_evaluation/cells.parquet'
OUT = BASE / 'joint_nuisance_audit'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def run():
    d = pd.read_parquet(SOURCE)
    assert len(d) == 6144 and d.global_index.nunique() == 96
    assert d.groupby('global_index').size().eq(64).all()
    assert d.visual_label.value_counts().to_dict() == {'E': 4565, 'C': 1426, 'U': 153}
    d['joint_nuisance'] = d.capture_consistent + d.tunnel_associated
    assert d.joint_nuisance.between(0, 1 + 1e-6).all()
    entries = []
    for (g, source), q in d.groupby(['global_index', 'source']):
        known = q[q.visual_label.isin(['E', 'C'])]
        if known.visual_label.nunique() != 2:
            continue
        y = known.visual_label.eq('C').to_numpy(np.uint8)
        entries.append(dict(global_index=int(g), source=source,
            E=int((known.visual_label == 'E').sum()), C=int(y.sum()),
            joint_auc_C=float(roc_auc_score(y, known.joint_nuisance)),
            capture_auc_C=float(roc_auc_score(y, known.capture_consistent)),
            low_landscape_auc_C=float(roc_auc_score(y, -known.landscape_consistent))))
    per = pd.DataFrame(entries)
    assert len(per) == 43
    rng = np.random.default_rng(20260925)
    values = per.joint_auc_C.to_numpy()
    boot = values[rng.integers(len(values), size=(10000, len(values)))].mean(axis=1)
    d['low_landscape_within_photo'] = d.landscape_consistent.lt(
        d.groupby('global_index').landscape_consistent.transform('median'))
    scene = d.groupby('global_index').visual_label.agg(
        lambda x: 'all_E' if x.eq('E').all() else ('all_C' if x.eq('C').all() else 'mixed_or_uncertain'))
    d = d.join(scene.rename('scene_type'), on='global_index')
    curve = []
    # These are exploratory tradeoff coordinates, not selected operating points.
    for cutoff in (.10, .15, .20, .25, .30):
        flag = d.joint_nuisance.ge(cutoff) & d.low_landscape_within_photo
        for (source, scene_type), q in d.assign(flag=flag).groupby(['source', 'scene_type']):
            for label in ('E', 'C', 'U'):
                z = q[q.visual_label.eq(label)]
                curve.append(dict(cutoff=cutoff, source=source, scene_type=scene_type,
                                  label=label, cells=len(z), flagged=int(z.flag.sum())))
    OUT.mkdir(exist_ok=True)
    per.to_csv(OUT / 'per_photo.csv', index=False)
    pd.DataFrame(curve).to_csv(OUT / 'tradeoff.csv', index=False)
    result = dict(complete=True, mixed_photos=43,
        joint_equal_photo_mean_auc_C=float(values.mean()),
        joint_photo_bootstrap_95=[float(v) for v in np.quantile(boot, [.025, .975])],
        source_means={s:dict(photos=len(q), joint_auc_C=float(q.joint_auc_C.mean()))
                      for s, q in per.groupby('source')},
        inputs={str(p):sha(p) for p in (SOURCE, Path(__file__))},
        products={name:sha(OUT / name) for name in ('per_photo.csv', 'tradeoff.csv')},
        scope='Exploratory post-label sum of two existing role shares on a selected panel; no prospective validation, threshold, national prevalence or certified mask.')
    (OUT / 'complete.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    run()
