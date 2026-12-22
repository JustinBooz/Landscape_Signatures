#!/usr/bin/env python3
"""Diagnostic, label-free photometric channels on the third blind part panel.

These statistics are not an exterior mask. The labels are joined only after
measurement to expose night/blur failure modes of the atom-only candidate.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'graph_pipeline/outputs_v2_vitl_regionfirst_f3_intact_20260925/exterior_part_third_challenge'
OUT = BASE / 'visibility_probe'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    selected = pd.read_parquet(BASE / 'selected.parquet')
    labels = pd.read_parquet(BASE / 'cell_labels/cells.parquet')
    assert len(selected) == 80 and len(labels) == 5120
    rows = []
    images = {}
    for r in selected.itertuples():
        path = BASE / 'images' / f'{r.image_uid}.jpg'
        with Image.open(path) as im:
            rgb = np.asarray(im.convert('RGB'), dtype=np.float32) / 255.
        assert rgb.shape == (224, 224, 3)
        images[path.name] = sha(path)
        luminance = rgb @ np.array([.2126, .7152, .0722], dtype=np.float32)
        for cell in range(64):
            y, x = divmod(cell, 8)
            patch = luminance[28*y:28*(y+1), 28*x:28*(x+1)]
            dx = np.abs(np.diff(patch, axis=1))
            dy = np.abs(np.diff(patch, axis=0))
            rows.append(dict(global_index=int(r.global_index), cell=cell,
                source=r.source, light_mean=float(patch.mean()),
                light_p90=float(np.quantile(patch, .9)),
                light_std=float(patch.std()),
                edge_mean=float((dx.mean()+dy.mean())/2),
                dark_fraction=float((patch < .06).mean()),
                near_black_fraction=float((patch < .02).mean())))
    q = pd.DataFrame(rows).merge(labels[['global_index', 'cell', 'visual_label']],
                                  on=['global_index', 'cell'], validate='one_to_one')
    assert len(q) == 5120
    mixed = []
    features = ['light_mean','light_p90','light_std','edge_mean','dark_fraction',
                'near_black_fraction']
    for g, x in q.groupby('global_index'):
        z = x[x.visual_label.isin(['E','C'])]
        if z.visual_label.nunique() != 2:
            continue
        y = z.visual_label.eq('E')
        row = {'global_index':int(g), 'source':x.source.iloc[0]}
        row.update({f:float(roc_auc_score(y,z[f])) for f in features})
        mixed.append(row)
    p = pd.DataFrame(mixed)
    assert len(p) == 22
    OUT.mkdir(exist_ok=True)
    q.to_parquet(OUT/'cells.parquet',index=False)
    p.to_csv(OUT/'mixed_photo_auc.csv',index=False)
    result = dict(complete=True,photos=80,cells=5120,mixed_photos=22,
        mean_mixed_auc={f:float(p[f].mean()) for f in features},
        night_examples={str(g):p[p.global_index.eq(g)][features].to_dict('records')
                        for g in [12295294,12721670,9807279]},
        inputs={str(x):sha(x) for x in [Path(__file__),BASE/'selected.parquet',
            BASE/'cell_labels/cells.parquet']},photo_hashes=images,
        products={f:sha(OUT/f) for f in ['cells.parquet','mixed_photo_auc.csv']},
        scope='Post-label mechanism diagnostic; not a frozen exterior rule')
    (OUT/'complete.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['mean_mixed_auc','night_examples']},indent=2))


if __name__ == '__main__':
    main()
