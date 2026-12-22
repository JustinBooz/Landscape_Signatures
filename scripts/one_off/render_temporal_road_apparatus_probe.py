#!/usr/bin/env python3
"""Render exact archived neighbors of two independently found road errors."""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/one_off'))
import render_mixed_atom_independent_challenge as R

META = ROOT / 'graph_pipeline/outputs_v2_7b/landscape_signal_index_20260923/metadata'
OUT = ROOT / 'graph_pipeline/outputs_v2_vitl_regionfirst_f3_intact_20260925/within_image_joint_nuisance_holdout/temporal_road_probe'
SPEC = ROOT / 'v2/temporal_road_apparatus_probe_20260925.md'
TARGETS = {
    'sequence': [9905591, 9907397, 9767227, 9907284],
    'pano_ch': [4978092, 4978248, 4976544, 4978438, 4977404],
}
OFFSETS = {'sequence': [-7.228, -5.136, 0., 5.173],
           'pano_ch': [-4., -2., 0., 2., 12.]}


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    selected = []
    for group, ids in TARGETS.items():
        for g in ids:
            d = pd.read_parquet(META / f'{g // 131072:04d}.parquet')
            q = d[d.global_index.eq(g)]
            assert len(q) == 1
            selected.append(q)
    rows = pd.concat(selected, ignore_index=True)
    assert len(rows) == 9 and rows.image_uid.is_unique
    R.BASE = OUT
    provenance = R.photo_cache(rows)
    assert len(provenance) == 9
    panels = {}
    for group, ids in TARGETS.items():
        q = rows.set_index('global_index').loc[ids].reset_index()
        assert q.source.nunique() == q.image_type.nunique() == q.fov_variant.nunique() == 1
        times = pd.to_numeric(q.capture_date).to_numpy()
        got = ((times - times[ids.index(9767227 if group == 'sequence' else 4976544)]) / 1000).tolist()
        assert all(abs(a-b)<.001 for a,b in zip(got,OFFSETS[group]))
        if group == 'pano_ch':
            assert q.sample_key.str.endswith('_0_180').all()
        w = 320
        canvas = Image.new('RGB', (w * len(ids), 360), 'white')
        draw = ImageDraw.Draw(canvas)
        for i, (r, sec) in enumerate(zip(q.itertuples(), got)):
            with Image.open(OUT / 'images' / f'{r.image_uid}.jpg') as im:
                canvas.paste(im.resize((w, w)), (w*i, 0))
            draw.text((w*i+4, 323), f'g{r.global_index}  {sec:+.3f}s', fill='black')
            draw.text((w*i+4, 339), str(r.sample_key)[:42], fill='black')
        path = OUT / f'{group}.jpg'
        canvas.save(path, quality=95)
        panels[group] = dict(rows=ids, offsets_s=got, sha256=sha(path))
    rows.to_parquet(OUT / 'selected.parquet', index=False)
    (OUT / 'complete.json').write_text(json.dumps(dict(complete=True,
        inputs={str(p):sha(p) for p in [SPEC, Path(__file__), OUT/'selected.parquet']},
        panels=panels, photographs=provenance), indent=2) + '\n')
    print('temporal road probe PASS 9 exact originals')


if __name__ == '__main__':
    main()
