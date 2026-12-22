#!/usr/bin/env python3
"""Visual controls for imported segmenter maps on fixed mixed-atom cases."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / 'graph_pipeline'
BASE = GP / 'outputs_v2_vitl_regionfirst_f3_intact_20260925/landscape_role_extremes/mixed_atom_independent_challenge'
SEG = BASE / 'segmenter_probe'
ROWS = (6957406, 988989, 14250462, 3176486, 8767330, 8858932,
        6954378, 10597204, 8721670)
COLORS = {13: (45, 125, 230), 63: (225, 50, 210),
          64: (235, 55, 50), 30: (55, 170, 65),
          29: (135, 160, 70), 19: (245, 200, 35)}


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    assert json.loads((SEG / 'complete.json').read_text())['complete']
    selected = pd.read_parquet(BASE / 'selected.parquet')
    selected = selected[selected.global_index.isin(ROWS)].copy()
    assert set(selected.global_index) == set(ROWS)
    items = []
    for g in ROWS:
        row = selected[selected.global_index == g].iloc[0]
        uid = row.image_uid
        with Image.open(BASE / 'images' / f'{uid}.jpg') as im:
            photo = im.convert('RGB')
        seg = np.load(SEG / 'maps' / f'{uid}.npy')
        assert seg.shape == (224, 224)
        color = np.full((224, 224, 3), 180, np.uint8)
        for label, rgb in COLORS.items():
            color[seg == label] = rgb
        strip = Image.new('RGB', (448, 248), 'white')
        strip.paste(photo, (0, 0))
        strip.paste(Image.fromarray(color), (224, 0))
        d = ImageDraw.Draw(strip)
        d.text((2, 228), f'g{g} {row.source} atom {row.atom}', fill='black')
        items.append(strip)
    canvas = Image.new('RGB', (3 * 448, 3 * 248), 'white')
    for j, im in enumerate(items):
        canvas.paste(im, ((j % 3) * 448, (j // 3) * 248))
    path = SEG / 'visual_controls.jpg'
    canvas.save(path, quality=94)
    (SEG / 'visual_controls.json').write_text(json.dumps(dict(
        complete=True, selected_global_rows=list(ROWS),
        classes={str(k): v for k, v in COLORS.items()},
        image_sha256=sha(path), source_receipt_sha256=sha(SEG / 'complete.json'),
        scope='Review of model transfer errors; no mask'), indent=2) + '\n')
    print(path)


if __name__ == '__main__':
    main()
