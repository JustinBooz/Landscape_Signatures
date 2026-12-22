#!/usr/bin/env python3
"""Source sheets in hash order, with the frozen old-bit strata concealed."""
import hashlib
import json
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'graph_pipeline/outputs_v2_vitl_regionfirst_f3_intact_20260925/within_image_atom_validation'
OUT = BASE / 'blind_sheets'
SPEC = ROOT / 'v2/within_image_atom_validation_20260925.md'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    r = json.loads((BASE / 'render_complete.json').read_text())
    assert r['complete'] and r['photos'] == 96
    selected = pd.read_parquet(BASE / 'selected.parquet')
    assert sha(BASE / 'selected.parquet') == r['selection_sha256']
    proof = {p['image_uid']: p for p in r['original_photo_provenance']}
    assert len(proof) == 96
    OUT.mkdir(exist_ok=True)
    products = {}
    for src, group in selected.groupby('source'):
        canvas = Image.new('RGB', (4*226, 3*254), 'white')
        draw = ImageDraw.Draw(canvas)
        for j, row in enumerate(group.sort_values(['hash_key','global_index']).itertuples()):
            photo = BASE / 'images' / f'{row.image_uid}.jpg'
            assert sha(photo) == proof[row.image_uid]['review_sha256']
            with Image.open(photo) as im:
                canvas.paste(im.convert('RGB'), ((j%4)*226,(j//4)*254))
            draw.text(((j%4)*226+2,(j//4)*254+230),
                      f'g{row.global_index}', fill='black')
        target = OUT / f'{src}.jpg'
        canvas.save(target, quality=94)
        products[target.name] = sha(target)
    (OUT / 'complete.json').write_text(json.dumps(dict(complete=True,
        sheets=8, photos=96, order='hash_key; no bit stratum or atom score',
        inputs={str(p):sha(p) for p in (SPEC, Path(__file__),
            BASE / 'selected.parquet', BASE / 'render_complete.json')},
        products=products), indent=2)+'\n')
    print('blind source sheets 8')


if __name__ == '__main__':
    main()
