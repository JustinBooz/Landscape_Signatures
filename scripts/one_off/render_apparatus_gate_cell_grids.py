#!/usr/bin/env python3
"""Reproduce the post-hoc exact-original 8x8 apparatus boundary cards."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/one_off'))
import probe_bottom_connected_apparatus as C

BASE = ROOT / 'graph_pipeline/outputs_v2_vitl_regionfirst_f3_intact_20260925/landscape_role_extremes/apparatus_atom_gate_transfer_independent'
OUT = BASE / 'candidate/grid_inspection'
REVIEW = ROOT / 'v2/review_2026-09-25/apparatus_gate_cell_boundary_review.md'
FONT = Path('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf')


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


def card(photo, marked, uncertain):
    assert photo.size == (224, 224)
    assert marked.shape == uncertain.shape == (64,)
    assert not np.any(marked & uncertain)
    image = photo.convert('RGB').resize((672, 672), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(str(FONT), 22)
    for j in range(64):
        y, x = divmod(j, 8)
        color = '#ff1111' if marked[j] else ('#00ffff' if uncertain[j] else '#ffffff')
        draw.rectangle((x * 84, y * 84, x * 84 + 83, y * 84 + 83),
                       outline=color, width=4)
        draw.text((x * 84 + 3, y * 84 + 3), str(j), fill='white',
                  stroke_width=2, stroke_fill='black', font=font)
    return image


def battery():
    photo = Image.new('RGB', (224, 224), (80, 90, 100))
    m = np.zeros(64, bool); u = np.zeros(64, bool)
    m[0] = True; u[63] = True
    out = card(photo, m, u)
    assert out.size == (672, 672)
    assert out.getpixel((40, 2)) != out.getpixel((500, 2))
    assert out.getpixel((670, 670)) != out.getpixel((500, 2))
    OUT.mkdir(parents=True, exist_ok=True)
    atomic_json(OUT / 'battery.json', dict(complete=True, checks=3,
        inputs={str(p): sha(p) for p in (Path(__file__), C.__file__, FONT)}))
    print('apparatus grid renderer battery PASS 3')


def run():
    cert = json.loads((OUT / 'battery.json').read_text())
    assert cert['complete'] and cert['inputs'] == {
        str(p): sha(p) for p in (Path(__file__), C.__file__, FONT)}
    rendered = json.loads((BASE / 'render_complete.json').read_text())
    assert rendered['complete'] and rendered['photos'] == 96
    assert json.loads((BASE / 'segmenter/complete.json').read_text())['complete']
    assert json.loads((BASE / 'candidate/complete.json').read_text())['complete']
    selected = pd.read_parquet(BASE / 'selected.parquet')
    candidate = pd.read_parquet(BASE / 'candidate/per_image.parquet')
    assert len(selected) == len(candidate) == 96
    proof = {r['image_uid']: r for r in rendered['original_photo_provenance']}
    rows = []
    for r in selected.itertuples():
        info = candidate[candidate.global_index == r.global_index]
        assert len(info) == 1 and info.image_uid.iloc[0] == r.image_uid
        if int(info.candidate_components.iloc[0]) == 0:
            continue
        image_path = BASE / 'images' / f'{r.image_uid}.jpg'
        map_path = BASE / 'segmenter/maps' / f'{r.image_uid}.npy'
        assert sha(image_path) == proof[r.image_uid]['review_sha256']
        seg = np.load(map_path)
        _, coverage, marked, uncertain, comps = C.candidate(seg)
        assert len(comps) == int(info.candidate_components.iloc[0])
        assert int(marked.sum()) == int(info.apparatus_cells.iloc[0])
        assert np.allclose(coverage, info.apparatus_coverage.iloc[0], atol=.00025)
        with Image.open(image_path) as im:
            target = OUT / f'g{r.global_index}.jpg'
            card(im, marked, uncertain).save(target, quality=95)
        rows.append(dict(global_index=int(r.global_index), image_uid=r.image_uid,
            source=r.source, marked_cells=np.flatnonzero(marked).tolist(),
            uncertain_cells=np.flatnonzero(uncertain).tolist(),
            photo_sha256=sha(image_path), map_sha256=sha(map_path),
            card_sha256=sha(target)))
    assert len(rows) == 16 and sum(len(r['marked_cells']) for r in rows) == 145
    atomic_json(OUT / 'complete.json', dict(complete=True, photos=16,
        marked_cells=145, uncertain_cells=sum(len(r['uncertain_cells']) for r in rows),
        inputs={str(p): sha(p) for p in (Path(__file__), C.__file__, FONT, REVIEW,
            BASE / 'render_complete.json', BASE / 'segmenter/complete.json',
            BASE / 'candidate/complete.json', BASE / 'selected.parquet',
            BASE / 'candidate/per_image.parquet')}, cards=rows,
        scope='Post-hoc boundary illustrations; not a validation accuracy estimate'))
    print('apparatus grid cards', len(rows))


if __name__ == '__main__':
    assert len(sys.argv) == 2 and sys.argv[1] in ('battery', 'run')
    {'battery': battery, 'run': run}[sys.argv[1]]()
