#!/usr/bin/env python3
"""Render exact originals and 8x8 response maps for panel mixed atoms."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / 'graph_pipeline'
sys.path.insert(0, str(ROOT / 'scripts/one_off'))

PANEL = GP / 'outputs_v2_vitl_regionfirst_f3_intact_20260925/landscape_role_extremes'
ATTR = PANEL / 'mixed_atom_part_attribution'
CODES = GP / 'outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv/codes'
OUT = ATTR / 'cards'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def response(stem, global_index, atom):
    gi = np.load(CODES / f'{stem}.global_index.npy')
    k = np.flatnonzero(gi == global_index)
    assert len(k) == 1
    k = int(k[0])
    with np.load(CODES / f'{stem}.codes.npz', allow_pickle=False) as z:
        ip, ix, data = z['indptr'], z['indices'], z['data']
        x = np.zeros(64, np.float32)
        for j in range(64):
            sl = slice(ip[k * 64 + j], ip[k * 64 + j + 1])
            x[j] = np.asarray(data[sl], np.float32)[ix[sl] == atom].sum()
    assert x.sum() > 0
    return x


def card(photo, heat, row):
    photo = photo.resize((256, 256))
    overlay = Image.new('RGBA', (256, 256), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    scale = max(float(np.quantile(heat[heat > 0], .9)), 1e-6)
    for j, value in enumerate(heat):
        z = min(1., float(value) / scale)
        yy, xx = divmod(j, 8)
        draw.rectangle((xx * 32, yy * 32, xx * 32 + 31, yy * 32 + 31),
                       fill=(255, 25, 0, int(160 * z)), outline=(255, 255, 255, 35))
    picture = Image.alpha_composite(photo.convert('RGBA'), overlay).convert('RGB')
    canvas = Image.new('RGB', (256, 294), 'white')
    canvas.paste(picture, (0, 0))
    d = ImageDraw.Draw(canvas)
    d.text((3, 259), f"g{row.global_index} {row.source}", fill='black')
    d.text((3, 276), f"atom {row.atom} / bottom {row.bottom_row_share:.2f}", fill='black')
    return canvas


def main():
    assert json.loads((ATTR / 'complete.json').read_text())['complete']
    selected = pd.read_parquet(PANEL / 'selected.parquet')
    d = pd.read_parquet(ATTR / 'photo_atoms.parquet')
    chosen = pd.concat((d[d.atom == 1109],
                        d[d.atom == 1404].sort_values('mass', ascending=False).head(24)))
    assert len(chosen[chosen.atom == 1109]) == 26
    assert chosen[['global_index', 'atom']].duplicated().sum() == 0
    meta = selected[['global_index', 'image_uid', 'source', 'embedding_file',
                     'sample_key', 'image_type']]
    chosen = chosen.drop(columns=['image_uid', 'source']).merge(
        meta, on='global_index', validate='many_to_one')
    unique = chosen.drop_duplicates('global_index')
    # Reuse the exact originals already decoded into the hash-checked panel
    # sheets; reopening dozens of tar archives contends with corpus writes.
    receipt = json.loads((PANEL / 'complete.json').read_text())
    photos = {}
    for source, frame in selected.groupby('source'):
        path = PANEL / f'{source}.jpg'
        assert sha(path) == receipt['products'][path.name]
        order = pd.concat((frame[frame.stratum == 'low'].sort_values('hash_key'),
                           frame[frame.stratum == 'high'].sort_values('hash_key')))
        assert len(order) == 24
        with Image.open(path) as im:
            for j, row in enumerate(order.itertuples()):
                if int(row.global_index) in set(unique.global_index):
                    x, y = (j % 6) * 226, (j // 6) * 254
                    photos[row.image_uid] = im.crop((x, y, x + 224, y + 224)).copy()
    assert len(photos) == len(unique)
    OUT.mkdir(exist_ok=True)
    files = {}
    for atom, group in chosen.groupby('atom'):
        group = group.sort_values(['source', 'global_index'])
        cards = []
        for row in group.itertuples():
            heat = response(row.embedding_file.removesuffix('.pt'), int(row.global_index), atom)
            cards.append(card(photos[row.image_uid], heat, row))
        cols = 5
        sheet = Image.new('RGB', (cols * 256, ((len(cards) + cols - 1) // cols) * 294), 'white')
        for j, picture in enumerate(cards):
            sheet.paste(picture, ((j % cols) * 256, (j // cols) * 294))
        path = OUT / f'atom_{atom}.jpg'
        sheet.save(path, quality=94)
        files[path.name] = sha(path)
    report = dict(complete=True, photos=len(unique), cards=len(chosen),
                  atoms={1109: 26, 1404: 24},
                  inputs={str(p): sha(p) for p in (Path(__file__), PANEL / 'selected.parquet',
                      ATTR / 'photo_atoms.parquet')},
                  original_panel_provenance_sha256=sha(PANEL / 'provenance.json'),
                  products=files,
                  scope='Frozen-panel contact-sheet photo/response overlays for visual review only')
    (OUT / 'complete.json').write_text(json.dumps(report, indent=2) + '\n')
    print('rendered', len(chosen), 'cards from', len(unique), 'exact photos')


if __name__ == '__main__':
    main()
