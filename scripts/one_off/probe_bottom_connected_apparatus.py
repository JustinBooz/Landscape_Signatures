#!/usr/bin/env python3
"""Pilot bottom-connected vehicle-component evidence on fixed photos."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / 'graph_pipeline'
BASE = GP / 'outputs_v2_vitl_regionfirst_f3_intact_20260925/landscape_role_extremes/mixed_atom_independent_challenge'
SEG = BASE / 'segmenter_probe'
OUT = BASE / 'bottom_connected_apparatus'
SPEC = ROOT / 'v2/bottom_connected_apparatus_pilot_20260925.md'
LABELS = (55, 63, 64)
H = W = 224


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, payload):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload, indent=2) + '\n')
    os.replace(tmp, path)


def candidate(seg):
    assert seg.shape == (H, W)
    binary = np.isin(seg, LABELS)
    cc, n = ndimage.label(binary, structure=np.ones((3, 3), np.uint8))
    keep = np.zeros((H, W), bool)
    components = []
    for label in np.unique(cc[-1]):
        if label == 0:
            continue
        comp = cc == label
        bottom_span = int(comp[-1].sum())
        area = int(comp.sum())
        if bottom_span >= .4 * W and area >= .02 * H * W:
            keep |= comp
            components.append(dict(bottom_edge_pixels=bottom_span, area_pixels=area))
    coverage = keep.reshape(8, 28, 8, 28).mean(axis=(1, 3)).reshape(64)
    suppressed = coverage >= .5
    uncertain = (coverage >= .2) & ~suppressed
    assert not np.any(suppressed & uncertain)
    return keep, coverage, suppressed, uncertain, components


def battery():
    seg = np.zeros((H, W), np.uint8)
    seg[-30:, :] = 55
    seg[10:40, 10:40] = 64
    keep, coverage, suppressed, uncertain, components = candidate(seg)
    assert len(components) == 1 and keep[-1].all()
    assert suppressed.reshape(8, 8)[-1].all()
    assert not keep[10:40, 10:40].any()
    OUT.mkdir(exist_ok=True)
    write_json(OUT / 'battery.json', dict(complete=True, checks=4,
        inputs={str(p): sha(p) for p in (SPEC, Path(__file__))}))
    print('bottom-connected candidate battery PASS 4')


def atom_cells(row):
    stem = row.embedding_file.removesuffix('.pt')
    code = GP / 'outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv/codes'
    gi = np.load(code / f'{stem}.global_index.npy')
    k = np.flatnonzero(gi == int(row.global_index))
    assert len(k) == 1
    k = int(k[0])
    with np.load(code / f'{stem}.codes.npz', allow_pickle=False) as z:
        ip, ix, data = z['indptr'], z['indices'], z['data']
        response = np.zeros(64, np.float32)
        for cell in range(64):
            sl = slice(ip[k * 64 + cell], ip[k * 64 + cell + 1])
            response[cell] = np.asarray(data[sl], np.float32)[ix[sl] == int(row.atom)].sum()
    assert response.sum() > 0
    return response


def render(photo, mask, supp, uncertain, row):
    image = photo.convert('RGBA')
    overlay = Image.new('RGBA', image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    shade = Image.fromarray((mask.astype(np.uint8) * 130), mode='L')
    red = Image.new('RGBA', image.size, (245, 20, 20, 0))
    red.putalpha(shade)
    overlay = Image.alpha_composite(overlay, red)
    draw = ImageDraw.Draw(overlay)
    for j in range(64):
        y, x = divmod(j, 8)
        if supp[j]:
            color = (255, 255, 0, 255)
        elif uncertain[j]:
            color = (255, 255, 255, 255)
        else:
            continue
        draw.rectangle((x * 28, y * 28, x * 28 + 27, y * 28 + 27), outline=color, width=2)
    panel = Image.new('RGB', (224, 246), 'white')
    panel.paste(Image.alpha_composite(image, overlay).convert('RGB'), (0, 0))
    ImageDraw.Draw(panel).text((2, 228), f'g{row.global_index} {row.source}', fill='black')
    return panel


def run():
    cert = json.loads((OUT / 'battery.json').read_text())
    assert cert['complete'] and cert['inputs'] == {
        str(p): sha(p) for p in (SPEC, Path(__file__))}
    assert json.loads((SEG / 'complete.json').read_text())['complete']
    selected = pd.read_parquet(BASE / 'selected.parquet')
    unique = selected.drop_duplicates('image_uid')
    assert len(selected) == 48 and len(unique) == 47
    per_image, per_case, cards = [], [], []
    for row in unique.itertuples():
        seg = np.load(SEG / 'maps' / f'{row.image_uid}.npy')
        mask, coverage, supp, uncertain, components = candidate(seg)
        per_image.append(dict(global_index=int(row.global_index),
            image_uid=row.image_uid, source=row.source,
            candidate_components=len(components),
            candidate_pixel_fraction=float(mask.mean()),
            suppressed_cells=int(supp.sum()), uncertain_cells=int(uncertain.sum()),
            coverage=coverage.astype(np.float16).tolist()))
        if components:
            with Image.open(BASE / 'images' / f'{row.image_uid}.jpg') as im:
                cards.append(render(im, mask, supp, uncertain, row))
    lookup = {r['image_uid']: r for r in per_image}
    for row in selected.itertuples():
        entry = lookup[row.image_uid]
        coverage = np.asarray(entry['coverage'], np.float32)
        suppressed = coverage >= .5
        uncertain = (coverage >= .2) & ~suppressed
        response = atom_cells(row)
        total = float(response.sum())
        per_case.append(dict(global_index=int(row.global_index), image_uid=row.image_uid,
            source=row.source, atom=int(row.atom), selection_band=row.selection_band,
            candidate_pixel_fraction=entry['candidate_pixel_fraction'],
            suppressed_cells=int(suppressed.sum()), uncertain_cells=int(uncertain.sum()),
            atom_response_on_suppressed_cells=float(response[suppressed].sum()/total),
            atom_response_on_uncertain_cells=float(response[uncertain].sum()/total)))
    d = pd.DataFrame(per_case)
    assert len(d) == 48
    OUT.mkdir(exist_ok=True)
    d.to_parquet(OUT / 'per_case.parquet', index=False)
    pd.DataFrame(per_image).to_parquet(OUT / 'per_image.parquet', index=False)
    if cards:
        cols = 5
        sheet = Image.new('RGB', (cols * 224, ((len(cards)+cols-1)//cols)*246), 'white')
        for j, card in enumerate(cards):
            sheet.paste(card, ((j % cols)*224, (j // cols)*246))
        sheet.save(OUT / 'candidate_cards.jpg', quality=95)
    report = dict(complete=True, photos=len(unique), cases=len(selected),
        candidate_photos=sum(x['candidate_components']>0 for x in per_image),
        candidate_cards=len(cards),
        inputs={str(p): sha(p) for p in (SPEC, Path(__file__), BASE / 'selected.parquet',
            SEG / 'complete.json')},
        products={p: sha(OUT / p) for p in ('per_case.parquet', 'per_image.parquet')},
        scope='Pilot candidate mask, not certified exterior eligibility')
    if cards:
        report['products']['candidate_cards.jpg'] = sha(OUT / 'candidate_cards.jpg')
    write_json(OUT / 'complete.json', report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('inputs','products')}, indent=2))


if __name__ == '__main__':
    import sys
    assert len(sys.argv) == 2 and sys.argv[1] in ('battery', 'run')
    {'battery': battery, 'run': run}[sys.argv[1]]()
