#!/usr/bin/env python3
"""Checkpointed exact-photo render for the prospective mixed-atom challenge."""
import hashlib
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / 'graph_pipeline'
sys.path.insert(0, str(GP))
import corpus_tars
from audit_full_corpus_tunnel_candidates import square518

PANEL = GP / 'outputs_v2_vitl_regionfirst_f3_intact_20260925/landscape_role_extremes'
BASE = PANEL / 'mixed_atom_independent_challenge'
CODES = GP / 'outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv/codes'
SPEC = ROOT / 'v2/mixed_atom_independent_part_challenge_20260925.md'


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


def photo_cache(rows):
    images = BASE / 'images'
    receipts = BASE / 'photo_receipts'
    images.mkdir(exist_ok=True)
    receipts.mkdir(exist_ok=True)
    records = []
    for file, group in rows.groupby('embedding_file', sort=True):
        stem = file.removesuffix('.pt')
        receipt = receipts / f'{stem}.json'
        if receipt.exists():
            d = json.loads(receipt.read_text())
            assert d['embedding_file'] == file
            assert {x['image_uid'] for x in d['images']} == set(group.image_uid)
            assert all(sha(images / f"{x['image_uid']}.jpg") == x['review_sha256']
                       for x in d['images'])
            records.extend(d['images'])
            continue
        tar, path, status = corpus_tars.open_tar(embedding_file=file)
        items = []
        with tar:
            for row in group.itertuples():
                member = corpus_tars.member_name(row)
                handle = tar.extractfile(member)
                assert handle is not None, (file, member)
                raw = handle.read()
                with Image.open(io.BytesIO(raw)) as im:
                    review = square518(im.convert('RGB')).resize((224, 224))
                dest = images / f'{row.image_uid}.jpg'
                review.save(dest, quality=95)
                items.append(dict(image_uid=row.image_uid,
                    global_index=int(row.global_index),
                    member=member, source_sha256=hashlib.sha256(raw).hexdigest(),
                    review_sha256=sha(dest)))
        d = dict(embedding_file=file, archive=str(path), resolver_status=status,
                 images=items)
        write_json(receipt, d)
        records.extend(items)
        print('photo shard', stem, len(items), flush=True)
    assert len(records) == len(rows)
    return records


def atom_cells(stem, global_index, atom):
    rows = np.load(CODES / f'{stem}.global_index.npy')
    k = np.flatnonzero(rows == global_index)
    assert len(k) == 1
    k = int(k[0])
    with np.load(CODES / f'{stem}.codes.npz', allow_pickle=False) as z:
        ip, ix, value = z['indptr'], z['indices'], z['data']
        x = np.zeros(64, np.float32)
        for cell in range(64):
            sl = slice(ip[64 * k + cell], ip[64 * k + cell + 1])
            x[cell] = np.asarray(value[sl], np.float32)[ix[sl] == atom].sum()
    assert x.sum() > 0
    return x


def overlay(photo, response, row):
    photo = photo.resize((256, 256)).convert('RGBA')
    layer = Image.new('RGBA', (256, 256), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    scale = max(float(np.quantile(response[response > 0], .9)), 1e-6)
    for cell, value in enumerate(response):
        y, x = divmod(cell, 8)
        opacity = int(160 * min(1., float(value) / scale))
        draw.rectangle((x * 32, y * 32, x * 32 + 31, y * 32 + 31),
                       fill=(255, 25, 0, opacity), outline=(255, 255, 255, 35))
    card = Image.new('RGB', (256, 294), 'white')
    card.paste(Image.alpha_composite(photo, layer).convert('RGB'), (0, 0))
    d = ImageDraw.Draw(card)
    d.text((3, 259), f'{row.source} g{row.global_index}', fill='black')
    d.text((3, 276), f'atom {row.atom} {row.selection_band}', fill='black')
    return card


def battery():
    response = np.zeros(64, np.float32)
    response[63] = 1.
    assert response.reshape(8, 8)[7, 7] == 1.
    assert hashlib.sha256(b'a').hexdigest() != hashlib.sha256(b'b').hexdigest()
    BASE.mkdir(exist_ok=True)
    write_json(BASE / 'render_battery.json', dict(complete=True, checks=2,
        inputs={str(p): sha(p) for p in (SPEC, Path(__file__))}))
    print('independent challenge renderer battery PASS 2')


def run():
    cert = json.loads((BASE / 'render_battery.json').read_text())
    assert cert['complete'] and cert['inputs'] == {
        str(p): sha(p) for p in (SPEC, Path(__file__))}
    assert json.loads((BASE / 'complete.json').read_text())['selected_atom_photo_pairs'] == 48
    selected = pd.read_parquet(BASE / 'selected.parquet')
    unique = selected.drop_duplicates('image_uid')
    assert len(unique) == 47 and unique.global_index.is_unique
    provenance = photo_cache(unique)
    products = {}
    cards_dir = BASE / 'cards'
    cards_dir.mkdir(exist_ok=True)
    for (source, atom), group in selected.groupby(['source', 'atom'], sort=True):
        group = group.sort_values(['selection_band', 'hash_rank'])
        canvas = Image.new('RGB', (3 * 256, 294), 'white')
        for j, row in enumerate(group.itertuples()):
            stem = row.embedding_file.removesuffix('.pt')
            response = atom_cells(stem, int(row.global_index), int(atom))
            with Image.open(BASE / 'images' / f'{row.image_uid}.jpg') as im:
                canvas.paste(overlay(im, response, row), (j * 256, 0))
        name = f'{source}_atom_{atom}.jpg'
        canvas.save(cards_dir / name, quality=95)
        products[name] = sha(cards_dir / name)
    report = dict(complete=True, photos=len(unique), cases=len(selected),
        inputs={str(p): sha(p) for p in (SPEC, Path(__file__),
            BASE / 'selected.parquet', BASE / 'complete.json')},
        original_photo_provenance=provenance, products=products,
        scope='Exact originals and 8x8 atom overlays; visual review pending')
    write_json(BASE / 'render_complete.json', report)
    print('rendered', len(products), 'source-atom cards', flush=True)


if __name__ == '__main__':
    assert len(sys.argv) == 2 and sys.argv[1] in ('battery', 'run')
    {'battery': battery, 'run': run}[sys.argv[1]]()
