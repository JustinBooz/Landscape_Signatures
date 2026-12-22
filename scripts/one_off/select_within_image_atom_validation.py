#!/usr/bin/env python3
"""Freeze and render an all-source, bit-stratified region-atom holdout."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / 'graph_pipeline'
sys.path.insert(0, str(ROOT / 'scripts/one_off'))
import select_national_part_control_holdout as N
import render_mixed_atom_independent_challenge as R
from summarize_full_corpus_region_evidence import source

INDEX = GP / 'outputs_v2_7b/landscape_signal_index_20260923'
PART = GP / 'outputs_v2_vitl_tunnel_filtered_20260924/full_corpus_region_evidence/part_index'
OUT = GP / 'outputs_v2_vitl_regionfirst_f3_intact_20260925/within_image_atom_validation'
SPEC = ROOT / 'v2/within_image_atom_validation_20260925.md'
FONT = Path('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf')
SALT = np.uint64(int.from_bytes(hashlib.sha256(
    b'within-image-region-atom-validation-20260925-v1').digest()[:8], 'little'))
QUOTA = {True: 8, False: 4}
EXTRA = [
    N.PANEL / 'national_part_control_holdout/selected.parquet',
    N.PANEL / 'apparatus_atom_gate_transfer_independent/selected.parquet',
    GP / 'outputs_v2_vitl_regionfirst_f3_intact_20260925/cohort_photo_audit/selected.parquet',
    GP / 'outputs_v2_vitl_regionfirst_f3_intact_20260925/review_queue_validation/selected.parquet',
    GP / 'outputs_v2_vitl_regionfirst_f3_intact_20260925/photo_review/selected.parquet',
]


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2) + '\n')
    os.replace(tmp, path)


def hash64(a):
    with np.errstate(over='ignore'):
        z = np.asarray(a, np.uint64) ^ SALT
        z = z + np.uint64(0x9e3779b97f4a7c15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)
        return z ^ (z >> np.uint64(31))


def distant(rows, old, distance):
    pos = np.searchsorted(old, rows)
    left = np.maximum(pos - 1, 0)
    right = np.minimum(pos, len(old) - 1)
    return (np.abs(rows - old[left]) > distance) & (np.abs(rows - old[right]) > distance)


def choose(pool, old):
    picked = []
    for src in sorted(pool.source.unique()):
        used_rows = []
        for marked in (True, False):
            used_shards = set()
            q = pool[(pool.source == src) & (pool.marked == marked)].sort_values(
                ['hash_key', 'global_index'])
            count = 0
            for r in q.itertuples():
                g = int(r.global_index)
                if r.embedding_stem in used_shards or not distant(
                        np.array([g]), old, 10)[0]:
                    continue
                if any(abs(g - prior) <= 1000 for prior in used_rows):
                    continue
                picked.append(r._asdict());used_shards.add(r.embedding_stem)
                used_rows.append(g);count += 1
                if count == QUOTA[marked]:
                    break
            assert count == QUOTA[marked], f'{src} marked={marked}: {count}'
    selected = pd.DataFrame(picked)
    assert len(selected) == 96 and selected.global_index.is_unique
    assert selected.groupby(['source', 'marked']).size().to_dict() == {
        (s, m): n for s in pool.source.unique() for m, n in QUOTA.items()}
    assert selected.groupby(['source', 'marked']).embedding_stem.nunique().to_dict() == {
        (s, m): n for s in pool.source.unique() for m, n in QUOTA.items()}
    return selected.sort_values(['source', 'marked', 'hash_key'],
                                ascending=[True, False, True]).reset_index(drop=True)


def battery():
    x = np.arange(1000, dtype=np.int64)
    assert np.array_equal(hash64(x), hash64(x.copy()))
    assert len(np.unique(hash64(x))) == 1000
    assert distant(np.array([10, 12, 100]), np.array([0, 20, 90]), 10).tolist() == [False, False, False]
    assert distant(np.array([110]), np.array([0, 20, 90]), 10).tolist() == [True]
    OUT.mkdir(parents=True, exist_ok=True)
    atomic_json(OUT / 'battery.json', dict(complete=True, checks=4,
        inputs={str(p): sha(p) for p in (SPEC, Path(__file__))}))
    print('within-image selector battery PASS 4')


def select():
    cert = json.loads((OUT / 'battery.json').read_text())
    assert cert['complete'] and cert['inputs'] == {
        str(p): sha(p) for p in (SPEC, Path(__file__))}
    prior, old_paths = N.exclusions()
    files = [*old_paths, *EXTRA]
    for p in EXTRA:
        assert p.exists(), p
        prior.update(pd.read_parquet(p, columns=['global_index']).global_index.astype(int))
    old = np.fromiter(sorted(prior), dtype=np.int64)
    inventory = json.loads((INDEX / 'inventory.json').read_text())
    assert len(inventory) == 2028 and json.loads((PART / 'complete.json').read_text())['complete']
    valid = np.load(INDEX / 'patch_decode_valid.npy', mmap_mode='r')
    assert len(valid) == 16576564
    candidate = []; scanned = {True: 0, False: 0}
    for j, item in enumerate(inventory, 1):
        stem = item['stem']
        q = pd.read_parquet(PART / 'parts' / f'{stem}.parquet',
            columns=['global_index', 'valid_regions', 'capture_bits', 'tunnel_bits'])
        assert len(q) == item['frames']
        assert q.global_index.is_monotonic_increasing
        rows = q.global_index.to_numpy(np.int64)
        assert np.array_equal(rows, np.load(
            N.CODES / f'{stem}.global_index.npy', mmap_mode='r'))
        eligible = (q.valid_regions.to_numpy() == 64) & valid[rows]
        eligible &= distant(rows, old, 10)
        marked = ((q.capture_bits.to_numpy(np.uint64) |
                   q.tunnel_bits.to_numpy(np.uint64)) != 0)
        for flag in (True, False):
            good = rows[eligible & (marked == flag)]
            scanned[flag] += len(good)
            if not len(good):
                continue
            key = hash64(good)
            k = min(QUOTA[flag], len(good))
            ix = np.argpartition(key, k - 1)[:k]
            candidate.append(pd.DataFrame(dict(global_index=good[ix],
                hash_key=key[ix], source=source(stem), embedding_stem=stem,
                marked=flag)))
        if j % 250 == 0:
            print('scanned', j, '/2028', flush=True)
    pool = pd.concat(candidate, ignore_index=True)
    selected = choose(pool, old)
    wanted = set(selected.global_index.astype(int))
    blocks = sorted({g // 131072 for g in wanted})
    cols = ['global_index', 'image_uid', 'source', 'embedding_file',
            'sample_key', 'image_type']
    meta = pd.concat((pd.read_parquet(INDEX / 'metadata' / f'{b:04d}.parquet',
        columns=cols) for b in blocks), ignore_index=True)
    meta = meta[meta.global_index.isin(wanted)]
    assert len(meta) == 96 and meta.image_uid.is_unique
    selected = selected.merge(meta, on=['global_index', 'source'], validate='one_to_one')
    assert (selected.embedding_file.str.removesuffix('.pt') == selected.embedding_stem).all()
    target = OUT / 'selected.parquet'
    if target.exists():
        # A specification clarification must never silently redraw a panel.
        old_selected = pd.read_parquet(target)
        pd.testing.assert_frame_equal(selected, old_selected, check_exact=True)
    else:
        selected.to_parquet(target, index=False)
    atomic_json(OUT / 'selection_complete.json', dict(complete=True,
        photos=96, sources=8, marked_per_source=8, zero_bit_per_source=4,
        shards=int(selected.embedding_stem.nunique()), scanned={str(k): v for k,v in scanned.items()},
        prior_rows=len(prior), salt_hex=f'{int(SALT):016x}',
        inputs={str(p): sha(p) for p in (SPEC, Path(__file__),
            INDEX / 'inventory.json', PART / 'complete.json', *files)},
        selected_sha256=sha(OUT / 'selected.parquet'),
        scope='Source/old-bit stratified exact-row challenge, selected before new photo or atom-score reading'))
    print('selected', len(selected), 'photos across', selected.embedding_stem.nunique(), 'shards')


def grid(photo):
    image = photo.convert('RGB').resize((448, 448), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(str(FONT), 16)
    for cell in range(64):
        y, x = divmod(cell, 8)
        draw.rectangle((x*56, y*56, x*56+55, y*56+55), outline='white', width=2)
        draw.text((x*56+2, y*56+2), str(cell), fill='white',
                  stroke_fill='black', stroke_width=2, font=font)
    return image


def render():
    r = json.loads((OUT / 'selection_complete.json').read_text())
    assert r['complete'] and r['photos'] == 96
    assert sha(OUT / 'selected.parquet') == r['selected_sha256']
    selected = pd.read_parquet(OUT / 'selected.parquet')
    R.BASE = OUT
    provenance = R.photo_cache(selected)
    assert len(provenance) == 96
    grids = OUT / 'numbered_grids';grids.mkdir(exist_ok=True)
    products = {}
    for row in selected.itertuples():
        inp = OUT / 'images' / f'{row.image_uid}.jpg'
        with Image.open(inp) as im:
            p = grids / f'g{row.global_index}.jpg'
            grid(im).save(p, quality=95)
        products[p.name] = sha(p)
    for src, group in selected.groupby('source'):
        canvas = Image.new('RGB', (4*226, 3*254), 'white')
        draw = ImageDraw.Draw(canvas)
        for j, row in enumerate(group.sort_values(['marked','hash_key'],
                ascending=[False,True]).itertuples()):
            with Image.open(OUT / 'images' / f'{row.image_uid}.jpg') as im:
                canvas.paste(im.convert('RGB'), ((j%4)*226,(j//4)*254))
            draw.text(((j%4)*226+2,(j//4)*254+230),
                      f'g{row.global_index}', fill='black')
        target = OUT / f'{src}.jpg';canvas.save(target,quality=94)
        products[target.name] = sha(target)
    atomic_json(OUT / 'render_complete.json', dict(complete=True,photos=96,sources=8,
        selection_sha256=sha(OUT / 'selected.parquet'),
        renderer_sha256=sha(Path(R.__file__)),
        original_photo_provenance=provenance,
        numbered_grids=96, products=products,
        scope='Blind exact-original and numbered-grid cards; old-bit strata hidden on cards'))
    print('rendered', len(provenance), 'photos and numbered grids')


if __name__ == '__main__':
    assert len(sys.argv) == 2 and sys.argv[1] in ('battery', 'select', 'render')
    {'battery': battery, 'select': select, 'render': render}[sys.argv[1]]()
