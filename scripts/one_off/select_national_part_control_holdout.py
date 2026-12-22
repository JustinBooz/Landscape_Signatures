#!/usr/bin/env python3
"""Freeze a source-balanced, all-shard photo holdout for part controls."""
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
import render_mixed_atom_independent_challenge as R
from summarize_full_corpus_region_evidence import source

INDEX = GP / 'outputs_v2_7b/landscape_signal_index_20260923'
CODES = GP / 'outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv/codes'
PANEL = GP / 'outputs_v2_vitl_regionfirst_f3_intact_20260925/landscape_role_extremes'
OUT = PANEL / 'national_part_control_holdout'
SPEC = ROOT / 'v2/national_part_control_holdout_20260925.md'
SEED = np.uint64(2026092501)
N_PER_SOURCE = 12


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2) + '\n')
    tmp.replace(path)


def hash64(a):
    with np.errstate(over='ignore'):
        z = np.asarray(a, np.uint64) + SEED + np.uint64(0x9e3779b97f4a7c15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)
        return z ^ (z >> np.uint64(31))


def exclusions():
    files = [
        PANEL / 'selected.parquet',
        PANEL / 'mixed_atom_independent_challenge/selected.parquet',
        PANEL / 'bottom_connected_holdout/selected.parquet',
        GP / 'outputs_v2_vitl_tunnel_filtered_20260924/source_balanced_region_context/selected_images.parquet',
        GP / 'outputs_v2_7b/landscape_filter_20260923/reference.parquet',
        GP / 'outputs_v2_vitl_tunnel_filtered_20260924/tunnel_structural_challenge/full_photo_review/selection.parquet',
    ]
    held = set()
    for path in files:
        assert path.exists(), path
        held.update(pd.read_parquet(path, columns=['global_index']).global_index.astype(int))
    return held, files


def battery():
    x = np.arange(1000, dtype=np.int64)
    assert np.array_equal(hash64(x), hash64(x.copy()))
    assert len(np.unique(hash64(x))) == len(x)
    assert source('fov90__corrected-google-000001') == 'google'
    OUT.mkdir(exist_ok=True)
    write_json(OUT / 'battery.json', dict(complete=True, checks=3,
        inputs={str(p): sha(p) for p in (SPEC, Path(__file__))}))
    print('national part-control selector battery PASS 3')


def select():
    cert = json.loads((OUT / 'battery.json').read_text())
    assert cert['complete'] and cert['inputs'] == {
        str(p): sha(p) for p in (SPEC, Path(__file__))}
    held, exclude_files = exclusions()
    held_array = np.fromiter(sorted(held), dtype=np.int64)
    inventory = json.loads((INDEX / 'inventory.json').read_text())
    assert len(inventory) == 2028 and sum(x['frames'] for x in inventory) == 16576564
    valid = np.load(INDEX / 'patch_decode_valid.npy', mmap_mode='r')
    assert len(valid) == 16576564
    candidates = []
    scanned = 0
    for j, item in enumerate(inventory, 1):
        stem = item['stem']
        rows = np.load(CODES / f'{stem}.global_index.npy', mmap_mode='r')
        assert len(rows) == item['frames']
        good = valid[rows].astype(bool)
        good &= ~np.isin(rows, held_array)
        eligible = np.asarray(rows[good], np.int64)
        scanned += len(eligible)
        if not len(eligible):
            continue
        hashes = hash64(eligible)
        k = min(N_PER_SOURCE, len(eligible))
        indices = np.argpartition(hashes, k - 1)[:k]
        candidates.append(pd.DataFrame(dict(global_index=eligible[indices],
            hash_key=hashes[indices], source=source(stem), embedding_stem=stem)))
        if j % 250 == 0:
            print(f'scanned {j}/2028 shards', flush=True)
    pool = pd.concat(candidates, ignore_index=True)
    selected = pool.sort_values(['source', 'hash_key', 'global_index']).groupby(
        'source', group_keys=False).head(N_PER_SOURCE).copy()
    assert len(selected) == 8 * N_PER_SOURCE
    assert selected.global_index.is_unique
    assert selected.groupby('source').size().eq(N_PER_SOURCE).all()
    assert not selected.global_index.isin(held).any()
    wanted = set(selected.global_index.astype(int))
    cols = ['global_index', 'image_uid', 'source', 'embedding_file',
            'sample_key', 'image_type']
    blocks = sorted({g // 131072 for g in wanted})
    meta = pd.concat((pd.read_parquet(INDEX / 'metadata' / f'{block:04d}.parquet',
                                     columns=cols) for block in blocks), ignore_index=True)
    meta = meta[meta.global_index.isin(wanted)]
    assert len(meta) == len(selected) and meta.global_index.is_unique
    selected = selected.merge(meta, on=['global_index', 'source'], validate='one_to_one')
    assert selected.image_uid.is_unique
    assert (selected.embedding_file.str.removesuffix('.pt') == selected.embedding_stem).all()
    selected = selected.sort_values(['source', 'hash_key', 'global_index']).reset_index(drop=True)
    selected.to_parquet(OUT / 'selected.parquet', index=False)
    write_json(OUT / 'selection_complete.json', dict(complete=True,
        population=16576564, decoded=int(valid.sum()), candidates=scanned,
        photos=len(selected), sources=8, per_source=N_PER_SOURCE,
        selected_shards=int(selected.embedding_stem.nunique()),
        inputs={str(p): sha(p) for p in (SPEC, Path(__file__),
            INDEX / 'inventory.json', INDEX / 'patch_decode_valid.npy', *exclude_files)},
        selected_sha256=sha(OUT / 'selected.parquet'),
        scope='All-shard hash selection without image/atom/model/geodata scores'))
    print('selected 96 national part-control photos', flush=True)


def render():
    receipt = json.loads((OUT / 'selection_complete.json').read_text())
    assert receipt['complete'] and receipt['photos'] == 96
    assert sha(OUT / 'selected.parquet') == receipt['selected_sha256']
    selected = pd.read_parquet(OUT / 'selected.parquet')
    R.BASE = OUT
    provenance = R.photo_cache(selected)
    assert len(provenance) == 96
    products = {}
    for src, group in selected.groupby('source'):
        canvas = Image.new('RGB', (4 * 226, 3 * 254), 'white')
        draw = ImageDraw.Draw(canvas)
        for j, row in enumerate(group.sort_values('hash_key').itertuples()):
            with Image.open(OUT / 'images' / f'{row.image_uid}.jpg') as im:
                canvas.paste(im.convert('RGB'), ((j % 4) * 226, (j // 4) * 254))
            draw.text(((j % 4) * 226 + 2, (j // 4) * 254 + 230),
                      f'g{row.global_index}', fill='black')
        target = OUT / f'{src}.jpg'
        canvas.save(target, quality=94)
        products[target.name] = sha(target)
    write_json(OUT / 'render_complete.json', dict(complete=True, photos=96,
        sources=8, selection_sha256=sha(OUT / 'selected.parquet'),
        renderer_sha256=sha(Path(R.__file__)),
        original_photo_provenance=provenance, products=products,
        scope='Exact originals for blind part-control review'))
    print('rendered 96 national originals', flush=True)


if __name__ == '__main__':
    assert len(sys.argv) == 2 and sys.argv[1] in ('battery', 'select', 'render')
    {'battery': battery, 'select': select, 'render': render}[sys.argv[1]]()
