#!/usr/bin/env python3
"""Fresh, source-balanced photographs for whole-corpus tunnel candidate review."""
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

import sys
ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / 'graph_pipeline'
sys.path.insert(0, str(GP))
sys.path.insert(0, str(ROOT / 'scripts/one_off'))
from summarize_full_corpus_region_evidence import source
from s37c_region_crop_select import square518
import corpus_tars

BASE = GP / 'outputs_v2_vitl_tunnel_filtered_20260924/full_corpus_region_evidence/part_index'
INDEX = GP / 'outputs_v2_7b/landscape_signal_index_20260923'
REF = GP / 'outputs_v2_7b/landscape_filter_20260923/reference.parquet'
TUN = GP / 'outputs_v2_vitl_tunnel_filtered_20260924/tunnel_structural_challenge/full_photo_review/selection.parquet'
FIT = GP / 'outputs_v2_vitl_tunnel_filtered_20260924/source_balanced_region_context/selected_images.parquet'
SPEC = ROOT / 'v2/full_corpus_tunnel_candidate_audit_20260924.md'
OUT = BASE / 'fresh_photo_audit'
SEED = np.uint64(20260924)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def hash64(a):
    """Seeded SplitMix64 permutation, independent of read/chunk order."""
    with np.errstate(over='ignore'):
        z = np.asarray(a, np.uint64) + SEED + np.uint64(0x9e3779b97f4a7c15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)
        return z ^ (z >> np.uint64(31))


def select():
    assert json.loads((BASE / 'complete.json').read_text())['complete']
    held = set(pd.read_parquet(REF, columns=['global_index']).global_index)
    held.update(pd.read_parquet(TUN, columns=['global_index']).global_index)
    held.update(pd.read_parquet(FIT, columns=['global_index']).global_index)
    assert len(held) == 4299
    inventory = json.loads((INDEX / 'inventory.json').read_text())
    candidates = []
    for item in inventory:
        stem = item['stem']
        d = pd.read_parquet(BASE / 'parts' / f'{stem}.parquet',
                            columns=['global_index', 'valid_regions',
                                     'tunnel_cells', 'tunnel_bits'])
        assert len(d) == item['frames']
        d = d[(d.valid_regions == 64) & ~d.global_index.isin(held)]
        for stratum, predicate, number in (
            ('eight_plus', d.tunnel_cells >= 8, 6),
            ('zero', d.tunnel_cells == 0, 4),
        ):
            q = d[predicate].copy()
            if q.empty:
                continue
            q['hash_key'] = hash64(q.global_index.to_numpy())
            q = q.nsmallest(min(number, len(q)), 'hash_key')
            q['source'] = source(stem)
            q['stratum'] = stratum
            candidates.append(q)
    pool = pd.concat(candidates, ignore_index=True)
    selected = pool.sort_values(['hash_key', 'global_index']).groupby(
        ['source', 'stratum'], group_keys=False).head(6)
    selected = pd.concat((selected[selected.stratum == 'eight_plus'],
                          selected[selected.stratum == 'zero'].sort_values(
                              ['hash_key', 'global_index']).groupby('source').head(4)))
    assert len(selected) == 80 and selected.global_index.is_unique
    assert selected.groupby(['source', 'stratum']).size().eq(
        selected.stratum.map({'eight_plus': 6, 'zero': 4}).groupby(
            [selected.source, selected.stratum]).first()).all()
    assert not (set(selected.global_index) & held)
    return selected.sort_values(['source', 'stratum', 'hash_key']).reset_index(drop=True)


def metadata(selected):
    wanted = set(map(int, selected.global_index))
    blocks = sorted({g // 131072 for g in wanted})
    cols = ['global_index', 'image_uid', 'source', 'embedding_file',
            'sample_key', 'image_type']
    parts = []
    for block in blocks:
        m = pd.read_parquet(INDEX / 'metadata' / f'{block:04d}.parquet', columns=cols)
        parts.append(m[m.global_index.isin(wanted)])
    meta = pd.concat(parts, ignore_index=True)
    assert len(meta) == 80 and meta.global_index.is_unique
    return selected.merge(meta, on=['global_index', 'source'], validate='one_to_one')


def images(selected):
    photos = {}
    provenance = []
    cols = ['image_uid', 'embedding_file', 'sample_key', 'image_type']
    for file, group in selected[cols].groupby('embedding_file'):
        tar, path, status = corpus_tars.open_tar(embedding_file=file)
        with tar:
            for row in group.itertuples():
                member = corpus_tars.member_name(row)
                handle = tar.extractfile(member)
                assert handle is not None, (file, member)
                raw = handle.read()
                with Image.open(io.BytesIO(raw)) as im:
                    photos[row.image_uid] = square518(im.convert('RGB')).resize((224, 224))
                provenance.append(dict(image_uid=row.image_uid,
                    embedding_file=file, archive=str(path), resolver_status=status,
                    member=member, source_sha256=hashlib.sha256(raw).hexdigest()))
    assert set(photos) == set(selected.image_uid)
    return photos, provenance


def render(selected, photos):
    products = {}
    for src, group in selected.groupby('source'):
        group = pd.concat((group[group.stratum == 'eight_plus'].sort_values('hash_key'),
                           group[group.stratum == 'zero'].sort_values('hash_key')))
        assert len(group) == 10
        canvas = Image.new('RGB', (5 * 256, 2 * 264), 'white')
        draw = ImageDraw.Draw(canvas)
        for j, row in enumerate(group.itertuples()):
            x, y = (j % 5) * 256, (j // 5) * 264
            im = photos[row.image_uid].convert('RGBA')
            mask = Image.new('RGBA', (224, 224), (0, 0, 0, 0))
            md = ImageDraw.Draw(mask)
            bits = int(row.tunnel_bits)
            for cell in range(64):
                if bits & (1 << cell):
                    cx, cy = cell % 8, cell // 8
                    md.rectangle((cx*28, cy*28, cx*28+27, cy*28+27),
                                 fill=(255, 0, 0, 96), outline=(255, 30, 0, 180))
            canvas.paste(Image.alpha_composite(im, mask).convert('RGB'), (x, y))
            draw.text((x+3, y+228), f'{row.stratum}  n={int(row.tunnel_cells)}', fill='black')
            draw.text((x+3, y+244), f'g{int(row.global_index)}', fill='black')
        name = f'{src}.jpg'
        canvas.save(OUT / name, quality=92)
        products[name] = sha(OUT / name)
    return products


def main():
    OUT.mkdir(exist_ok=True)
    selected = metadata(select())
    selected.to_parquet(OUT / 'selected.parquet', index=False)
    photos, provenance = images(selected)
    (OUT / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    sheets = render(selected, photos)
    report = dict(complete=True, photos=len(selected), sources=8,
        strata=selected.groupby(['source', 'stratum']).size().to_dict(),
        inputs={str(p): sha(p) for p in (SPEC, Path(__file__),
            BASE / 'complete.json', INDEX / 'inventory.json', REF, TUN, FIT)},
        products={'selected.parquet': sha(OUT / 'selected.parquet'),
                  'provenance.json': sha(OUT / 'provenance.json'), **sheets},
        scope='Fresh source-balanced candidate photographs, not a mask or precision estimate.')
    # JSON object keys must be strings, not source/stratum tuples.
    report['strata'] = {f'{a}:{b}': int(n) for (a, b), n in report['strata'].items()}
    (OUT / 'complete.json').write_text(json.dumps(report, indent=2) + '\n')
    print('rendered', len(selected), 'fresh candidate/control photos')


if __name__ == '__main__':
    main()
