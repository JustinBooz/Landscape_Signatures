#!/usr/bin/env python3
"""Fresh cross-source capture-cell photographs, exact original row identity."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

import audit_full_corpus_tunnel_candidates as T

ROOT, GP, BASE, INDEX = T.ROOT, T.GP, T.BASE, T.INDEX
SPEC = ROOT / 'v2/full_corpus_capture_part_audit_20260924.md'
OUT = BASE / 'capture_photo_audit'


def select():
    held = set(pd.read_parquet(T.REF, columns=['global_index']).global_index)
    held.update(pd.read_parquet(T.TUN, columns=['global_index']).global_index)
    held.update(pd.read_parquet(T.FIT, columns=['global_index']).global_index)
    held.update(pd.read_parquet(BASE / 'fresh_photo_audit/selected.parquet',
                                columns=['global_index']).global_index)
    assert len(held) == 4379
    inventory = json.loads((INDEX / 'inventory.json').read_text())
    candidates = []
    for item in inventory:
        stem = item['stem']
        d = pd.read_parquet(BASE / 'parts' / f'{stem}.parquet',
            columns=['global_index', 'valid_regions', 'capture_cells',
                     'tunnel_cells', 'capture_bits'])
        assert len(d) == item['frames']
        d = d[(d.valid_regions == 64) & ~d.global_index.isin(held)]
        for stratum, condition, number in (
            ('localized_capture', d.capture_cells.between(1, 16) &
             (d.tunnel_cells < 8), 4),
            ('zero_both', (d.capture_cells == 0) & (d.tunnel_cells == 0), 2),
        ):
            q = d[condition].copy()
            if q.empty:
                continue
            q['hash_key'] = T.hash64(q.global_index.to_numpy() + np.uint64(137))
            q = q.nsmallest(min(number, len(q)), 'hash_key')
            q['source'] = T.source(stem)
            q['stratum'] = stratum
            candidates.append(q)
    pool = pd.concat(candidates, ignore_index=True)
    high = pool[pool.stratum == 'localized_capture'].sort_values(
        ['hash_key', 'global_index']).groupby('source').head(4)
    zero = pool[pool.stratum == 'zero_both'].sort_values(
        ['hash_key', 'global_index']).groupby('source').head(2)
    selected = pd.concat((high, zero), ignore_index=True)
    assert len(selected) == 48 and selected.global_index.is_unique
    assert selected.groupby(['source', 'stratum']).size().eq(
        selected.stratum.map({'localized_capture': 4, 'zero_both': 2}).groupby(
            [selected.source, selected.stratum]).first()).all()
    assert not (set(selected.global_index) & held)
    return selected.sort_values(['source', 'stratum', 'hash_key']).reset_index(drop=True)


def metadata(selected):
    wanted = set(map(int, selected.global_index))
    cols = ['global_index', 'image_uid', 'source', 'embedding_file',
            'sample_key', 'image_type']
    parts = []
    for block in sorted({g // 131072 for g in wanted}):
        m = pd.read_parquet(INDEX / 'metadata' / f'{block:04d}.parquet', columns=cols)
        parts.append(m[m.global_index.isin(wanted)])
    meta = pd.concat(parts, ignore_index=True)
    assert len(meta) == 48 and meta.global_index.is_unique
    return selected.merge(meta, on=['global_index', 'source'], validate='one_to_one')


def render(selected, photos):
    sheets = {}
    for src, group in selected.groupby('source'):
        group = pd.concat((group[group.stratum == 'localized_capture'].sort_values('hash_key'),
                           group[group.stratum == 'zero_both'].sort_values('hash_key')))
        assert len(group) == 6
        canvas = Image.new('RGB', (3 * 256, 2 * 264), 'white')
        draw = ImageDraw.Draw(canvas)
        for j, row in enumerate(group.itertuples()):
            x, y = (j % 3) * 256, (j // 3) * 264
            im = photos[row.image_uid].convert('RGBA')
            overlay = Image.new('RGBA', (224, 224), (0, 0, 0, 0))
            od = ImageDraw.Draw(overlay)
            bits = int(row.capture_bits)
            for cell in range(64):
                if bits & (1 << cell):
                    cx, cy = cell % 8, cell // 8
                    od.rectangle((cx*28, cy*28, cx*28+27, cy*28+27),
                                 fill=(255, 0, 0, 96), outline=(255, 30, 0, 180))
            canvas.paste(Image.alpha_composite(im, overlay).convert('RGB'), (x, y))
            draw.text((x+3, y+228), f'{row.stratum}  n={int(row.capture_cells)}', fill='black')
            draw.text((x+3, y+244), f'g{int(row.global_index)}', fill='black')
        name = f'{src}.jpg'
        canvas.save(OUT / name, quality=92)
        sheets[name] = T.sha(OUT / name)
    return sheets


def main():
    OUT.mkdir(exist_ok=True)
    selected = metadata(select())
    selected.to_parquet(OUT / 'selected.parquet', index=False)
    photos, provenance = T.images(selected)
    (OUT / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    sheets = render(selected, photos)
    report = dict(complete=True, photos=len(selected), sources=8,
        strata={f'{a}:{b}': int(n) for (a, b), n in
                selected.groupby(['source', 'stratum']).size().items()},
        inputs={str(p): T.sha(p) for p in (SPEC, Path(__file__),
            BASE / 'complete.json', BASE / 'fresh_photo_audit/complete.json',
            INDEX / 'inventory.json', T.REF, T.TUN, T.FIT)},
        products={'selected.parquet': T.sha(OUT / 'selected.parquet'),
                  'provenance.json': T.sha(OUT / 'provenance.json'), **sheets},
        scope='Fresh source-balanced capture-part photographs; no certified mask.')
    (OUT / 'complete.json').write_text(json.dumps(report, indent=2) + '\n')
    print('rendered', len(selected), 'fresh capture-part photos')


if __name__ == '__main__':
    main()
