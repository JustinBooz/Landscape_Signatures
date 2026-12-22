#!/usr/bin/env python3
"""Fresh 96-photo, source-balanced region-first axis-fit review panel."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

import audit_full_corpus_tunnel_candidates as T

ROOT, GP, PART, INDEX = T.ROOT, T.GP, T.BASE, T.INDEX
OUT = GP / 'outputs_v2_vitl_tunnel_filtered_20260924/region_first_exterior_sensitivity/photo_review'
SPEC = ROOT / 'v2/region_first_cohort_photo_review_20260924.md'


def held_rows():
    paths = (T.REF, T.TUN, T.FIT,
        PART / 'fresh_photo_audit/selected.parquet',
        PART / 'capture_photo_audit/selected.parquet')
    held = set()
    for p in paths:
        held.update(pd.read_parquet(p, columns=['global_index']).global_index)
    assert len(held) == 4427
    return held, paths


def select():
    held, _ = held_rows()
    inventory = json.loads((INDEX / 'inventory.json').read_text())
    pool = []
    for item in inventory:
        stem = item['stem']
        d = pd.read_parquet(PART / 'parts' / (stem+'.parquet'),
            columns=['global_index','valid_regions','capture_bits',
                     'tunnel_bits','capture_cells','tunnel_cells'])
        d = d[(d.valid_regions == 64) & ~d.global_index.isin(held)].copy()
        union = np.bitwise_or(d.capture_bits.to_numpy(np.uint64),
                              d.tunnel_bits.to_numpy(np.uint64))
        count = np.unpackbits(union.view(np.uint8).reshape(-1,8),
                              axis=1, bitorder='little').sum(1)
        d['marked_cells'] = count
        for stratum, predicate in (
            ('zero_both', d.marked_cells == 0),
            ('marked_1_16', d.marked_cells.between(1,16) &
             (d.tunnel_cells < 8)),
        ):
            q = d[predicate].copy()
            if q.empty:
                continue
            q['hash_key'] = T.hash64(q.global_index.to_numpy(np.uint64)
                                    + np.uint64(20261001))
            q = q.nsmallest(min(6,len(q)), 'hash_key')
            q['source'] = T.source(stem)
            q['stratum'] = stratum
            pool.append(q)
    d = pd.concat(pool, ignore_index=True)
    chosen = d.sort_values(['hash_key','global_index']).groupby(
        ['source','stratum'], group_keys=False).head(6)
    assert len(chosen) == 96 and chosen.global_index.is_unique
    assert chosen.groupby(['source','stratum']).size().eq(6).all()
    assert not (set(chosen.global_index) & held)
    return chosen.sort_values(['source','stratum','hash_key']).reset_index(drop=True)


def metadata(selected):
    wanted = set(map(int, selected.global_index))
    cols = ['global_index','image_uid','source','embedding_file',
            'sample_key','image_type']
    parts = []
    for block in sorted({g//131072 for g in wanted}):
        meta = pd.read_parquet(INDEX / 'metadata' / f'{block:04d}.parquet',
                               columns=cols)
        parts.append(meta[meta.global_index.isin(wanted)])
    meta = pd.concat(parts, ignore_index=True)
    assert len(meta) == 96 and meta.global_index.is_unique
    return selected.merge(meta, on=['global_index','source'], validate='one_to_one')


def render(selected, photos):
    sheets = {}
    for src, group in selected.groupby('source'):
        group = pd.concat((group[group.stratum == 'zero_both'].sort_values('hash_key'),
                           group[group.stratum == 'marked_1_16'].sort_values('hash_key')))
        assert len(group) == 12
        canvas = Image.new('RGB', (4*256,3*264), 'white')
        draw = ImageDraw.Draw(canvas)
        for j, row in enumerate(group.itertuples()):
            x, y = (j%4)*256, (j//4)*264
            im = photos[row.image_uid].convert('RGBA')
            overlay = Image.new('RGBA',(224,224),(0,0,0,0))
            od = ImageDraw.Draw(overlay)
            for cell in range(64):
                cap = bool(int(row.capture_bits) & (1<<cell))
                tun = bool(int(row.tunnel_bits) & (1<<cell))
                if not (cap or tun):
                    continue
                color = ((195,0,195,95) if cap and tun else
                         ((255,0,0,95) if cap else (0,130,255,95)))
                cx,cy = cell%8,cell//8
                od.rectangle((cx*28,cy*28,cx*28+27,cy*28+27),
                             fill=color, outline=color[:3]+(190,))
            canvas.paste(Image.alpha_composite(im,overlay).convert('RGB'),(x,y))
            draw.text((x+3,y+228),f'{row.stratum}  n={int(row.marked_cells)}',
                      fill='black')
            draw.text((x+3,y+244),f'g{int(row.global_index)}',fill='black')
        name = f'{src}.jpg'
        canvas.save(OUT/name,quality=93)
        sheets[name] = T.sha(OUT/name)
    return sheets


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    selected = metadata(select())
    selected.to_parquet(OUT/'selected.parquet',index=False)
    photos,provenance = T.images(selected)
    (OUT/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    sheets = render(selected,photos)
    _,held_paths = held_rows()
    report = dict(complete=True,photos=len(selected),sources=8,
        strata={f'{a}:{b}':int(n) for (a,b),n in
                selected.groupby(['source','stratum']).size().items()},
        inputs={str(p):T.sha(p) for p in (
            SPEC,Path(__file__),PART/'complete.json',INDEX/'inventory.json',
            *held_paths)},
        products={'selected.parquet':T.sha(OUT/'selected.parquet'),
                  'provenance.json':T.sha(OUT/'provenance.json'),**sheets},
        scope='Independent source-balanced photo adequacy panel; not national prevalence')
    (OUT/'complete.json').write_text(json.dumps(report,indent=2)+'\n')
    print('rendered region-first photo panel',len(selected),flush=True)


if __name__ == '__main__':
    main()
