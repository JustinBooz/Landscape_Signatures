#!/usr/bin/env python3
"""Canonical-archive contact sheet for structural tunnel challenge positives."""
import hashlib
import html
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / 'graph_pipeline'
sys.path.insert(0, str(GP))
import corpus_tars
from s37c_region_crop_select import square518

BASE = GP / 'outputs_v2_vitl_tunnel_filtered_20260924/tunnel_structural_challenge'
OUT = BASE / 'photographs'
SPEC = ROOT / 'v2/tunnel_structural_challenge_20260924.md'
SOURCES = ['apple', 'google', 'mapillary_sequence']


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    receipt = json.loads((BASE / 'complete.json').read_text())
    assert receipt['complete'] and sha(BASE / 'groups.parquet') == receipt['products']['groups.parquet']
    groups = pd.read_parquet(BASE / 'groups.parquet')
    positives = groups[groups.structural_positive & groups.source.isin(SOURCES)].copy()
    positives['hash'] = positives.image_uid.map(lambda s: hashlib.sha256(str(s).encode()).hexdigest())
    uids = positives.image_uid.tolist()
    meta = pd.read_parquet(ROOT / 'v2_data/caption_campaign/images_manifest.parquet',
                           filters=[('image_uid','in',uids)])
    assert meta.image_uid.is_unique and set(meta.image_uid) == set(uids)
    assert meta.identity_ok.all() and meta.usable.all()
    frame = positives.merge(meta[['image_uid','embedding_file','row','sample_key','image_type',
                                  'image_path','lv95_easting','lv95_northing']],
                            on='image_uid', validate='one_to_one')
    selected = []
    for source in SOURCES:
        seen_cells = set()
        for row in frame[frame.source == source].sort_values('hash').itertuples():
            cell = (int(row.lv95_easting // 1000),int(row.lv95_northing // 1000))
            if cell in seen_cells:
                continue
            seen_cells.add(cell)
            selected.append(row)
            if len([r for r in selected if r.source == source]) == 4:
                break
        assert len([r for r in selected if r.source == source]) == 4
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT / 'images').mkdir(exist_ok=True)
    selection = pd.DataFrame([dict(image_uid=r.image_uid, source=r.source,
                    global_index=int(r.global_index), structural_models=int(r.structural_models),
                    broad_models=int(r.broad_models), embedding_file=r.embedding_file,
                    row=int(r.row), lv95_easting=float(r.lv95_easting),
                    lv95_northing=float(r.lv95_northing)) for r in selected])
    selection.to_parquet(OUT / 'selection.parquet',index=False)
    buckets = defaultdict(list)
    for r in selected:
        buckets[r.embedding_file].append(r)
    image_records = []
    for file, rows in sorted(buckets.items()):
        wanted = {corpus_tars.member_name(r):r for r in rows}
        assert len(wanted) == len(rows)
        tar, path, status = corpus_tars.open_tar(embedding_file=file)
        with tar:
            for member in tar:
                if member.name not in wanted:
                    continue
                row = wanted.pop(member.name)
                raw = tar.extractfile(member).read()
                cache = Path(row.image_path)
                assert cache.exists() and raw == cache.read_bytes(), row.image_uid
                target = OUT / 'images' / f'{row.image_uid}.jpg'
                with Image.open(io.BytesIO(raw)) as im:
                    crop = square518(im.convert('RGB'))
                    crop.thumbnail((320,320))
                    crop.save(target,quality=91)
                image_records.append(dict(image_uid=row.image_uid, archive=str(path),
                            member=member.name, resolver_status=status,
                            source_sha256=hashlib.sha256(raw).hexdigest(),
                            rendered_sha256=sha(target), cache_bytes_equal=True))
                if not wanted:
                    break
        assert not wanted
    assert len(image_records) == 12
    (OUT / 'image_provenance.json').write_text(json.dumps(image_records,indent=2)+'\n')
    sheet = Image.new('RGB',(1280,3*380),'white')
    draw = ImageDraw.Draw(sheet)
    cards = []
    for i,row in selection.iterrows():
        x,y = (i%4)*320,(i//4)*380
        with Image.open(OUT/'images'/f'{row.image_uid}.jpg') as im:
            sheet.paste(im,(x,y))
        label = f'{row.source} | {row.image_uid[:17]}'
        draw.text((x+4,y+324),label,fill='black')
        draw.text((x+4,y+344),f'models: {row.structural_models}/4',fill='black')
        cards.append(f'<figure><img src="images/{html.escape(row.image_uid)}.jpg"><figcaption>'
                     f'{html.escape(row.source)} · {html.escape(row.image_uid)} · '
                     f'{row.structural_models}/4 structural caption models</figcaption></figure>')
    sheet.save(OUT/'contact_sheet.jpg',quality=91)
    (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Structural tunnel challenge photographs</title>'
        '<style>body{font:16px system-ui;background:#f6f4ef;margin:30px}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}figure{margin:0;background:white;padding:8px}img{width:100%}figcaption{font-size:12px;overflow-wrap:anywhere}</style>'
        '<h1>Structural tunnel-caption challenge</h1><p>Four deterministic canonical archive photographs each from Apple, Google and Mapillary sequence. Source/caption-selected examples, not a prevalence sample or ground truth.</p><div class="grid">'
        + ''.join(cards) + '</div>')
    products = {n:sha(OUT/n) for n in ['selection.parquet','image_provenance.json','contact_sheet.jpg','index.html']}
    result = dict(complete=True,selected=len(selection),per_source=4,
                  source_receipt_sha256=sha(BASE/'complete.json'),products=products,
                  inputs={str(p):sha(p) for p in [BASE/'complete.json',BASE/'groups.parquet',SPEC,Path(__file__)]},
                  scope='Deterministic caption-selected canonical photos; visual review required.')
    (OUT/'complete.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Rendered structural challenge',len(selection))


if __name__ == '__main__':
    main()
