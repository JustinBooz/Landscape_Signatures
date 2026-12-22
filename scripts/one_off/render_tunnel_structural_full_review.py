#!/usr/bin/env python3
"""Resumable canonical-archive rendering for all 75 structural tunnel candidates."""
import hashlib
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
OUT = BASE / 'full_photo_review'
SPEC = ROOT / 'v2/tunnel_structural_full_photo_review_20260924.md'
SOURCES = ('apple', 'google', 'mapillary_sequence')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    base_receipt = json.loads((BASE / 'complete.json').read_text())
    assert base_receipt['complete'] and sha(BASE / 'groups.parquet') == base_receipt['products']['groups.parquet']
    groups = pd.read_parquet(BASE / 'groups.parquet')
    positives = groups[groups.structural_positive & groups.source.isin(SOURCES)].copy()
    assert len(positives) == 75 and positives.image_uid.is_unique
    meta = pd.read_parquet(ROOT / 'v2_data/caption_campaign/images_manifest.parquet',
                           filters=[('image_uid', 'in', positives.image_uid.tolist())])
    assert meta.image_uid.is_unique and set(meta.image_uid) == set(positives.image_uid)
    assert meta.identity_ok.all() and meta.usable.all()
    cols = ['image_uid', 'embedding_file', 'sample_key', 'image_type', 'image_path']
    frame = positives.merge(meta[cols], on='image_uid', validate='one_to_one')
    frame = frame.sort_values(['source', 'image_uid']).reset_index(drop=True)
    OUT.mkdir(exist_ok=True)
    (OUT / 'images').mkdir(exist_ok=True)
    (OUT / 'parts').mkdir(exist_ok=True)
    frame[['image_uid', 'source', 'global_index', 'embedding_file', 'sample_key',
           'image_type', 'image_path']].to_parquet(OUT / 'selection.parquet', index=False)
    by_file = defaultdict(list)
    for row in frame.itertuples():
        by_file[row.embedding_file].append(row)
    all_records = []
    for file, rows in sorted(by_file.items()):
        stem = file.removesuffix('.pt')
        part = OUT / 'parts' / f'{stem}.json'
        if part.exists():
            p = json.loads(part.read_text())
            if (p.get('stem') == stem and p.get('uids') == sorted(r.image_uid for r in rows)
                    and all((OUT/'images'/f"{r['image_uid']}.jpg").exists()
                            and sha(OUT/'images'/f"{r['image_uid']}.jpg") == r['rendered_sha256']
                            for r in p['records'])):
                all_records.extend(p['records'])
                continue
        wanted = {corpus_tars.member_name(r): r for r in rows}
        assert len(wanted) == len(rows)
        tar, path, status = corpus_tars.open_tar(embedding_file=file)
        records = []
        with tar:
            for member in tar:
                if member.name not in wanted:
                    continue
                row = wanted.pop(member.name)
                raw = tar.extractfile(member).read()
                assert raw == Path(row.image_path).read_bytes(), row.image_uid
                target = OUT / 'images' / f'{row.image_uid}.jpg'
                with Image.open(io.BytesIO(raw)) as im:
                    crop = square518(im.convert('RGB'))
                    crop.thumbnail((256, 256))
                    crop.save(target, quality=90)
                records.append(dict(image_uid=row.image_uid, source=row.source,
                                    archive=str(path), member=member.name,
                                    resolver_status=status, source_sha256=hashlib.sha256(raw).hexdigest(),
                                    rendered_sha256=sha(target), cache_bytes_equal=True))
                if not wanted:
                    break
        assert not wanted, (stem, list(wanted))
        records.sort(key=lambda r: r['image_uid'])
        p = dict(stem=stem, uids=sorted(r.image_uid for r in rows), records=records)
        part.write_text(json.dumps(p, indent=2) + '\n')
        all_records.extend(records)
        print('rendered', stem, len(records), flush=True)
    assert len(all_records) == 75 and len({r['image_uid'] for r in all_records}) == 75
    (OUT / 'image_provenance.json').write_text(json.dumps(sorted(all_records, key=lambda r: r['image_uid']), indent=2) + '\n')
    sheets = {}
    for source in SOURCES:
        rows = frame[frame.source == source]
        w, h = 7 * 256, ((len(rows) + 6) // 7) * 288
        sheet = Image.new('RGB', (w, h), 'white')
        draw = ImageDraw.Draw(sheet)
        for i, row in enumerate(rows.itertuples()):
            x, y = (i % 7) * 256, (i // 7) * 288
            with Image.open(OUT/'images'/f'{row.image_uid}.jpg') as im:
                sheet.paste(im, (x, y))
            draw.text((x + 4, y + 258), f'{i+1:02d} {row.image_uid[:14]}', fill='black')
        name = f'{source}_contact_sheet.jpg'
        sheet.save(OUT/name, quality=92)
        sheets[source] = dict(path=name, count=len(rows), sha256=sha(OUT/name))
    part_hashes = {p.name: sha(p) for p in sorted((OUT/'parts').glob('*.json'))}
    assert len(part_hashes) == len(by_file)
    receipt = dict(complete=True, images=75, shards=len(part_hashes), sheets=sheets,
                   parts=part_hashes,
                   products={name:sha(OUT/name) for name in ['selection.parquet','image_provenance.json']},
                   inputs={str(p):sha(p) for p in [BASE/'complete.json', BASE/'groups.parquet', SPEC, Path(__file__)]},
                   scope='All 75 caption-nominated structural positives from canonical archives; visual categories pending.')
    (OUT/'complete.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print('complete', len(all_records), 'images', len(part_hashes), 'shards', flush=True)


if __name__ == '__main__':
    main()
