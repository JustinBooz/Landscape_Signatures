#!/usr/bin/env python3
"""Caption-blind, source/mass-stratified canonical tunnel photo review."""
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

PANEL = GP / 'outputs_v2_vitl_iso/f3_landscape_anchor_20260924/semantic_counterexamples/external_motif_transfer/panel_scores.parquet'
PANEL_RECEIPT = PANEL.parent / 'complete.json'
OUT = GP / 'outputs_v2_vitl_tunnel_filtered_20260924/tunnel_mass_blind_review'
SPEC = ROOT / 'v2/tunnel_mass_blind_photo_review_20260924.md'
SOURCES = ('apple', 'google', 'mapillary_sequence')
EDGES = (0.0, .01, .03, .08, .16, 1.0001)
LABELS = ('00-01', '01-03', '03-08', '08-16', '16-100')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def choose():
    er = json.loads(PANEL_RECEIPT.read_text())
    assert er['complete'] and sha(PANEL) == er['products']['panel_scores.parquet']
    p = pd.read_parquet(PANEL, columns=['image_uid', 'global_index', 'source',
        'lv95_easting', 'lv95_northing', 'tunnel_control_mass_share', 'response_defined'])
    p = p[p.source.isin(SOURCES) & p.response_defined].copy()
    assert p.image_uid.is_unique and p.tunnel_control_mass_share.notna().all()
    p['bin'] = pd.cut(p.tunnel_control_mass_share, EDGES, labels=LABELS, right=False,
                      include_lowest=True)
    assert p.bin.notna().all()
    p['hash'] = p.image_uid.map(lambda s: hashlib.sha256(f'tunnel-mass-blind-v1|{s}'.encode()).hexdigest())
    p['cell_e'] = (p.lv95_easting // 1000).astype(int)
    p['cell_n'] = (p.lv95_northing // 1000).astype(int)
    selected = []
    for source in SOURCES:
        for band in LABELS:
            seen = set()
            group = p[(p.source == source) & (p.bin == band)].sort_values('hash')
            for row in group.itertuples():
                cell = (row.cell_e, row.cell_n)
                if cell in seen:
                    continue
                seen.add(cell)
                selected.append(row)
                if len(seen) == 5:
                    break
            assert len(seen) == 5, (source, band, len(seen))
    s = pd.DataFrame([dict(image_uid=r.image_uid, global_index=int(r.global_index),
                           source=r.source, bin=str(r.bin),
                           tunnel_control_mass_share=float(r.tunnel_control_mass_share),
                           cell_e=int(r.cell_e), cell_n=int(r.cell_n),
                           selector_hash=r.hash) for r in selected])
    assert len(s) == 75 and s.image_uid.is_unique and s.global_index.is_unique
    return s


def main():
    selection = choose()
    meta = pd.read_parquet(ROOT / 'v2_data/caption_campaign/images_manifest.parquet',
                           filters=[('image_uid', 'in', selection.image_uid.tolist())])
    assert meta.image_uid.is_unique and set(meta.image_uid) == set(selection.image_uid)
    assert meta.identity_ok.all() and meta.usable.all()
    cols = ['image_uid','embedding_file','sample_key','image_type','image_path']
    frame = selection.merge(meta[cols],on='image_uid',validate='one_to_one')
    frame = frame.sort_values(['source','bin','selector_hash']).reset_index(drop=True)
    OUT.mkdir(exist_ok=True)
    (OUT/'images').mkdir(exist_ok=True)
    (OUT/'parts').mkdir(exist_ok=True)
    frame.to_parquet(OUT/'selection.parquet', index=False)
    by_file = defaultdict(list)
    for row in frame.itertuples():
        by_file[row.embedding_file].append(row)
    records_all = []
    for file, rows in sorted(by_file.items()):
        stem = file.removesuffix('.pt')
        part = OUT/'parts'/f'{stem}.json'
        if part.exists():
            receipt = json.loads(part.read_text())
            if (receipt.get('uids') == sorted(r.image_uid for r in rows)
                    and all((OUT/'images'/f"{r['image_uid']}.jpg").exists()
                            and sha(OUT/'images'/f"{r['image_uid']}.jpg") == r['rendered_sha256']
                            for r in receipt['records'])):
                records_all.extend(receipt['records'])
                continue
        wanted = {corpus_tars.member_name(r):r for r in rows}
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
                target = OUT/'images'/f'{row.image_uid}.jpg'
                with Image.open(io.BytesIO(raw)) as im:
                    crop = square518(im.convert('RGB'))
                    crop.thumbnail((256,256))
                    crop.save(target,quality=90)
                records.append(dict(image_uid=row.image_uid, archive=str(path), member=member.name,
                                    status=status, source_sha256=hashlib.sha256(raw).hexdigest(),
                                    rendered_sha256=sha(target), cache_bytes_equal=True))
                if not wanted:
                    break
        assert not wanted, (stem,list(wanted))
        records.sort(key=lambda r:r['image_uid'])
        part.write_text(json.dumps(dict(stem=stem,uids=sorted(r.image_uid for r in rows),records=records),indent=2)+'\n')
        records_all.extend(records)
        print('rendered', stem, len(records), flush=True)
    assert len(records_all) == 75 and len({r['image_uid'] for r in records_all}) == 75
    (OUT/'image_provenance.json').write_text(json.dumps(sorted(records_all,key=lambda r:r['image_uid']),indent=2)+'\n')
    sheets = {}
    for source in SOURCES:
        rows = frame[frame.source == source]
        assert len(rows) == 25
        canvas = Image.new('RGB',(5*256,5*288),'white')
        draw = ImageDraw.Draw(canvas)
        for i,row in enumerate(rows.itertuples()):
            x,y = (i%5)*256,(i//5)*288
            with Image.open(OUT/'images'/f'{row.image_uid}.jpg') as im:
                canvas.paste(im,(x,y))
            draw.text((x+4,y+258),f'{i+1:02d} {row.image_uid[:14]}',fill='black')
        name=f'{source}_contact_sheet.jpg'
        canvas.save(OUT/name,quality=92)
        sheets[source]=dict(path=name,sha256=sha(OUT/name))
    parts={p.name:sha(p) for p in sorted((OUT/'parts').glob('*.json'))}
    assert len(parts)==len(by_file)
    receipt=dict(complete=True,selected=75,shards=len(parts),sheets=sheets,parts=parts,
                 products={n:sha(OUT/n) for n in ['selection.parquet','image_provenance.json']},
                 inputs={str(p):sha(p) for p in [PANEL_RECEIPT,PANEL,SPEC,Path(__file__)]},
                 scope='Caption-blind selection within frozen caption-complete external panel; visual review pending.')
    (OUT/'complete.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('complete', len(frame), 'images', len(parts), 'shards', flush=True)


if __name__=='__main__':
    main()
