#!/usr/bin/env python3
"""Render full-corpus score-stratified review directly from canonical tars."""
import hashlib
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[2]
GP=ROOT/'graph_pipeline'
sys.path.insert(0,str(GP))
import corpus_tars
from s37c_region_crop_select import square518

OUT=GP/'outputs_v2_vitl_tunnel_filtered_20260924/tunnel_full_corpus_photo_probe'
SPEC=ROOT/'v2/tunnel_full_corpus_photo_probe_20260924.md'
CACHE=ROOT/'v2_data/caption_campaign/images'
SOURCES=('apple','commons','flickr','google','mapillary_expansion','mapillary_pano',
         'mapillary_pano_ch','mapillary_sequence')
BANDS=('high','transition','low_mid','baseline')


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):
            h.update(b)
    return h.hexdigest()


def main():
    receipt=json.loads((OUT/'selection.complete.json').read_text())
    assert receipt['complete'] and sha(OUT/'selection.parquet')==receipt['products']['selection.parquet']
    selection=pd.read_parquet(OUT/'selection.parquet')
    assert len(selection)==receipt['selected'] and selection.image_uid.is_unique
    selection['band']=pd.Categorical(selection.band,categories=BANDS,ordered=True)
    selection=selection.sort_values(['source','band','selector_hash']).reset_index(drop=True)
    (OUT/'images').mkdir(exist_ok=True)
    (OUT/'parts').mkdir(exist_ok=True)
    groups=defaultdict(list)
    for row in selection.itertuples():groups[row.embedding_file].append(row)
    all_records=[]
    for file,rows in sorted(groups.items()):
        stem=file.removesuffix('.pt');part=OUT/'parts'/f'{stem}.json'
        if part.exists():
            p=json.loads(part.read_text())
            if (p.get('uids')==sorted(r.image_uid for r in rows)
                    and all((OUT/'images'/f"{r['image_uid']}.jpg").exists()
                            and sha(OUT/'images'/f"{r['image_uid']}.jpg")==r['rendered_sha256']
                            for r in p['records'])):
                all_records.extend(p['records']);continue
        wanted={corpus_tars.member_name(r):r for r in rows}
        assert len(wanted)==len(rows)
        tar,path,status=corpus_tars.open_tar(embedding_file=file)
        records=[]
        with tar:
            for member in tar:
                if member.name not in wanted:continue
                row=wanted.pop(member.name)
                raw=tar.extractfile(member).read()
                cache=CACHE/f'{row.image_uid}.jpg';present=cache.exists()
                if present:assert raw==cache.read_bytes(),row.image_uid
                target=OUT/'images'/f'{row.image_uid}.jpg'
                with Image.open(io.BytesIO(raw)) as im:
                    crop=square518(im.convert('RGB'));crop.thumbnail((256,256));crop.save(target,quality=90)
                records.append(dict(image_uid=row.image_uid,global_index=int(row.global_index),
                                    archive=str(path),member=member.name,resolver_status=status,
                                    source_sha256=hashlib.sha256(raw).hexdigest(),
                                    rendered_sha256=sha(target),cache_present=present,
                                    cache_bytes_equal=True if present else None))
                if not wanted:break
        assert not wanted,(stem,list(wanted))
        records.sort(key=lambda r:r['image_uid'])
        part.write_text(json.dumps(dict(stem=stem,uids=sorted(r.image_uid for r in rows),records=records),indent=2)+'\n')
        all_records.extend(records)
        print('rendered',stem,len(records),flush=True)
    assert len(all_records)==len(selection) and len({r['image_uid'] for r in all_records})==len(selection)
    (OUT/'image_provenance.json').write_text(json.dumps(sorted(all_records,key=lambda r:r['image_uid']),indent=2)+'\n')
    sheets={}
    for source in SOURCES:
        rows=selection[selection.source==source].reset_index(drop=True)
        if rows.empty:continue
        canvas=Image.new('RGB',(5*256,((len(rows)+4)//5)*288),'white')
        draw=ImageDraw.Draw(canvas)
        for i,row in enumerate(rows.itertuples()):
            x,y=(i%5)*256,(i//5)*288
            with Image.open(OUT/'images'/f'{row.image_uid}.jpg') as im:canvas.paste(im,(x,y))
            draw.text((x+4,y+258),f'{i+1:02d} {row.image_uid[:14]}',fill='black')
        name=f'{source}_contact_sheet.jpg';canvas.save(OUT/name,quality=92)
        sheets[source]=dict(path=name,count=len(rows),sha256=sha(OUT/name))
    parts={p.name:sha(p) for p in sorted((OUT/'parts').glob('*.json'))}
    assert len(parts)==len(groups)
    result=dict(complete=True,images=len(selection),shards=len(parts),sheets=sheets,parts=parts,
        cache_present=sum(r['cache_present'] for r in all_records),
        products={'image_provenance.json':sha(OUT/'image_provenance.json')},
        inputs={str(p):sha(p) for p in [OUT/'selection.complete.json',OUT/'selection.parquet',SPEC,Path(__file__)]},
        scope='Full-corpus caption-free selected canonical photographs; visual review pending.')
    (OUT/'photographs.complete.json').write_text(json.dumps(result,indent=2)+'\n')
    print('complete',len(selection),'images',len(parts),'shards',flush=True)


if __name__=='__main__':main()
