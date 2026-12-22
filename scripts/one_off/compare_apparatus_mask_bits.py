#!/usr/bin/env python3
"""Exact 8x8 old/new candidate-bit contrast on source-balanced photos."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[2]
GP=ROOT/'graph_pipeline'
BASE=GP/'outputs_v2_vitl_regionfirst_f3_intact_20260925/landscape_role_extremes/bottom_connected_holdout'
NEW=BASE/'candidate'
PART=GP/'outputs_v2_vitl_tunnel_filtered_20260924/full_corpus_region_evidence/part_index/parts'
OUT=BASE/'old_new_comparison'
SPEC=ROOT/'v2/apparatus_mask_incremental_comparison_20260925.md'


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()


def bits(x):
    return np.array([bool((int(x)>>j)&1) for j in range(64)])


def battery():
    assert bits(1)[0] and not bits(1)[1]
    assert bits(1<<63)[63] and bits(1<<63).sum()==1
    OUT.mkdir(exist_ok=True)
    (OUT/'battery.json').write_text(json.dumps(dict(complete=True,checks=2,
        inputs={str(p):sha(p) for p in (SPEC,Path(__file__))}),indent=2)+'\n')
    print('old/new part-bit comparison battery PASS 2')


def card(photo,old,new,uncertain,row):
    canvas=photo.convert('RGB').resize((224,224))
    overlay=Image.new('RGBA',(224,224),(0,0,0,0))
    draw=ImageDraw.Draw(overlay)
    for j in range(64):
        y,x=divmod(j,8)
        color=(150,45,200,120) if old[j] and new[j] else (
            (35,95,235,120) if old[j] else (
            (245,45,35,120) if new[j] else (
            (255,255,255,90) if uncertain[j] else None)))
        if color:
            draw.rectangle((x*28,y*28,x*28+27,y*28+27),fill=color,
                           outline=(255,255,255,160))
    canvas=Image.alpha_composite(canvas.convert('RGBA'),overlay).convert('RGB')
    out=Image.new('RGB',(224,246),'white');out.paste(canvas,(0,0))
    ImageDraw.Draw(out).text((2,228),f'g{row.global_index} {row.source}',fill='black')
    return out


def run():
    cert=json.loads((OUT/'battery.json').read_text())
    assert cert['complete'] and cert['inputs']=={
        str(p):sha(p) for p in (SPEC,Path(__file__))}
    assert json.loads((NEW/'complete.json').read_text())['complete']
    selected=pd.read_parquet(BASE/'selected.parquet')
    new=pd.read_parquet(NEW/'per_image.parquet')
    assert len(selected)==len(new)==96
    joined=selected.merge(new[['global_index','coverage']],on='global_index',validate='one_to_one')
    records=[];cards={};sources=[]
    for stem,group in joined.groupby('stem'):
        path=PART/f'{stem}.parquet'
        p=pd.read_parquet(path,columns=['global_index','capture_bits','tunnel_bits'])
        frame=group.merge(p,on='global_index',validate='one_to_one')
        assert len(frame)==len(group)
        for row in frame.itertuples():
            old=bits(int(row.capture_bits)|int(row.tunnel_bits))
            coverage=np.asarray(row.coverage,np.float32)
            assert len(coverage)==64
            now=coverage>=.5
            uncertain=(coverage>=.2)&~now
            record=dict(global_index=int(row.global_index),image_uid=row.image_uid,
                source=row.source,old_cells=int(old.sum()),new_cells=int(now.sum()),
                overlap=int((old&now).sum()),old_only=int((old&~now).sum()),
                new_only=int((now&~old).sum()),uncertain_cells=int(uncertain.sum()))
            assert record['overlap']+record['new_only']==record['new_cells']
            assert record['overlap']+record['old_only']==record['old_cells']
            records.append(record)
            if old.any() or now.any():
                with Image.open(BASE/'images'/f'{row.image_uid}.jpg') as im:
                    cards[int(row.global_index)]=card(im,old,now,uncertain,row)
        sources.append(dict(stem=stem,part_sha256=sha(path),photos=len(group)))
    d=pd.DataFrame(records).sort_values(['source','global_index'])
    assert len(d)==96 and d.global_index.is_unique
    OUT.mkdir(exist_ok=True)
    d.to_parquet(OUT/'per_image.parquet',index=False)
    summary=d.groupby('source')[['old_cells','new_cells','overlap','old_only','new_only']].sum().reset_index()
    summary.to_csv(OUT/'source_summary.csv',index=False)
    flagged=d[(d.old_cells>0)|(d.new_cells>0)]
    cols=5
    sheet=Image.new('RGB',(cols*224,((len(flagged)+cols-1)//cols)*246),'white')
    for j,row in enumerate(flagged.itertuples()):
        sheet.paste(cards[int(row.global_index)],((j%cols)*224,(j//cols)*246))
    sheet.save(OUT/'comparison_cards.jpg',quality=95)
    report=dict(complete=True,photos=96,flagged_photos=len(flagged),
        totals={k:int(d[k].sum()) for k in
            ('old_cells','new_cells','overlap','old_only','new_only')},
        inputs={str(p):sha(p) for p in (SPEC,Path(__file__),BASE/'selected.parquet',
            NEW/'complete.json')},part_shards=sources,
        products={p:sha(OUT/p) for p in
            ('per_image.parquet','source_summary.csv','comparison_cards.jpg')},
        scope='Exact-cell candidate overlap; visual verdict separate')
    (OUT/'complete.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('inputs','part_shards','products')},indent=2))


if __name__=='__main__':
    import sys
    assert len(sys.argv)==2 and sys.argv[1] in ('battery','run')
    {'battery':battery,'run':run}[sys.argv[1]]()
