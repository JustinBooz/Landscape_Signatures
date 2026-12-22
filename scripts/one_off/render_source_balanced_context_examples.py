#!/usr/bin/env python3
"""Deterministic cross-source photo cards for six ambiguous region contexts."""
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image,ImageDraw

import sys
ROOT=Path(__file__).resolve().parents[2]
GP=ROOT/'graph_pipeline'
sys.path.insert(0,str(GP))
from s37c_region_crop_select import square518
import corpus_tars

BASE=GP/'outputs_v2_vitl_tunnel_filtered_20260924/source_balanced_region_context'
INDEX=GP/'outputs_v2_7b/landscape_signal_index_20260923'
SPEC=ROOT/'v2/source_balanced_region_context_photos_20260924.md'
OUT=BASE/'photographic_audit'
CLUSTERS=(49,85,124,34,16,18)


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(8<<20),b''):h.update(chunk)
    return h.hexdigest()


def key(row):
    return hashlib.sha256(f'{int(row.global_index)}:{int(row.region)}:20260924'.encode()).hexdigest()


def main():
    assert json.loads((BASE/'model_v2/complete.json').read_text())['complete']
    train=pd.read_parquet(BASE/'model_v2/training_assignments.parquet')
    train=train[(train.k==128)&train.cluster.isin(CLUSTERS)].copy()
    src=pd.read_parquet(BASE/'selected_images.parquet')[['global_index','source']]
    train=train.merge(src,on=['global_index','source'],validate='many_to_one')
    train['order_key']=[key(r) for r in train.itertuples()]
    train=train.sort_values('order_key',kind='stable').drop_duplicates(
        ['cluster','source','global_index'])
    train=train.groupby(['cluster','source'],group_keys=False).head(2)
    assert set(train.cluster)==set(CLUSTERS)
    assert len(train)<=96 and train.global_index.nunique()>=32
    wanted=set(map(int,train.global_index))
    blocks=sorted({g//131072 for g in wanted})
    meta=[]
    columns=['global_index','image_uid','source','embedding_file','sample_key','image_type']
    for block in blocks:
        path=INDEX/'metadata'/f'{block:04d}.parquet'
        m=pd.read_parquet(path,columns=columns)
        meta.append(m[m.global_index.isin(wanted)])
    meta=pd.concat(meta,ignore_index=True)
    assert len(meta)==len(wanted) and meta.global_index.is_unique
    train=train.merge(meta,on=['global_index','source'],validate='many_to_one')
    assert train.image_uid.notna().all()
    OUT.mkdir(exist_ok=True)
    train.to_parquet(OUT/'selected.parquet',index=False)
    photos={}
    provenance=[]
    for file,group in train[['image_uid','embedding_file','sample_key','image_type']].drop_duplicates().groupby('embedding_file'):
        tar,path,status=corpus_tars.open_tar(embedding_file=file)
        with tar:
            for row in group.itertuples():
                member=corpus_tars.member_name(row)
                handle=tar.extractfile(member)
                assert handle is not None,(file,member)
                raw=handle.read()
                with Image.open(io.BytesIO(raw)) as image:
                    crop=square518(image.convert('RGB')).resize((224,224))
                photos[row.image_uid]=crop
                provenance.append(dict(image_uid=row.image_uid,embedding_file=file,
                                       archive=str(path),resolver_status=status,
                                       member=member,source_sha256=hashlib.sha256(raw).hexdigest()))
    assert set(photos)==set(train.image_uid)
    (OUT/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    sheets={}
    for cluster in CLUSTERS:
        rows=train[train.cluster==cluster].sort_values(['source','order_key'])
        canvas=Image.new('RGB',(4*256,4*264),'white');draw=ImageDraw.Draw(canvas)
        for j,row in enumerate(rows.itertuples()):
            x,y=(j%4)*256,(j//4)*264
            canvas.paste(photos[row.image_uid],(x,y))
            cx,cy=divmod(int(row.region),8)[1],divmod(int(row.region),8)[0]
            draw.rectangle((x+cx*28,y+cy*28,x+(cx+1)*28-1,y+(cy+1)*28-1),
                           outline=(255,30,20),width=4)
            draw.text((x+3,y+228),f'{row.source} g{int(row.global_index)}',fill='black')
            draw.text((x+3,y+244),f'region {int(row.region)}',fill='black')
        name=f'k128_cluster_{cluster}.jpg';canvas.save(OUT/name,quality=92)
        sheets[name]=sha(OUT/name)
    report=dict(complete=True,selected_cells=len(train),unique_photos=train.image_uid.nunique(),
                clusters=list(CLUSTERS),source_counts=train.groupby('cluster').source.nunique().to_dict(),
                inputs={str(p):sha(p) for p in [SPEC,Path(__file__),
                        GP/'outputs_v2_7b/canonical_tar_index.parquet',
                        BASE/'model_v2/complete.json',BASE/'selected_images.parquet']},
                products={'selected.parquet':sha(OUT/'selected.parquet'),
                          'provenance.json':sha(OUT/'provenance.json'),**sheets},
                scope='Deterministic examples for visual polysemy audit; not cluster labels or a mask.')
    (OUT/'complete.json').write_text(json.dumps(report,indent=2)+'\n')
    print('rendered',len(train),'cells',train.image_uid.nunique(),'photos')


if __name__=='__main__':main()
