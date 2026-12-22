#!/usr/bin/env python3
"""Fresh source-balanced original-photo audit of intact F3 cohort."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[2]
GP=ROOT/'graph_pipeline'
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import audit_full_corpus_tunnel_candidates as T
from render_region_first_cohort_photo_review import held_rows
from summarize_full_corpus_region_evidence import source

BASE=GP/'outputs_v2_vitl_regionfirst_f3_intact_20260925'
OUT=BASE/'cohort_photo_audit'
INDEX=GP/'outputs_v2_7b/landscape_signal_index_20260923'
PRIOR=GP/'outputs_v2_vitl_tunnel_filtered_20260924/region_first_exterior_sensitivity/photo_review/selected.parquet'
SPEC=ROOT/'v2/f3_regionfirst_intact_cohort_photo_audit_20260925.md'


def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()


def select():
    prepared=json.loads((BASE/'prepared.json').read_text())
    assert prepared['complete'] and prepared['eligible']==627521
    eligible=np.load(BASE/'eligible.npy')
    align=pd.read_parquet(BASE/'alignment.parquet',
                          columns=['global_index_7b_v2','image_uid'])
    assert len(align)==len(eligible) and align.image_uid.is_unique
    frame=align.loc[eligible].rename(columns={'global_index_7b_v2':'global_index'}).copy()
    held, paths=held_rows()
    held.update(pd.read_parquet(PRIOR,columns=['global_index']).global_index)
    assert len(held)>=4427
    frame=frame[~frame.global_index.isin(held)].copy()
    shards=np.load(INDEX/'native_shard.npy',mmap_mode='r')
    inventory=json.loads((INDEX/'inventory.json').read_text())
    by_shard={int(item['shard']):source(item['stem']) for item in inventory}
    frame['source']=[by_shard[int(s)] for s in shards[frame.global_index.to_numpy(np.int64)]]
    frame['hash_key']=T.hash64(frame.global_index.to_numpy(np.uint64)+np.uint64(20261025))
    chosen=frame.sort_values(['hash_key','global_index']).groupby('source',group_keys=False).head(20)
    assert len(chosen)==160 and chosen.source.nunique()==8
    assert chosen.groupby('source').size().eq(20).all()
    assert chosen.global_index.is_unique and chosen.image_uid.is_unique
    return chosen.sort_values(['source','hash_key']).reset_index(drop=True),paths


def metadata(selected):
    wanted=set(map(int,selected.global_index))
    cols=['global_index','image_uid','source','embedding_file','sample_key','image_type']
    bits=[]
    for block in sorted({g//131072 for g in wanted}):
        m=pd.read_parquet(INDEX/'metadata'/f'{block:04d}.parquet',columns=cols)
        bits.append(m[m.global_index.isin(wanted)])
    m=pd.concat(bits,ignore_index=True)
    assert len(m)==len(wanted) and m.global_index.is_unique
    out=selected.merge(m,on=['global_index','image_uid','source'],validate='one_to_one')
    assert len(out)==160
    return out


def render(selected,photos):
    products={}
    for src,group in selected.groupby('source'):
        group=group.sort_values('hash_key')
        canvas=Image.new('RGB',(5*226,4*254),'white')
        draw=ImageDraw.Draw(canvas)
        for j,row in enumerate(group.itertuples()):
            x,y=(j%5)*226,(j//5)*254
            im=photos[row.image_uid].convert('RGB')
            im.thumbnail((224,224))
            canvas.paste(im,(x,y))
            draw.text((x+3,y+228),f'g{int(row.global_index)}',fill='black')
        name=f'{src}.jpg'
        canvas.save(OUT/name,quality=93)
        products[name]=sha(OUT/name)
    return products


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'complete.json').exists():
        r=json.loads((OUT/'complete.json').read_text())
        assert r['complete'] and all(sha(OUT/p)==h for p,h in r['products'].items())
        print('F3 intact cohort photo audit checkpoint verified');return
    selected,held_paths=select()
    selected=metadata(selected)
    selected.to_parquet(OUT/'selected.parquet',index=False)
    photos,provenance=T.images(selected)
    (OUT/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    sheets=render(selected,photos)
    products={p:sha(OUT/p) for p in ('selected.parquet','provenance.json')}
    products.update(sheets)
    receipt=dict(complete=True,photos=len(selected),sources=8,
        inputs={str(p):sha(p) for p in (SPEC,Path(__file__),BASE/'prepared.json',
            BASE/'eligible.npy',INDEX/'inventory.json',PRIOR,*held_paths)},
        products=products,scope='Source-balanced independent original-photo audit; no national prevalence or eligibility certification')
    (OUT/'complete.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('rendered 160 intact-cohort originals',flush=True)


if __name__=='__main__':main()
