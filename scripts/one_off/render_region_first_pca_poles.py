#!/usr/bin/env python3
"""Held-out, source-balanced photo panels for leading region-first PCA poles."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[2]
GP=ROOT/'graph_pipeline'
sys.path.insert(0,str(GP))
sys.path.insert(0,str(ROOT/'scripts/one_off'))
from explanatory_axes import cli as C
import audit_full_corpus_tunnel_candidates as T

BASE=GP/'outputs_v2_vitl_regionfirst_geometry'
AXES=BASE/'explanatory_axes_20260924'
OUT=BASE/'pca_pole_photo_review_20260925'
INDEX=GP/'outputs_v2_7b/landscape_signal_index_20260923'
PART=GP/'outputs_v2_vitl_tunnel_filtered_20260924/full_corpus_region_evidence/part_index'
SPEC=ROOT/'v2/region_first_pca_pole_photo_review_20260925.md'
K=16


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()


def battery():
    x=np.array([[1.,2.],[3.,4.],[5.,6.]])
    assert np.argpartition(x[:,0],-2)[-2:].tolist()==[1,2]
    assert np.argpartition(-x[:,0],-2)[-2:].tolist()==[1,0]
    assert len({('a',1),('b',2)})==2
    OUT.mkdir(exist_ok=True)
    C.atomic_json(OUT/'battery.json',dict(complete=True,checks=3,
        inputs={str(p):sha(p) for p in (SPEC,Path(__file__))}))
    print('pole photo sampler battery PASS 3')


def select():
    b=json.loads((OUT/'battery.json').read_text())
    assert b['complete'] and b['inputs']=={
        str(p):sha(p) for p in (SPEC,Path(__file__))}
    assert (AXES/'fit.done.json').exists()
    meta,a,x=C.load_bundle(AXES/'input')
    with np.load(AXES/'geometry.npz',allow_pickle=False) as z:
        mu=z['mean'].astype(np.float32)
        q=z['basis'][:,:K].astype(np.float32)
    assert q.shape==(1024,K)
    candidates=[]
    rows=a['rows'];folds=a['folds'];places=a['place'];uids=a['uids']
    for start in range(0,len(rows),65536):
        end=min(start+65536,len(rows))
        local=np.flatnonzero(folds[start:end]==3)
        if not len(local):continue
        positions=local+start
        z=(np.asarray(x[rows[positions]],np.float32)-mu)@q
        top=min(100,len(positions))
        for axis in range(K):
            for pole in (-1,1):
                s=pole*z[:,axis]
                picked=np.argpartition(s,-top)[-top:]
                candidates.extend((axis+1,pole,int(positions[j]),
                                   float(z[j,axis])) for j in picked)
        if start//65536%10==0:
            print('scored',end,'/',len(rows),flush=True)
    cand=pd.DataFrame(candidates,columns=['axis','pole','position','score'])
    cand['effective_score']=cand.pole*cand.score
    cand['dense_row']=np.asarray(rows[cand.position.to_numpy(np.int64)],np.int64)
    manifest=pq.read_table(BASE/'manifest.parquet',columns=['source'])
    cand['source']=pc.take(manifest['source'],pa.array(
        cand.dense_row.to_numpy(np.int64))).to_pylist()
    cand['place']=np.asarray(places[cand.position.to_numpy(np.int64)],np.int64)
    original=np.load(BASE/'original_row.npy',mmap_mode='r')
    cand['global_index']=np.asarray(original[cand.dense_row.to_numpy(np.int64)],np.int64)
    cand['image_uid']=np.asarray(uids[cand.position.to_numpy(np.int64)])
    records=[];source_mix=[]
    for (axis,pole),group in cand.groupby(['axis','pole'],sort=True):
        group=group.sort_values('effective_score',ascending=False)
        top100=group.head(100)
        for s,n in top100.source.value_counts().items():
            source_mix.append(dict(axis=int(axis),pole=int(pole),source=s,
                                   top100_candidates=int(n)))
        chosen=[];sources=set();cells=set();seen_uid=set()
        for row in group.itertuples(index=False):
            if row.source in sources or row.place in cells or row.image_uid in seen_uid:
                continue
            chosen.append(row)
            sources.add(row.source);cells.add(row.place);seen_uid.add(row.image_uid)
            if len(chosen)==4:break
        assert len(chosen)==4,(axis,pole,len(chosen))
        records.extend(dict(axis=int(row.axis),pole=int(row.pole),
            position=int(row.position),score=float(row.score),
            dense_row=int(row.dense_row),source=row.source,place=int(row.place),
            global_index=int(row.global_index),image_uid=row.image_uid)
            for row in chosen)
    selected=pd.DataFrame(records)
    assert len(selected)==K*2*4
    assert selected.groupby(['axis','pole']).size().eq(4).all()
    assert np.all(np.asarray(folds[selected.position.to_numpy()])==3)
    pd.DataFrame(source_mix).to_csv(OUT/'top100_source_mix.csv',index=False)
    selected.to_parquet(OUT/'selected.parquet',index=False)
    return selected


def attach_originals_and_bits(selected):
    wanted=set(map(int,selected.global_index))
    parts=[]
    for block in sorted({g//131072 for g in wanted}):
        p=INDEX/'metadata'/f'{block:04d}.parquet'
        m=pd.read_parquet(p,columns=['global_index','image_uid','embedding_file',
                                     'sample_key','image_type'])
        parts.append(m[m.global_index.isin(wanted)])
    m=pd.concat(parts,ignore_index=True)
    assert len(m)==len(wanted) and m.global_index.is_unique
    assert selected[['global_index','image_uid']].drop_duplicates().merge(
        m,on=['global_index','image_uid'],validate='one_to_one').shape[0]==len(m)
    out=selected.merge(m,on=['global_index','image_uid'],validate='many_to_one')
    inventory=json.loads((INDEX/'inventory.json').read_text())
    by_shard={int(z['shard']):z['stem'] for z in inventory}
    native=np.load(INDEX/'native_shard.npy',mmap_mode='r')
    out['native_shard']=np.asarray(native[out.global_index.to_numpy(np.int64)],np.int32)
    bitrows=[]
    for shard,g in out.groupby('native_shard'):
        stem=by_shard[int(shard)]
        p=pd.read_parquet(PART/'parts'/f'{stem}.parquet',
                          columns=['global_index','capture_bits','tunnel_bits'])
        bitrows.append(p[p.global_index.isin(g.global_index)])
    bits=pd.concat(bitrows,ignore_index=True)
    assert bits.global_index.is_unique and len(bits)==len(wanted)
    return out.merge(bits,on='global_index',validate='many_to_one')


def render(selected,photos):
    products={}
    for axis,group in selected.groupby('axis'):
        group=pd.concat((group[group.pole==-1].sort_values('score'),
                         group[group.pole==1].sort_values('score',ascending=False)))
        assert len(group)==8
        canvas=Image.new('RGB',(4*256,2*264),'white')
        draw=ImageDraw.Draw(canvas)
        for j,row in enumerate(group.itertuples()):
            x,y=(j%4)*256,(j//4)*264
            im=photos[row.image_uid].convert('RGBA')
            overlay=Image.new('RGBA',(224,224),(0,0,0,0))
            od=ImageDraw.Draw(overlay)
            for cell in range(64):
                cap=bool(int(row.capture_bits)&(1<<cell))
                tun=bool(int(row.tunnel_bits)&(1<<cell))
                if not(cap or tun):continue
                color=((190,0,190,95) if cap and tun else
                       ((255,0,0,95) if cap else (0,130,255,95)))
                cx,cy=cell%8,cell//8
                od.rectangle((cx*28,cy*28,cx*28+27,cy*28+27),
                             fill=color,outline=color[:3]+(190,))
            canvas.paste(Image.alpha_composite(im,overlay).convert('RGB'),(x,y))
            draw.text((x+3,y+228),f'{row.source}  {row.score:+.3f}',fill='black')
            draw.text((x+3,y+244),f'g{int(row.global_index)}',fill='black')
        name=f'axis_{axis:02d}.jpg'
        canvas.save(OUT/name,quality=93)
        products[name]=sha(OUT/name)
    return products


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'complete.json').exists():
        r=json.loads((OUT/'complete.json').read_text())
        assert r['complete'] and all(sha(OUT/p)==h for p,h in r['products'].items())
        print('pole photo review checkpoint verified');return
    if (OUT/'selected.parquet').exists():
        selected=pd.read_parquet(OUT/'selected.parquet')
    else:selected=select()
    selected=attach_originals_and_bits(selected)
    selected.to_parquet(OUT/'selected_with_provenance.parquet',index=False)
    photos,provenance=T.images(selected.drop_duplicates('image_uid'))
    (OUT/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    sheets=render(selected,photos)
    products={p:sha(OUT/p) for p in ('selected.parquet','selected_with_provenance.parquet',
                                    'top100_source_mix.csv','provenance.json')}
    products.update(sheets)
    r=dict(complete=True,axes=K,photos=len(selected),unique_photos=len(photos),
           folds='geographic held-out test only',
           inputs={str(p):sha(p) for p in (SPEC,Path(__file__),
               AXES/'fit.done.json',BASE/'audit.json',PART/'complete.json')},
           products=products,scope='PCA extreme visual review, no semantic labels')
    (OUT/'complete.json').write_text(json.dumps(r,indent=2)+'\n')
    print('rendered',K,'axis sheets and',len(photos),'unique originals',flush=True)


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('battery','run')
    {'battery':battery,'run':main}[sys.argv[1]]()
