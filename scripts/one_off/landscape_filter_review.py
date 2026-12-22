#!/usr/bin/env python
"""Frozen photographic reference for the graded landscape filter."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pyarrow as pa
from PIL import Image, ImageDraw
from scipy import sparse
import index_landscape_signal as I
import global_atom_landscape as G
sys.path.insert(0,str(I.REPO/'graph_pipeline'))
import corpus_tars
from s37c_region_crop_select import square518

OUT=I.BASE/'landscape_filter_20260923'
SPEC=I.REPO/'v2/landscape_filter_prereg.md'
SEED=2026092307
HELD={'commons','mapillary_pano_ch'}
BOUNDARY=[2148,1304,2867,1957,453,3513,1789,855]

def key():
    return I.digest([I.ident(__file__,True),I.ident(SPEC,True),I.ident(Path(I.__file__),True),
                     I.ident(Path(corpus_tars.__file__),True),I.ident(I.REPO/'graph_pipeline/s37c_region_crop_select.py',True)])

def draw_distinct(candidates,places,used,rng,n):
    chosen=[]
    for g in rng.permutation(candidates):
        p=int(places[g])
        if p in used:continue
        used.add(p);chosen.append(int(g))
        if len(chosen)==n:break
    assert len(chosen)==n,'insufficient distinct places'
    return chosen

def verify_splits(d):
    assert d.global_index.is_unique and d.place_index.is_unique
    assert not d.loc[d.role!='test','source'].isin(HELD).any()
    assert set(d.role)=={'train','calibration','test'}

def battery():
    rng=np.random.default_rng(SEED);p=np.array([0,0,1,2,3,4]);used={1}
    q=draw_distinct(np.arange(6),p,used,rng,3)
    assert len(set(p[q]))==3 and 1 not in p[q]
    d=pd.DataFrame({'global_index':[0,1,2],'place_index':[1,2,3],'role':['train','calibration','test'],'source':['google','apple','commons']})
    verify_splits(d)
    d.loc[0,'source']='commons'
    try:verify_splits(d)
    except AssertionError:pass
    else:raise AssertionError('source leakage allowed')
    OUT.mkdir(parents=True,exist_ok=True)
    I.atomic_json(OUT/'review_certificate.json',{'key':key(),'status':'PASS','checks':3})
    print('Review battery PASS 3',flush=True)

def prepare():
    cert=json.loads((OUT/'review_certificate.json').read_text());assert cert['key']==key() and cert['status']=='PASS'
    inputs=[I.ident(G.ROOT/'complete.json',True),I.ident(I.OUT/'prepare.done.json',True),I.ident(I.BASE/'canonical_tar_index.parquet',True)]
    rootkey=I.digest([key(),inputs]);done=OUT/'selection.done.json'
    if I.check_receipt(done,rootkey):return rootkey,pd.read_parquet(OUT/'reference.parquet')
    src=np.load(G.ROOT/'source.npy',mmap_mode='r');places=np.load(G.ROOT/'place.npy',mmap_mode='r')
    valid=np.load(I.OUT/'patch_decode_valid.npy',mmap_mode='r');names=json.loads((G.ROOT/'config.json').read_text())['sources']
    rng=np.random.default_rng(SEED);used=set();records=[]
    for s,name in enumerate(names):
        selected=draw_distinct(np.flatnonzero((src==s)&valid),places,used,rng,12)
        for j,g in enumerate(selected):
            role='test' if name in HELD else ('train' if j<6 else ('calibration' if j<9 else 'test'))
            records.append(dict(global_index=g,place_index=int(places[g]),source=name,role=role,arm='reference',nomination_atom=-1))
    examples=pd.read_parquet(G.ROOT/'examples.parquet')
    for a in BOUNDARY:
        pool=examples[(examples.atom==a)&(examples.arm=='hash_sampled')].copy()
        pool['order']=pool.sample_key_uint64.map(int);pool=pool.sort_values('order',kind='stable')
        source_used=set()
        for role in ['train','train','calibration','test']:
            can=pool[~pool.place_index.isin(used)]
            if role!='test':can=can[~can.source.isin(HELD)]
            diverse=can[~can.source.isin(source_used)]
            if len(diverse):can=diverse
            assert len(can),f'no boundary example {a} {role}'
            r=can.iloc[0];used.add(int(r.place_index));source_used.add(r.source)
            records.append(dict(global_index=int(r.global_index),place_index=int(r.place_index),source=r.source,role=role,arm='boundary',nomination_atom=a))
    d=pd.DataFrame(records);verify_splits(d);rows=[]
    for f in sorted((I.OUT/'metadata').glob('*.parquet')):
        m=pd.read_parquet(f);rows.append(m[m.global_index.isin(d.global_index)])
    m=pd.concat(rows,ignore_index=True);d=d.merge(m,on=['global_index','source'],validate='one_to_one')
    assert len(d)==128 and d.image_uid.notna().all()
    # Random display order hides source, arm, selected atom and role during annotation.
    d=d.iloc[rng.permutation(len(d))].reset_index(drop=True);d['review_id']=np.arange(len(d))
    I.atomic_parquet(OUT/'reference.parquet',pa.Table.from_pandas(d,preserve_index=False))
    I.receipt(done,rootkey,[OUT/'reference.parquet'],roles=d.groupby(['arm','role']).size().to_dict() if False else d.groupby(['arm','role']).size().reset_index(name='images').to_dict('records'))
    print(d.groupby(['arm','role']).size().to_string(),flush=True);return rootkey,d

def extract(task):
    stem,rows,rootkey=task;done=OUT/'shards'/(stem+'.done.json');k=I.digest([rootkey,stem,rows])
    if I.check_receipt(done,k):return len(rows)
    gi=np.load(I.CODES/(stem+'.global_index.npy'))
    with np.load(I.CODES/(stem+'.codes.npz')) as z:
        codes=sparse.csr_matrix((z['data'].astype(np.float32),z['indices'].astype(np.int32),z['indptr']),shape=tuple(z['shape']))
    norms=np.load(I.CODES/(stem+'.norms.npy'));products=[]
    wants={corpus_tars.member_name(SimpleNamespace(**r)):r for r in rows}
    tar,path,status=corpus_tars.open_tar(embedding_file=stem+'.pt')
    tar_identity=I.ident(path)
    with tar:
        for member in tar:
            if member.name not in wants:continue
            r=wants.pop(member.name);g=r['global_index'];local=r['row_index_in_file'];rid=r['review_id']
            assert int(gi[local])==g
            with Image.open(tar.extractfile(member)) as im:im=square518(im.convert('RGB'))
            image_path=OUT/'images'/f'{rid:03d}.jpg';im.save(image_path,quality=94);products.append(image_path)
            cp=OUT/'features'/f'{rid:03d}.npz';sparse.save_npz(cp,codes[local*64:(local+1)*64]);products.append(cp)
            norm=norms[local*64:(local+1)*64]
            rp=OUT/'features'/f'{rid:03d}.json';I.atomic_json(rp,dict(global_index=g,review_id=rid,valid=(np.isfinite(norm)&(norm>0)).tolist(),canonical_status=status,tar=tar_identity));products.append(rp)
            if not wants:break
    assert not wants,f'canonical image members missing: {list(wants)[:3]}'
    I.receipt(done,k,products);return len(rows)

def montage():
    d=pd.read_parquet(OUT/'reference.parquet').sort_values('review_id')
    for start in range(0,len(d),8):
        canvas=Image.new('RGB',(4*416,2*444),'white');draw=ImageDraw.Draw(canvas)
        for j,r in enumerate(d.iloc[start:start+8].itertuples()):
            p=OUT/'images'/f'{r.review_id:03d}.jpg'
            if not p.exists():continue
            im=Image.open(p).resize((400,400));x=(j%4)*416+8;y=(j//4)*444+32;canvas.paste(im,(x,y))
            draw.text((x,y-23),f'{r.review_id:03d}',fill='black')
            for t in range(1,8):
                draw.line((x+t*50,y,x+t*50,y+400),fill=(190,190,190),width=1)
                draw.line((x,y+t*50,x+400,y+t*50),fill=(190,190,190),width=1)
        canvas.save(OUT/'montages'/f'{start//8:02d}.jpg',quality=94)

def run(workers):
    rootkey,d=prepare()
    for folder in ['images','features','shards','montages']:(OUT/folder).mkdir(exist_ok=True)
    tasks=[(str(stem).removesuffix('.pt'),gg.to_dict('records'),rootkey) for stem,gg in d.groupby('embedding_file')]
    complete=0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for f in as_completed([pool.submit(extract,t) for t in tasks]):
            complete+=f.result();I.atomic_json(OUT/'review_progress.json',dict(images=complete,total=len(d)))
            if complete%8==0:print(f'Extracted {complete}/{len(d)}',flush=True)
    montage();I.receipt(OUT/'reference.complete.json',rootkey,[OUT/'selection.done.json']+[OUT/'shards'/(t[0]+'.done.json') for t in tasks],images=len(d))
    print('Reference photographs COMPLETE',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['battery','prepare','run','montage']);ap.add_argument('--workers',type=int,default=6);a=ap.parse_args()
    if a.stage=='battery':battery()
    elif a.stage=='prepare':prepare()
    elif a.stage=='montage':montage()
    else:run(a.workers)
