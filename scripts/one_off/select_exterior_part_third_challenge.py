#!/usr/bin/env python3
"""Freeze a fresh atom-evidence-stratified exact-photo part challenge."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[2]
GP=ROOT/'graph_pipeline'
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import select_within_image_atom_validation as V
import render_mixed_atom_independent_challenge as R
from summarize_full_corpus_region_evidence import source

INDEX=GP/'outputs_v2_7b/landscape_signal_index_20260923'
SUMMARY=GP/'outputs_v2_vitl_tunnel_filtered_20260924/full_corpus_region_evidence/frame_summary/parts'
OUT=GP/'outputs_v2_vitl_regionfirst_f3_intact_20260925/exterior_part_third_challenge'
SPEC=ROOT/'v2/exterior_part_third_challenge_20260925.md'
SALT=np.uint64(int.from_bytes(hashlib.sha256(b'exterior-part-third-challenge-20260925-v1').digest()[:8],'little'))
STRATA=('capture_high_landscape','capture_low_landscape','tunnel','uncertain','low_risk')
FEATURES=['global_index','valid_regions','q90_capture','mean_landscape','mean_tunnel','mean_uncertain']
PREVIOUS=[*V.EXTRA,
          GP/'outputs_v2_vitl_regionfirst_f3_intact_20260925/within_image_atom_validation/selected.parquet',
          GP/'outputs_v2_vitl_regionfirst_f3_intact_20260925/within_image_joint_nuisance_holdout/selected.parquet']


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for q in iter(lambda:f.read(8<<20),b''):h.update(q)
    return h.hexdigest()


def save(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2)+'\n')
    tmp.replace(path)


def hash64(values):
    with np.errstate(over='ignore'):
        q=np.asarray(values,np.uint64)^SALT
        q=(q+np.uint64(0x9e3779b97f4a7c15))
        q=(q^(q>>np.uint64(30)))*np.uint64(0xbf58476d1ce4e5b9)
        q=(q^(q>>np.uint64(27)))*np.uint64(0x94d049bb133111eb)
        return q^(q>>np.uint64(31))


def battery():
    a=np.arange(10000,dtype=np.uint64)
    assert np.array_equal(hash64(a),hash64(a.copy()))
    assert np.unique(hash64(a)).size==len(a)
    assert len(STRATA)==5 and len(FEATURES)==6
    OUT.mkdir(parents=True,exist_ok=True)
    save(OUT/'battery.json',dict(complete=True,checks=3,
        inputs={str(p):sha(p) for p in [SPEC,Path(__file__)]}))
    print('third challenge selector battery PASS 3')


def reference_quantiles(inventory,valid):
    sample=[]
    for item in inventory:
        stem=item['stem']
        q=pd.read_parquet(SUMMARY/f'{stem}.parquet',columns=FEATURES)
        g=q.global_index.to_numpy(np.int64)
        assert len(q)==item['frames']
        keep=(q.valid_regions.to_numpy()==64)&valid[g]&((hash64(g)%100)==0)
        if keep.any():
            a=q.loc[keep,FEATURES].copy();a['source']=source(stem);sample.append(a)
    x=pd.concat(sample,ignore_index=True)
    assert len(x)>100_000
    result={}
    for src,q in x.groupby('source'):
        assert len(q)>=300,(src,len(q))
        result[src]=dict(sample=len(q),
            capture_p90=float(q.q90_capture.quantile(.90)),
            capture_p25=float(q.q90_capture.quantile(.25)),
            landscape_p50=float(q.mean_landscape.quantile(.50)),
            tunnel_p95=float(q.mean_tunnel.quantile(.95)),
            tunnel_p25=float(q.mean_tunnel.quantile(.25)),
            uncertain_p95=float(q.mean_uncertain.quantile(.95)),
            uncertain_p25=float(q.mean_uncertain.quantile(.25)))
        assert result[src]['capture_p90']>0
    assert len(result)==8
    return result


def strata(q,t):
    a=q.q90_capture.to_numpy();e=q.mean_landscape.to_numpy()
    u=q.mean_uncertain.to_numpy();n=q.mean_tunnel.to_numpy()
    c=a>=t['capture_p90']
    groups={
        'capture_high_landscape':c&(e>=t['landscape_p50']),
        'capture_low_landscape':c&(e<t['landscape_p50']),
        'tunnel':n>=t['tunnel_p95'],
        'uncertain':u>=t['uncertain_p95'],
        'low_risk':(a<=t['capture_p25'])&(n<=t['tunnel_p25'])&(u<=t['uncertain_p25']),
    }
    # Priority freezes one stratum per image before any candidate ranking.
    used=np.zeros(len(q),bool)
    for name in STRATA:
        raw=groups[name];groups[name]=raw&~used;used|=raw
    return groups


def select():
    b=json.loads((OUT/'battery.json').read_text())
    assert b['complete'] and b['inputs']=={str(p):sha(p) for p in [SPEC,Path(__file__)]}
    prior,paths=V.N.exclusions()
    for p in PREVIOUS:
        assert p.exists(),p
        prior.update(pd.read_parquet(p,columns=['global_index']).global_index.astype(int))
    previous=np.fromiter(sorted(prior),dtype=np.int64)
    inventory=json.loads((INDEX/'inventory.json').read_text())
    assert len(inventory)==2028
    valid=np.load(INDEX/'patch_decode_valid.npy',mmap_mode='r')
    qref=reference_quantiles(inventory,valid)
    pool=[];eligible_counts={s:{k:0 for k in STRATA} for s in qref}
    for number,item in enumerate(inventory,1):
        stem=item['stem'];src=source(stem)
        q=pd.read_parquet(SUMMARY/f'{stem}.parquet',columns=FEATURES)
        g=q.global_index.to_numpy(np.int64)
        assert len(q)==item['frames']
        eligible=(q.valid_regions.to_numpy()==64)&valid[g]&V.distant(g,previous,10)
        groups=strata(q,qref[src])
        for name,mask in groups.items():
            rows=g[eligible&mask]
            eligible_counts[src][name]+=len(rows)
            if not len(rows):continue
            keys=hash64(rows)
            k=min(20,len(rows));where=np.argpartition(keys,k-1)[:k]
            pool.append(pd.DataFrame(dict(global_index=rows[where],hash_key=keys[where],
                source=src,stratum=name,embedding_stem=stem)))
        if number%250==0:print('candidate scan',number,'/2028',flush=True)
    candidates=pd.concat(pool,ignore_index=True)
    chosen=[]
    for src in sorted(qref):
        used=[]
        for name in STRATA:
            used_shards=set();count=0
            q=candidates[(candidates.source==src)&(candidates.stratum==name)].sort_values(
                ['hash_key','global_index'])
            for row in q.itertuples():
                g=int(row.global_index)
                if row.embedding_stem in used_shards or any(abs(g-v)<=1000 for v in used):continue
                chosen.append(row._asdict());used_shards.add(row.embedding_stem);used.append(g)
                count+=1
                if count==2:break
            assert count==2,(src,name,count,eligible_counts[src][name])
    selected=pd.DataFrame(chosen).sort_values(['source','stratum','hash_key']).reset_index(drop=True)
    assert len(selected)==80 and selected.global_index.is_unique
    wanted=set(selected.global_index.astype(int))
    blocks=sorted({g//131072 for g in wanted})
    cols=['global_index','image_uid','source','embedding_file','sample_key','image_type']
    m=pd.concat([pd.read_parquet(INDEX/'metadata'/f'{i:04d}.parquet',columns=cols)
                 for i in blocks],ignore_index=True)
    m=m[m.global_index.isin(wanted)]
    selected=selected.merge(m,on=['global_index','source'],validate='one_to_one')
    assert len(selected)==80 and selected.image_uid.is_unique and selected.sample_key.is_unique
    assert (selected.embedding_file.str.removesuffix('.pt')==selected.embedding_stem).all()
    target=OUT/'selected.parquet'
    if target.exists():pd.testing.assert_frame_equal(pd.read_parquet(target),selected,check_exact=True)
    else:selected.to_parquet(target,index=False)
    save(OUT/'selection_complete.json',dict(complete=True,photos=80,sources=8,
        per_source_stratum=2,shards=int(selected.embedding_stem.nunique()),
        previous_rows=len(prior),source_quantiles=qref,eligible_counts=eligible_counts,
        salt_hex=f'{int(SALT):016x}',
        inputs={str(p):sha(p) for p in [SPEC,Path(__file__),INDEX/'inventory.json',
            INDEX/'patch_decode_valid.npy',*paths,*PREVIOUS]},
        selected_sha256=sha(target)))
    print('third challenge frozen',len(selected),'photos',selected.embedding_stem.nunique(),'shards')


def render():
    receipt=json.loads((OUT/'selection_complete.json').read_text())
    assert receipt['complete'] and receipt['selected_sha256']==sha(OUT/'selected.parquet')
    selected=pd.read_parquet(OUT/'selected.parquet')
    R.BASE=OUT
    provenance=R.photo_cache(selected)
    grids=OUT/'numbered_grids';grids.mkdir(exist_ok=True)
    pages={}
    for row in selected.itertuples():
        path=OUT/'images'/f'{row.image_uid}.jpg'
        with Image.open(path) as im:canvas=V.grid(im)
        output=grids/f'g{row.global_index}.jpg';canvas.save(output,quality=95)
        pages[output.name]=sha(output)
    for src,q in selected.groupby('source'):
        canvas=Image.new('RGB',(5*226,2*254),'white');draw=ImageDraw.Draw(canvas)
        for j,row in enumerate(q.sort_values('hash_key').itertuples()):
            with Image.open(OUT/'images'/f'{row.image_uid}.jpg') as im:
                canvas.paste(im.convert('RGB'),((j%5)*226,(j//5)*254))
            draw.text(((j%5)*226+2,(j//5)*254+230),f'g{row.global_index}',fill='black')
        path=OUT/f'{src}.jpg';canvas.save(path,quality=95);pages[path.name]=sha(path)
    save(OUT/'render_complete.json',dict(complete=True,photos=80,
        selection_sha256=sha(OUT/'selected.parquet'),
        original_photo_provenance=provenance,products=pages,
        scope='Blind originals and 8x8 grids; numerical strata hidden'))
    print('third challenge rendered 80 exact originals')


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('battery','select','render')
    {'battery':battery,'select':select,'render':render}[sys.argv[1]]()
