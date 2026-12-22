#!/usr/bin/env python3
"""Exact-row all-corpus angular contrast: atom-filtered vs all-atom ViT-L."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

ROOT=Path(__file__).resolve().parents[2]
GP=ROOT/'graph_pipeline'
sys.path.insert(0,str(ROOT/'scripts/one_off'))
from summarize_full_corpus_region_evidence import source
from isolated_signal_reconstruction import load_decoder
import build_region_first_exterior_sensitivity as B

OLD=GP/'outputs_v2_vitl_tunnel_filtered_20260924/region_first_exterior_sensitivity'
NEW=GP/'outputs_v2_vitl_regionfirst_all_atoms_20260925'
INDEX=GP/'outputs_v2_7b/landscape_signal_index_20260923'
OUT=NEW/'paired_comparison_vs_filtered'
SPEC=ROOT/'v2/all_atom_region_first_full_corpus_comparison_20260925.md'
N,D=16_576_564,1024
BLOCK=131072
EXACT=(1226164,4976544,9767227,14734402,14773076,15181883,6800688,8866883)
SELECTED=GP/'outputs_v2_vitl_regionfirst_f3_intact_20260925/within_image_joint_nuisance_holdout/selected.parquet'


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()


def sha_array(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def write_json(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2)+'\n')
    os.replace(tmp,path)


def angles(a,b,eligible):
    assert a.shape==b.shape and len(a)==len(eligible)
    out=np.full(len(a),np.nan,np.float32)
    if np.any(eligible):
        x=np.asarray(a[eligible],np.float32)
        y=np.asarray(b[eligible],np.float32)
        nx=np.linalg.norm(x,axis=1);ny=np.linalg.norm(y,axis=1)
        assert np.all(nx>0) and np.all(ny>0)
        cos=np.clip(np.sum(x*y,axis=1)/(nx*ny),-1,1)
        out[eligible]=np.degrees(np.arccos(cos))
    return out


def direct_spread(newmm,eligible):
    selected=pd.read_parquet(SELECTED).set_index('global_index')
    W,b=load_decoder(B.PARAMS)
    records=[]
    for g in EXACT:
        row=selected.loc[g]
        stem=row.embedding_stem
        gi=np.load(B.CODES/f'{stem}.global_index.npy',mmap_mode='r')
        j=int(np.searchsorted(gi,g))
        assert gi[j]==g
        saved=np.asarray(newmm[g],np.float32)
        if not eligible[g]:
            assert not np.any(saved)
            records.append(dict(global_index=g,source=row.source,eligible=False,
                                max_abs_fp16_error=0.))
            continue
        q=pd.read_parquet(B.PART/'parts'/f'{stem}.parquet',
                          columns=['global_index','capture_bits','tunnel_bits'])
        assert q.global_index.iloc[j]==g
        flags=B.unpack(q.capture_bits.to_numpy()[j:j+1],
                       q.tunnel_bits.to_numpy()[j:j+1])[0]
        R=B.csr(B.CODES/f'{stem}.codes.npz',len(gi)*64)
        x=R[np.arange(j*64,(j+1)*64)[~flags]].mean(axis=0)
        z=np.asarray(sparse.csr_matrix(x)@W,np.float32).ravel()+b
        z/=np.linalg.norm(z)
        err=float(np.max(np.abs(z.astype(np.float16).astype(np.float32)-saved)))
        assert err<.002,(g,err)
        records.append(dict(global_index=g,source=row.source,eligible=True,
                            retained_cells=int((~flags).sum()),max_abs_fp16_error=err))
    return records


def battery():
    a=np.array([[1,0],[0,0],[1,0]],np.float16)
    b=np.array([[0,1],[0,0],[1,0]],np.float16)
    e=np.array([1,0,1],bool)
    x=angles(a,b,e)
    assert abs(float(x[0])-90)<1e-4 and np.isnan(x[1]) and abs(float(x[2]))<1e-4
    OUT.mkdir(exist_ok=True)
    write_json(OUT/'battery.json',dict(complete=True,checks=3,
        inputs={str(p):sha(p) for p in (SPEC,Path(__file__))}))
    print('all-atom full comparison battery PASS 3')


def run():
    cert=json.loads((OUT/'battery.json').read_text())
    assert cert['complete'] and cert['inputs']=={
        str(p):sha(p) for p in (SPEC,Path(__file__))}
    old=json.loads((OLD/'complete.json').read_text())
    new=json.loads((NEW/'complete.json').read_text())
    assert old['complete'] and new['complete']
    assert old['rows']==new['rows']==N and old['eligible']==new['eligible']==15_903_632
    assert old['shards']==new['shards']==2028
    elig=np.load(OLD/'eligible.npy',mmap_mode='r')
    retained=np.load(OLD/'retained_regions.npy',mmap_mode='r')
    assert len(elig)==len(retained)==N and int(np.count_nonzero(elig))==old['eligible']
    oldmm=np.memmap(OLD/'embeddings_normed.mmap',dtype=np.float16,mode='r',shape=(N,D))
    newmm=np.memmap(NEW/'embeddings_normed.mmap',dtype=np.float16,mode='r',shape=(N,D))
    contract=dict(n=N,d=D,block=BLOCK,old_complete=sha(OLD/'complete.json'),
        new_complete=sha(NEW/'complete.json'),eligibility_sha256=sha(OLD/'eligible.npy'),
        spec_sha256=sha(SPEC),code_sha256=sha(Path(__file__)))
    OUT.mkdir(exist_ok=True);(OUT/'parts').mkdir(exist_ok=True)
    cp=OUT/'contract.json'
    if cp.exists():assert json.loads(cp.read_text())==contract
    else:write_json(cp,contract)
    path=OUT/'angles_degrees.npy'
    if not path.exists():
        mm=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(N,))
        mm[:]=np.nan;mm.flush();del mm
    mm=np.load(path,mmap_mode='r+')
    assert mm.shape==(N,) and mm.dtype==np.float32
    for i,start in enumerate(range(0,N,BLOCK)):
        end=min(start+BLOCK,N);sl=slice(start,end)
        key=dict(contract_sha256=sha(cp),start=start,end=end)
        rp=OUT/'parts'/f'{i:04d}.json'
        if rp.exists():
            rec=json.loads(rp.read_text())
            assert rec['key']==key and rec['sha256']==sha_array(mm[sl])
            continue
        e=np.asarray(elig[sl],bool)
        x=angles(oldmm[sl],newmm[sl],e)
        assert np.array_equal(np.isnan(x),~e)
        mm[sl]=x;mm.flush()
        write_json(rp,dict(key=key,eligible=int(e.sum()),sha256=sha_array(x)))
        if (i+1)%8==0 or end==N:print('paired blocks',i+1,'/',(N+BLOCK-1)//BLOCK,flush=True)
    assert np.array_equal(np.isnan(mm),~np.asarray(elig,bool))
    inventory=json.loads((INDEX/'inventory.json').read_text())
    counts={};cursor=0
    for item in inventory:
        n=int(item['frames']);src=source(item['stem']);sl=slice(cursor,cursor+n)
        d=counts.setdefault(src,[])
        d.append((cursor,cursor+n))
        cursor+=n
    assert cursor==N and len(counts)==8
    records=[]
    for src,ranges in counts.items():
        allvals=[];unmarked=[];marked=[]
        for start,end in ranges:
            sl=slice(start,end);e=np.asarray(elig[sl],bool)
            a=np.asarray(mm[sl][e],np.float32)
            r=np.asarray(retained[sl][e],np.uint8)
            allvals.append(a);unmarked.append(a[r==64]);marked.append(a[r<64])
        for name,parts in [('all',allvals),('unmarked',unmarked),('part_suppressed',marked)]:
            vals=np.concatenate(parts)
            records.append(dict(source=src,stratum=name,n=len(vals),
                median_degrees=float(np.median(vals)) if len(vals) else None,
                q90_degrees=float(np.quantile(vals,.9)) if len(vals) else None,
                q99_degrees=float(np.quantile(vals,.99)) if len(vals) else None))
    summary=pd.DataFrame(records)
    assert summary[summary.stratum=='all'].n.sum()==old['eligible']
    summary.to_csv(OUT/'source_summary.csv',index=False)
    oracle=direct_spread(newmm,elig)
    val=np.asarray(mm[np.asarray(elig,bool)],np.float32)
    report=dict(complete=True,rows=N,eligible=len(val),
        median_degrees=float(np.median(val)),q90_degrees=float(np.quantile(val,.9)),
        q99_degrees=float(np.quantile(val,.99)),direct_oracle_rows=oracle,
        contract_sha256=sha(cp),products={p:sha(OUT/p) for p in ('angles_degrees.npy','source_summary.csv')},
        scope='Full-corpus same-row/same-old-part-bit all-atom sensitivity; not exterior certification')
    write_json(OUT/'complete.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='products'},indent=2),flush=True)


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('battery','run')
    {'battery':battery,'run':run}[sys.argv[1]]()
