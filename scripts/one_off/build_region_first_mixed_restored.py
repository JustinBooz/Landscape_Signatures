#!/usr/bin/env python3
"""Checkpointed full-corpus ViT-L region-first arm with mixed atoms restored."""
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
from isolated_signal_reconstruction import load_decoder
from reconstruct_tunnel_filtered_vitl import ATOMS,FLAGS,PARAMS
import build_region_first_exterior_sensitivity as B
from pilot_restore_mixed_exterior_atoms import masks

SOURCE=B.OUT
PART=B.PART
POOL=B.POOL
CODES=B.CODES
INDEX=B.INDEX
OUT=GP/'outputs_v2_vitl_regionfirst_mixed_restored_20260925'
SPEC=ROOT/'v2/region_first_mixed_restored_sensitivity_20260925.md'
N,D,M=B.N,B.D,B.M


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()


def sha_arrays(*arrays):
    h=hashlib.sha256()
    for a in arrays:h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def write_json(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2)+'\n')
    os.replace(tmp,path)


def decode(x,keep,W,b):
    z=np.asarray(x[:,keep]@W[keep],np.float32)+b
    norm=np.linalg.norm(z,axis=1)
    assert np.isfinite(z).all() and np.all(norm>0)
    return (z/norm[:,None]).astype(np.float16)


def part(stem,W,b,current,inclusive,old,elig,retained):
    rows=np.load(CODES/f'{stem}.global_index.npy')
    n=len(rows);assert n>0 and np.array_equal(rows,np.arange(rows[0],rows[0]+n))
    p=pd.read_parquet(PART/'parts'/f'{stem}.parquet',
        columns=['global_index','valid_regions','capture_bits','tunnel_bits','tunnel_cells'])
    assert len(p)==n and np.array_equal(p.global_index.to_numpy(),rows)
    flags=B.unpack(p.capture_bits.to_numpy(),p.tunnel_bits.to_numpy())
    marked=flags.sum(axis=1).astype(np.uint8)
    valid=p.valid_regions.to_numpy()==64
    expected=valid&(p.tunnel_cells.to_numpy()<8)&(64-marked>=48)
    expected &= np.any(old[rows[0]:rows[-1]+1]!=0,axis=1)
    e=np.asarray(elig[rows[0]:rows[-1]+1],bool)
    k=np.asarray(retained[rows[0]:rows[-1]+1],np.uint8)
    assert np.array_equal(e,expected)
    assert np.array_equal(k,np.where(valid,64-marked,0))
    whole=e&(marked==0);affected=e&(marked>0)
    P=B.csr(POOL/f'{stem}.means.npz',n)
    out=np.zeros((n,D),np.float16)
    if whole.any():
        x=P[whole]
        out[whole]=decode(x,inclusive,W,b)
        # The old atom set must reproduce the saved intact-arm vector.
        chk=decode(x[:min(3,x.shape[0])],current,W,b)
        assert np.array_equal(chk,old[rows[whole][:len(chk)]])
    if affected.any():
        R=B.csr(CODES/f'{stem}.codes.npz',n*64)
        x=B.corrected_codes(P,R,flags,affected,k)
        out[affected]=decode(x,inclusive,W,b)
        chk=decode(x[:min(3,x.shape[0])],current,W,b)
        assert np.array_equal(chk,old[rows[affected][:len(chk)]])
        # Independent direct mean of retained region codes for one row.
        j=int(np.flatnonzero(affected)[0])
        direct=R[np.arange(j*64,(j+1)*64)[~flags[j]]].mean(axis=0)
        oracle=decode(sparse.csr_matrix(direct),inclusive,W,b)[0]
        assert np.max(np.abs(oracle.astype(np.float32)-out[j].astype(np.float32)))<.002
    assert not np.any(out[~e]) and np.all(np.any(out[e]!=0,axis=1))
    return rows,out,int(e.sum()),int(affected.sum()),int(whole.sum())


def battery():
    bits=B.unpack(np.array([np.uint64(1)<<np.uint64(63)],np.uint64),
                  np.array([1],np.uint64))
    assert bits.shape==(1,64) and bits[0,0] and bits[0,63] and bits.sum()==2
    W=np.array([[1.,0.],[0.,1.]],np.float32);b=np.zeros(2,np.float32)
    x=sparse.csr_matrix([[2.,1.]],dtype=np.float32)
    a=decode(x,np.array([1,0],bool),W,b)
    c=decode(x,np.array([1,1],bool),W,b)
    assert np.array_equal(a[0],np.array([1.,0.],np.float16))
    assert c[0,1]>0 and c[0,0]<a[0,0]
    PP=sparse.csr_matrix([[1/64,1/64]],dtype=np.float32)
    RR=sparse.vstack([sparse.csr_matrix([[1,0],[0,1]],dtype=np.float32),
                      sparse.csr_matrix((62,2),dtype=np.float32)],format='csr')
    ff=np.zeros((1,64),bool);ff[0,1]=True
    got=B.corrected_codes(PP,RR,ff,np.array([True]),np.array([63]))
    assert np.allclose(got.toarray(),[[1/63,0]])
    OUT.mkdir(exist_ok=True)
    write_json(OUT/'battery.json',dict(complete=True,checks=6,
        inputs={str(p):sha(p) for p in (SPEC,Path(__file__),Path(B.__file__))}))
    print('region-first mixed-restored battery PASS 6')


def contract():
    src=json.loads((SOURCE/'complete.json').read_text())
    assert src['complete'] and src['rows']==N and src['shards']==2028
    current,inclusive,restored=masks()
    assert current.sum()==30291 and inclusive.sum()==30749 and restored.sum()==458
    inputs=(SPEC,Path(__file__),Path(B.__file__),ATOMS,FLAGS,PARAMS,
            SOURCE/'complete.json',PART/'complete.json',INDEX/'inventory.json')
    return dict(n=N,d=D,shards=2028,eligible=src['eligible'],
        current_atoms=int(current.sum()),inclusive_atoms=int(inclusive.sum()),
        restored_atoms=int(restored.sum()),inputs={str(p):sha(p) for p in inputs})


def pilot():
    cert=json.loads((OUT/'battery.json').read_text())
    assert cert['complete'] and cert['inputs']=={
        str(p):sha(p) for p in (SPEC,Path(__file__),Path(B.__file__))}
    current,inclusive,_=masks();W,b=load_decoder(PARAMS)
    old=np.memmap(SOURCE/'embeddings_normed.mmap',dtype=np.float16,mode='r',shape=(N,D))
    elig=np.load(SOURCE/'eligible.npy',mmap_mode='r')
    retained=np.load(SOURCE/'retained_regions.npy',mmap_mode='r')
    stems=('fov_capped__corrected-apple-000001',
           'fov90__corrected-google-000001',
           'native_corrected__expansion-mapillary_expansion-000000')
    stats=[]
    for stem in stems:
        rows,out,ne,na,nw=part(stem,W,b,current,inclusive,old,elig,retained)
        assert ne>0 and na>0 and nw>0
        stats.append(dict(stem=stem,rows=len(rows),eligible=ne,affected=na,whole=nw,
                          output_sha256=sha_arrays(out)))
    OUT.mkdir(exist_ok=True)
    write_json(OUT/'pilot.json',dict(complete=True,records=stats,contract=contract()))
    print('region-first mixed-restored real pilot PASS 3 sources',flush=True)


def run():
    pil=json.loads((OUT/'pilot.json').read_text())
    assert pil['complete'] and pil['contract']==contract()
    ct=contract();cp=OUT/'contract.json'
    if cp.exists():assert json.loads(cp.read_text())==ct
    else:write_json(cp,ct)
    inventory=json.loads((INDEX/'inventory.json').read_text())
    assert len(inventory)==2028
    OUT.mkdir(exist_ok=True);(OUT/'parts').mkdir(exist_ok=True)
    path=OUT/'embeddings_normed.mmap'
    if not path.exists():
        mm=np.memmap(path,dtype=np.float16,mode='w+',shape=(N,D));mm.flush();del mm
    assert path.stat().st_size==N*D*2
    mm=np.memmap(path,dtype=np.float16,mode='r+',shape=(N,D))
    old=np.memmap(SOURCE/'embeddings_normed.mmap',dtype=np.float16,mode='r',shape=(N,D))
    elig=np.load(SOURCE/'eligible.npy',mmap_mode='r')
    retained=np.load(SOURCE/'retained_regions.npy',mmap_mode='r')
    current,inclusive,_=masks();W,b=load_decoder(PARAMS)
    totals=[];expected_next=0
    for i,item in enumerate(inventory,1):
        stem=item['stem'];n=int(item['frames'])
        code=CODES/f'{stem}.codes.npz';pool=POOL/f'{stem}.means.npz'
        index=CODES/f'{stem}.global_index.npy';part_index=PART/'parts'/f'{stem}.parquet'
        first=int(np.load(index,mmap_mode='r')[0])
        assert first==expected_next;expected_next+=n
        sl=slice(first,first+n)
        key=dict(contract_sha256=sha(cp),stem=stem,row0=first,rows=n,
            code_sha256=sha(code),pool_sha256=sha(pool),
            index_sha256=sha(index),part_index_sha256=sha(part_index))
        rp=OUT/'parts'/f'{stem}.json'
        if rp.exists():
            rec=json.loads(rp.read_text())
            assert rec['key']==key and rec['output_sha256']==sha_arrays(mm[sl])
        else:
            rows,out,ne,na,nw=part(stem,W,b,current,inclusive,old,elig,retained)
            assert len(rows)==n and rows[0]==first
            mm[sl]=out;mm.flush()
            rec=dict(key=key,eligible=ne,affected=na,whole=nw,
                     zero=int(np.count_nonzero(~np.any(out!=0,axis=1))),
                     output_sha256=sha_arrays(out))
            write_json(rp,rec)
        totals.append(rec)
        if i%25==0 or i==len(inventory):
            write_json(OUT/'progress.json',dict(shards=i,total=2028,
                rows=sum(r['key']['rows'] for r in totals),
                eligible=sum(r['eligible'] for r in totals)))
            print(f'{i}/2028 mixed-restored shards',flush=True)
    assert expected_next==N
    assert sum(r['eligible'] for r in totals)==ct['eligible']
    assert sum(r['eligible']+r['zero'] for r in totals)==N
    assert sum(r['affected']+r['whole'] for r in totals)==ct['eligible']
    write_json(OUT/'complete.json',dict(complete=True,rows=N,shards=2028,
        eligible=ct['eligible'],affected=sum(r['affected'] for r in totals),
        whole=sum(r['whole'] for r in totals),zero=sum(r['zero'] for r in totals),
        contract_sha256=sha(cp),scope='Full-corpus mixed-restored region-first sensitivity; not certified exterior'))
    print('full mixed-restored region-first arm complete',N,flush=True)


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('battery','pilot','run')
    {'battery':battery,'pilot':pilot,'run':run}[sys.argv[1]]()
