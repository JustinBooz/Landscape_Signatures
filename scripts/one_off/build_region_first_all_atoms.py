#!/usr/bin/env python3
"""Checkpointed all-atom ViT-L reconstruction under historical part bits."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import build_region_first_exterior_sensitivity as B
from isolated_signal_reconstruction import load_decoder

GP=ROOT/'graph_pipeline'
OUT=GP/'outputs_v2_vitl_regionfirst_all_atoms_20260925'
SPEC=ROOT/'v2/region_first_all_atom_sensitivity_20260925.md'
SOURCE=B.OUT
N,D,M=B.N,B.D,B.M


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(8<<20),b''):
            h.update(chunk)
    return h.hexdigest()


def hash_arrays(*arrays):
    h=hashlib.sha256()
    for x in arrays:h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()


def save(path,obj):
    t=path.with_suffix('.tmp')
    t.write_text(json.dumps(obj,indent=2)+'\n')
    os.replace(t,path)


def decode(x,W,b):
    z=np.asarray(x@W,np.float32)+b
    assert z.ndim==2 and z.shape[1]==D and np.isfinite(z).all()
    norms=np.linalg.norm(z,axis=1)
    assert np.all(norms>0)
    return (z/norms[:,None]).astype(np.float16)


def part(stem,W,b,old,eligible,retained):
    rows=np.load(B.CODES/f'{stem}.global_index.npy')
    n=len(rows)
    assert n>0 and np.array_equal(rows,np.arange(rows[0],rows[0]+n))
    q=pd.read_parquet(B.PART/'parts'/f'{stem}.parquet',
        columns=['global_index','valid_regions','capture_bits','tunnel_bits','tunnel_cells'])
    assert len(q)==n and np.array_equal(q.global_index.to_numpy(),rows)
    flags=B.unpack(q.capture_bits.to_numpy(),q.tunnel_bits.to_numpy())
    marked=flags.sum(axis=1).astype(np.uint8)
    valid=q.valid_regions.to_numpy()==64
    kept=np.where(valid,64-marked,0).astype(np.uint8)
    e=np.asarray(eligible[rows[0]:rows[-1]+1],bool)
    k=np.asarray(retained[rows[0]:rows[-1]+1],np.uint8)
    expected=valid&(q.tunnel_cells.to_numpy()<8)&(kept>=48)
    expected &= np.any(old[rows[0]:rows[-1]+1]!=0,axis=1)
    assert np.array_equal(e,expected) and np.array_equal(k,kept)
    intact=e&(marked==0)
    affected=e&(marked>0)
    P=B.csr(B.POOL/f'{stem}.means.npz',n)
    out=np.zeros((n,D),np.float16)
    if intact.any():out[intact]=decode(P[intact],W,b)
    if affected.any():
        R=B.csr(B.CODES/f'{stem}.codes.npz',n*64)
        corrected=B.corrected_codes(P,R,flags,affected,k)
        out[affected]=decode(corrected,W,b)
        # Independent direct cell mean for one affected row per shard.
        j=int(np.flatnonzero(affected)[0])
        direct=R[np.arange(j*64,(j+1)*64)[~flags[j]]].mean(axis=0)
        oracle=decode(sparse.csr_matrix(direct),W,b)[0]
        assert np.max(np.abs(oracle.astype(np.float32)-out[j].astype(np.float32)))<.002
    assert not np.any(out[~e]) and np.all(np.any(out[e]!=0,axis=1))
    return rows,out,int(e.sum()),int(intact.sum()),int(affected.sum())


def battery():
    flags=B.unpack(np.array([np.uint64(1)<<np.uint64(63)],np.uint64),
                   np.array([1],np.uint64))
    assert flags.shape==(1,64) and flags[0,0] and flags[0,63] and flags.sum()==2
    W=np.zeros((2,D),dtype=np.float32);W[0,0]=W[1,1]=1
    b=np.zeros(D,np.float32)
    z=decode(sparse.csr_matrix([[2.,0.]],dtype=np.float32),W,b)
    assert z.shape==(1,D) and z[0,0]==1 and not np.any(z[0,1:])
    P=sparse.csr_matrix([[1/64,1/64]],dtype=np.float32)
    R=sparse.vstack([sparse.csr_matrix([[1.,0.],[0.,1.]],dtype=np.float32),
                     sparse.csr_matrix((62,2),dtype=np.float32)],format='csr')
    bad=np.zeros((1,64),bool);bad[0,1]=True
    x=B.corrected_codes(P,R,bad,np.array([True]),np.array([63]))
    assert np.allclose(x.toarray(),[[1/63,0.]])
    assert not np.any(np.zeros((1,2),np.float16))
    OUT.mkdir(exist_ok=True)
    save(OUT/'battery.json',dict(complete=True,checks=5,
        inputs={str(p):sha(p) for p in (SPEC,Path(__file__),Path(B.__file__))}))
    print('all-atom region-first battery PASS 5')


def contract():
    source=json.loads((SOURCE/'complete.json').read_text())
    assert source['complete'] and source['rows']==N and source['shards']==2028
    assert source['eligible']==15_903_632
    inputs=(SPEC,Path(__file__),Path(B.__file__),B.PARAMS,
            SOURCE/'complete.json',B.PART/'complete.json',B.INDEX/'inventory.json')
    return dict(rows=N,dimensions=D,atoms=M,shards=2028,
                eligible=source['eligible'],method='all-atom region-first old-bit sensitivity',
                inputs={str(p):sha(p) for p in inputs})


def pilot():
    cert=json.loads((OUT/'battery.json').read_text())
    assert cert['complete'] and cert['inputs']=={
        str(p):sha(p) for p in (SPEC,Path(__file__),Path(B.__file__))}
    W,b=load_decoder(B.PARAMS)
    old=np.memmap(SOURCE/'embeddings_normed.mmap',dtype=np.float16,mode='r',shape=(N,D))
    eligible=np.load(SOURCE/'eligible.npy',mmap_mode='r')
    retained=np.load(SOURCE/'retained_regions.npy',mmap_mode='r')
    raw=np.memmap(B.BASE/'iso_embeddings_normed.mmap',dtype=np.float16,mode='r',shape=(N,D))
    stems=('fov_capped__corrected-apple-000001',
           'fov90__corrected-google-000001',
           'native_corrected__expansion-mapillary_expansion-000000')
    results=[]
    for stem in stems:
        rows,out,ne,ni,na=part(stem,W,b,old,eligible,retained)
        assert ne>0 and ni>0 and na>0
        j=int(np.flatnonzero(np.any(out!=0,axis=1))[0])
        a=out[j].astype(np.float32);r=raw[rows[j]].astype(np.float32)
        cosine=float(np.dot(a,r)/(np.linalg.norm(a)*np.linalg.norm(r)))
        assert 0<cosine<=1.0001
        results.append(dict(stem=stem,rows=len(rows),eligible=ne,intact=ni,
                            affected=na,first_reconstruction_raw_cosine=cosine,
                            output_sha256=hash_arrays(out)))
    save(OUT/'pilot.json',dict(complete=True,contract=contract(),results=results))
    print('all-atom real pilot PASS 3 sources',flush=True)


def run():
    p=json.loads((OUT/'pilot.json').read_text())
    assert p['complete'] and p['contract']==contract()
    ct=contract();cp=OUT/'contract.json'
    if cp.exists():assert json.loads(cp.read_text())==ct
    else:save(cp,ct)
    inventory=json.loads((B.INDEX/'inventory.json').read_text())
    assert len(inventory)==2028
    OUT.mkdir(exist_ok=True);(OUT/'parts').mkdir(exist_ok=True)
    path=OUT/'embeddings_normed.mmap'
    if not path.exists():
        mm=np.memmap(path,dtype=np.float16,mode='w+',shape=(N,D));mm.flush();del mm
    assert path.stat().st_size==N*D*2
    mm=np.memmap(path,dtype=np.float16,mode='r+',shape=(N,D))
    old=np.memmap(SOURCE/'embeddings_normed.mmap',dtype=np.float16,mode='r',shape=(N,D))
    eligible=np.load(SOURCE/'eligible.npy',mmap_mode='r')
    retained=np.load(SOURCE/'retained_regions.npy',mmap_mode='r')
    W,b=load_decoder(B.PARAMS)
    totals=[];expected_next=0
    for number,item in enumerate(inventory,1):
        stem=item['stem'];n=int(item['frames'])
        code=B.CODES/f'{stem}.codes.npz';pool=B.POOL/f'{stem}.means.npz'
        index=B.CODES/f'{stem}.global_index.npy'
        part_index=B.PART/'parts'/f'{stem}.parquet'
        first=int(np.load(index,mmap_mode='r')[0])
        assert first==expected_next;expected_next+=n
        sl=slice(first,first+n)
        key=dict(contract_sha256=sha(cp),stem=stem,row0=first,rows=n,
            code_sha256=sha(code),pool_sha256=sha(pool),
            index_sha256=sha(index),part_index_sha256=sha(part_index))
        receipt=OUT/'parts'/f'{stem}.json'
        if receipt.exists():
            rec=json.loads(receipt.read_text())
            assert rec['key']==key and rec['output_sha256']==hash_arrays(mm[sl])
        else:
            rows,out,ne,ni,na=part(stem,W,b,old,eligible,retained)
            assert len(rows)==n and rows[0]==first
            mm[sl]=out;mm.flush()
            rec=dict(key=key,eligible=ne,intact=ni,affected=na,
                zero=int(np.count_nonzero(~np.any(out!=0,axis=1))),
                output_sha256=hash_arrays(out))
            save(receipt,rec)
        totals.append(rec)
        if number%25==0 or number==len(inventory):
            save(OUT/'progress.json',dict(shards=number,total=2028,
                rows=sum(x['key']['rows'] for x in totals),
                eligible=sum(x['eligible'] for x in totals)))
            print(f'{number}/2028 all-atom shards',flush=True)
    assert expected_next==N
    assert sum(x['eligible'] for x in totals)==ct['eligible']
    assert sum(x['intact']+x['affected'] for x in totals)==ct['eligible']
    assert sum(x['zero'] for x in totals)==N-ct['eligible']
    for name in ('eligible.npy','retained_regions.npy'):
        target=OUT/name
        if not target.exists():target.symlink_to((SOURCE/name).resolve())
        assert sha(target)==sha(SOURCE/name)
    save(OUT/'complete.json',dict(complete=True,rows=N,shards=2028,
        eligible=ct['eligible'],intact=sum(x['intact'] for x in totals),
        affected=sum(x['affected'] for x in totals),
        zero=sum(x['zero'] for x in totals),contract_sha256=sha(cp),
        scope='Full-corpus all-atom region-first old-bit sensitivity; old bits are not a certified exterior mask.'))
    print('all-atom region-first sensitivity complete',flush=True)


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('battery','pilot','run')
    {'battery':battery,'pilot':pilot,'run':run}[sys.argv[1]]()
