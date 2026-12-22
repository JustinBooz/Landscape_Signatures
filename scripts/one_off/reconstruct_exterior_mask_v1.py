#!/usr/bin/env python3
"""Resumable all-atom ViT-L pooling over a frozen exterior-part mask."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
from scipy import sparse

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import build_exterior_mask_v1 as M
import build_region_first_exterior_sensitivity as B
from isolated_signal_reconstruction import load_decoder


def outdir(arm):return ROOT/f'graph_pipeline/outputs_v2_vitl_exterior_v1_{arm}'


def unpack(bits):
    return np.unpackbits(np.asarray(bits,dtype='<u8').view(np.uint8).reshape(-1,8),
                         axis=1,bitorder='little').astype(bool)


def pool_codes(R,keep):
    n=len(keep);count=keep.sum(axis=1)
    assert R.shape[0]==n*64
    owner,cell=np.where(keep)
    weights=(1./count[owner]).astype(np.float32)
    selector=sparse.csr_matrix((weights,(owner,owner*64+cell)),shape=(n,n*64))
    return (selector@R).tocsr(),count


def decode(stem,bits,W,b):
    gi=np.load(B.CODES/f'{stem}.global_index.npy',mmap_mode='r')
    assert np.array_equal(gi,np.arange(gi[0],gi[0]+len(gi)))
    keep=unpack(bits[gi[0]:gi[-1]+1])
    R=B.csr(B.CODES/f'{stem}.codes.npz',len(gi)*64)
    pooled,count=pool_codes(R,keep);eligible=count>=8
    output=np.zeros((len(gi),B.D),np.float16)
    if eligible.any():
        z=np.asarray(pooled[eligible]@W,np.float32)+b
        norm=np.linalg.norm(z,axis=1)
        assert np.isfinite(z).all() and np.all(norm>0)
        output[eligible]=(z/norm[:,None]).astype(np.float16)
        for j in np.flatnonzero(eligible)[np.unique(np.linspace(0,eligible.sum()-1,3,dtype=int))]:
            mean=sparse.csr_matrix(R[j*64:(j+1)*64][keep[j]].mean(axis=0))
            direct=np.asarray(mean@W,np.float32).ravel()+b
            direct/=np.linalg.norm(direct)
            assert np.max(np.abs(direct-output[j].astype(np.float32)))<.002
    assert not output[~eligible].any()
    return gi,output,count.astype(np.uint8),eligible.astype(np.uint8)


def battery(arm):
    R=sparse.csr_matrix(np.arange(2*64*3,dtype=np.float32).reshape(128,3))
    keep=np.zeros((2,64),bool);keep[0,[0,2,63]]=True
    p,n=pool_codes(R,keep)
    assert np.allclose(p.toarray()[0],R[[0,2,63]].toarray().mean(axis=0))
    assert n.tolist()==[3,0] and not p.toarray()[1].any()
    assert np.array_equal(unpack(M.pack(keep)),keep)
    out=outdir(arm);out.mkdir(exist_ok=True)
    M.save(out/'battery.json',dict(complete=True,checks=3,
        inputs={str(p):M.sha(p) for p in [Path(__file__),Path(M.__file__),Path(B.__file__),M.SPEC]}))
    print('exterior vector battery PASS',flush=True)


def run(arm,pilot=False):
    out=outdir(arm)
    cert=json.loads((out/'battery.json').read_text())
    assert cert['complete'] and cert['inputs']=={
        str(p):M.sha(p) for p in [Path(__file__),Path(M.__file__),Path(B.__file__),M.SPEC]}
    done=json.loads((M.OUT/'complete.json').read_text())
    assert done['complete'] and done['rows']==B.N and done['shards']==2028
    bitpath=M.OUT/f'{arm}_bits.npy';bits=np.load(bitpath,mmap_mode='r')
    ct=dict(arm=arm,rows=B.N,dimensions=B.D,mask_receipt_sha256=M.sha(M.OUT/'complete.json'),
        bitmap_sha256=M.sha(bitpath),decoder_sha256=M.sha(B.PARAMS),
        code_sha256=M.sha(Path(__file__)),min_retained=8)
    cp=out/'contract.json'
    if cp.exists():assert json.loads(cp.read_text())==ct
    else:M.save(cp,ct)
    W,b=load_decoder(B.PARAMS)
    inventory=json.loads((B.INDEX/'inventory.json').read_text())
    if pilot:
        examples=['fov_capped__corrected-apple-000001','fov90__corrected-google-000001',
                  'native_corrected__expansion-mapillary_expansion-000000']
        results=[]
        for stem in examples:
            gi,z,k,e=decode(stem,bits,W,b)
            assert e.any()
            results.append(dict(stem=stem,rows=len(gi),eligible=int(e.sum()),
                                retained_cells=int(k.sum()),sha256=B.sha_bytes(z)))
        M.save(out/'pilot.json',dict(complete=True,contract=ct,results=results))
        print('exterior vector pilot PASS',results,flush=True);return
    assert json.loads((out/'pilot.json').read_text())['contract']==ct
    path=out/'embeddings_normed.mmap'
    mm=np.memmap(path,dtype=np.float16,mode='r+' if path.exists() else 'w+',shape=(B.N,B.D))
    arrays={}
    for name in ['eligible','retained_regions']:
        p=out/f'{name}.npy'
        arrays[name]=np.load(p,mmap_mode='r+') if p.exists() else \
            np.lib.format.open_memmap(p,mode='w+',dtype=np.uint8,shape=(B.N,))
    (out/'parts').mkdir(exist_ok=True);cursor=0;records=[]
    for no,item in enumerate(inventory,1):
        stem=item['stem'];n=int(item['frames']);sl=slice(cursor,cursor+n)
        gi=np.load(B.CODES/f'{stem}.global_index.npy',mmap_mode='r')
        assert len(gi)==n and np.array_equal(gi,np.arange(cursor,cursor+n))
        key=dict(contract_sha256=M.sha(cp),stem=stem,start=cursor,rows=n,
                 index_sha256=M.sha(B.CODES/f'{stem}.global_index.npy'),
                 code_sha256=M.sha(B.CODES/f'{stem}.codes.npz'))
        rp=out/'parts'/f'{stem}.json'
        if rp.exists():
            rec=json.loads(rp.read_text());assert rec['key']==key
            assert rec['output_sha256']==B.sha_bytes(mm[sl],arrays['eligible'][sl],arrays['retained_regions'][sl])
        else:
            rows,z,k,e=decode(stem,bits,W,b)
            mm[sl]=z;arrays['eligible'][sl]=e;arrays['retained_regions'][sl]=k
            mm.flush()
            for a in arrays.values():a.flush()
            rec=dict(key=key,eligible=int(e.sum()),intact=int(((k==64)&e.astype(bool)).sum()),
                retained_cells=int(k.sum()),output_sha256=B.sha_bytes(z,e,k))
            M.save(rp,rec)
        records.append(rec);cursor+=n
        if no%25==0:
            progress=dict(shards=no,total=2028,rows=cursor,eligible=sum(r['eligible'] for r in records))
            M.save(out/'progress.json',progress);print(progress,flush=True)
    assert cursor==B.N
    if arm=='primary':assert sum(r['eligible'] for r in records)==done['eligible']
    M.save(out/'complete.json',dict(complete=True,rows=B.N,shards=2028,arm=arm,
        eligible=sum(r['eligible'] for r in records),intact=sum(r['intact'] for r in records),
        mask_generation_sha256=ct['mask_receipt_sha256'],contract_sha256=M.sha(cp),
        products={p.name:M.sha(p) for p in [path,out/'eligible.npy',out/'retained_regions.npy']},
        scope='Region-suppressed all-atom reconstruction; semantic validation separately gated'))
    print('exterior vector complete',arm,flush=True)


if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[1] in ('battery','pilot','run') and sys.argv[2] in M.RULES
    stage,arm=sys.argv[1:]
    if stage=='battery':battery(arm)
    else:run(arm,pilot=stage=='pilot')
