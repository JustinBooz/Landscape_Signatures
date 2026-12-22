#!/usr/bin/env python3
"""Full-corpus atom-derived candidate sketch of the masked token field.

The final metric is unchanged and exact. This 512D signed CountSketch only
retrieves candidates; 24 smooth spatial eigenmodes retain 95.1% of the
positional kernel trace before hashing. Candidate recall must be audited.
"""
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
from numba import njit

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import build_exterior_mask_v1 as M
import build_region_first_exterior_sensitivity as B
import direct_atom_flat_codes as F
import direct_atom_exact_kernel as E

OUT=Path('/media/jubooz/DISK_1/v2_direct_atom_spatial_sketch_20260925')
GEO=ROOT/'graph_pipeline/outputs_v2_vitl_maskaware_regionmean_geometry'
WIDTH=512
MODES=24
WORKERS=8
SEED=20260925

def basis():
    w,U=np.linalg.eigh(E.spatial_kernel().astype(np.float64))
    order=np.argsort(w)[::-1];w=w[order];U=U[:,order]
    captured=float(w[:MODES].sum()/w.sum())
    spatial=(U[:,:MODES]*np.sqrt(w[:MODES])[None,:]).astype(np.float32)
    rng=np.random.default_rng(SEED)
    bucket=rng.integers(0,WIDTH,size=(B.M,MODES),dtype=np.uint16)
    sign=(rng.integers(0,2,size=(B.M,MODES),dtype=np.int8)*2-1).astype(np.int8)
    return spatial,bucket,sign,captured

@njit(cache=True)
def encode(rows,ptr,ix,val,norm,bits,spatial,bucket,sign,lut):
    out=np.zeros((len(rows),WIDTH),np.float32)
    for i in range(len(rows)):
        row=rows[i];mask=bits[row]
        for c in range(64):
            if ((mask>>np.uint64(c))&np.uint64(1))==0:continue
            token=row*64+c;nr=norm[token]
            if nr<=0:continue
            for j in range(ptr[token],ptr[token+1]):
                atom=ix[j];x=E.half_value(val[j],lut)/nr
                for m in range(MODES):
                    h=bucket[atom,m]
                    out[i,h]+=x*spatial[c,m]*sign[atom,m]
    return out

def split(total,worker):
    return range(worker*total//WORKERS,(worker+1)*total//WORKERS)

def battery():
    spatial,bucket,sign,captured=basis()
    assert spatial.shape==(64,MODES) and bucket.shape==(B.M,MODES)
    assert .95<captured<.96
    assert bucket.min()>=0 and bucket.max()<WIDTH and np.isin(sign,[-1,1]).all()
    ptr=np.ones(65,np.int64);ptr[0]=0
    val=np.array([1],np.float16).view(np.uint16)
    norms=np.zeros(64,np.float32);norms[0]=1
    toy=encode(np.array([0],np.int64),ptr,np.array([7],np.uint16),val,
        norms,np.array([1],np.uint64),spatial,bucket,sign,E.half_lut())
    assert toy.shape==(1,WIDTH) and np.linalg.norm(toy)>0
    OUT.mkdir(exist_ok=True,parents=True)
    M.save(OUT/'battery.json',dict(complete=True,checks=4,
        script_sha256=M.sha(__file__)))
    print('spatial CountSketch battery PASS 4, positional trace',captured,flush=True)

def prepare():
    assert json.loads((OUT/'battery.json').read_text())['script_sha256']==M.sha(__file__)
    flat=json.loads((F.OUT/'complete.json').read_text())
    original=np.load(GEO/'original_row.npy',mmap_mode='r')
    assert len(original)==15902406 and flat['rows']==B.N
    spatial,bucket,sign,captured=basis()
    ct=dict(script_sha256=M.sha(__file__),flat_sha256=M.sha(F.OUT/'complete.json'),
        mask_sha256=M.sha(M.OUT/'primary_bits.npy'),
        original_row_sha256=M.sha(GEO/'original_row.npy'),
        width=WIDTH,modes=MODES,seed=SEED,workers=WORKERS,
        spatial_kernel_sha256=M.sha(E.__file__),
        spatial_trace_captured=captured,
        scope='candidate retrieval only; exact original sparse token kernel final')
    cp=OUT/'contract.json'
    if cp.exists():assert json.loads(cp.read_text())==ct
    else:M.save(cp,ct)
    shape=(len(original),WIDTH)
    path=OUT/'sketch_f16.npy'
    if path.exists():assert np.load(path,mmap_mode='r').shape==shape
    else:
        need=len(original)*WIDTH*2+4096
        assert shutil.disk_usage(OUT).free-need>60_000_000_000
        np.lib.format.open_memmap(path,mode='w+',dtype=np.float16,shape=shape)
    (OUT/'parts').mkdir(exist_ok=True)
    print('spatial CountSketch prepared',shape,'positional trace',captured,flush=True)

def worker(worker_id):
    ct=json.loads((OUT/'contract.json').read_text())
    assert ct['script_sha256']==M.sha(__file__)
    layout=json.loads((F.OUT/'layout.json').read_text())
    flat=json.loads((F.OUT/'complete.json').read_text())
    original=np.load(GEO/'original_row.npy',mmap_mode='r')
    out=np.load(OUT/'sketch_f16.npy',mmap_mode='r+')
    ptr=np.load(F.OUT/'indptr.npy',mmap_mode='r')
    ix=np.memmap(F.OUT/'indices_uint16.mmap',dtype=np.uint16,mode='r',shape=(flat['nnz'],))
    val=np.memmap(F.OUT/'values_uint16.mmap',dtype=np.uint16,mode='r',shape=(flat['nnz'],))
    norm=np.load(F.OUT/'token_l2.npy',mmap_mode='r')
    bits=np.load(M.OUT/'primary_bits.npy',mmap_mode='r')
    spatial,bucket,sign,_=basis();lut=E.half_lut()
    parts=OUT/'parts'
    for j in split(len(layout['parts']),worker_id):
        p=layout['parts'][j];receipt=parts/f"{p['stem']}.json"
        a=int(np.searchsorted(original,p['row_start']))
        b=int(np.searchsorted(original,p['row_end']))
        if receipt.exists():
            rec=json.loads(receipt.read_text())
            assert rec['start']==a and rec['end']==b
            assert rec['output_sha256']==B.sha_bytes(out[a:b])
            continue
        rows=np.asarray(original[a:b],np.int64)
        z=encode(rows,ptr,ix,val,norm,bits,spatial,bucket,sign,lut)
        lengths=np.linalg.norm(z,axis=1)
        assert np.isfinite(z).all() and np.all(lengths>0)
        z/=lengths[:,None]
        out[a:b]=z.astype(np.float16)
        F.flush_slice(out,a*WIDTH,b*WIDTH)
        M.save(receipt,dict(start=a,end=b,worker=worker_id,source_stem=p['stem'],
            output_sha256=B.sha_bytes(out[a:b])))
        if j%50==0:
            M.save(OUT/f'worker_{worker_id}.json',dict(shard=j,compact_row=b))
            print('spatial CountSketch worker',worker_id,'shard',j,'/',len(layout['parts']),flush=True)
    print('spatial CountSketch worker',worker_id,'complete',flush=True)

def finalize():
    layout=json.loads((F.OUT/'layout.json').read_text())
    parts=OUT/'parts'
    assert all((parts/f"{p['stem']}.json").exists() for p in layout['parts'])
    path=OUT/'sketch_f16.npy'
    M.save(OUT/'complete.json',dict(complete=True,rows=15902406,width=WIDTH,
        modes=MODES,contract_sha256=M.sha(OUT/'contract.json'),
        sketch_sha256=M.sha(path),receipts=len(layout['parts']),
        note='Candidate sketch only; exact sparse atom-token kernel unchanged'))
    print('spatial CountSketch complete',flush=True)

if __name__=='__main__':
    assert len(sys.argv)>=2
    if sys.argv[1]=='battery':battery()
    elif sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='worker':worker(int(sys.argv[2]))
    elif sys.argv[1]=='finalize':finalize()
    else:raise SystemExit('battery|prepare|worker ID|finalize')
