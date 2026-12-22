#!/usr/bin/env python3
"""Width-parameterized CountSketch of the masked sparse token field (candidate proposer only).

Same construction as direct_atom_spatial_countsketch.py (24 spatial eigenmodes
of the Gaussian positional kernel, signed bucket hashing of every original atom
activation, image-level normalization after all observed tokens contribute),
with the width and output directory as parameters. `fold(z, w2)` derives a
narrower CountSketch exactly by summing bucket pairs modulo w2 (uniform low
bits of the bucket draw; signs are per atom x mode) in float32 and
renormalizing. The exact sparse token kernel remains the only image metric.

Modes: battery | prepare | worker ID | finalize   (all take --width W)
"""
import json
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

GEO=ROOT/'graph_pipeline/outputs_v2_vitl_maskaware_regionmean_geometry'
MODES=24
WORKERS=8
SEED=20260925
N_COMPACT=15902406

def out_dir(width):return Path(f'/media/jubooz/DISK_1/v2_direct_atom_spatial_sketch_w{width}_20260925')

def basis(width):
    w,U=np.linalg.eigh(E.spatial_kernel().astype(np.float64))
    order=np.argsort(w)[::-1];w=w[order];U=U[:,order]
    captured=float(w[:MODES].sum()/w.sum())
    spatial=(U[:,:MODES]*np.sqrt(w[:MODES])[None,:]).astype(np.float32)
    rng=np.random.default_rng(SEED)
    bucket=rng.integers(0,width,size=(B.M,MODES),dtype=np.uint16)
    sign=(rng.integers(0,2,size=(B.M,MODES),dtype=np.int8)*2-1).astype(np.int8)
    return spatial,bucket,sign,captured

@njit(cache=True)
def encode(rows,ptr,ix,val,norm,bits,spatial,bucket,sign,lut,width):
    out=np.zeros((len(rows),width),np.float32)
    for i in range(len(rows)):
        row=rows[i];mask=bits[row]
        for c in range(64):
            if ((mask>>np.uint64(c))&np.uint64(1))==0:continue
            token=row*64+c;nr=norm[token]
            if nr<=0:continue
            for j in range(ptr[token],ptr[token+1]):
                atom=ix[j];x=E.half_value(val[j],lut)/nr
                for m in range(MODES):
                    out[i,bucket[atom,m]]+=x*spatial[c,m]*sign[atom,m]
    return out

def fold(z,width2):
    """Exact narrower CountSketch: sum buckets h and h+k*width2, then renormalize."""
    z=np.asarray(z,np.float32);w=z.shape[-1];assert w%width2==0
    y=z.reshape(*z.shape[:-1],w//width2,width2).sum(-2)
    return y/np.maximum(np.linalg.norm(y,axis=-1,keepdims=True),1e-12)

def split(total,worker):return range(worker*total//WORKERS,(worker+1)*total//WORKERS)

def battery(width):
    spatial,bucket,sign,captured=basis(width)
    assert spatial.shape==(64,MODES) and bucket.shape==(B.M,MODES) and .95<captured<.96
    assert bucket.min()>=0 and bucket.max()<width and np.isin(sign,[-1,1]).all()
    ptr=np.ones(65,np.int64);ptr[0]=0
    val=np.array([1],np.float16).view(np.uint16);norms=np.zeros(64,np.float32);norms[0]=1
    toy=encode(np.array([0],np.int64),ptr,np.array([7],np.uint16),val,norms,np.array([1],np.uint64),spatial,bucket,sign,E.half_lut(),width)
    assert toy.shape==(1,width) and np.linalg.norm(toy)>0
    # folding: an exact CountSketch at width/2 with hash h mod (width/2), i.e. the same
    # encode() with bucket % (width/2), up to normalization.
    rng=np.random.default_rng(3);T=30
    ptr=np.zeros(65,np.int64);idx=[];vals=[]
    for t in range(T):
        k=int(rng.integers(3,9));idx+=rng.choice(B.M,k,replace=False).tolist();vals+=(rng.random(k)+.1).tolist();ptr[t+1]=len(idx)
    ptr[T+1:]=len(idx)
    idx=np.array(idx,np.uint16);vals=np.array(vals,np.float16).view(np.uint16)
    norms=np.zeros(64,np.float32)
    v32=vals.view(np.float16).astype(np.float32)
    for t in range(T):norms[t]=np.sqrt((v32[ptr[t]:ptr[t+1]]**2).sum())
    bits=np.array([(1<<T)-1],np.uint64)
    z=encode(np.array([0],np.int64),ptr,idx,vals,norms,bits,spatial,bucket,sign,E.half_lut(),width)
    z/=np.linalg.norm(z)
    half=width//2
    z2=encode(np.array([0],np.int64),ptr,idx,vals,norms,bits,spatial,(bucket%half).astype(np.uint16),sign,E.half_lut(),half)
    z2/=np.linalg.norm(z2)
    assert np.allclose(fold(z,half),z2,atol=1e-5)
    o=out_dir(width);o.mkdir(exist_ok=True,parents=True)
    M.save(o/'battery.json',dict(complete=True,checks=5,width=width,script_sha256=M.sha(__file__)))
    print('width-parameterized CountSketch battery PASS 5, width',width,'positional trace',captured,flush=True)

def prepare(width):
    o=out_dir(width)
    assert json.loads((o/'battery.json').read_text())['script_sha256']==M.sha(__file__)
    flat=json.loads((F.OUT/'complete.json').read_text())
    original=np.load(GEO/'original_row.npy',mmap_mode='r');assert len(original)==N_COMPACT and flat['rows']==B.N
    spatial,bucket,sign,captured=basis(width)
    ct=dict(script_sha256=M.sha(__file__),flat_sha256=M.sha(F.OUT/'complete.json'),mask_sha256=M.sha(M.OUT/'primary_bits.npy'),
        original_row_sha256=M.sha(GEO/'original_row.npy'),width=width,modes=MODES,seed=SEED,workers=WORKERS,
        spatial_kernel_sha256=M.sha(E.__file__),spatial_trace_captured=captured,
        scope='candidate retrieval only; exact original sparse token kernel final')
    cp=o/'contract.json'
    if cp.exists():assert json.loads(cp.read_text())==ct
    else:M.save(cp,ct)
    path=o/'sketch_f16.npy';shape=(N_COMPACT,width)
    if path.exists():assert np.load(path,mmap_mode='r').shape==shape
    else:
        need=N_COMPACT*width*2+4096
        assert shutil.disk_usage(o).free-need>60_000_000_000
        # NTFS3 rejects one huge extension: write the npy header, then grow in bounded steps.
        with open(path,'wb') as f:
            np.lib.format.write_array_header_1_0(f,dict(descr='<f2',fortran_order=False,shape=shape))
            header=f.tell()
        F.ensure_large_file(path,header+N_COMPACT*width*2)
        assert np.load(path,mmap_mode='r').shape==shape
    (o/'parts').mkdir(exist_ok=True)
    print('CountSketch prepared',shape,'positional trace',captured,flush=True)

def worker(width,worker_id):
    o=out_dir(width);ct=json.loads((o/'contract.json').read_text());assert ct['script_sha256']==M.sha(__file__)
    layout=json.loads((F.OUT/'layout.json').read_text());flat=json.loads((F.OUT/'complete.json').read_text())
    original=np.load(GEO/'original_row.npy',mmap_mode='r')
    out=np.load(o/'sketch_f16.npy',mmap_mode='r+')
    ptr=np.load(F.OUT/'indptr.npy',mmap_mode='r')
    ix=np.memmap(F.OUT/'indices_uint16.mmap',dtype=np.uint16,mode='r',shape=(flat['nnz'],))
    val=np.memmap(F.OUT/'values_uint16.mmap',dtype=np.uint16,mode='r',shape=(flat['nnz'],))
    norm=np.load(F.OUT/'token_l2.npy',mmap_mode='r');bits=np.load(M.OUT/'primary_bits.npy',mmap_mode='r')
    spatial,bucket,sign,_=basis(width);lut=E.half_lut()
    for j in split(len(layout['parts']),worker_id):
        p=layout['parts'][j];receipt=o/'parts'/f"{p['stem']}.json"
        a=int(np.searchsorted(original,p['row_start']));b=int(np.searchsorted(original,p['row_end']))
        if receipt.exists():
            rec=json.loads(receipt.read_text());assert rec['start']==a and rec['end']==b
            assert rec['output_sha256']==B.sha_bytes(out[a:b]);continue
        rows=np.asarray(original[a:b],np.int64)
        z=encode(rows,ptr,ix,val,norm,bits,spatial,bucket,sign,lut,width)
        lengths=np.linalg.norm(z,axis=1);assert np.isfinite(z).all() and np.all(lengths>0)
        z/=lengths[:,None];out[a:b]=z.astype(np.float16)
        F.flush_slice(out,a*width,b*width)
        M.save(receipt,dict(start=a,end=b,worker=worker_id,source_stem=p['stem'],output_sha256=B.sha_bytes(out[a:b])))
        if j%50==0:print('CountSketch worker',width,worker_id,'shard',j,'/',len(layout['parts']),flush=True)
    print('CountSketch worker',width,worker_id,'complete',flush=True)

def finalize(width):
    o=out_dir(width);layout=json.loads((F.OUT/'layout.json').read_text())
    assert all((o/'parts'/f"{p['stem']}.json").exists() for p in layout['parts'])
    M.save(o/'complete.json',dict(complete=True,rows=N_COMPACT,width=width,modes=MODES,contract_sha256=M.sha(o/'contract.json'),
        sketch_sha256=M.sha(o/'sketch_f16.npy'),receipts=len(layout['parts']),
        note='Candidate sketch only; exact sparse atom-token kernel unchanged'))
    print('CountSketch complete',width,flush=True)

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['battery','prepare','worker','finalize'])
    ap.add_argument('--width',type=int,default=2048);ap.add_argument('--worker',type=int,default=0)
    a=ap.parse_args()
    if a.mode=='battery':battery(a.width)
    elif a.mode=='prepare':prepare(a.width)
    elif a.mode=='worker':worker(a.width,a.worker)
    else:finalize(a.width)
