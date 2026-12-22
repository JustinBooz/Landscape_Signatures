#!/usr/bin/env python3
"""Immediate full-corpus mask-aware geometry from observed ViT-L region scores."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import build_exterior_mask_v1 as M
import reconstruct_exterior_mask_v1 as R
import build_region_first_exterior_sensitivity as B
import atom_field_region_fit as F

OUT=ROOT/'graph_pipeline/outputs_v2_vitl_maskaware_regionmean_v1_20260925'
SPEC=ROOT/'v2/atom_field_fast_geometry_20260925.md'
K=127
P=32
BIN=np.array([(r//4)*2+c//4 for r in range(8) for c in range(8)])

def reduce_scores(q,scale,keep):
    n=keep.sum(1).astype(np.uint8)
    x=q.astype(np.float32)*scale.astype(np.float32)[...,None]
    x*=keep[...,None]
    mean=x.sum(1)/np.maximum(n[:,None],1)
    norm=np.linalg.norm(mean,axis=1)
    good=(n>=8)&(norm>1e-8)
    out=np.zeros((len(n),K),np.float16)
    out[good]=(mean[good]/norm[good,None]).astype(np.float16)
    variance=np.full((len(n),P),np.nan,np.float16)
    if good.any():
        raw_var=(x[:,:,:P]**2).sum(1)/np.maximum(n[:,None],1)-mean[:,:P]**2
        variance[good]=np.maximum(raw_var[good],0).astype(np.float16)
    bins=np.full((len(n),4,P),np.nan,np.float16)
    support=np.zeros((len(n),4),np.uint8)
    for j in range(4):
        ix=BIN==j
        support[:,j]=keep[:,ix].sum(1).astype(np.uint8)
        yes=good&(support[:,j]>=4)
        if yes.any():
            bins[yes,j]=(x[yes][:,ix,:P].sum(1)/support[yes,j,None]).astype(np.float16)
    return out,n,good,variance,bins,support

def battery():
    q=np.zeros((2,64,K),np.int8);s=np.ones((2,64),np.float16)
    q[0,0,0]=2;q[0,1,0]=4;q[0,2:4,1]=1
    q[1,:,0]=2
    keep=np.zeros((2,64),bool);keep[0,:8]=True;keep[1]=True
    z,n,g,v,b,bs=reduce_scores(q,s,keep)
    assert n.tolist()==[8,64] and g.tolist()==[True,True]
    assert np.allclose(z[0,:2],[3,1]/np.sqrt(10),atol=.001)
    assert z[1,0]==1 and not z[1,1:].any()
    assert bs[0].tolist()==[4,4,0,0] and np.isnan(b[0,2:]).all()
    assert bs[1].tolist()==[16,16,16,16] and np.isfinite(v[1]).all()
    OUT.mkdir(parents=True,exist_ok=True)
    M.save(OUT/'battery.json',dict(complete=True,checks=6,
        inputs={str(p):M.sha(p) for p in [Path(__file__),SPEC]}))
    print('mask-aware region-token battery PASS 6',flush=True)

def run():
    cert=json.loads((OUT/'battery.json').read_text())
    assert cert['complete'] and cert['inputs']=={
        str(p):M.sha(p) for p in [Path(__file__),SPEC]}
    mask=json.loads((M.OUT/'complete.json').read_text())
    ct=dict(script_sha256=M.sha(__file__),spec_sha256=M.sha(SPEC),
        mask_sha256=M.sha(M.OUT/'complete.json'),
        bits_sha256=M.sha(M.OUT/'primary_bits.npy'),
        score_meta_sha256=M.sha(F.META),
        score_shape=[B.N,64,K],rows=B.N,axes=K,
        scope='Region-token observed mean, first32 variance and supported spatial bins; n>=8')
    cp=OUT/'contract.json'
    if cp.exists():assert json.loads(cp.read_text())==ct
    else:M.save(cp,ct)
    if (OUT/'complete.json').exists():
        done=json.loads((OUT/'complete.json').read_text())
        assert done['contract_sha256']==M.sha(cp)
        print('mask-aware region mean checkpoint verified');return
    q=np.load(F.SCORES/'scores8_centered.npy',mmap_mode='r')
    s=np.load(F.SCORES/'scores8_centered.scale.npy',mmap_mode='r')
    bits=np.load(M.OUT/'primary_bits.npy',mmap_mode='r')
    assert q.shape==(B.N,64,K) and s.shape==(B.N,64)
    path=OUT/'region_mean_normed.mmap'
    y=np.memmap(path,dtype=np.float16,mode='r+' if path.exists() else 'w+',shape=(B.N,K))
    countpath=OUT/'retained_cells.npy'
    counts=np.load(countpath,mmap_mode='r+') if countpath.exists() else np.lib.format.open_memmap(countpath,mode='w+',dtype=np.uint8,shape=(B.N,))
    fields={}
    for name,shape,dtype in [('variance.npy',(B.N,P),np.float16),
                             ('bin_mean.npy',(B.N,4,P),np.float16),
                             ('bin_support.npy',(B.N,4),np.uint8)]:
        p=OUT/name
        fields[name]=np.load(p,mmap_mode='r+') if p.exists() else \
            np.lib.format.open_memmap(p,mode='w+',dtype=dtype,shape=shape)
    inv=json.loads((B.INDEX/'inventory.json').read_text())
    parts=OUT/'parts';parts.mkdir(exist_ok=True)
    start=0;eligible=0;retained=0;intact=0
    for no,item in enumerate(inv,1):
        end=start+int(item['frames']);stem=item['stem'];sl=slice(start,end)
        rp=parts/f'{stem}.json'
        if rp.exists():
            rec=json.loads(rp.read_text())
            assert rec['start']==start and rec['end']==end
            assert rec['output_sha256']==B.sha_bytes(y[sl],counts[sl],
                *(fields[name][sl] for name in fields))
        else:
            stats=[]
            for a in range(start,end,512):
                e=min(a+512,end)
                z,n,good,v,bb,bs=reduce_scores(q[a:e],s[a:e],R.unpack(bits[a:e]))
                assert np.array_equal(good,n>=8)
                y[a:e]=z;counts[a:e]=n
                fields['variance.npy'][a:e]=v
                fields['bin_mean.npy'][a:e]=bb
                fields['bin_support.npy'][a:e]=bs
                stats.append((int(good.sum()),int(n.sum()),int((n==64).sum())))
            y.flush();counts.flush()
            for field in fields.values():field.flush()
            rec=dict(start=start,end=end,eligible=sum(v[0] for v in stats),
                retained=sum(v[1] for v in stats),intact=sum(v[2] for v in stats),
                output_sha256=B.sha_bytes(y[sl],counts[sl],
                    *(fields[name][sl] for name in fields)))
            M.save(rp,rec)
        eligible+=rec['eligible'];retained+=rec['retained'];intact+=rec['intact'];start=end
        if no%25==0:
            M.save(OUT/'progress.json',dict(shards=no,rows=start,eligible=eligible))
            print('mask-aware region mean',no,'/',len(inv),'rows',start,flush=True)
    assert start==B.N and eligible==mask['eligible']
    assert retained==mask['E_cells'] and intact==mask['intact']
    M.save(OUT/'complete.json',dict(complete=True,rows=B.N,eligible=eligible,
        retained_regions=retained,intact=intact,axes=K,
        contract_sha256=M.sha(cp),vector_sha256=M.sha(path),counts_sha256=M.sha(countpath),
        bits_sha256=ct['bits_sha256'],
        fields={name:M.sha(OUT/name) for name in fields},
        token_mapping='Original row r, cell c -> original CSR code shard and row (r-shard_start)*64+c',
        scope='Original-row observed region-token means, variance, spatial bins and support'))
    print('mask-aware region-token geometry input complete',eligible,flush=True)

if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('battery','run')
    {'battery':battery,'run':run}[sys.argv[1]]()
