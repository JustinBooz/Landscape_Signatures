#!/usr/bin/env python3
"""Compact observed-token axis distributions without hard spatial bins."""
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

OUT=ROOT/'graph_pipeline/outputs_v2_vitl_token_axes_summary_v1_20260925'
K=32
POLES=16
SPEC=ROOT/'v2/direct_atom_token_geometry_20260925.md'

def summarize(z,keep):
    n=keep.sum(1)
    good=n>=8
    masked=np.where(keep[...,None],z,0.)
    mean=masked.sum(1)/np.maximum(n[:,None],1)
    var=np.maximum((masked*masked).sum(1)/np.maximum(n[:,None],1)-mean*mean,0)
    pos=np.where(keep[...,None],z[:,:,:POLES],-np.inf)
    neg=np.where(keep[...,None],z[:,:,:POLES],np.inf)
    top_pos=pos.argmax(1).astype(np.uint8);top_neg=neg.argmin(1).astype(np.uint8)
    pos_val=np.take_along_axis(pos,top_pos[:,None,:],axis=1)[:,0]
    neg_val=np.take_along_axis(neg,top_neg[:,None,:],axis=1)[:,0]
    for x in (mean,var,pos_val,neg_val):x[~good]=np.nan
    top_pos[~good]=255;top_neg[~good]=255
    return mean,var,pos_val,neg_val,top_pos,top_neg,n

def battery():
    z=np.zeros((2,64,K),np.float32);keep=np.zeros((2,64),bool)
    keep[0,:8]=True;z[0,:8,0]=np.arange(8)
    keep[1,:]=True;z[1,:,0]=2
    m,v,p,n,pc,nc,c=summarize(z,keep)
    assert c.tolist()==[8,64]
    assert m[0,0]==3.5 and np.isclose(v[0,0],5.25)
    assert pc[0,0]==7 and nc[0,0]==0 and p[0,0]==7 and n[0,0]==0
    assert m[1,0]==2 and v[1,0]==0
    OUT.mkdir(exist_ok=True,parents=True)
    M.save(OUT/'battery.json',dict(complete=True,checks=5,
        inputs={str(p):M.sha(p) for p in [Path(__file__),SPEC]}))
    print('observed token-axis summary battery PASS 5',flush=True)

def run():
    b=json.loads((OUT/'battery.json').read_text())
    assert b['complete'] and b['inputs']=={str(p):M.sha(p) for p in [Path(__file__),SPEC]}
    fit=json.loads((F.OUT/'region_fit_complete.json').read_text())
    assert fit['complete']
    with np.load(F.OUT/'region_fit.npz') as x:
        mu=x['mean'].astype(np.float32);U=x['rotation'][:,:K].astype(np.float32)
    offset=mu@U
    ct=dict(script_sha256=M.sha(__file__),spec_sha256=M.sha(SPEC),
        fit_sha256=M.sha(F.OUT/'region_fit_complete.json'),
        mask_sha256=M.sha(M.OUT/'complete.json'),
        score_meta_sha256=M.sha(F.META),rows=B.N,k=K,poles=POLES)
    cp=OUT/'contract.json'
    if cp.exists():assert json.loads(cp.read_text())==ct
    else:M.save(cp,ct)
    if (OUT/'complete.json').exists():
        done=json.loads((OUT/'complete.json').read_text())
        assert done['contract_sha256']==M.sha(cp)
        print('token-axis summary checkpoint verified');return
    q=np.load(F.SCORES/'scores8_centered.npy',mmap_mode='r')
    scale=np.load(F.SCORES/'scores8_centered.scale.npy',mmap_mode='r')
    bits=np.load(M.OUT/'primary_bits.npy',mmap_mode='r')
    shapes={'mean.npy':(B.N,K),'variance.npy':(B.N,K),
        'pole_positive.npy':(B.N,POLES),'pole_negative.npy':(B.N,POLES),
        'pole_positive_cell.npy':(B.N,POLES),'pole_negative_cell.npy':(B.N,POLES)}
    arr={}
    for name,shape in shapes.items():
        p=OUT/name;dtype=np.uint8 if name.endswith('_cell.npy') else np.float16
        arr[name]=np.load(p,mmap_mode='r+') if p.exists() else np.lib.format.open_memmap(p,mode='w+',dtype=dtype,shape=shape)
    inv=json.loads((B.INDEX/'inventory.json').read_text())
    parts=OUT/'parts';parts.mkdir(exist_ok=True)
    start=0;eligible=0
    for no,item in enumerate(inv,1):
        end=start+int(item['frames']);stem=item['stem'];sl=slice(start,end)
        rp=parts/f'{stem}.json'
        if rp.exists():
            rec=json.loads(rp.read_text())
            assert rec['start']==start and rec['end']==end
            assert rec['sha256']==B.sha_bytes(*(arr[name][sl] for name in shapes))
        else:
            c=0
            for a in range(start,end,512):
                e=min(a+512,end);keep=R.unpack(bits[a:e])
                z=np.zeros((e-a,64,K),np.float32)
                if keep.any():
                    x=q[a:e][keep].astype(np.float32)*scale[a:e][keep].astype(np.float32)[:,None]
                    z[keep]=x@U-offset
                mean,var,p,n,pc,nc,count=summarize(z,keep)
                values=[mean,var,p,n,pc,nc]
                for name,value in zip(shapes,values):arr[name][a:e]=value
                c+=int((count>=8).sum())
            for x in arr.values():x.flush()
            rec=dict(start=start,end=end,eligible=c,
                sha256=B.sha_bytes(*(arr[name][sl] for name in shapes)))
            M.save(rp,rec)
        eligible+=rec['eligible'];start=end
        if no%25==0:
            M.save(OUT/'progress.json',dict(shards=no,rows=start,eligible=eligible))
            print('observed token-axis summaries',no,'/',len(inv),flush=True)
    mask=json.loads((M.OUT/'complete.json').read_text())
    assert start==B.N and eligible==mask['eligible']
    M.save(OUT/'complete.json',dict(complete=True,rows=B.N,eligible=eligible,
        axes=K,pole_axes=POLES,contract_sha256=M.sha(cp),
        products={name:M.sha(OUT/name) for name in shapes},
        scope='Observed region-token axis means, variance and extremal cell addresses; no bins'))
    print('observed token-axis summary complete',eligible,flush=True)

if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('battery','run')
    {'battery':battery,'run':run}[sys.argv[1]]()
