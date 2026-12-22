#!/usr/bin/env python3
"""Support-normalized image statistics derived from sparse region atom codes."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import build_exterior_mask_v1 as M
import reconstruct_exterior_mask_v1 as R
import build_region_first_exterior_sensitivity as B
import atom_field_code_fit as F

OUT=F.OUT
K=F.K
BIN=np.array([(r//4)*2+(c//4) for r in range(8) for c in range(8)],np.uint8)
SPEC=F.SPEC

def digest(*arrays):return B.sha_bytes(*arrays)

def summarize(z,keep):
    n=keep.sum(1).astype(np.uint8)
    b=len(n);good=n>=8
    mean=np.full((b,K),np.nan,np.float32)
    var=np.full((b,K),np.nan,np.float32)
    bins=np.full((b,4,K),np.nan,np.float32)
    support=np.zeros((b,4),np.uint8)
    if good.any():
        sm=z.sum(1)
        mean[good]=sm[good]/n[good,None]
        sq=np.einsum('ijk,ijk->ik',z,z)
        var[good]=np.maximum(sq[good]/n[good,None]-mean[good]**2,0)
    for j in range(4):
        idx=BIN==j;count=keep[:,idx].sum(1)
        support[:,j]=count.astype(np.uint8)
        yes=good&(count>=4)
        if yes.any():bins[yes,j]=z[yes][:,idx].sum(1)/count[yes,None]
    return mean,var,bins,support,n

def battery():
    z=np.zeros((2,64,K),np.float32)
    keep=np.zeros((2,64),bool)
    idx=np.array([0,1,2,3,8,9,10,11])
    keep[0,idx]=True;z[0,idx,0]=np.arange(8)
    keep[1,:64]=True;z[1,:,0]=2
    mean,var,bins,support,n=summarize(z,keep)
    assert n.tolist()==[8,64]
    assert mean[0,0]==3.5 and np.isclose(var[0,0],5.25)
    assert mean[1,0]==2 and var[1,0]==0
    assert support[0].tolist()==[8,0,0,0] and np.isnan(bins[0,1:]).all()
    assert np.isfinite(bins[1]).all()
    OUT.mkdir(exist_ok=True,parents=True)
    M.save(OUT/'aggregate_battery.json',dict(complete=True,checks=6,
        inputs={str(p):M.sha(p) for p in [Path(__file__),SPEC]}))
    print('atom-field support aggregation battery PASS 6',flush=True)

def run():
    b=json.loads((OUT/'aggregate_battery.json').read_text())
    assert b['complete'] and b['inputs']=={str(p):M.sha(p) for p in [Path(__file__),SPEC]}
    fit=json.loads((OUT/'fit_complete.json').read_text())
    assert fit['complete'] and fit['fit_sha256']==M.sha(OUT/'fit.npz')
    with np.load(OUT/'fit.npz') as x:
        mu=x['mean'].astype(np.float32);U=x['rotation'].astype(np.float32)
        A=x['atom_to_frozen_region_axes'].astype(np.float32)
        position_intercept=x['position_intercept'].astype(np.float32)
        assert U.shape==(K,K)
    position_offset=(position_intercept-mu[None,:])@U
    atom_axes=A@U
    ct=dict(region_fit_sha256=M.sha(OUT/'fit_complete.json'),
        mask_sha256=M.sha(M.OUT/'complete.json'),
        decoder_sha256=M.sha(B.PARAMS),script_sha256=M.sha(__file__),
        spec_sha256=M.sha(SPEC),rows=B.N,axes=K,
        eligibility='at least eight E cells; 2x2 bin mean requires four E cells')
    cp=OUT/'aggregate_contract.json'
    if cp.exists():assert json.loads(cp.read_text())==ct
    else:M.save(cp,ct)
    if (OUT/'aggregate_complete.json').exists():
        done=json.loads((OUT/'aggregate_complete.json').read_text())
        assert done['contract_sha256']==M.sha(cp)
        for name,h in done['products'].items():assert M.sha(OUT/name)==h
        print('atom-field aggregate checkpoint verified');return
    bits=np.load(M.OUT/'primary_bits.npy',mmap_mode='r')
    names={'mean.npy':(B.N,K),'variance.npy':(B.N,K),
           'bin_mean.npy':(B.N,4,K),'bin_support.npy':(B.N,4)}
    arr={}
    for name,shape in names.items():
        path=OUT/name;dtype=np.uint8 if name=='bin_support.npy' else np.float16
        arr[name]=np.load(path,mmap_mode='r+') if path.exists() else \
            np.lib.format.open_memmap(path,mode='w+',dtype=dtype,shape=shape)
        assert arr[name].shape==shape and arr[name].dtype==dtype
    inv=json.loads((B.INDEX/'inventory.json').read_text())
    parts=OUT/'aggregate_parts';parts.mkdir(exist_ok=True)
    start=0;eligible=0;retained=0;intact=0
    for no,item in enumerate(inv,1):
        end=start+int(item['frames']);stem=item['stem'];sl=slice(start,end)
        rp=parts/f'{stem}.json'
        if rp.exists():
            rec=json.loads(rp.read_text())
            assert rec['start']==start and rec['end']==end
            assert rec['output_sha256']==digest(*(arr[n][sl] for n in names))
        else:
            code=B.CODES/f'{stem}.codes.npz'
            X=B.csr(code,(end-start)*64)
            rows=[]
            for a in range(start,end,512):
                e=min(a+512,end);keep=R.unpack(bits[a:e]);count=keep.sum(1)
                z=np.zeros((e-a,64,K),np.float32)
                if keep.any():
                    local=X[(a-start)*64:(e-start)*64]
                    y=np.asarray(local[keep.reshape(-1)]@atom_axes,np.float32)
                    cell=np.flatnonzero(keep.reshape(-1))%64
                    z[keep]=y+position_offset[cell]
                mean,var,bins,support,n=summarize(z,keep)
                assert np.array_equal(n,count.astype(np.uint8))
                arr['mean.npy'][a:e]=mean.astype(np.float16)
                arr['variance.npy'][a:e]=var.astype(np.float16)
                arr['bin_mean.npy'][a:e]=bins.astype(np.float16)
                arr['bin_support.npy'][a:e]=support
                rows.append((int((n>=8).sum()),int(n.sum()),int((n==64).sum())))
            for a in arr.values():a.flush()
            rec=dict(start=start,end=end,eligible=sum(x[0] for x in rows),
                retained=sum(x[1] for x in rows),intact=sum(x[2] for x in rows),
                code_sha256=M.sha(code),
                output_sha256=digest(*(arr[n][sl] for n in names)))
            M.save(rp,rec)
        eligible+=rec['eligible'];retained+=rec['retained'];intact+=rec['intact'];start=end
        if no%25==0:
            M.save(OUT/'aggregate_progress.json',dict(shards=no,rows=start,
                eligible=eligible,retained_regions=retained))
            print('atom-field aggregate',no,'/',len(inv),'rows',start,flush=True)
    mask=json.loads((M.OUT/'complete.json').read_text())
    assert start==B.N and eligible==mask['eligible']
    assert retained==mask['E_cells'] and intact==mask['intact']
    products={name:M.sha(OUT/name) for name in names}
    M.save(OUT/'aggregate_complete.json',dict(complete=True,rows=start,
        eligible=eligible,retained_regions=retained,intact=intact,
        axes=K,contract_sha256=M.sha(cp),products=products,
        token_mapping='For original row r and 8x8 cell c, sparse token is code shard row (r-shard_start)*64+c; E is primary_bits[r] bit c',
        scope='Sparse-code-derived observed-support-normalized factor means/variances/bin means; unsupported bins are NaN'))
    print('atom-field full aggregate complete',eligible,'eligible',flush=True)

if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('battery','run')
    {'battery':battery,'run':run}[sys.argv[1]]()
