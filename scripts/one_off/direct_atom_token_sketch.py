#!/usr/bin/env python3
"""Smooth 8x8 sparse-atom token-kernel feature map for all masked images."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import build_exterior_mask_v1 as M
import reconstruct_exterior_mask_v1 as R
import build_region_first_exterior_sensitivity as B

OUT=ROOT/'graph_pipeline/outputs_v2_vitl_direct_atom_token_v1_20260925'
SPEC=ROOT/'v2/direct_atom_token_geometry_20260925.md'
WIDTH=64
SEED=20260925
SIGMA=1.25

def basis():
    rng=np.random.default_rng(SEED)
    H=rng.choice(np.array([-1.,1.],np.float32),size=(B.M,WIDTH))/np.sqrt(WIDTH)
    x=np.arange(8,dtype=np.float64)
    K=np.exp(-((x[:,None]-x[None,:])**2)/(2*SIGMA**2))
    w,V=np.linalg.eigh(K)
    assert w.min()>0
    L=((V*np.sqrt(w))@V.T).astype(np.float32)
    return H,L

def smooth(y,L):
    # y: image x row x column x atom-sketch coordinate.
    a=np.einsum('ar,nrck->nack',L,y,optimize=True)
    return np.einsum('bc,nack->nabk',L,a,optimize=True)

def battery():
    H,L=basis()
    assert H.shape==(B.M,WIDTH) and L.shape==(8,8)
    rng=np.random.default_rng(1)
    x=rng.normal(size=(2,8,8,3)).astype(np.float32)
    y=smooth(x,L).reshape(2,64,3)
    grid=np.array([(r,c) for r in range(8) for c in range(8)])
    D=np.sum((grid[:,None]-grid[None,:])**2,axis=2)
    K=np.exp(-D/(2*SIGMA**2))
    direct=np.einsum('ic,cd,jd->ij',x.reshape(2,64,3)[:,:,0],K,x.reshape(2,64,3)[:,:,0])
    mapped=y[:,:,0]@y[:,:,0].T
    assert np.allclose(direct,mapped,atol=1e-4)
    m=np.zeros((1,8,8,1),np.float32);m[0,0,0,0]=1
    assert np.isclose(np.sum(smooth(m,L)**2),1.,atol=1e-5)
    OUT.mkdir(exist_ok=True,parents=True)
    M.save(OUT/'battery.json',dict(complete=True,checks=4,
        inputs={str(p):M.sha(p) for p in [Path(__file__),SPEC]}))
    print('direct token kernel battery PASS 4',flush=True)

def run():
    b=json.loads((OUT/'battery.json').read_text())
    assert b['complete'] and b['inputs']=={
        str(p):M.sha(p) for p in [Path(__file__),SPEC]}
    mask=json.loads((M.OUT/'complete.json').read_text())
    ct=dict(script_sha256=M.sha(__file__),spec_sha256=M.sha(SPEC),
        bits_sha256=M.sha(M.OUT/'primary_bits.npy'),
        mask_sha256=M.sha(M.OUT/'complete.json'),
        decoder_codes=str(B.CODES.resolve()),inventory_sha256=M.sha(B.INDEX/'inventory.json'),
        rows=B.N,retained_regions=mask['E_cells'],width=WIDTH,seed=SEED,sigma=SIGMA,
        token_similarity='L2-normalized sparse atom dot approximated by signed random projection',
        spatial_similarity='separable Gaussian on all 8x8 cell coordinates')
    cp=OUT/'contract.json'
    if cp.exists():assert json.loads(cp.read_text())==ct
    else:M.save(cp,ct)
    if (OUT/'complete.json').exists():
        done=json.loads((OUT/'complete.json').read_text())
        assert done['contract_sha256']==M.sha(cp)
        print('direct token sketch checkpoint verified');return
    H,L=basis();bits=np.load(M.OUT/'primary_bits.npy',mmap_mode='r')
    qpath=OUT/'field_int8.npy';sp=OUT/'field_scale.npy';mp=OUT/'mask_feature.npy'
    q=np.load(qpath,mmap_mode='r+') if qpath.exists() else np.lib.format.open_memmap(qpath,mode='w+',dtype=np.int8,shape=(B.N,64,WIDTH))
    scale=np.load(sp,mmap_mode='r+') if sp.exists() else np.lib.format.open_memmap(sp,mode='w+',dtype=np.float16,shape=(B.N,))
    mf=np.load(mp,mmap_mode='r+') if mp.exists() else np.lib.format.open_memmap(mp,mode='w+',dtype=np.float16,shape=(B.N,64))
    inv=json.loads((B.INDEX/'inventory.json').read_text())
    parts=OUT/'parts';parts.mkdir(exist_ok=True)
    start=0;eligible=0;retained=0
    for no,item in enumerate(inv,1):
        end=start+int(item['frames']);stem=item['stem'];sl=slice(start,end)
        rp=parts/f'{stem}.json'
        if rp.exists():
            rec=json.loads(rp.read_text())
            assert rec['start']==start and rec['end']==end
            assert rec['output_sha256']==B.sha_bytes(q[sl],scale[sl],mf[sl])
        else:
            X=B.csr(B.CODES/f'{stem}.codes.npz',(end-start)*64)
            keep=R.unpack(bits[sl]);n=keep.sum(1)
            nr=np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel()).astype(np.float32)
            invnorm=np.zeros_like(nr);np.divide(1.,nr,out=invnorm,where=nr>1e-8)
            X=X.multiply(invnorm[:,None]).tocsr()
            y=np.asarray(X@H,np.float32).reshape(end-start,8,8,WIDTH)
            y*=keep.reshape(-1,8,8,1)
            z=smooth(y,L).reshape(end-start,64,WIDTH)
            norm=np.linalg.norm(z.reshape(end-start,-1),axis=1)
            good=(n>=8)&(norm>1e-8)
            z[good]/=norm[good,None,None]
            z[~good]=0
            peak=np.max(np.abs(z),axis=(1,2));sf=np.maximum(peak/127,1e-8)
            q[sl]=np.rint(z/sf[:,None,None]).clip(-127,127).astype(np.int8)
            scale[sl]=sf.astype(np.float16)
            maskmap=smooth(keep.reshape(-1,8,8,1).astype(np.float32),L).reshape(end-start,64)
            masknorm=np.linalg.norm(maskmap,axis=1)
            maskmap/=np.maximum(masknorm[:,None],1e-8)
            mf[sl]=maskmap.astype(np.float16)
            q.flush();scale.flush();mf.flush()
            rec=dict(start=start,end=end,eligible=int(good.sum()),retained=int(n.sum()),
                zero_code_with_E=int(((n>=8)&~good).sum()),
                code_sha256=M.sha(B.CODES/f'{stem}.codes.npz'),
                output_sha256=B.sha_bytes(q[sl],scale[sl],mf[sl]))
            M.save(rp,rec)
        eligible+=rec['eligible'];retained+=rec['retained'];start=end
        if no%25==0:
            M.save(OUT/'progress.json',dict(shards=no,rows=start,eligible=eligible))
            print('direct atom token sketch',no,'/',len(inv),'rows',start,flush=True)
    assert start==B.N and retained==mask['E_cells']
    assert eligible==mask['eligible'],'eligible image with zero atom field'
    M.save(OUT/'complete.json',dict(complete=True,rows=B.N,
        eligible=eligible,retained_regions=retained,width=WIDTH,
        contract_sha256=M.sha(cp),
        products={name:M.sha(OUT/name) for name in ['field_int8.npy','field_scale.npy','mask_feature.npy']},
        scope='Unit-norm smooth spatial atom-token field; original row order, retained-code provenance'))
    print('direct atom token sketch complete',eligible,flush=True)

if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('battery','run')
    {'battery':battery,'run':run}[sys.argv[1]]()
