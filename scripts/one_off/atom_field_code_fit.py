#!/usr/bin/env python3
"""Fit retained-region factors directly from sparse SAE atom activations."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import build_exterior_mask_v1 as M
import reconstruct_exterior_mask_v1 as R
import build_region_first_exterior_sensitivity as B
import atom_field_region_fit as CONTROL
from isolated_signal_reconstruction import load_decoder

OUT=ROOT/'graph_pipeline/outputs_v2_vitl_exterior_atom_code_field_v2_20260925'
K=127
SPEC=ROOT/'v2/masked_view_comparability_20260925.md'
CELL_MEANS=ROOT/'graph_pipeline/outputs_v2_vitl/region_axes/gather/fit8_aligned.cell_means.npy'

def atom_map():
    W,b=load_decoder(B.PARAMS)
    with np.load(CONTROL.PROJECTOR) as z:
        V=z['V'][:,:K].astype(np.float32)
        mu=z['mu'].astype(np.float32)
    assert W.shape==(B.M,B.D) and b.shape==(B.D,) and V.shape==(B.D,K)
    A=np.asarray(W@V,np.float32)
    cell_means=np.load(CELL_MEANS).astype(np.float32)
    assert cell_means.shape==(64,B.D)
    position_intercept=np.asarray((b[None,:]-cell_means-mu[None,:])@V,np.float32)
    assert A.shape==(B.M,K) and position_intercept.shape==(64,K)
    assert np.isfinite(A).all() and np.isfinite(position_intercept).all()
    return A,position_intercept

def battery():
    from scipy import sparse
    A=np.array([[1.,2.],[3.,4.],[5.,6.]],np.float32)
    X=sparse.csr_matrix([[1,0,2],[0,3,0]],dtype=np.float32)
    pos=np.array([[.5,-.5],[1.,-1.]],np.float32)
    z=np.asarray(X@A,np.float32)+pos
    assert np.allclose(z,[[11.5,13.5],[10.,11.]])
    OUT.mkdir(parents=True,exist_ok=True)
    M.save(OUT/'fit_battery.json',dict(complete=True,checks=2,
        inputs={str(p):M.sha(p) for p in [Path(__file__),SPEC]}))
    print('sparse atom field fit battery PASS 2',flush=True)

def run():
    assert json.loads((OUT/'fit_battery.json').read_text())['inputs']=={
        str(p):M.sha(p) for p in [Path(__file__),SPEC]}
    mask=json.loads((M.OUT/'complete.json').read_text())
    ct=dict(mask_sha256=M.sha(M.OUT/'complete.json'),
        bitmap_sha256=M.sha(M.OUT/'primary_bits.npy'),
        decoder_sha256=M.sha(B.PARAMS),projector_sha256=M.sha(CONTROL.PROJECTOR),
        cell_means_sha256=M.sha(CELL_MEANS),
        inventory_sha256=M.sha(B.INDEX/'inventory.json'),
        script_sha256=M.sha(__file__),spec_sha256=M.sha(SPEC),
        rows=B.N,retained_regions=mask['E_cells'],factors=K,
        source='sparse 32768-atom SAE activations at each retained 8x8 region')
    cp=OUT/'fit_contract.json'
    if cp.exists():assert json.loads(cp.read_text())==ct
    else:M.save(cp,ct)
    if (OUT/'fit_complete.json').exists():
        done=json.loads((OUT/'fit_complete.json').read_text())
        assert done['contract_sha256']==M.sha(cp)
        assert done['fit_sha256']==M.sha(OUT/'fit.npz')
        print('sparse atom field fit checkpoint verified');return
    A,position_intercept=atom_map()
    bits=np.load(M.OUT/'primary_bits.npy',mmap_mode='r')
    inv=json.loads((B.INDEX/'inventory.json').read_text())
    parts=OUT/'fit_parts';parts.mkdir(exist_ok=True)
    sums=np.zeros(K,np.float64);cross=np.zeros((K,K),np.float64)
    start=0;total=0
    for no,item in enumerate(inv,1):
        end=start+int(item['frames']);stem=item['stem']
        rp=parts/f'{stem}.npz'
        if rp.exists():
            with np.load(rp) as x:
                assert int(x['start'])==start and int(x['end'])==end
                n=int(x['n']);su=x['sum'];cr=x['cross']
        else:
            code=B.CODES/f'{stem}.codes.npz'
            X=B.csr(code,(end-start)*64)
            keep=R.unpack(bits[start:end]).reshape(-1)
            Y=X[keep]
            cell=np.flatnonzero(keep)%64
            n=Y.shape[0]
            su=np.zeros(K,np.float64);cr=np.zeros((K,K),np.float64)
            for a in range(0,n,32768):
                z=np.asarray(Y[a:a+32768]@A,np.float32)+position_intercept[cell[a:a+32768]]
                su+=z.sum(axis=0,dtype=np.float64)
                cr+=(z.T@z).astype(np.float64)
            np.savez(rp,start=start,end=end,n=n,sum=su,cross=cr,
                code_sha256=M.sha(code))
        total+=n;sums+=su;cross+=cr;start=end
        if no%25==0:
            M.save(OUT/'fit_progress.json',dict(shards=no,rows=start,regions=total))
            print('sparse atom field fit',no,'/',len(inv),'regions',total,flush=True)
    assert start==B.N and total==mask['E_cells']
    mean=sums/total
    cov=(cross-total*np.outer(mean,mean))/(total-1)
    cov=(cov+cov.T)/2
    w,V=np.linalg.eigh(cov);order=np.argsort(w)[::-1];w=w[order];V=V[:,order]
    assert np.isfinite(w).all() and w[-1]>-1e-4
    w=np.maximum(w,0)
    k90=int(np.searchsorted(np.cumsum(w)/w.sum(),.9)+1)
    np.savez(OUT/'fit.npz',mean=mean,eigenvalues=w,rotation=V,
        atom_to_frozen_region_axes=A,position_intercept=position_intercept,
        region_count=np.int64(total),k90=np.int64(k90))
    M.save(OUT/'fit_complete.json',dict(complete=True,rows=B.N,
        retained_regions=total,factors=K,k90=k90,
        contract_sha256=M.sha(cp),fit_sha256=M.sha(OUT/'fit.npz'),
        scope='E-only covariance rotation of sparse-code-decoded region scores within frozen 127-dimensional regional subspace'))
    print('sparse atom field fit complete',total,'K90',k90,flush=True)

if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('battery','run')
    {'battery':battery,'run':run}[sys.argv[1]]()
