#!/usr/bin/env python3
"""Exact observed-token self-kernel normalization for every corpus image."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import build_exterior_mask_v1 as M
import build_region_first_exterior_sensitivity as B
import direct_atom_flat_codes as F
import direct_atom_exact_kernel as E

OUT=F.OUT
BLOCK=100000

def run():
    cert=json.loads((OUT/'exact_kernel_battery.json').read_text())
    assert cert['complete'] and cert['inputs']=={
        str(p):M.sha(p) for p in [Path(E.__file__),E.SPEC]}
    flat=json.loads((OUT/'complete.json').read_text())
    assert flat['complete'] and flat['rows']==B.N
    ct=dict(flat_sha256=M.sha(OUT/'complete.json'),
        bits_sha256=M.sha(M.OUT/'primary_bits.npy'),
        script_sha256=M.sha(__file__),kernel_sha256=M.sha(E.__file__),
        rows=B.N,block=BLOCK)
    cp=OUT/'self_contract.json'
    if cp.exists():assert json.loads(cp.read_text())==ct
    else:M.save(cp,ct)
    if (OUT/'self_complete.json').exists():
        done=json.loads((OUT/'self_complete.json').read_text())
        assert done['contract_sha256']==M.sha(cp)
        print('exact self kernel checkpoint verified');return
    ptr=np.load(OUT/'indptr.npy',mmap_mode='r')
    ix=np.memmap(OUT/'indices_uint16.mmap',dtype=np.uint16,mode='r',shape=(flat['nnz'],))
    val=np.memmap(OUT/'values_uint16.mmap',dtype=np.uint16,mode='r',shape=(flat['nnz'],))
    norms=np.load(OUT/'token_l2.npy',mmap_mode='r')
    bits=np.load(M.OUT/'primary_bits.npy',mmap_mode='r')
    path=OUT/'self_energy.npy'
    energy=np.load(path,mmap_mode='r+') if path.exists() else np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(B.N,))
    parts=OUT/'self_parts';parts.mkdir(exist_ok=True)
    K=E.spatial_kernel();lut=E.half_lut()
    for a in range(0,B.N,BLOCK):
        e=min(a+BLOCK,B.N);rp=parts/f'{a:08d}.json'
        if rp.exists():
            rec=json.loads(rp.read_text())
            assert rec['start']==a and rec['end']==e
            assert rec['sha256']==B.sha_bytes(energy[a:e])
            continue
        E.self_range(a,e,ptr,ix,val,norms,bits,K,lut,energy)
        energy.flush()
        count=np.unpackbits(np.asarray(bits[a:e],dtype='<u8').view(np.uint8).reshape(-1,8),axis=1,bitorder='little').sum(1)
        assert np.isfinite(energy[a:e]).all()
        assert (energy[a:e][count>=8]>0).all()
        M.save(rp,dict(start=a,end=e,sha256=B.sha_bytes(energy[a:e]),
            eligible=int((count>=8).sum()),mean_energy=float(np.mean(energy[a:e][count>=8]))))
        if (a//BLOCK)%10==0:
            M.save(OUT/'self_progress.json',dict(rows=e,total=B.N))
            print('exact token self energy',e,'/',B.N,flush=True)
    M.save(OUT/'self_complete.json',dict(complete=True,rows=B.N,
        contract_sha256=M.sha(cp),self_sha256=M.sha(path),
        scope='Exact Gaussian-spatial sparse-atom self kernel, original row order'))
    print('exact token self energy complete',B.N,flush=True)

if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1]=='run'
    run()
