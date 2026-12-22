#!/usr/bin/env python3
"""Independent disjoint-shard worker for the direct token field build."""
import json
import sys

import numpy as np

import direct_atom_token_sketch as T
import build_exterior_mask_v1 as M
import reconstruct_exterior_mask_v1 as R
import build_region_first_exterior_sensitivity as B

def run(begin,stop):
    ct=json.loads((T.OUT/'contract.json').read_text())
    assert ct['script_sha256']==M.sha(T.__file__) and ct['spec_sha256']==M.sha(T.SPEC)
    H,L=T.basis();bits=np.load(M.OUT/'primary_bits.npy',mmap_mode='r')
    q=np.load(T.OUT/'field_int8.npy',mmap_mode='r+')
    scale=np.load(T.OUT/'field_scale.npy',mmap_mode='r+')
    mf=np.load(T.OUT/'mask_feature.npy',mmap_mode='r+')
    inv=json.loads((B.INDEX/'inventory.json').read_text())
    assert 0<=begin<stop<=len(inv)
    start=sum(int(x['frames']) for x in inv[:begin]);parts=T.OUT/'parts'
    for no in range(begin,stop):
        item=inv[no];end=start+int(item['frames']);stem=item['stem'];sl=slice(start,end)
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
            y=np.asarray(X@H,np.float32).reshape(end-start,8,8,T.WIDTH)
            y*=keep.reshape(-1,8,8,1)
            z=T.smooth(y,L).reshape(end-start,64,T.WIDTH)
            norm=np.linalg.norm(z.reshape(end-start,-1),axis=1)
            good=(n>=8)&(norm>1e-8)
            z[good]/=norm[good,None,None];z[~good]=0
            peak=np.max(np.abs(z),axis=(1,2));sf=np.maximum(peak/127,1e-8)
            q[sl]=np.rint(z/sf[:,None,None]).clip(-127,127).astype(np.int8)
            scale[sl]=sf.astype(np.float16)
            maskmap=T.smooth(keep.reshape(-1,8,8,1).astype(np.float32),L).reshape(end-start,64)
            masknorm=np.linalg.norm(maskmap,axis=1)
            maskmap/=np.maximum(masknorm[:,None],1e-8)
            mf[sl]=maskmap.astype(np.float16)
            q.flush();scale.flush();mf.flush()
            rec=dict(start=start,end=end,eligible=int(good.sum()),retained=int(n.sum()),
                zero_code_with_E=int(((n>=8)&~good).sum()),
                code_sha256=M.sha(B.CODES/f'{stem}.codes.npz'),
                output_sha256=B.sha_bytes(q[sl],scale[sl],mf[sl]),
                range_worker_sha256=M.sha(__file__))
            M.save(rp,rec)
        start=end
        if (no+1)%25==0:print('direct atom token range',begin,stop,'shard',no+1,flush=True)
    M.save(T.OUT/f'range_{begin}_{stop}.json',dict(complete=True,begin=begin,stop=stop,
        rows_end=start,worker_sha256=M.sha(__file__),parent_contract_sha256=M.sha(T.OUT/'contract.json')))

if __name__=='__main__':
    assert len(sys.argv)==3
    run(int(sys.argv[1]),int(sys.argv[2]))
