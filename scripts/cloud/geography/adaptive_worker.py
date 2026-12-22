#!/usr/bin/env python3
"""Execute one SHA-bound geography request without modifying running screen code."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
import traceback


def run(path, device='cuda:0', package_root=None, ownership_lock=None):
    import numpy as np
    import torch
    from explanatory_axes.multilevel import geo_cloud as CLOUD, geo_heads as H, geo_local as L, model as M
    from explanatory_axes.multilevel import geo_route as R, geo_refinement as REF, config as C
    from explanatory_axes.multilevel.store import Store, atomic_json, sha, require, fast_identity, digest, same_identity
    path=Path(path); root=path.parent; r=json.loads(path.read_text()); out=root/'output'; out.mkdir(exist_ok=True)
    request_lock=open(root/'request.lock','w');fcntl.flock(request_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    gpu_lock=open(ownership_lock or '/workspace/handoff/optimized_chain.lock','a')
    while True:
        CLOUD.deadline(r)
        try:fcntl.flock(gpu_lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
        except BlockingIOError:time.sleep(1)
    os.environ['MLAXES_GEO_CLOUD_WORKER']='1';os.environ['GEO_LARGE_LOCAL']='1'
    torch.set_num_threads(20 if str(device).startswith('cuda') else 2)
    if str(device).startswith('cuda'):torch.backends.cuda.preferred_linalg_library('magma')
    def check(): CLOUD.deadline(r)
    status=dict(request_id=r['id'],package=r['package'],pid=os.getpid(),started_unix=time.time())
    atomic_json(root/'status.json',dict(status,status='running'))
    try:
        check()
        package=Path(package_root) if package_root is not None else Path(__file__).resolve().parents[3]
        require(CLOUD.request_key(r)==r['id'],'Cloud request digest differs')
        manifest=json.loads((package/'PACKAGE.json').read_text())
        require(manifest['package']==r['package'],'Worker package identity differs')
        for rel,want in manifest['files'].items():require(sha(package/rel)==want,f'Worker code changed: {rel}')
        def get(rec):
            p=Path(r['objects'][rec['name']]);require(p.stat().st_size==rec['bytes'],'Cloud input size changed')
            # All uploads receive a full SHA before atomic commit. Inherited
            # input paths are fully checked once by the dispatcher as well.
            require(p.exists(),'Cloud input missing')
            proof=root.parent.parent/'objects'/(rec['name']+'.worker_checked.json')
            proof.parent.mkdir(parents=True,exist_ok=True)
            old=json.loads(proof.read_text()) if proof.exists() else None
            if old is None or not same_identity(old):
                require(sha(p)==rec['name'],'Cloud input SHA256 mismatch')
                atomic_json(proof,fast_identity(p,full=False))
            return p
        def cache(desc):
            a={k:np.load(get(v),mmap_mode='r') for k,v in desc['arrays'].items()}
            result=H.HeadCache(desc['level'],a,desc['meta'])
            require(H.cache_identity(result)==desc['identity'],'Cloud cache binding changed')
            return result
        from explanatory_axes.multilevel import geo_large as LG,geo_multi_fit as MF,geo_rowkernel_fused as RK
        LG._host_available=MF.host_available
        if str(device).startswith('cuda'):
            RK.install();LG.ROW_KERNEL=RK.identity()
        train=cache(r['training']);store=Store(C.generation(r['generation'],placeholder_amendments=r['generation']=='mlaxes_smoke'))
        if r['kind']=='features':
            head,proof=REF.feature_for(train,r['length'],out/'feature_files',device=device,
                                      doublings=r['doublings'],origin=r['origin'],check=check)
            torch.save(M._plain(head.state_dict()),out/'features.pt');atomic_json(out/'admission.json',proof)
            selected=['features.pt','admission.json']
        elif r['kind']=='fit':
            selection=cache(r['selection'])
            state=M.state_from_dict(torch.load(get(r['state']),map_location='cpu',weights_only=True),device)
            fs=[L.LocalHead.from_state_dict(x,device) for x in torch.load(get(r['features']),map_location='cpu',weights_only=True)]
            initial=None if r['initial'] is None else H.Heads.from_state_dict(torch.load(get(r['initial']),map_location='cpu',weights_only=True),device)
            from explanatory_axes.multilevel import geographic as G
            # Dense statistics must survive a pod stop; inputs may be in /dev/shm.
            G.statistics_dir=lambda cache,directory:root.parent.parent/'statistics'/digest(H.cache_identity(cache))
            require(G.fit_identity(train,selection,fs,r['ranks'],r['lam'],r['purpose'],initial)==r['expected_identity'],'Cloud problem identity changed')
            class Budget:
                def check(self,*a,**k):check()
            hs,rec,loss=R.fit_any(store,state,train,selection,fs,r['ranks'],r['lam'],out,
                                  initial=initial,purpose=r['purpose'],budget=Budget(),index={})
            require(R.numerically_accepted(rec),'Cloud fit did not pass independent numerical acceptance')
            selected=['heads.pt','G.npy','result.json']
        else:raise ValueError('Unknown cloud geography operation')
        files={n:fast_identity(out/n,full=True) for n in selected}
        response=dict(status,status='complete',finished_unix=time.time(),files=files)
    except BaseException as e:
        from explanatory_axes.multilevel.resources import BudgetInterrupted
        response=dict(status,status='interrupted' if isinstance(e,BudgetInterrupted) else 'failed',error=str(e),traceback=traceback.format_exc(),finished_unix=time.time())
        atomic_json(root/'response.json',response);raise
    atomic_json(root/'response.json',response)
    atomic_json(root/'status.json',response)
    return response


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--request',required=True);p.add_argument('--device',default='cuda:0');a=p.parse_args()
    run(a.request,a.device)
