"""One previously failing H=2048,Q=16 S evaluation, at smaller engineering batches.
Preserves the complete development population and original weights. Does not
rerun or overwrite the benchmark stage, or impose a maximum model rank.
"""
import argparse,time
import numpy as np
import torch
from . import config as C, fit as F, benchmark as B, model as M, moments as MO
from .store import Store,atomic_json,require,log


def main():
    p=argparse.ArgumentParser();p.add_argument('--card',type=int,required=True)
    p.add_argument('--threads',type=int,default=4);p.add_argument('--device',default='cuda')
    a=p.parse_args();MO.set_threads(a);dev,name=MO.device_of(a)
    st=Store(C.generation(C.GEN_PRODUCTION));st.verify('benchmark');st.verify('moments.accumulate')
    prov=F.StoreProvider(st,fit_batch=1024,eval_batch=1024)
    src=prov.source('dev');host=list(src.batches());mom=prov.moments('dev')
    fixed,info=B.fixed_stats(M,mom,host,dev)
    require(fixed is not None and fixed.Sb is not None,'Could not reproduce benchmark fixed-statistic memory residency')
    basis=prov.stored_basis('dev');require(basis is not None,'Individual development PCA basis is unavailable')
    state,_=B.make_state(M,mom,2048,16,dev,basis=np.load(basis['vectors'],mmap_mode='r'))
    torch.cuda.reset_peak_memory_stats(dev)
    t0=time.time();n=0;eligible=0;finite=True
    for b in host:
        qb=B.query_bits(src.views,b.rows)
        result=M.S_task_losses(b,state,qb,'kappa')
        finite=finite and bool(torch.isfinite(result['s'][result['eligible']]).all())
        n+=int(b.n_views);eligible+=int(result['eligible'].sum())
    torch.cuda.synchronize()
    require(finite,'Nonfinite S losses at smaller processing batches')
    out=dict(H=2048,Q=16,view_batch=1024,views=n,eligible_views=eligible,all_development_views=n==len(src.views),
             device=name,passed=finite,peak_vram_gb=torch.cuda.max_memory_allocated(dev)/2**30,
             seconds=time.time()-t0,fixed=info,
             note='Former 8192-view S allocation retried at 1024; rank, full atom dimension, tokens and weights unchanged')
    require(out['all_development_views'],'Development population changed')
    atomic_json(st.out/'benchmark'/'memory_recovery_H2048_Q16.json',out)
    log('memory_check',str(out))

if __name__=='__main__':main()
