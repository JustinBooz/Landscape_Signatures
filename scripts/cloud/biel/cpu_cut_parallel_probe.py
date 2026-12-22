"""CPU-only equivalence and throughput probe for unchanged Biel Lanczos cuts."""
import argparse,json,time,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'graph_pipeline/attention_lane'))
import corpus_pass as CP

def cut_one(x):
    tokens,support=x
    ix=np.flatnonzero(support>=.5)
    W=CP.affinity(tokens[ix])
    labels,ncut,lam=CP.nested_cuts(W,depth=3,min_n=CP.CFG['min_split_patches'],solver=CP.CFG['split_solver'])
    return labels,ncut,lam

def same(a,b):
    for i in range(3):
        np.testing.assert_allclose(a[i],b[i],rtol=0,atol=0,equal_nan=True)

def run(pool,work):
    t=time.perf_counter();result=list(pool.map(cut_one,work));return result,time.perf_counter()-t

def main(args):
    f=np.load(args.references,allow_pickle=False)
    work=[]
    for i in range(16):
        q=f[f'{i}/token/al_q'];s=f[f'{i}/token/al_s'];support=f[f'{i}/token/support33'].reshape(-1)
        tokens=q.astype(np.float32)*s.astype(np.float32)[:,None]
        work.append((tokens,support))
    # Warm independently before timing; no CUDA/device import.
    reference=[cut_one(x) for x in work]
    out={}
    for name in ('serial','threads4','processes4'):
        if name=='serial':
            t=time.perf_counter();r=[cut_one(x) for x in work];elapsed=time.perf_counter()-t
        elif name=='threads4':
            with ThreadPoolExecutor(max_workers=4) as pool:r,elapsed=run(pool,work)
        else:
            with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('fork')) as pool:r,elapsed=run(pool,work)
        for a,b in zip(reference,r):same(a,b)
        out[name]=dict(seconds=elapsed,images=len(work),images_per_second=len(work)/elapsed,exact_equivalence=True)
    out['scope']='one real native layer-24 token field per image; affinity+Lanczos cuts only; not full teacher throughput'
    args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--references',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    main(p.parse_args())
