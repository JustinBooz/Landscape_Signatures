#!/usr/bin/env python
"""Schedule the registered s44 null draws across processes without changing their tests.

This module only replaces s44's serial `for d in range(n_null)` block. The
rest of analyse is executed from its hash-pinned source verbatim.
"""
import concurrent.futures as futures
import hashlib
import inspect
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np

import s44_content_regions as S

SOURCE_SHA='5f6e80c59548d297c25b7855d99320a358654dd239f110b57c59a9c47a585080'
OLD='''    null_bc = {K: [] for K in Ks}      # list of (bc, size) arrays
    t0 = time.time()
    for d in range(n_null):
        G = units.grf_draw(pars, rng)
        G = (G - G.mean(0)) / np.maximum(G.std(0), 1e-9) * F.std(0)
        Gs = smooth_field(G, A1, n_cell)
        ln = ward_labels(Gs, A, Ks, A1)
        for K in Ks:
            bc, n_in, n_b = boundary_contrast(Gs, ln[K], qi, qj)
            sz = np.bincount(ln[K], minlength=K)
            null_bc[K].append(np.stack([bc, sz], 1))
        if (d + 1) % log_every == 0:
            log(f"null draws {d + 1}/{n_null} ({time.time() - t0:.0f}s)")
'''
NEW='''    null_bc = parallel_nulls(units, pars, F.std(0), A, A1, qi, qj,
                             n_cell, Ks, n_null, rng, min(log_every, 5))
'''
CTX={}


def _init_worker(units,pars,scale,A,A1,qi,qj,n_cell,Ks,device):
    import faulthandler
    import torch
    from gpu_native_region_runner import gpu_null
    from sparse_refine_native import refine_boundaries
    device=torch.device(device)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable in null worker')
    faulthandler.enable()
    S.refine_boundaries=refine_boundaries
    CTX.update(units=units,pars=pars,scale=scale,A=A,A1=A1,qi=qi,qj=qj,
               n_cell=n_cell,Ks=Ks,device=device,gpu_null=gpu_null)


def _one_null(seed):
    c=CTX
    rng=np.random.default_rng(int(seed))
    G=c['gpu_null'](c['units'],c['pars'],rng,device=c['device'])
    G=(G-G.mean(0))/np.maximum(G.std(0),1e-9)*c['scale']
    Gs=S.smooth_field(G,c['A1'],c['n_cell'])
    ln=S.ward_labels(Gs,c['A'],c['Ks'],c['A1'])
    out={}
    for K in c['Ks']:
        bc,_,_=S.boundary_contrast(Gs,ln[K],c['qi'],c['qj'])
        sz=np.bincount(ln[K],minlength=K)
        out[K]=np.stack([bc,sz],1)
    return out


def parallel_nulls(units,pars,scale,A,A1,qi,qj,n_cell,Ks,n_null,rng,log_every):
    workers=int(os.environ.get('NATIVE_NULL_WORKERS','6'))
    assert 1<=workers<=12
    device=os.environ.get('NATIVE_NULL_DEVICE','cuda:0')
    seeds=rng.integers(0,2**63-1,size=n_null,dtype=np.int64)
    cache_env=os.environ.get('NATIVE_NULL_CACHE_DIR')
    cache=Path(cache_env) if cache_env else None
    def digest(*arrays):
        h=hashlib.sha256()
        for a in arrays:
            x=np.ascontiguousarray(a)
            h.update(str(x.shape).encode())
            h.update(str(x.dtype).encode())
            h.update(x.tobytes())
        return h.hexdigest()
    def load_draw(path,seed):
        with np.load(path,allow_pickle=False) as z:
            if int(z['seed'])!=int(seed):
                raise RuntimeError(f'Null checkpoint seed mismatch: {path}')
            result={K:z[f'k{K}'].copy() for K in Ks}
        for K in Ks:
            if result[K].shape!=(K,2):
                raise RuntimeError(f'Null checkpoint shape mismatch: {path}, K={K}')
        return result
    if cache is not None:
        cache.mkdir(parents=True,exist_ok=True)
        identity={'version':1,'n_null':n_null,'Ks':list(Ks),'n_cells':units.n,
                  'n_features':len(pars),'seeds_sha256':digest(seeds),
                  'pars_sha256':digest(pars),'scale_sha256':digest(scale),
                  'geometry_sha256':digest(A.indptr,A.indices,A1.indptr,A1.indices,qi,qj,n_cell)}
        manifest=cache/'identity.json'
        if manifest.exists():
            if json.loads(manifest.read_text())!=identity:
                raise RuntimeError(f'Null checkpoint identity mismatch: {manifest}')
        else:
            tmp=cache/'identity.tmp.json'
            tmp.write_text(json.dumps(identity,indent=2,sort_keys=True)+'\n')
            os.replace(tmp,manifest)
    completed=[None]*n_null
    if cache is not None:
        for d,seed in enumerate(seeds):
            path=cache/f'draw_{d:04d}.npz'
            if path.exists():
                completed[d]=load_draw(path,seed)
    n_saved=sum(result is not None for result in completed)
    if n_saved:
        S.log(f'parallel null resume: {n_saved}/{n_null} draw checkpoints verified')
    missing=[d for d,result in enumerate(completed) if result is None]
    t0=time.time()
    if missing:
        context=mp.get_context('spawn')
        failure=None
        with futures.ProcessPoolExecutor(max_workers=workers,mp_context=context,
                initializer=_init_worker,
                initargs=(units,pars,scale,A,A1,qi,qj,n_cell,Ks,device)) as pool:
            pending={pool.submit(_one_null,int(seeds[d])):d for d in missing}
            for future in futures.as_completed(pending):
                d=pending[future]
                try:
                    result=future.result()
                except Exception as exc:
                    if failure is None:
                        failure=exc
                    continue
                if cache is not None:
                    path=cache/f'draw_{d:04d}.npz'
                    tmp=cache/f'draw_{d:04d}.tmp.{os.getpid()}.npz'
                    np.savez(tmp,seed=seeds[d],**{f'k{K}':result[K] for K in Ks})
                    os.replace(tmp,path)
                completed[d]=result
                n_saved+=1
                if n_saved%log_every==0 or n_saved==n_null:
                    S.log(f'parallel null draws {n_saved}/{n_null} in {time.time()-t0:.0f}s; workers {workers}')
        if failure is not None:
            raise RuntimeError(f'Null worker failed; {n_saved}/{n_null} draws checkpointed') from failure
    return {K:[completed[d][K] for d in range(n_null)] for K in Ks}


def install():
    path=inspect.getfile(S.analyse)
    if hashlib.sha256(open(path,'rb').read()).hexdigest()!=SOURCE_SHA:
        raise RuntimeError('s44 code changed; parallel null patch is no longer certified')
    source=inspect.getsource(S.analyse)
    if source.count(OLD)!=1:
        raise RuntimeError('Expected serial null block not found exactly once')
    S.parallel_nulls=parallel_nulls
    scope=S.__dict__
    exec(compile(source.replace(OLD,NEW),path,'exec'),scope)
    return S.analyse
