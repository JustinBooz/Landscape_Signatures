"""One national Q64 network-observation action and complete spatial penalty probe.

Fit cells, weight and delta only; never opens h, d1, held-out rows or imagery.
"""
from __future__ import annotations

import json
import math
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import scipy.sparse as sp
import torch

REPO=Path('/home/jubooz/landscape_signatures')
sys.path.insert(0,str(REPO))
from scripts.landscape_qualification.national.bodily_q_action import AttachmentChunk,QObservationOperator
from scripts.landscape_qualification.national import bodily_gpu_resource_probe as penalty

S=Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/bodily_network_field_20270101/solver_readiness')
MOM=S/'attachment/moments_v1'
MAP=S/'observation'
OUT=S/'q_action/national_receipt.json'
PROGRESS=S/'q_action/national_progress.json'
FIT=Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007/trials/_geographic_cache/f93f49af27b63acfa930de473379a31e945f760efdcb928ef05809a6eca4670d')
STATE=Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007/trials/9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475/state.pt')
N=17136631
CHUNKS=96


def read_status():
    if OUT.exists():raise SystemExit('national receipt exists; preserve it')
    reg=json.loads((S/'q_action/national_registration.json').read_text())
    if reg['status'] not in {'registered_before_run','registered_retry_before_run'}:
        raise RuntimeError('national benchmark not registered')
    obs=json.loads((MAP/'receipt.json').read_text())
    G=float(obs['original_G'])
    if not math.isfinite(G) or G<=0:raise RuntimeError('observation receipt lacks positive full-fit G')
    return reg,obs,G


def moment_fit_chunk(index,cells_cache,weight_cache,delta_cache):
    mp=MOM/f'chunk_{index:05d}.npz';rp=MAP/f'fit_rows_{index:05d}.npy'
    fitmap=np.load(rp,mmap_mode='r',allow_pickle=False)
    with np.load(mp,allow_pickle=False) as z:
        ptr=np.asarray(z['candidate_ptr'],np.int64)
        if fitmap.shape!=(len(ptr)-1,):raise RuntimeError(f'fit map shape mismatch at {index}')
        mask=np.asarray(fitmap>=0)
        ids=np.asarray(fitmap[mask],np.int64)
        if len(ids) and (ids.min()<0 or ids.max()>=len(cells_cache)):
            raise RuntimeError(f'fit cache index out of range at {index}')
        counts=np.diff(ptr)
        keep=np.repeat(mask,counts)
        selected_counts=counts[mask]
        selected_ptr=np.empty(len(ids)+1,np.int64);selected_ptr[0]=0
        np.cumsum(selected_counts,out=selected_ptr[1:])
        moments={'candidate_ptr':selected_ptr,'u':z['u'][keep], 'v':z['v'][keep],
                 'first':z['first'][keep], 'second':z['second'][keep]}
    cells=np.asarray(cells_cache[ids],np.float64)
    g=np.asarray(weight_cache[ids],np.float64)*np.asarray(delta_cache[ids],np.float64)
    return AttachmentChunk.from_mapping(moments,cells,g),int(len(fitmap)),int(len(ids)),int(len(moments['u']))


def main():
    start=time.monotonic()
    reg,obs,G=read_status()
    free=psutil.virtual_memory().available
    if free < 40*1024**3:raise RuntimeError(f'host available {free} below 40 GiB preflight')
    device,name,snap=penalty.select_device(0,'NVIDIA GeForce RTX 4090',penalty.EXPECTED_UUID)
    gpu_free=torch.cuda.mem_get_info(device)[0]
    penalty_forecast=1407698008+10*N*8*8+2*1024**3
    if penalty_forecast+2*1024**3>gpu_free:
        raise RuntimeError('4090 live-free penalty block forecast plus 2 GiB headroom fails')
    state=torch.load(STATE,map_location='cpu',weights_only=False)
    raw=state['state']['B']
    raw_dtype=str(raw.dtype)
    B=raw.detach().cpu().numpy().astype(np.float64,copy=True)
    del raw,state
    if B.shape!=(64,2048,64):raise RuntimeError(f'frozen B shape {B.shape}')
    op=QObservationOperator(B,N,G,backend='cuda',device='cuda:0',
                            capture_tile=256,candidate_tile=8192,
                            allow_unresolved_network_block=True)
    q=np.empty((N,64),np.float64)
    col=np.arange(1,65,dtype=np.float64)[None,:]
    planted_s=0.;planted_sq=0.
    for a in range(0,N,65536):
        b=min(N,a+65536)
        row=np.arange(a+1,b+1,dtype=np.float64)[:,None]
        q[a:b]=np.sin(1e-5*row*col)+0.1*np.cos(3e-6*(row+7)*(col+2))
        planted_s+=float(np.sum(q[a:b]))
        planted_sq+=float(np.einsum('ij,ij->',q[a:b],q[a:b]))
    out=np.zeros_like(q)
    cells=np.load(FIT/'cells.npy',mmap_mode='r',allow_pickle=False)
    weight=np.load(FIT/'weight.npy',mmap_mode='r',allow_pickle=False)
    delta=np.load(FIT/'delta.npy',mmap_mode='r',allow_pickle=False)
    if cells.shape!=(6707421,64) or weight.shape!=(len(cells),) or delta.shape!=(len(cells),):
        raise RuntimeError('frozen fit metadata shape mismatch')
    t_obs=time.monotonic()
    total_rows=fit_rows=candidates=0;g_sum=0.;unresolved_n=0;unresolved_g=0.;chunk_times=[]
    for k in range(CHUNKS):
        t=time.monotonic()
        chunk,nrows,nfit,ncand=moment_fit_chunk(k,cells,weight,delta)
        total_rows+=nrows;fit_rows+=nfit;candidates+=ncand;g_sum+=float(np.sum(chunk.g))
        op.action_q(q,[chunk],out=out)
        diag=op.last_action_diagnostics
        unresolved_n+=diag['unresolved_positive_rows'];unresolved_g+=diag['unresolved_g_mass']
        elapsed=time.monotonic()-t;chunk_times.append(elapsed)
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        if rss>40*1024**3:raise RuntimeError(f'host peak RSS {rss} exceeded 40 GiB')
        print(json.dumps({'chunk':k,'elapsed_s':elapsed,'fit_rows':fit_rows,
                          'progress_s':time.monotonic()-t_obs,
                          'projected_remaining_s_from_first_chunk':chunk_times[0]*(CHUNKS-k-1),
                          'peak_rss_bytes':rss}),flush=True)
    obs_elapsed=time.monotonic()-t_obs
    if total_rows!=9570939 or fit_rows!=6707421 or not np.isclose(g_sum,G,rtol=1e-10,atol=1e-8):
        raise RuntimeError(f'full fit binding/G mismatch: {total_rows}, {fit_rows}, {g_sum}, {G}')
    obs_sq=0.;obs_energy=0.;obs_sum=0.
    for a in range(0,N,65536):
        b=min(N,a+65536)
        obs_sq+=float(np.einsum('ij,ij->',out[a:b],out[a:b]))
        obs_energy+=float(np.einsum('ij,ij->',q[a:b],out[a:b]))
        obs_sum+=float(np.sum(out[a:b]))
    obs_norm=math.sqrt(obs_sq)
    if obs_energy<-1e-8*max(1.,abs(obs_energy)):
        raise RuntimeError('observation quadratic energy is negative')
    PROGRESS.write_text(json.dumps({'status':'observation_complete','attempt':2,
                                    'observation_wall_s':obs_elapsed,'output_norm':obs_norm,
                                    'energy':obs_energy,'output_sum':obs_sum,
                                    'fit_rows_seen':fit_rows,'computed_g_sum':g_sum,
                                    'unresolved_positive_rows':unresolved_n,
                                    'unresolved_g_mass':unresolved_g},indent=2)+'\n')
    t_pen=time.monotonic()
    mc=sp.load_npz(penalty.SOURCE/'M_p1.npz');sc=sp.load_npz(penalty.SOURCE/'S_p1.npz')
    if mc.shape!=(N,N) or sc.shape!=(N,N):raise RuntimeError('penalty matrices shape mismatch')
    m=penalty._gpu_csr(mc,device);s=penalty._gpu_csr(sc,device)
    d=torch.tensor(mc.diagonal(),dtype=torch.float64,device=device)
    del mc,sc
    torch.cuda.synchronize()
    penalty_load_s=time.monotonic()-t_pen
    torch.cuda.reset_peak_memory_stats(device)
    penalty_times=[];penalty_res=[];penalty_iter=[];penalty_sq=0.;penalty_energy=0.;penalty_sum=0.
    for j in range(0,64,8):
        incremental_forecast=10*N*8*8
        if incremental_forecast+2*1024**3>torch.cuda.mem_get_info(device)[0]:
            raise RuntimeError('live GPU free memory fell below next penalty block forecast')
        x=torch.from_numpy(np.ascontiguousarray(q[:,j:j+8])).to(device)
        t=time.monotonic()
        y,it,res=penalty._action(m,s,d,x)
        torch.cuda.synchronize()
        penalty_times.append(time.monotonic()-t)
        penalty_res.extend(res);penalty_iter.extend(it)
        penalty_sq+=float(torch.sum(y*y));penalty_energy+=float(torch.sum(x*y));penalty_sum+=float(torch.sum(y))
        del x,y
        torch.cuda.empty_cache()
        PROGRESS.write_text(json.dumps({'status':'spatial_penalty_in_progress','attempt':2,
                                        'blocks_complete':len(penalty_times),'block_wall_s':penalty_times,
                                        'fresh_mass_residual_max':max(penalty_res),
                                        'penalty_energy':penalty_energy,
                                        'observation_wall_s':obs_elapsed,'observation_energy':obs_energy,
                                        'observation_output_norm':obs_norm},indent=2)+'\n')
    penalty_elapsed=time.monotonic()-t_pen
    if max(penalty_res)>penalty.RTOL:raise RuntimeError('penalty inner mass solve residual failed')
    receipt={'schema':'bodily_national_q64_observation_action/1','status':'complete_network_block_only',
             'registration':str(S/'q_action/national_registration.json'),'frozen_B_dtype':raw_dtype,
             'B_shape':list(B.shape),'known_mass_full_original':G,'computed_g_sum':g_sum,
             'release_rows_seen':total_rows,'fit_rows_seen':fit_rows,'fit_candidates_seen':candidates,
             'unresolved_positive_rows':unresolved_n,'unresolved_g_mass':unresolved_g,
             'full_model_treatment_complete':False,'normalization':'original full G, no renormalization',
             'observation':{'wall_s':obs_elapsed,'output_norm':obs_norm,'energy':obs_energy,'output_sum':obs_sum,
                            'chunk_seconds_min':min(chunk_times),'chunk_seconds_max':max(chunk_times),
                            'chunk_seconds_first':chunk_times[0]},
             'planted_input':{'rule':'sin(1e-5*(node+1)*(coordinate+1))+0.1*cos(3e-6*(node+8)*(coordinate+3))',
                              'sum':planted_s,'squared_norm':planted_sq},
             'spatial_penalty':{'kappa_per_m':penalty.KAPPA,'lambda_applied':False,
                                'lambda_note':'Report separate Q penalty because numerical lambda is not a selected landscape scale',
                                'load_s':penalty_load_s,'total_wall_s':penalty_elapsed,
                                'block_wall_s':penalty_times,'fresh_mass_residual_max':max(penalty_res),
                                'mass_iterations_min':min(penalty_iter),'mass_iterations_max':max(penalty_iter),
                                'output_norm':math.sqrt(penalty_sq),'energy':penalty_energy,'output_sum':penalty_sum},
             'hardware':{'device':name,'physical_uuid':penalty.EXPECTED_UUID,'gpu_snapshot_before':snap,
                         'gpu_snapshot_after':penalty._gpu_snapshot(),
                         'peak_allocated_bytes':torch.cuda.max_memory_allocated(device),
                         'peak_reserved_bytes':torch.cuda.max_memory_reserved(device),
                         'peak_host_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024},
             'source_logical_bytes_upper_bound':reg['resources']['logical_source_size_sum_bytes'],
             'read_accounting_note':'Conservative bound from registered source file sizes; each moment/map chunk and M/S read once; cells/weight/delta memory-mapped and paged by fit row access; actual physical reads not inferred from this bound',
             'visual_h_d1_bytes_read':0,'heldout_bytes_read':0,'total_wall_s':time.monotonic()-start}
    OUT.write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({'status':receipt['status'],'observation_s':obs_elapsed,'penalty_s':penalty_elapsed,
                      'peak_rss_bytes':receipt['hardware']['peak_host_rss_bytes']}),flush=True)


if __name__=='__main__':main()
