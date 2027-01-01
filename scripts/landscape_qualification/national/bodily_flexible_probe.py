"""Registered national scalar H solve with accurate variable preconditioning.

The frozen full fitting RHS is cached; no protected outcomes are opened.
Fixed float64 GPU actions are accepted only against the original CPU action.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import resource
import time

import numpy as np
import scipy.sparse as sp
import torch
from threadpoolctl import threadpool_limits

from bodily_metric_operator import Alpha2Action
from bodily_conditional_solver import HNormal, AuxiliaryAMG, AMGGuard
from bodily_solver_revision import ConvergedAuxiliary, flexible_gmres, national_memory_count
from bodily_fixed_gpu_operator import FixedGPUAlpha2


def write(path, obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(path)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--registration',type=Path,required=True)
    args=parser.parse_args();reg=json.loads(args.registration.read_text())
    if reg['status']!='registered_before_run':raise RuntimeError('unregistered solve')
    out=Path(reg['output']);out.mkdir(parents=True,exist_ok=True)
    if (out/'receipt.json').exists():raise RuntimeError('existing attempt; no automatic overwrite/retry')
    for name,binding in reg['source_bindings'].items():
        p=Path(binding['path'])
        if p.stat().st_size!=binding['bytes']:raise RuntimeError(f'changed source size: {name}')
        if binding.get('sha256') and hashlib.sha256(p.read_bytes()).hexdigest()!=binding['sha256']:
            raise RuntimeError(f'changed small source: {name}')
    available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
    if available<reg['min_available_host_bytes']:raise MemoryError('host admission failed')
    t=time.monotonic();report=dict(schema='bodily_flexible_probe/1',status='running',protected_outcome_reads=0,
        full_training=False,registration=str(args.registration),attempts=1,cases=[],available_before_bytes=available)
    receipt=out/'receipt.json';write(receipt,report)
    try:
        with threadpool_limits(limits=reg['cpu_threads']):
            paths=reg['source_bindings'];M=sp.load_npz(paths['M']['path']);S=sp.load_npz(paths['S']['path']);R=sp.load_npz(paths['R']['path'])
            rhsmap=np.load(paths['rhs']['path'],mmap_mode='r',allow_pickle=False)
            if rhsmap.shape!=(17_136_631,4) or rhsmap.dtype!=np.float64:raise ValueError('RHS binding changed')
            b=np.array(rhsmap[:,0]);del rhsmap
            if not np.isclose(np.linalg.norm(b),reg['rhs_norm'],rtol=1e-12):raise ValueError('RHS norm changed')
            dev=torch.device('cuda:1');torch.cuda.set_device(dev)
            if str(torch.cuda.get_device_properties(dev).uuid)!=reg['gpu_uuid']:raise RuntimeError('GPU binding changed')
            torch.cuda.reset_peak_memory_stats(dev)
            metric=FixedGPUAlpha2(M,S,reg['kappa'],dev,degree=30)
            normal=HNormal(R,metric,reg['lambda'])
            cpu=Alpha2Action(M,S,reg['kappa'])
            def reference(x):return R@x+reg['lambda']*cpu(x,rtol=1e-13)
            amg=AuxiliaryAMG(normal,AMGGuard(max_coarse=15000,max_coarse_component=4096))
            pre=ConvergedAuxiliary(normal,amg,inner_rtol=reg['inner_rtol'],inner_maxiter=reg['inner_maxiter'])
            report.update(amg=amg.receipt(),memory_count=national_memory_count(len(b),M.nnz,S.nnz,R.nnz,restart=reg['restart']),
                          setup_seconds=time.monotonic()-t)
            write(receipt,report)
            total_pre=0.;total_inner_iterations=0;calls=0;history=[]
            def apply_pre(v):
                nonlocal total_pre,total_inner_iterations,calls
                st=time.monotonic();z=pre(v);elapsed=time.monotonic()-st
                total_pre+=elapsed;calls+=1;total_inner_iterations+=sum(s['iterations'] for s in pre.last_solves)
                history.append(dict(call=calls,seconds=elapsed,stages=list(pre.last_solves)))
                return z
            for case in reg['cases']:
                if case=='actual_H0':rhs=b
                elif case=='constant_known_answer':
                    one=np.ones(len(b));rhs=R@one+reg['lambda']*reg['kappa']**4*(M@one);del one
                else:raise ValueError('unknown case')
                current=dict(name=case,status='running',checkpoints=[]);report['cases'].append(current)
                def progress(rec):
                    current['checkpoints'].append(rec)
                    report.update(preconditioner_calls=calls,preconditioner_seconds=total_pre,
                                  inner_iterations=total_inner_iterations,preconditioner_history=history,
                                  elapsed_s=time.monotonic()-t)
                    write(receipt,report);print(json.dumps(dict(case=case,**rec)),flush=True)
                x,solved=flexible_gmres(normal,rhs,apply_pre,restart=reg['restart'],maxiter=reg['maxiter'],rtol=reg['rtol'],callback=progress)
                norm=max(np.linalg.norm(rhs),1e-300);orig=reference(x);fixed=normal(x)
                fresh=float(np.linalg.norm(rhs-orig)/norm)
                current.update(solver=solved,original_fresh_relative_residual=fresh,
                    action_discrepancy_relative_rhs=float(np.linalg.norm(orig-fixed)/norm),
                    original_objective=float(.5*np.dot(x,orig)-np.dot(rhs,x)),
                    converged=bool(solved['converged'] and fresh<=reg['rtol']),status='finished')
                if case=='constant_known_answer':current['relative_solution_error']=float(np.linalg.norm(x-1)/np.sqrt(len(x)))
                np.save(out/(case+'.npy'),x,allow_pickle=False)
                write(receipt,report)
                if not current['converged']:
                    (out/'NOT_A_CONVERGED_FIELD.md').write_text('Diagnostic iterate only. Original residual criterion was not met.\n')
                    break
            report['status']='passed' if len(report['cases'])==len(reg['cases']) and all(c.get('converged') for c in report['cases']) else 'not_converged'
    except Exception as exc:
        report.update(status='failed',error_type=type(exc).__name__,error=str(exc));raise
    finally:
        report.update(elapsed_s=time.monotonic()-t,peak_host_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        if torch.cuda.is_initialized():report['gpu_peak_reserved_bytes']=torch.cuda.max_memory_reserved(1)
        write(receipt,report)


if __name__=='__main__':main()
