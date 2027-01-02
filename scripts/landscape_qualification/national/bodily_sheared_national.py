"""Resident national sheared factor diagnostic, not an automatic model fit.

One bound H0 solve and interval residual are retained. The factor waits for a
coordinator command, allowing a qualified projected solve to reuse it rather
than repeat expensive symbolic/numeric work. No selection outcome is scored.
"""
from __future__ import annotations
import argparse
import gc
import importlib.util
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
import numpy as np
import scipy.sparse as sp
from bodily_mixed_direct import LinearComponentCoordinates
from bodily_metric_operator import Alpha2Action
from bodily_mixed_shear import ShearedStructuredMixed
from bodily_sheared_inverse import FixedShearedInverse
from bodily_pardiso64_nomatch import Pardiso64NoMatch
from bodily_pardiso_national_nomatch import upper_equilibrated,sha256,binding,atomic_json
from bodily_interval_residual import compile_evaluator,sheared_residual_intervals
from bodily_completion_factor_probe import memory_snapshot,start_memory_watchdog,mem_available_bytes
from bodily_pardiso_memory_admission import stage_targets,admit_incremental_memory

def run(reg_path):
    reg_path=Path(reg_path);reg=json.loads(reg_path.read_text());out=reg_path.parent
    if (out/'receipt.json').exists(): raise FileExistsError('no automatic factor replay')
    for key,obj in reg['sources'].items():
        if binding(Path(obj['path']))!=obj: raise ValueError(f'changed source: {key}')
    for name,h in reg['code_sha256'].items():
        if sha256(Path(__file__).parent/name)!=h: raise ValueError(f'changed code: {name}')
    n=int(reg['n']);kappa=float(reg['kappa']);lam=float(reg['lambda']);threads=reg['threads']
    numeric_pivot=int(reg.get('numeric_pivot_exponent',8))
    if numeric_pivot not in (8,13): raise ValueError('unregistered symmetric pivot exponent')
    if int(os.environ.get('MKL_NUM_THREADS','0'))!=threads: raise ValueError('MKL threads differ')
    start=time.monotonic();rec={'schema':'bodily_sheared_national/1','status':'loading',
        'registration_sha256':sha256(reg_path),'full_training':False,'n':n,
        'kappa':kappa,'lambda':lam,'fixed_passes':reg['fixed_passes'],
        'memory_initial':memory_snapshot()}
    atomic_json(out/'receipt.json',rec)
    guard=start_memory_watchdog(out,peak_limit=reg['max_rss_bytes'],headroom=reg['min_available_bytes'])
    try:
        M,S,R=(sp.load_npz(reg['sources'][k]['path']).tocsr() for k in ('M','S','R'))
        if any(a.shape!=(n,n) or a.dtype!=np.float64 for a in (M,S,R)):
            raise ValueError('matrix shape/precision changed')
        metric=Alpha2Action(M,S,kappa)
        base=SimpleNamespace(n=n,M=M,S=S,R=R,kappa=kappa,lam=lam,g=float(np.sqrt(lam)),
            coords=LinearComponentCoordinates(S),stiffness=metric.stiffness)
        shear=ShearedStructuredMixed(base)
        upper=upper_equilibrated(shear)
        rec.update(status='formed',components=int(base.coords.count),
                   formed_seconds=time.monotonic()-start,memory_formed=memory_snapshot(),
                   K_nnz=int(shear.K.nnz),upper_nnz=int(upper.nnz))
        atomic_json(out/'receipt.json',rec)
        with Pardiso64NoMatch(upper,threads=threads) as factor:
            del upper;gc.collect()
            t=time.monotonic();forecast=factor.analyze()
            rec.update(status='phase11_ready',phase11=factor.phase_info[11],forecast=forecast,
                       phase11_seconds=time.monotonic()-t,memory_phase11=memory_snapshot())
            atomic_json(out/'phase11.json',rec);atomic_json(out/'receipt.json',rec)
            token={'admit':'sheared_numeric','registration_sha256':sha256(reg_path),
                   'phase11_sha256':sha256(out/'phase11.json')}
            atomic_json(out/'required_numeric_admission.json',token)
            while not (out/'admit_numeric.json').exists():
                if (out/'STOP').exists(): raise RuntimeError('coordinator stop before numeric')
                time.sleep(5)
            if json.loads((out/'admit_numeric.json').read_text())!=token: raise ValueError('numeric admission differs')
            stages=stage_targets(forecast)
            target=max(stages['mkl_symbolic_peak_bytes'],stages['mkl_permanent_plus_numeric_bytes'])+reg['factor_external_bytes']
            admission=admit_incremental_memory(target_process_bytes=int(target),
                current_rss_bytes=int(memory_snapshot()['rss_bytes']),
                host_available_bytes=int(mem_available_bytes()),
                process_guard_bytes=reg['max_rss_bytes'],host_floor_bytes=reg['min_available_bytes'])
            rec['numeric_memory_admission']=admission
            factor.iparm[9]=numeric_pivot
            t=time.monotonic();factor.factorize()
            rec.update(status='numeric_ready',phase22=factor.phase_info[22],
                       numeric_seconds=time.monotonic()-t,memory_numeric=memory_snapshot(),
                       numeric_pivot_exponent=numeric_pivot)
            numeric_receipt={'schema':'bodily_sheared_numeric_factor/1',
                'status':'factorized_resident_pending_independent_accuracy',
                'registration_sha256':sha256(reg_path),
                'phase11_sha256':sha256(out/'phase11.json'),
                'source_coefficients':{key:reg['sources'][key] for key in ('M','S','R')},
                'n':n,'kappa':kappa,'lambda':lam,'K_nnz':rec['K_nnz'],
                'upper_nnz':rec['upper_nnz'],'pivot_exponent':numeric_pivot,
                'phase22':factor.phase_info[22],
                'iparm':{str(i):int(factor.iparm[i]) for i in (3,7,9,10,12,20,38)},
                'factor_resident_at_receipt':True,
                'accuracy_admitted':False}
            atomic_json(out/'numeric_factor.json',numeric_receipt)
            rec['numeric_factor_sha256']=sha256(out/'numeric_factor.json')
            atomic_json(out/'receipt.json',rec)
            inverse=FixedShearedInverse(shear,factor,max_columns=8)
            b=np.asarray(np.load(reg['sources']['h0']['path'],mmap_mode='r')[:,0]).copy()
            upper_rhs=base.coords.transpose(b)[:,None]
            u=np.empty((n,1));w=np.empty((n,1));res=np.empty((2*n,1));fr=np.empty((2*n,1),order='F')
            t=time.monotonic()
            solve=inverse.solve_working(upper_rhs,u,w,res,fr,passes=reg['fixed_passes'])
            rec.update(status='H0_solved_pending_certificate',solve=solve,solve_seconds=time.monotonic()-t)
            for name,array in (('h0_u',u[:,0]),('h0_w',w[:,0]),('root_of_node',base.coords.roots[base.coords.labels])):
                np.save(out/(name+'.npy'),array,allow_pickle=False)
            del upper_rhs,res,fr
            atomic_json(out/'receipt.json',rec)
            # The coefficient witness can finish in parallel with factor setup.
            witness=Path(reg['coercivity_complete'])
            while not witness.exists():
                if (out/'STOP').exists(): raise RuntimeError('coordinator stop before interval check')
                time.sleep(5)
            cw=json.loads(witness.read_text())
            # Root binds the exact accepted row-upper file in a small token.
            interval_admit=out/'admit_interval.json'
            while not interval_admit.exists():
                if (out/'STOP').exists(): raise RuntimeError('coordinator stop before interval check')
                time.sleep(5)
            ia=json.loads(interval_admit.read_text())
            if ia['coercivity_sha256']!=sha256(witness): raise ValueError('coercivity witness changed')
            row=np.load(ia['mass_row_upper_path'],mmap_mode='r')
            lib=compile_evaluator(out/'native')
            t=time.monotonic();root_of_node=base.coords.roots[base.coords.labels]
            result=sheared_residual_intervals(lib,M,S,R,root_of_node,u[:,0],w[:,0],b,row,
                                              kappa=kappa,lam=lam,threads=threads,
                                              coefficient_witness=ia['coefficient_witness'])
            for name in ('r1','r1_error','r2','r2_error'):
                np.save(out/(name+'.npy'),result[name],allow_pickle=False)
            rec.update(status='H0_intervals_ready_factor_resident',interval_seconds=time.monotonic()-t,
                approximate_H_energy_squared_lower=result['approximate_H_energy_squared_lower'],
                interval_witness=result['witness'],memory_interval=memory_snapshot())
            atomic_json(out/'receipt.json',rec)
            del result,row,u,w,b,root_of_node;gc.collect()
            # Preserve this exact factor while the separate B residual certificate
            # is evaluated. No repeated factor build or hidden fitting follows.
            handled=set()
            while not (out/'release_factor.json').exists():
                if (out/'STOP').exists(): break
                # An explicitly registered successor can reuse this resident
                # factor. Its code and inputs are checked before a single call;
                # no successor is inferred from H0 or interval completion.
                for command in sorted(out.glob('resident_command_*.json')):
                    if (command.name in handled or command.name.endswith(
                            ('.result.json','.acknowledge.json',
                             '.required_acknowledgement.json'))): continue
                    try:
                        cmd=json.loads(command.read_text())
                        if cmd['parent_registration_sha256']!=sha256(reg_path):
                            raise ValueError('resident command parent binding differs')
                        path=Path(cmd['module_path']).resolve()
                        if path.parent!=Path(__file__).resolve().parent or not path.name.startswith('bodily_') or path.suffix!='.py':
                            raise ValueError('resident successor outside national source directory')
                        for file,digest in cmd['code_sha256'].items():
                            if sha256(Path(file))!=digest: raise ValueError('resident successor source changed')
                        if str(path) not in cmd['code_sha256']:
                            raise ValueError('successor entry point is unbound')
                        for source in cmd['sources'].values():
                            if binding(Path(source['path']))!=source: raise ValueError('resident successor input changed')
                        if cmd['max_rss_bytes']>reg['max_rss_bytes'] or cmd['min_available_bytes']<reg['min_available_bytes']:
                            raise ValueError('successor exceeds resident resource envelope')
                        spec=importlib.util.spec_from_file_location('_bodily_resident_successor',path)
                        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
                        answer=module.run_resident(base=base,shear=shear,factor=factor,inverse=inverse,
                                                   registration=cmd,output=Path(cmd['output']))
                        atomic_json(command.with_suffix('.result.json'),answer)
                        handled.add(command.name)
                    except Exception as e:
                        failure={'schema':'bodily_resident_command_failure_hold/1',
                                 'status':'resident_command_failed_hold',
                                 'command_sha256':sha256(command),
                                 'failure':type(e).__name__+': '+str(e),
                                 'factor_integrity_verified':False}
                        atomic_json(command.with_suffix('.result.json'),failure)
                        rec.update(status='resident_command_failed_hold',resident_failure=failure)
                        atomic_json(out/'receipt.json',rec)
                        ack=out/(command.stem+'.acknowledge.json')
                        required={'acknowledge':'resident_command_failed_hold',
                                  'command_sha256':failure['command_sha256'],
                                  'failure_result_sha256':sha256(command.with_suffix('.result.json')),
                                  'factor_integrity_verified_by_driver':False}
                        atomic_json(out/(command.stem+'.required_acknowledgement.json'),required)
                        while not ack.exists() and not (out/'release_factor.json').exists() and not (out/'STOP').exists():
                            time.sleep(10)
                        if ack.exists():
                            if json.loads(ack.read_text())!=required:
                                raise ValueError('resident failure acknowledgement differs')
                            handled.add(command.name)
                            rec.update(status='resident_failure_acknowledged_factor_unverified')
                            atomic_json(out/'receipt.json',rec)
                        else:
                            break
                time.sleep(10)
            rec.update(status='factor_released',elapsed_seconds=time.monotonic()-start,
                       memory_final=memory_snapshot())
            atomic_json(out/'receipt.json',rec)
    except Exception as e:
        rec.update(status='failed',failure=type(e).__name__+': '+str(e),elapsed_seconds=time.monotonic()-start)
        atomic_json(out/'receipt.json',rec);raise
    finally:
        guard.terminate();guard.wait(timeout=10)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('registration');run(p.parse_args().registration)
