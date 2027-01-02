"""Prepared two-stage PARDISO64 scalar H0 qualifier on the union graph.

Phase 11 remains resident while a coordinator inspects its memory receipt and
writes the exact numeric-admission token. There is no factor serialization and
no implicit replay; this entry point is not a full H/Q training run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import scipy.sparse as sp

from bodily_completion_factor_probe import (CoordinatorStop, mem_available_bytes,
    memory_snapshot, start_memory_watchdog)
from bodily_metric_operator import Alpha2Action
from bodily_mixed_direct import DirectStructuredMixed
from bodily_mixed_national import make_structured_original_action, atomic_array
from bodily_pardiso64_nomatch import Pardiso64NoMatch
from bodily_pardiso_memory_admission import (stage_targets, admit_incremental_memory,
    PHASE11_EXTERNAL_BYTES, NUMERIC_EXTERNAL_BYTES, BATCH8_EXTERNAL_BYTES)


N = 23_816_751
KAPPA = .001
LAM = 110.0333503301481
ORIGINAL_RTOL = 1e-8
MASS_RTOL = 1e-13
MASS_MAXITER = 100
MAX_REFINEMENT = 6
MAX_RSS = 90_000_000_000
MIN_AVAILABLE = 16_000_000_000
THREADS = 16
BATCH_COLUMNS = 8
ROOT = Path(__file__).parent
C = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/bodily_network_field_20270101/solver_revision/model_completion_20270101')
NEW = C/'union_domain_operator_v1'
OUT = C/'national_mixed_pardiso_nomatch_v2'
SOURCE_PATHS = {
    'M': NEW/'operator/M_p1.npz',
    'S': NEW/'operator/S_p1.npz',
    'R': NEW/'observation/R_network.npz',
    'rhs': C/'union_rhs_v1/h0.npy',
}
RECEIPT_PATHS = {
    'metric': NEW/'operator/receipt.json',
    'observation': NEW/'observation/receipt.json',
    'h0': C/'union_rhs_v1/h0.json',
}
H0_SHA256 = '717295344b098f48d64ed21754352a0952ac72e44be4148dd080593fc00e6572'
GRAPH_SHA256 = 'bed1667a047bf5f6af2a08593a3e4a331604684f39bd9d10aab10559365c97db'


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def npy_payload_sha256(path: Path) -> str:
    array = np.load(path, mmap_mode='r', allow_pickle=False)
    if not array.flags.c_contiguous:
        raise ValueError('H0 payload is not contiguous')
    return hashlib.sha256(memoryview(array).cast('B')).hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    tmp = path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+'\n')
    os.replace(tmp, path)


def binding(path: Path) -> dict:
    s = path.stat()
    return {'path': str(path), 'bytes': s.st_size, 'mtime_ns': s.st_mtime_ns}


def check_registration(reg: dict, registration_path: Path) -> None:
    fixed = {'schema':'bodily_pardiso64_nomatch_registration/2',
             'status':'registered_not_launched', 'n':N, 'kappa':KAPPA,
             'lambda':LAM, 'scalar_column':0, 'full_training':False,
             'cpu_threads':THREADS, 'max_process_rss_bytes':MAX_RSS,
             'minimum_host_available_bytes':MIN_AVAILABLE,
             'original_rtol':ORIGINAL_RTOL, 'mass_rtol':MASS_RTOL,
             'mass_maxiter':MASS_MAXITER, 'max_refinement':MAX_REFINEMENT,
             'output':str(OUT), 'graph_manifest_sha256':GRAPH_SHA256,
             'h0_payload_sha256':H0_SHA256,
             'gate_rule':'root_written_exact_phase11_receipt_hash',
             'memory_admission_policy':'incremental_process_growth_from_resident_phase11',
             'internal_pardiso_strategy':'parallel_ND_no_internal_scaling_no_weighted_matching_return_permutation',
             'post_accepted_H0_timing_columns':BATCH_COLUMNS,
             'post_accepted_H0_timing_rule':'repeat_bound_H0_rhs_not_independent_fields'}
    for key,value in fixed.items():
        if reg.get(key) != value:
            raise ValueError(f'registration mismatch: {key}')
    forecast=reg.get('resource_forecast',{})
    expected_batch_bytes=2*N*BATCH_COLUMNS*8
    for key,value in {'post_H0_eight_rhs_bytes':expected_batch_bytes,
                      'post_H0_eight_solution_bytes':expected_batch_bytes,
                      'post_H0_batch_pair_bytes':2*expected_batch_bytes,
                      'batch_occurs_only_after_H0_acceptance':True,
                      'process_guard_bytes':MAX_RSS,
                      'host_available_floor_bytes':MIN_AVAILABLE,
                      'phase11_external_allowance_bytes':PHASE11_EXTERNAL_BYTES,
                      'numeric_external_allowance_bytes':NUMERIC_EXTERNAL_BYTES,
                      'batch8_external_allowance_bytes':BATCH8_EXTERNAL_BYTES}.items():
        if forecast.get(key)!=value:
            raise ValueError(f'batch resource forecast mismatch: {key}')
    if registration_path.resolve() != (OUT/'registration.json').resolve():
        raise ValueError('only bound registration path may launch')
    for key,path in SOURCE_PATHS.items():
        if reg['sources'].get(key) != binding(path):
            raise ValueError(f'changed input binding: {key}')
    for key,path in RECEIPT_PATHS.items():
        if reg['receipts'].get(key) != {**binding(path),'sha256':sha256(path)}:
            raise ValueError(f'changed receipt binding: {key}')
    expected_code = {'bodily_pardiso_national_nomatch_v2.py', 'bodily_pardiso_memory_admission.py',
                     'bodily_pardiso64_nomatch.py',
                     'bodily_pardiso_national.py', 'bodily_pardiso64.py',
                     'bodily_mixed_direct.py', 'bodily_mixed_national.py',
                     'bodily_metric_operator.py', 'bodily_completion_factor_probe.py'}
    if set(reg['code_sha256']) != expected_code:
        raise ValueError('incomplete code binding')
    for name,digest in reg['code_sha256'].items():
        if sha256(ROOT/name) != digest:
            raise ValueError(f'changed code binding: {name}')
    metric = json.loads(RECEIPT_PATHS['metric'].read_text())
    obs = json.loads(RECEIPT_PATHS['observation'].read_text())
    h0 = json.loads(RECEIPT_PATHS['h0'].read_text())
    if (metric['status'] != 'complete' or metric['node_count'] != N or
        metric['graph_binding']['manifest_sha256'] != GRAPH_SHA256 or
        obs['status'] != 'complete_full_observation_system' or
        obs['n_nodes'] != N or obs['unresolved_fit_rows'] != 0 or
        obs['R_sha256'] != reg['R_payload_sha256'] or
        h0['status'] != 'complete' or h0['shape'] != [N,1] or
        h0['verification']['payload_sha256'] != H0_SHA256):
        raise ValueError('source completion/provenance mismatch')
    if int(os.environ.get('MKL_NUM_THREADS', '0')) != THREADS:
        raise ValueError('set MKL_NUM_THREADS=16 before launch')
    if int(os.environ.get('OMP_NUM_THREADS', '0')) > THREADS:
        raise ValueError('OMP_NUM_THREADS must be <=16')


def upper_equilibrated(solver: DirectStructuredMixed) -> sp.csr_matrix:
    """Form the exact D K D upper triangle, retaining all zero diagonals."""
    upper = sp.triu(solver.K, format='csr')
    upper.sum_duplicates()
    # PARDISO -2 requires a diagonal entry in every row, including locations
    # with no observation mass. Zero is structural here, not a new penalty.
    upper.setdiag(upper.diagonal())
    upper.sum_duplicates()
    upper.sort_indices()
    d = solver.equilibration
    for row0 in range(0, upper.shape[0], 250_000):
        row1 = min(upper.shape[0], row0+250_000)
        lo,hi = int(upper.indptr[row0]),int(upper.indptr[row1])
        if lo == hi:
            raise ValueError('empty mixed upper row')
        rows = np.repeat(np.arange(row0,row1,dtype=np.int64),
                         np.diff(upper.indptr[row0:row1+1]))
        if len(rows) != hi-lo:
            raise RuntimeError('upper CSR row accounting changed')
        upper.data[lo:hi] *= d[rows]
        upper.data[lo:hi] *= d[upper.indices[lo:hi]]
    if upper.dtype != np.float64 or not np.isfinite(upper.data).all():
        raise ValueError('nonfinite or non-float64 equilibrated mixed K')
    return upper


def raw_inverse_adjoint(solver: DirectStructuredMixed, factor: Pardiso64NoMatch) -> dict:
    """One fixed two-RHS probe of the bare equilibrated inverse."""
    n2 = 2*solver.n
    b = np.zeros((n2,2), dtype=np.float64, order='F')
    pidx=np.array([0, solver.n//3, solver.n, n2-1],dtype=np.int64)
    qidx=np.array([0, solver.n//3, solver.n, n2-1],dtype=np.int64)
    pv=np.array([1.,-.75,.25,.5]); qv=np.array([.3,.4,-1.,.2])
    b[pidx,0]=pv; b[qidx,1]=qv
    b *= solver.equilibration[:,None]
    x=factor.solve(b)
    x *= solver.equilibration[:,None]
    pq=float(pv @ x[pidx,1]); qp=float(qv @ x[qidx,0])
    return {'plant_seed':'fixed four mixed-coordinate impulses',
            'nrhs':2,'absolute_bilinear_error':abs(pq-qp),
            'relative_bilinear_error':abs(pq-qp)/max(abs(pq),abs(qp),1e-300),
            'p_inv_q':pq,'q_inv_p':qp,
            'note':'One planted adjoint probe; national Schur inverse still needs broader residual qualification'}


def repeated_h0_batch_timing(solver: DirectStructuredMixed, factor: Pardiso64NoMatch,
                             physical_rhs: np.ndarray) -> dict:
    """One 8-RHS phase-33 throughput measurement after H0 certification."""
    if factor.state != 'factorized' or physical_rhs.shape != (solver.n,):
        raise ValueError('factor and physical H0 RHS required for timing')
    n2=2*solver.n
    target=np.r_[solver.coords.transpose(physical_rhs),np.zeros(solver.n)]
    before=memory_snapshot()
    wall=time.monotonic(); cpu=time.process_time()
    b=np.empty((n2,BATCH_COLUMNS),dtype=np.float64,order='F')
    for col in range(BATCH_COLUMNS):
        np.multiply(solver.equilibration,target,out=b[:,col])
    prepared=time.monotonic()
    x=factor.solve(b)
    solved=time.monotonic()
    x *= solver.equilibration[:,None]
    if not all(np.array_equal(x[:,0],x[:,col]) for col in range(1,BATCH_COLUMNS)):
        raise RuntimeError('repeated H0 batch columns yielded unequal factor solves')
    after=memory_snapshot()
    result={'columns':BATCH_COLUMNS,'semantics':'same bound H0 transformed RHS repeated; timing fixture, not 8 independent fields',
            'rhs_bytes':int(b.nbytes),'solution_bytes':int(x.nbytes),
            'rhs_fortran_contiguous':bool(b.flags.f_contiguous),
            'solution_fortran_contiguous':bool(x.flags.f_contiguous),
            'phase33_seconds':solved-prepared,
            'total_prepare_solve_scale_check_seconds':time.monotonic()-wall,
            'cpu_seconds':time.process_time()-cpu,
            'mkl_threads':factor.phase_info[33]['mkl_threads'],
            'memory_before':before,'memory_after':after,
            'process_peak_rss_bytes_at_end':after['peak_rss_bytes'],
            'process_peak_is_cumulative':True,
            'all_repeated_columns_bit_equal':True}
    del b,x,target
    return result


def wait_for_numeric_gate(token: dict) -> None:
    gate = OUT/'admit_numeric.json'
    while True:
        if (OUT/'STOP').exists():
            raise CoordinatorStop('coordinator STOP before numeric factor')
        if gate.exists():
            if json.loads(gate.read_text()) != token:
                raise ValueError('numeric admission token mismatch')
            return
        time.sleep(5)


def run(registration_path: Path) -> dict:
    reg=json.loads(registration_path.read_text())
    check_registration(reg,registration_path)
    if (OUT/'phase11.json').exists() or (OUT/'admit_numeric.json').exists():
        raise FileExistsError('existing phase11 or admission; no implicit replay')
    if mem_available_bytes() < MIN_AVAILABLE+24_000_000_000:
        raise MemoryError('less than 24GB loading allowance beyond host floor')
    OUT.mkdir(parents=True,exist_ok=True)
    started=time.monotonic(); cpu_started=time.process_time()
    rec={'schema':'bodily_pardiso64_nomatch_receipt/2', 'status':'loading',
         'registration_sha256':sha256(registration_path),
         'sources':reg['sources'], 'receipts':reg['receipts'],
         'source_logical_bytes':sum(x['bytes'] for x in reg['sources'].values()),
         'full_training':False,'Q_fixed_zero':True,
         'kappa':KAPPA,'lambda':LAM,'n':N,'memory_initial':memory_snapshot()}
    atomic_json(OUT/'receipt.json',rec)
    guard=start_memory_watchdog(OUT,peak_limit=MAX_RSS,headroom=MIN_AVAILABLE)
    rec['watchdog_pid']=guard.pid; atomic_json(OUT/'receipt.json',rec)
    try:
        if npy_payload_sha256(SOURCE_PATHS['rhs']) != H0_SHA256:
            raise ValueError('H0 payload digest changed')
        if sha256(SOURCE_PATHS['R']) != reg['R_payload_sha256']:
            raise ValueError('R payload digest changed')
        M,S,R=(sp.load_npz(SOURCE_PATHS[k]).tocsr() for k in ('M','S','R'))
        if any(a.shape!=(N,N) or a.dtype!=np.float64 for a in (M,S,R)):
            raise ValueError('union M/S/R shape or float64 changed')
        mapped=np.load(SOURCE_PATHS['rhs'],mmap_mode='r',allow_pickle=False)
        if mapped.shape!=(N,1) or mapped.dtype!=np.float64:
            raise ValueError('H0 shape/precision changed')
        rhs=np.array(mapped[:,0],dtype=np.float64)
        del mapped
        for key,path in SOURCE_PATHS.items():
            if binding(path)!=reg['sources'][key]:
                raise ValueError(f'source changed during load: {key}')
        M,S,R=(a.tocsc() for a in (M,S,R))
        metric0=Alpha2Action(M,S,KAPPA)
        formed=time.monotonic()
        solver=DirectStructuredMixed(M,S,R,metric0.stiffness,kappa=KAPPA,
                                     lam=LAM,factorize_now=False)
        metric=Alpha2Action(solver.M,solver.S,KAPPA)
        solver.stiffness=metric.stiffness
        del metric0,M,S,R
        original_h=make_structured_original_action(solver,metric,solver.R,
                      mass_rtol=MASS_RTOL,mass_maxiter=MASS_MAXITER)
        upper=upper_equilibrated(solver)
        rec.update(status='K_formed',components=int(solver.coords.count),
                   K_nnz=solver.K_nnz,K_bytes=solver.K_bytes,
                   upper_nnz=int(upper.nnz),
                   upper_csr_bytes=int(upper.data.nbytes+upper.indices.nbytes+upper.indptr.nbytes),
                   formed_seconds=time.monotonic()-formed,memory_formed=memory_snapshot())
        atomic_json(OUT/'receipt.json',rec)
        with Pardiso64NoMatch(upper,threads=THREADS) as factor:
            del upper
            symbolic_started=time.monotonic()
            forecast=factor.analyze()
            permutation_started=time.monotonic()
            perm_report=factor.permutation_report()
            perm_path=OUT/'phase11_permutation.npy'
            perm_tmp=OUT/'phase11_permutation.tmp.npy'
            np.save(perm_tmp,factor.perm,allow_pickle=False)
            os.replace(perm_tmp,perm_path)
            perm_report.update(path=str(perm_path),file_binding=binding(perm_path),
                               file_sha256=sha256(perm_path),
                               save_and_hash_elapsed_seconds=time.monotonic()-permutation_started)
            rec.update(status='phase11_ready',phase11=factor.phase_info[11],
                       returned_permutation=perm_report,
                       phase11_memory=forecast,
                       phase11_elapsed_excluding_admission_wait_seconds=time.monotonic()-symbolic_started,
                       memory_phase11=memory_snapshot())
            rec['memory_stage_targets'] = stage_targets(forecast)
            atomic_json(OUT/'phase11.json',rec)
            token={'admit':'root_numeric_pardiso64_nomatch',
                   'registration_sha256':sha256(registration_path),
                   'phase11_sha256':sha256(OUT/'phase11.json'),
                   'n':N,'kappa':KAPPA,'lambda':LAM}
            atomic_json(OUT/'required_numeric_admission.json',token)
            wait_for_numeric_gate(token)
            targets = stage_targets(forecast)
            before_numeric = memory_snapshot()
            # Phase-11 symbolic memory is already resident. Reserve only the
            # additional process growth above current RSS, including later 8-RHS
            # timing, while preserving the host floor and process watchdog.
            admission = admit_incremental_memory(
                target_process_bytes=max(targets['numeric_process_target_bytes'],
                                         targets['batch8_process_target_bytes']),
                current_rss_bytes=int(before_numeric['rss_bytes']),
                host_available_bytes=int(mem_available_bytes()),
                process_guard_bytes=MAX_RSS, host_floor_bytes=MIN_AVAILABLE)
            rec.update(status='numeric_started',memory_before_numeric=before_numeric,
                       memory_stage_targets=targets,incremental_admission=admission)
            atomic_json(OUT/'receipt.json',rec)
            t=time.monotonic(); factor.factorize()
            solver.factor=factor
            solver.factor_seconds=time.monotonic()-t
            solver.factor_nnz=int(factor.iparm[17])
            rec.update(status='numeric_ready',factor_seconds=solver.factor_seconds,
                       phase22=factor.phase_info[22],memory_numeric=memory_snapshot())
            atomic_json(OUT/'receipt.json',rec)
            adj_started=time.monotonic()
            adj=raw_inverse_adjoint(solver,factor)
            adj['elapsed_seconds']=time.monotonic()-adj_started
            rec['raw_inverse_adjoint']=adj
            bare_started=time.monotonic()
            target=np.r_[solver.coords.transpose(rhs),np.zeros(N)]
            bare=solver.solve_factor(target)
            bare_original=float(np.linalg.norm(rhs-original_h(bare[:N]))/np.linalg.norm(rhs))
            bare_mixed=float(np.linalg.norm(target-solver.action(bare))/np.linalg.norm(target))
            rec['bare_factor']={'original_H_relative_residual':bare_original,
                                'mixed_relative_residual':bare_mixed,
                                'inverse_adjoint':adj,
                                'elapsed_seconds':time.monotonic()-bare_started}
            del bare,target
            progress=[]
            def mark(step,u,t,row):
                progress.append(row)
                atomic_json(OUT/'solve_progress.json',{'status':'running','history':progress})
            refinement_started=time.monotonic()
            u,t,result=solver.solve(rhs,original_h,max_refinement=MAX_REFINEMENT,
                                    rtol=ORIGINAL_RTOL,progress=mark)
            refinement_elapsed=time.monotonic()-refinement_started
            fresh_original=float(np.linalg.norm(rhs-original_h(u))/np.linalg.norm(rhs))
            pair=np.r_[u,t]
            target=np.r_[solver.coords.transpose(rhs),np.zeros(N)]
            fresh_mixed=float(np.linalg.norm(target-solver.action(pair))/np.linalg.norm(target))
            gbu=solver.g*solver.b_structured(u); mt=solver.M@t
            constraint=float(np.linalg.norm(gbu-mt)/max(np.linalg.norm(gbu),np.linalg.norm(mt),1e-300))
            strict=make_structured_original_action(solver,metric,solver.R,
                          mass_rtol=1e-15,mass_maxiter=200)
            ordinary=original_h(u); tighter=strict(u)
            strict_residual=float(np.linalg.norm(rhs-tighter)/np.linalg.norm(rhs))
            strict_difference=float(np.linalg.norm(tighter-ordinary)/np.linalg.norm(rhs))
            accepted=bool(result['accepted'] and
                max(fresh_original,fresh_mixed,constraint,strict_residual)<=ORIGINAL_RTOL and
                strict_difference<=1e-9 and adj['relative_bilinear_error']<=ORIGINAL_RTOL)
            atomic_array(OUT/'structured_u.npy',u)
            atomic_array(OUT/'auxiliary_t.npy',t)
            rec.update(status='H0_passed' if accepted else 'H0_not_converged',
                H0={'accepted':accepted,'solve':result,
                    'refinement_total_elapsed_seconds':refinement_elapsed,
                    'fresh_original_H_relative_residual':fresh_original,
                    'fresh_mixed_relative_residual':fresh_mixed,
                    'fresh_constraint_relative_residual':constraint,
                    'strict_mass_original_relative_residual':strict_residual,
                    'strict_mass_action_difference_relative_to_rhs':strict_difference,
                    'strict_mass_rtol':1e-15,'strict_mass_maxiter':200,
                    'output_u':binding(OUT/'structured_u.npy'),
                    'output_t':binding(OUT/'auxiliary_t.npy')},
                memory_after_H0=memory_snapshot())
            atomic_json(OUT/'receipt.json',rec)
            if accepted:
                rec['post_H0_batch8_timing']=repeated_h0_batch_timing(solver,factor,rhs)
                rec['H0_certificate_preserved_after_timing']=True
            return rec
    except CoordinatorStop as exc:
        rec.update(status='coordinator_stopped',error=str(exc)); return rec
    except Exception as exc:
        rec.update(status='failed',error_type=type(exc).__name__,error=str(exc)); raise
    finally:
        if guard.poll() is None:
            guard.terminate()
            try: guard.wait(timeout=2)
            except Exception: guard.kill(); guard.wait(timeout=2)
        rec.update(wall_seconds=time.monotonic()-started,
                   cpu_seconds=time.process_time()-cpu_started,
                   memory_final=memory_snapshot())
        atomic_json(OUT/'receipt.json',rec)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--registration',type=Path,required=True)
    run(p.parse_args().registration)
