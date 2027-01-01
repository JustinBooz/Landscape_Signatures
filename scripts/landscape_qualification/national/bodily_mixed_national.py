"""Gated full-G scalar H0 direct mixed attempt; no Q64 solve or training.

National execution requires a coordinator-written admission token after K
formation and symbolic-fill receipt. This file is prepared, not self-launching.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import time

import numpy as np
import scipy.sparse as sp
from threadpoolctl import threadpool_limits

from bodily_completion_factor_probe import (start_memory_watchdog, memory_snapshot,
                                             mem_available_bytes, CoordinatorStop)
from bodily_metric_operator import Alpha2Action
from bodily_mixed_direct import DirectStructuredMixed


N = 17_136_631
KAPPA = .001
LAM = 110.0333503301481
RHS_NORM = .0002674286424885181
MAX_RSS = 70_000_000_000
MIN_AVAILABLE = 16_000_000_000
ORIGINAL_RTOL = 1e-8
MASS_RTOL = 1e-13
MASS_MAXITER = 100
MAX_REFINEMENT = 6
BASE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/bodily_network_field_20270101')
OUT = BASE/'solver_revision/model_completion_20270101/national_mixed_v1'
GATE_TOKEN = {'admit':'direct_mixed_LU', 'registration_id':'national_direct_mixed_H0_20270101_v1'}


def atomic_json(path: Path, value: dict) -> None:
    temp = path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+'\n')
    os.replace(temp, path)


def atomic_array(path: Path, value: np.ndarray) -> None:
    temp = path.with_name(path.name+'.tmp.npy')
    np.save(temp, np.asarray(value, np.float64), allow_pickle=False)
    os.replace(temp, path)


def source_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1<<20), b''):
            h.update(block)
    return h.hexdigest()


def proc_read_bytes() -> int | None:
    try:
        return int(next(line.split(':',1)[1] for line in Path('/proc/self/io').read_text().splitlines()
                        if line.startswith('read_bytes:')))
    except (OSError,StopIteration):
        return None


def validate_registration(reg: dict) -> None:
    frozen = dict(schema='bodily_mixed_national_registration/1',
        status='registered_not_launched', n=N, kappa=KAPPA,
        **{'lambda':LAM}, rhs_norm=RHS_NORM,
        output=str(OUT), scalar_column=0, q_count=64,
        original_rtol=ORIGINAL_RTOL, mass_rtol=MASS_RTOL,
        mass_maxiter=MASS_MAXITER, max_refinement=MAX_REFINEMENT,
        max_host_rss_bytes=MAX_RSS, minimum_headroom_bytes=MIN_AVAILABLE,
        cpu_threads=8, full_training=False, gpu_used=False,
        gate_token=GATE_TOKEN)
    for key, value in frozen.items():
        if reg.get(key) != value:
            raise ValueError(f'frozen mixed national registration mismatch: {key}')
    sources = reg.get('sources', {})
    if set(sources) != {'M','S','R','rhs'}:
        raise ValueError('missing or extra data binding')
    expected = {'M':(BASE/'operator/M_p1.npz',703850261),
                'S':(BASE/'operator/S_p1.npz',703850261),
                'R':(BASE/'solver_readiness/observation/R_network.npz',198822989),
                'rhs':(Path('/media/jubooz/DISK_1/landscape_bodily_solver_20270101/h68/rhs_H4.npy'),548372320)}
    for name,(path,size) in expected.items():
        binding = sources[name]
        st = path.stat()
        if binding != {'path':str(path),'bytes':size,'mtime_ns':st.st_mtime_ns} or st.st_size != size:
            raise RuntimeError(f'national source path/size changed: {name}')
    if sum(v['bytes'] for v in sources.values()) != 2_154_895_831:
        raise ValueError('logical national data inventory changed')
    code = reg.get('code_sha256',{})
    expected_code = ('bodily_mixed_national.py','bodily_mixed_direct.py',
                     'bodily_metric_operator.py','bodily_completion_factor_probe.py')
    if set(code) != set(expected_code):
        raise ValueError('code source hash binding incomplete')
    root = Path(__file__).parent
    for name in expected_code:
        if source_hash(root/name) != code[name]:
            raise RuntimeError(f'changed code hash: {name}')


def wait_for_lu_gate(out: Path, token: dict, *, timeout_s: int = 3600) -> None:
    start = time.monotonic()
    while True:
        if (out/'STOP').exists():
            raise CoordinatorStop('STOP before LU')
        gate = out/'admit_lu.json'
        if gate.exists():
            if json.loads(gate.read_text()) != token:
                raise ValueError('LU gate token mismatch')
            return
        if time.monotonic()-start > timeout_s:
            raise TimeoutError('LU admission gate expired')
        time.sleep(5)


def symbolic_fill_report(K: sp.csc_matrix) -> dict:
    """AMD symbolic pattern proxy; SuperLU MMD/pivot fill is not bounded."""
    from sksparse import cholmod
    start = time.monotonic()
    symbolic = cholmod.CholeskyFactor(K, order='amd')
    lnz = int(symbolic.nnz)
    if lnz <= 0:
        raise RuntimeError('symbolic nnz unavailable')
    rss = memory_snapshot()['rss_bytes']
    forecast = rss + 64*lnz + 8_000_000_000
    del symbolic
    return dict(method='SuiteSparse CHOLMOD AMD symbolic pattern on indefinite K; no numeric Cholesky',
                symbolic_L_nnz=lnz, elapsed_s=time.monotonic()-start,
                superlu_ordering='MMD_AT_PLUS_A with numeric pivoting',
                orderings_differ=True,
                superlu_fill_forecast_bytes=forecast,
                forecast_is_bound=False,
                memory_after=memory_snapshot())


def make_structured_original_action(solver: DirectStructuredMixed, metric: Alpha2Action,
                                    R: sp.csr_matrix, *, mass_rtol: float, mass_maxiter: int):
    """Same bound M/R/physical S, with u retained as constant+deviation."""
    if metric.M is not solver.M or metric.S is not solver.S or R is not solver.R:
        raise ValueError('original H matrices differ from factored mixed K')
    def action(u):
        c,d = solver.coords.parts(u)
        sd = metric.stiffness(d)
        mass_solution = metric.solve_mass(sd, rtol=mass_rtol, maxiter=mass_maxiter)
        return (R@c + R@d + solver.lam*(solver.kappa**4*(metric.M@c+metric.M@d)
               + 2*solver.kappa**2*sd + metric.stiffness(mass_solution)))
    return action


def solve_injected(solver: DirectStructuredMixed, rhs: np.ndarray,
                   original_h, out: Path, *, max_refinement: int = MAX_REFINEMENT):
    """Tiny fixture test entry and national post-factor solve phase."""
    if solver.factor is None:
        raise RuntimeError('factor not ready')
    times = []
    factor_solve = solver.solve_factor
    def timed_factor(v):
        t = time.monotonic()
        result = factor_solve(v)
        times.append(time.monotonic()-t)
        return result
    solver.solve_factor = timed_factor
    progress = []
    def save(step,u,t,rec):
        atomic_array(out/'latest_u.npy',u)
        atomic_array(out/'latest_t.npy',t)
        progress.append(rec)
        atomic_json(out/'solve_progress.json',dict(status='running',history=progress,
                    factor_solve_times_s=times,saved_structured_u=True))
    u,t,result = solver.solve(rhs,original_h,max_refinement=max_refinement,
                              rtol=ORIGINAL_RTOL,progress=save)
    saved_u=np.load(out/'latest_u.npy',allow_pickle=False)
    saved_t=np.load(out/'latest_t.npy',allow_pickle=False)
    if not np.array_equal(saved_u,u) or not np.array_equal(saved_t,t):
        raise RuntimeError('saved structured coefficients differ from result')
    b=np.asarray(rhs,np.float64)
    final_original=float(np.linalg.norm(b-original_h(saved_u))/np.linalg.norm(b))
    target=np.r_[solver.coords.transpose(b),np.zeros(solver.n)]
    pair=np.r_[saved_u,saved_t]
    final_mixed=float(np.linalg.norm(target-solver.action(pair))/np.linalg.norm(target))
    constraint=solver.g*solver.b_structured(saved_u)-solver.M@saved_t
    denom=max(np.linalg.norm(solver.g*solver.b_structured(saved_u)),
              np.linalg.norm(solver.M@saved_t),1e-300)
    final_constraint=float(np.linalg.norm(constraint)/denom)
    result.update(final_fresh_original_relative_residual=final_original,
                  final_fresh_mixed_relative_residual=final_mixed,
                  final_fresh_constraint_relative_residual=final_constraint,
                  accepted=bool(result['accepted'] and max(final_original,final_mixed,
                                                            final_constraint)<=ORIGINAL_RTOL),
                  factor_solve_times_s=times,
                  factor_solve_count=len(times),
                  factor_solve_seconds_total=sum(times),
                  saved_structured_u=str(out/'latest_u.npy'),
                  saved_auxiliary_t=str(out/'latest_t.npy'),
                  nodal_recombination_used_for_acceptance=False)
    return result


def run_registered(registration_path: Path) -> dict:
    reg=json.loads(registration_path.read_text())
    validate_registration(reg)
    out=OUT
    out.mkdir(parents=True,exist_ok=True)
    receipt_path=out/'receipt.json'
    if receipt_path.exists():
        raise FileExistsError('existing national mixed attempt; no implicit retry')
    if (out/'admit_lu.json').exists():
        raise FileExistsError('preexisting LU admission cannot authorize a new attempt')
    if mem_available_bytes()<MIN_AVAILABLE+4_000_000_000:
        raise MemoryError('initial host headroom below loading allowance')
    started=time.monotonic()
    cpu_started=time.process_time()
    io_before=proc_read_bytes()
    receipt=dict(schema='bodily_mixed_national_receipt/1',status='loading',
                 registration=str(registration_path),registration_sha256=source_hash(registration_path),
                 code_sha256=reg['code_sha256'],source_bindings=reg['sources'],
                 logical_national_data_bytes=2_154_895_831,
                 full_training=False,gpu_used=False,scalar_H0_only=True,
                 network_domain='full G',Q_fixed_zero=True,
                 original_operator='fresh expanded consistent-mass Alpha2Action, rtol1e-13 maxiter100',
                 memory_initial=memory_snapshot())
    atomic_json(receipt_path,receipt)
    guard=start_memory_watchdog(out,peak_limit=MAX_RSS,headroom=MIN_AVAILABLE)
    receipt['watchdog_pid']=guard.pid
    atomic_json(receipt_path,receipt)
    try:
        with threadpool_limits(limits=reg['cpu_threads']):
            src=reg['sources']
            M,S,R=(sp.load_npz(src[k]['path']).tocsr() for k in ('M','S','R'))
            if any(a.shape!=(N,N) for a in (M,S,R)):
                raise ValueError('full G matrix shape mismatch')
            mapped=np.load(src['rhs']['path'],mmap_mode='r',allow_pickle=False)
            if mapped.shape!=(N,4) or mapped.dtype!=np.float64:
                raise ValueError('cached H0 RHS shape/precision mismatch')
            rhs=np.array(mapped[:,0],dtype=np.float64)
            del mapped
            # The immutable source bank is bound by path/size/mtime before and
            # after its single load; this is provenance, not an adversarial hash.
            for binding in src.values():
                st=Path(binding['path']).stat()
                if st.st_size != binding['bytes'] or st.st_mtime_ns != binding['mtime_ns']:
                    raise RuntimeError('source bank changed during load')
            if not np.isclose(np.linalg.norm(rhs),RHS_NORM,rtol=1e-12,atol=0):
                raise ValueError('actual H0 RHS norm mismatch')
            receipt.update(status='sources_loaded',memory_loaded=memory_snapshot(),
                           M_nnz=int(M.nnz),S_nnz=int(S.nnz),R_nnz=int(R.nnz))
            atomic_json(receipt_path,receipt)
            # The same CSC objects are shared by K assembly and the original H.
            M,S,R=(a.tocsc() for a in (M,S,R))
            metric_for_stiffness=Alpha2Action(M,S,KAPPA)
            formed=time.monotonic()
            solver=DirectStructuredMixed(M,S,R,metric_for_stiffness.stiffness,kappa=KAPPA,
                                         lam=LAM,factorize_now=False)
            metric=Alpha2Action(solver.M,solver.S,KAPPA)
            solver.stiffness=metric.stiffness
            del metric_for_stiffness,M,S,R
            original_h=make_structured_original_action(solver,metric,solver.R,
                         mass_rtol=MASS_RTOL,mass_maxiter=MASS_MAXITER)
            for name,value in (('component_labels',solver.coords.labels),
                               ('component_roots',solver.coords.roots)):
                path=out/(name+'.npy')
                np.save(path,value,allow_pickle=False)
            atomic_json(out/'structured_coordinates.json',dict(
                schema='bodily_structured_coordinates/1',n=solver.n,
                source_S=src['S'],code_sha256=reg['code_sha256'],
                reconstruction='x[i]=u[roots[labels[i]]]+(0 if i is a root else u[i]); keep these summands separate for stiffness and accuracy checks',
                arrays={name:dict(path=str(out/(name+'.npy')),
                                  sha256=source_hash(out/(name+'.npy')))
                        for name in ('component_labels','component_roots')}))
            receipt.update(status='K_formed',K_nnz=solver.K_nnz,K_csc_bytes=solver.K_bytes,
                           components=int(solver.coords.count),
                           formed_seconds=time.monotonic()-formed,
                           memory_formed=memory_snapshot())
            atomic_json(receipt_path,receipt)
            symbolic=symbolic_fill_report(solver.K)
            receipt.update(status='symbolic_ready',symbolic=symbolic,
                           memory_symbolic=memory_snapshot())
            atomic_json(receipt_path,receipt)
            gate_token=dict(reg['gate_token'],registration_sha256=source_hash(registration_path),
                            symbolic_receipt_sha256=source_hash(receipt_path))
            atomic_json(out/'required_lu_admission.json',gate_token)
            if symbolic['superlu_fill_forecast_bytes']>MAX_RSS:
                receipt['status']='LU_not_admitted_forecast'
                return receipt
            wait_for_lu_gate(out,gate_token,timeout_s=reg['gate_timeout_s'])
            if mem_available_bytes()<MIN_AVAILABLE+max(0,
                 symbolic['superlu_fill_forecast_bytes']-memory_snapshot()['rss_bytes']):
                raise MemoryError('LU admission lost host headroom')
            receipt.update(status='LU_started',memory_before_LU=memory_snapshot())
            atomic_json(receipt_path,receipt)
            factor_started=time.monotonic()
            solver.factorize()
            receipt.update(status='LU_ready',factor_seconds=time.monotonic()-factor_started,
                           factor_nnz=solver.factor_nnz,memory_after_LU=memory_snapshot())
            atomic_json(receipt_path,receipt)
            h_timing=[]
            def timed_h(u):
                tick=time.monotonic()
                value=original_h(u)
                h_timing.append(time.monotonic()-tick)
                return value
            result=solve_injected(solver,rhs,timed_h,out,max_refinement=MAX_REFINEMENT)
            # Independent tighter inner solve quantifies the numerical action
            # uncertainty at the saved solution instead of assuming it harmless.
            strict_h=make_structured_original_action(solver,metric,solver.R,
                         mass_rtol=1e-15,mass_maxiter=200)
            saved=np.load(out/'latest_u.npy',allow_pickle=False)
            try:
                ordinary=original_h(saved)
                stricter=strict_h(saved)
                discrepancy=float(np.linalg.norm(stricter-ordinary)/np.linalg.norm(rhs))
                strict_residual=float(np.linalg.norm(rhs-stricter)/np.linalg.norm(rhs))
                result['tighter_mass_check']=dict(mass_rtol=1e-15,maxiter=200,
                    original_relative_residual=strict_residual,
                    action_difference_relative_to_rhs=discrepancy,
                    passed=bool(strict_residual<=ORIGINAL_RTOL and discrepancy<=1e-9))
            except RuntimeError as exc:
                result['tighter_mass_check']=dict(passed=False,error=str(exc))
            result['accepted']=bool(result['accepted'] and result['tighter_mass_check']['passed'])
            receipt.update(status='H0_passed' if result['accepted'] else 'H0_not_converged',
                           H0=result,original_H_action_count=len(h_timing),
                           original_H_action_times_s=h_timing,
                           memory_after_H0=memory_snapshot())
            return receipt
    except CoordinatorStop as exc:
        receipt.update(status='coordinator_stopped',stop_reason=str(exc))
        return receipt
    except Exception as exc:
        receipt.update(status='failed',error_type=type(exc).__name__,error=str(exc))
        raise
    finally:
        if guard.poll() is None:
            guard.terminate()
            try: guard.wait(timeout=2)
            except Exception: guard.kill(); guard.wait(timeout=2)
        io_after=proc_read_bytes()
        receipt.update(elapsed_s=time.monotonic()-started,
                       cpu_seconds=time.process_time()-cpu_started,
                       peak_host_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                       process_physical_read_bytes=(io_after-io_before if io_after is not None
                                                    and io_before is not None else None),
                       memory_final=memory_snapshot())
        atomic_json(receipt_path,receipt)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--registration',type=Path,required=True)
    run_registered(parser.parse_args().registration)
