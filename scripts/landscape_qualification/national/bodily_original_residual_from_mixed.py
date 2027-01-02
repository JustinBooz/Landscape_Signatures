"""Independent diagnostic of the original Euclidean H residual from mixed residuals.

For B=L+kappa²M and g=sqrt(lambda), where L is the symmetric physical
edge-difference operator built from the stored S offdiagonals, the mixed
equations give
 r1=b-Rx-gBt, r2=gBx-Mt, hence b-Hx=r1-g B M^-1 r2.
This avoids evaluating the large S M^-1 Sx term. It does not change the
registered original-H acceptance criterion or qualify a national field.
"""
from __future__ import annotations

import math
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

try:
    from .bodily_interval_residual import bz_intervals, compile_evaluator
except ImportError:
    from bodily_interval_residual import bz_intervals, compile_evaluator


_U = 2.0 ** -53
STIFFNESS_DEFINITION = 'symmetric_offdiagonal_edge_difference'
FROZEN_POLICY_SHA256 = 'efb45c5e09e2aa61c50e58f6f06a5f959528dabedce7548dff024fa1c46a6e2d'
FIRST_INPUTS_SHA256 = 'e402e98c2c33c1f45867cf4c5b3cc594c6d83bf41ad027dbb2d5ef9b3c13531e'


def _up(x):
    return np.nextafter(x, np.inf)


def _down(x):
    return np.nextafter(x, -np.inf)


def _gamma(n: int) -> float:
    t = n * _U
    if not 0 <= t < 0.5:
        raise ValueError('reduction too long for gamma bound')
    return float(_up(t / _down(1.0 - t)))


def _norm_upper(a: np.ndarray) -> float:
    # Sum-of-squares rounding, with one multiplication and one addition per term.
    n = a.size
    q = float(np.dot(a, a))
    underflow = (2*n+2)*np.nextafter(0.0,1.0)
    return float(_up(math.sqrt(_up(_up(q / _down(1.0 - _gamma(2*n)))+underflow))))


def _norm_lower(a: np.ndarray) -> float:
    q = float(np.dot(a, a))
    q = max(0.0, _down(q-(2*a.size+2)*np.nextafter(0.0,1.0)))
    if q == 0:
        return 0.0
    return float(_down(math.sqrt(_down(q / _up(1.0 + _gamma(2*a.size))))))


def diagnose_original_from_mixed(
    M: sp.csr_matrix, S: sp.csr_matrix,
    r1: np.ndarray, r1_error: np.ndarray, r2: np.ndarray, r2_error: np.ndarray,
    b: np.ndarray, d_lower: np.ndarray, mass_row_sum_upper: np.ndarray,
    *, kappa: float, lam: float, interval_library, z: np.ndarray | None = None,
    stiffness_definition: str,
    mass_rtol: float = 1e-13, mass_maxiter: int = 100, threads: int = 2,
    resource_guard=None,
) -> dict:
    """Evaluate an unchanged original-H residual and conservative error envelope.

    ``z`` may be a separately computed M^-1 r2 approximation. If omitted,
    CG solves this *small mixed residual*, not the original large Sx forcing.
    The envelope includes the saved mixed-residual intervals, Bz interval,
    mass-solve defect, and a componentwise comparison-matrix envelope. Its
    possible looseness never changes the point diagnostic or primary gate.
    """
    if stiffness_definition != STIFFNESS_DEFINITION:
        raise ValueError('original H requires physical symmetric offdiagonal edge-difference stiffness; literal CSR S is unsupported')
    n = len(r1)
    vectors = (r1, r1_error, r2, r2_error, b, d_lower, mass_row_sum_upper)
    if (n == 0 or any(not isinstance(a, np.ndarray) or a.shape != (n,)
            or a.dtype != np.float64 or not np.isfinite(a).all() for a in vectors)
            or any(np.any(a < 0) for a in (r1_error, r2_error))
            or np.any(d_lower <= 0) or np.any(mass_row_sum_upper <= 0)):
        raise ValueError('invalid finite float64 vector or mass witness')
    if (not sp.isspmatrix_csr(M) or not sp.isspmatrix_csr(S)
            or M.shape != (n,n) or S.shape != (n,n)
            or M.dtype != np.float64 or S.dtype != np.float64
            or not np.isfinite(M.data).all() or not np.isfinite(S.data).all()
            or np.any(M.data < 0) or not np.isfinite([kappa, lam]).all()
            or min(kappa,lam) <= 0):
        raise ValueError('invalid stored M/S or coefficients')
    mdiff, sdiff = M-M.T, S-S.T
    if ((mdiff.nnz and np.any(mdiff.data != 0)) or
            (sdiff.nnz and np.any(sdiff.data != 0))):
        raise ValueError('exact symmetric stored operators required')
    if z is None:
        diagonal=M.diagonal()
        if np.any(diagonal <= 0):
            raise ValueError('positive mass diagonal required')
        pre=sla.LinearOperator((n,n),matvec=lambda v: v/diagonal,dtype=np.float64)
        z, info = sla.cg(M, r2, M=pre, rtol=mass_rtol, atol=0.0,
                         maxiter=mass_maxiter,
                         callback=(lambda _: resource_guard()) if resource_guard else None)
    else:
        info = None
    if z.shape != (n,) or z.dtype != np.float64 or not np.isfinite(z).all():
        raise ValueError('invalid mass-solve vector')
    bz, bz_error = bz_intervals(interval_library, M, S, np.ascontiguousarray(z),
                                kappa=kappa, threads=threads)
    # Fresh stored-mass defect. A full-row gamma bound encloses ordinary
    # binary64 sparse dot products, including unknown summation order.
    mz = M @ z
    row_nnz = int(np.diff(M.indptr).max())
    row_gamma = _gamma(2*row_nnz+1)
    mz_abs_upper = _up((M @ np.abs(z))/_down(1.0-row_gamma))
    mz_round = _up(row_gamma * mz_abs_upper)
    mz_round = _up(mz_round + (2*row_nnz+2)*np.nextafter(0.0,1.0))
    mass_defect = r2 - mz
    subtraction_round = _up(2*_U*_up(np.abs(r2)+np.abs(mz))+
                            2*np.nextafter(0.0,1.0))
    rho = _up(_up(np.abs(mass_defect)+subtraction_round)+_up(mz_round+r2_error))
    # M is a strictly diagonally dominant nonnegative consistent mass.
    # Let C=diag(M)-off(M). If a>=C^-1 rho, the Jacobi map
    # (rho+off(M)a)/diag(M) preserves that enclosure. The uniform initial
    # supersolution follows from the explicitly computed row gap, not an
    # assumption that the input witness belongs to a particular P1 mesh.
    diag = M.diagonal()
    if np.any(diag <= 0):
        raise ValueError('positive mass diagonal required')
    off_m = M.copy()
    off_m.setdiag(0)
    off_m.eliminate_zeros()
    off_nnz = int(np.diff(off_m.indptr).max())
    off_gamma = _gamma(2*off_nnz+1)
    off_row_upper = _up(np.asarray(off_m.sum(axis=1)).ravel() /
                        _down(1.0-off_gamma) +
                        (2*off_nnz+2)*np.nextafter(0.0,1.0))
    theta_upper = float(_up(np.max(off_row_upper/_down(diag))))
    if not theta_upper < 1.0:
        raise ValueError('unproved strictly dominant mass matrix')
    gap_lower = _down(diag-off_row_upper)
    if np.any(gap_lower <= 0):
        raise ValueError('unproved comparison-matrix row gap')
    a0 = float(_up(np.max(rho/gap_lower)))
    a = np.full(n, a0, dtype=np.float64)
    for _ in range(64):
        if resource_guard is not None and _ % 8 == 0:
            resource_guard()
        off_product_upper = _up((off_m @ a)/_down(1.0-off_gamma) +
                                (2*off_nnz+2)*np.nextafter(0.0,1.0))
        a = _up(_up(rho+off_product_upper)/_down(diag))
    # S uses physical edge differences, not the rounded stored diagonal.
    # |S e|_i <= sum_j (-Sij)(a_i+a_j) over off-diagonal neighbours.
    off_s = S.copy()
    off_s.setdiag(0)
    off_s.eliminate_zeros()
    if np.any(off_s.data > 0):
        raise ValueError('physical stiffness requires nonpositive offdiagonals')
    off_s.data *= -1
    s_nnz = int(np.diff(off_s.indptr).max())
    s_gamma = _gamma(2*s_nnz+1)
    s_row = _up(np.asarray(off_s.sum(axis=1)).ravel()/_down(1.0-s_gamma) +
                (2*s_nnz+2)*np.nextafter(0.0,1.0))
    s_a = _up((off_s @ a)/_down(1.0-s_gamma) +
              (2*s_nnz+2)*np.nextafter(0.0,1.0))
    k2_upper = float(_up(kappa*kappa))
    g = math.sqrt(lam)
    g_upper = float(_up(g))
    g_round = float(_up(abs(g_upper-g)))
    q_bar = _up(g_upper*_up(_up(s_a+_up(s_row*a))+_up(k2_upper*rho)))
    q_norm_upper = _norm_upper(q_bar)
    midpoint = np.asarray(np.longdouble(r1)-np.longdouble(g)*np.longdouble(bz), dtype=np.float64)
    if not np.isfinite(midpoint).all():
        raise FloatingPointError('nonfinite physical residual midpoint')
    # Extra binary64 ulp envelope covers cast and long-double elementary ops.
    midpoint_round = _up(4*_U * _up(np.abs(r1)+g_upper*np.abs(bz))+
                         4*np.nextafter(0.0,1.0))
    v_error = _up(_up(r1_error+_up(g_upper*bz_error))+
                  _up(g_round*np.abs(bz))+midpoint_round)
    v_lower = _norm_lower(np.maximum(0.0, _down(np.abs(midpoint)-v_error)))
    v_upper = _norm_upper(_up(np.abs(midpoint)+v_error))
    norm_b_lower = _norm_lower(b)
    if norm_b_lower <= 0:
        raise ValueError('positive physical RHS norm not proved')
    norm_b_upper = _norm_upper(b)
    residual_point = float(np.linalg.norm(midpoint)/float(np.linalg.norm(b)))
    residual_lower = float(max(0.0,_down(max(0.0,_down(v_lower-q_norm_upper))/norm_b_upper)))
    residual_upper = float(_up(_up(v_upper+q_norm_upper)/norm_b_lower))
    return {
        'schema':'bodily_original_residual_from_mixed_diagnostic/1',
        'acceptance_role':'diagnostic_only',
        'stiffness_definition':STIFFNESS_DEFINITION,
        'identity':'b-Hx=r1-sqrt(lambda)*(L+kappa^2*M)*M^-1*r2; L uses stored S offdiagonals in symmetric edge differences',
        'original_H_relative_Euclidean_point':residual_point,
        'original_H_relative_Euclidean_lower':residual_lower,
        'original_H_relative_Euclidean_upper':residual_upper,
        'physical_residual_point_norm':float(np.linalg.norm(midpoint)),
        'v_norm_lower':v_lower,'v_norm_upper':v_upper,
        'mass_defect_remainder_norm_upper':q_norm_upper,
        'mass_defect_rho_norm_upper':_norm_upper(rho),
        'comparison_theta_upper':theta_upper,
        'comparison_min_row_gap_lower':float(gap_lower.min()),
        'comparison_sweeps':64,
        'physical_rhs_norm_lower':norm_b_lower,
        'mass_solver_info':info,
        'mass_solver_rtol':mass_rtol if z is not None else mass_rtol,
        'mass_solver_maxiter':mass_maxiter,
        'long_double_Bz_interval':True,
    }


def tiny_interval_library(tmp_path: Path):
    """Compile the shared long-double evaluator for a fixture or admitted run."""
    return compile_evaluator(tmp_path)


def _sha(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8<<20),b''):
            h.update(chunk)
    return h.hexdigest()


def _available_bytes() -> int:
    with open('/proc/meminfo') as f:
        for line in f:
            if line.startswith('MemAvailable:'):
                return int(line.split()[1])*1024
    raise RuntimeError('MemAvailable unavailable')


def _rss_bytes() -> int:
    with open('/proc/self/statm') as f:
        return int(f.read().split()[1])*os.sysconf('SC_PAGE_SIZE')


def _read_bound_json(binding: dict, name: str) -> dict:
    path=Path(binding['path'])
    if path.stat().st_size!=binding['bytes'] or _sha(path)!=binding['sha256']:
        raise ValueError(f'changed {name} binding')
    return json.loads(path.read_text())


def _validate_frozen_candidate(reg: dict) -> dict:
    """Validate either the historical 1000 m route or a bound frozen-grid row."""
    keys=('frozen_policy','first_estimator_inputs','candidate_index')
    present=[key in reg for key in keys]
    if any(present) and not all(present):
        raise ValueError('partial frozen candidate binding')
    if not all(present):
        if reg.get('n')!=23816751 or reg.get('kappa')!=.001 or reg.get('lambda')!=105.83689546047088:
            raise ValueError('wrong historical 1000 m H0 dimensions or coefficients')
        return {'mode':'historical_1000m','candidate_index':4,'inverse_kappa_m':1000}
    if (reg['frozen_policy'].get('sha256')!=FROZEN_POLICY_SHA256 or
            reg['first_estimator_inputs'].get('sha256')!=FIRST_INPUTS_SHA256):
        raise ValueError('unrecognized frozen scientific policy or first-estimator inputs')
    policy=_read_bound_json(reg['frozen_policy'],'frozen policy')
    inputs=_read_bound_json(reg['first_estimator_inputs'],'first-estimator inputs')
    if (policy.get('schema')!='national_bodily_first_estimator/1' or
            inputs.get('schema')!='first_estimator_outcome_blind_inputs/1' or
            inputs.get('outcomes_read') is not False or
            reg.get('n')!=policy.get('population',{}).get('graph_nodes')):
        raise ValueError('wrong frozen policy, inputs or national population')
    lengths=policy.get('selection',{}).get('candidate_inverse_kappa_metres')
    candidates=inputs.get('candidate_parameters')
    index=reg['candidate_index']
    if (lengths!=[10,30,100,300,1000] or not isinstance(candidates,list) or
            len(candidates)!=len(lengths) or type(index) is not int or
            not 0<=index<len(lengths) or
            policy['selection'].get('kappa_definition')!='1 / listed length, in inverse metres' or
            policy['selection'].get('shared_lambda_H_Q') is not True):
        raise ValueError('invalid frozen five-candidate grid')
    for i,(length,row) in enumerate(zip(lengths,candidates)):
        if (row.get('inverse_kappa_m')!=length or row.get('kappa')!=1.0/length or
                row.get('lambda_H')!=row.get('lambda_Q')):
            raise ValueError(f'invalid frozen candidate row {i}')
    chosen=candidates[index]
    if reg.get('kappa')!=chosen['kappa'] or reg.get('lambda')!=chosen['lambda_H']:
        raise ValueError('diagnostic coefficients differ from frozen candidate')
    return {'mode':'bound_frozen_grid','candidate_index':index,
            'inverse_kappa_m':lengths[index],
            'frozen_policy_sha256':reg['frozen_policy']['sha256'],
            'first_estimator_inputs_sha256':reg['first_estimator_inputs']['sha256']}


def run_registered(registration_path: Path) -> dict:
    """One admitted, immutable H0 diagnostic; never scores or fits a model."""
    registration_path=Path(registration_path)
    reg=json.loads(registration_path.read_text())
    if reg.get('schema')!='bodily_original_residual_diagnostic_registration/1' or reg.get('status')!='registered_before_run':
        raise ValueError('wrong diagnostic registration')
    source=Path(__file__)
    interval_source=source.with_name('bodily_interval_residual.py')
    interval_cpp=source.with_name('bodily_interval_residual.cpp')
    for name,path in (('diagnostic',source),('interval_python',interval_source),('interval_cpp',interval_cpp)):
        if _sha(path)!=reg['code_sha256'][name]:
            raise ValueError('changed diagnostic source')
    frozen_candidate=_validate_frozen_candidate(reg)
    if reg.get('stiffness_definition') != STIFFNESS_DEFINITION:
        raise ValueError('literal CSR S is not the registered original H stiffness action')
    if reg.get('original_H_Euclidean_threshold_unchanged')!=1e-8 or reg.get('no_fit') is not True:
        raise ValueError('original acceptance or fit scope changed')
    if reg.get('max_rss_bytes')!=24*(1<<30) or reg.get('host_available_floor_bytes')!=16*(1<<30):
        raise ValueError('unreviewed resource limits')
    admission=Path(reg['admission_path'])
    admitted=json.loads(admission.read_text())
    if (admitted.get('status')!='admitted' or
            admitted.get('registration_sha256')!=_sha(registration_path)):
        raise ValueError('root admission missing or mismatched')
    out=Path(reg['output_dir'])
    if out.exists():
        raise FileExistsError(out)
    if _available_bytes()<reg['host_available_start_min_bytes']:
        raise MemoryError('host start headroom gate')
    start=time.monotonic()
    out.mkdir(parents=True)
    peak_rss=0
    def guard():
        nonlocal peak_rss
        rss=_rss_bytes();peak_rss=max(peak_rss,rss)
        if rss>reg['max_rss_bytes'] or _available_bytes()<reg['host_available_floor_bytes']:
            raise MemoryError('diagnostic memory gate')
        if time.monotonic()-start>reg['max_seconds']:
            raise TimeoutError('diagnostic time gate')
    receipt={'schema':'bodily_original_residual_diagnostic_receipt/1',
             'status':'failed','registration_sha256':_sha(registration_path),
             'acceptance_role':'diagnostic_only','no_fit':True,
             'stiffness_definition':STIFFNESS_DEFINITION,
             'stored_S_sha256':reg['inputs']['S']['sha256'],
             'coercivity_witness_sha256':reg['coercivity_witness']['sha256'],
             'candidate_receipt_sha256':reg['candidate_receipt']['sha256'],
             'frozen_candidate':frozen_candidate}
    try:
        candidate_path=Path(reg['candidate_receipt']['path'])
        candidate=_read_bound_json(reg['candidate_receipt'],'candidate mixed-residual receipt')
        refined=(candidate.get('schema')=='bodily_interval_refined_H0/1' and
                 candidate.get('status')=='pending_independent_accuracy' and
                 candidate.get('lambda_H')==reg['lambda'])
        direct=(candidate.get('schema')=='bodily_sheared_national/1' and
                candidate.get('status')=='H0_intervals_ready_factor_resident' and
                candidate.get('lambda')==reg['lambda'])
        if (not (refined or direct) or candidate.get('n')!=reg['n'] or
                candidate.get('kappa')!=reg['kappa'] or
                any(Path(reg['inputs'][name]['path']).parent!=candidate_path.parent
                    or Path(reg['inputs'][name]['path']).name!=name+'.npy'
                    for name in ('r1','r1_error','r2','r2_error')) or
                (refined and any(candidate.get('output_sha256',{}).get(name)!=reg['inputs'][name]['sha256']
                    for name in ('r1','r1_error','r2','r2_error')))):
            raise ValueError('mixed residual arrays not bound to refined H0 candidate')
        witness_path=Path(reg['coercivity_witness']['path'])
        if (_sha(witness_path)!=reg['coercivity_witness']['sha256'] or
                witness_path.stat().st_size!=reg['coercivity_witness']['bytes']):
            raise ValueError('changed coercivity witness receipt')
        witness=json.loads(witness_path.read_text())
        if (witness.get('schema')!='coercivity_witness_complete/1' or
                witness.get('status')!='complete' or
                witness.get('stiffness',{}).get('identity','').find('Rounded stored diagonals are not used')<0 or
                witness.get('coefficient_sha256',{}).get('S')!=reg['inputs']['S']['sha256'] or
                witness.get('coefficient_sha256',{}).get('M')!=reg['inputs']['M']['sha256'] or
                any(witness.get('arrays',{}).get(name,{}).get('sha256')!=reg['inputs'][name]['sha256']
                    for name in ('d_lower','mass_row_sum_upper'))):
            raise ValueError('coercivity witness does not bind physical stiffness and M/S')
        inputs={}
        for name,binding in reg['inputs'].items():
            p=Path(binding['path']);st=p.stat()
            if st.st_size!=binding['bytes'] or _sha(p)!=binding['sha256']:
                raise ValueError(f'changed input: {name}')
            inputs[name]=p
            guard()
        M=sp.load_npz(inputs['M']).tocsr()
        S=sp.load_npz(inputs['S']).tocsr()
        arrays={k:np.load(p,mmap_mode='r') for k,p in inputs.items() if k not in ('M','S')}
        n=reg['n']
        for k,a in arrays.items():
            if a.shape == (n,1) and k=='b':
                arrays[k]=a[:,0]
            elif a.shape!=(n,):
                raise ValueError(f'wrong vector shape: {k}')
        guard()
        lib=compile_evaluator(out/'interval_binary')
        result=diagnose_original_from_mixed(M,S,arrays['r1'],arrays['r1_error'],
            arrays['r2'],arrays['r2_error'],arrays['b'],arrays['d_lower'],
            arrays['mass_row_sum_upper'],kappa=reg['kappa'],lam=reg['lambda'],
            interval_library=lib,mass_rtol=reg['mass_rtol'],
            mass_maxiter=reg['mass_maxiter'],threads=reg['threads'],resource_guard=guard,
            stiffness_definition=reg['stiffness_definition'])
        guard()
        receipt.update(status='complete',result=result)
    except Exception as exc:
        receipt.update(error_type=type(exc).__name__,error=str(exc))
        raise
    finally:
        receipt.update(elapsed_seconds=time.monotonic()-start,peak_rss_bytes=peak_rss,
                       host_available_bytes_at_end=_available_bytes())
        tmp=out/'receipt.json.tmp'
        tmp.write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
        tmp.replace(out/'receipt.json')
    return receipt


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--registration',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(run_registered(args.registration)['result'],sort_keys=True))
