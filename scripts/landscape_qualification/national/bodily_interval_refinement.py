"""Two fixed high-precision residual corrections using the retained inverse.

The original sheared K and factor are unchanged. Each outer correction uses
the same two-pass mixed inverse. The lower correction load is -s2, never +s2.
This module supplies a numerical method, not an accuracy admission.
"""
from __future__ import annotations
import ctypes as ct
import hashlib
import json
from pathlib import Path
import subprocess
import time
import numpy as np

if __package__:
    from .bodily_interval_residual import compile_evaluator, sheared_residual_intervals
else:
    from bodily_interval_residual import compile_evaluator, sheared_residual_intervals


TRANSPOSE_SOURCE = r'''
#include <cmath>
#include <cstdint>
#include <vector>
extern "C" int upper_residual(int n, const int32_t* roots,
 const double* rhs, const double* r1, const double* r2,
 double gk2, double* out) {
 std::vector<long double> sums(n, 0.L);
 for(int i=0;i<n;++i) {
  long double s=(long double)r1[i]-(long double)gk2*r2[i];
  sums[roots[i]]+=s;
  if(roots[i]!=i) out[i]=(double)((long double)rhs[i]+s);
 }
 for(int i=0;i<n;++i) if(roots[i]==i)
  out[i]=(double)((long double)rhs[i]+sums[i]);
 for(int i=0;i<n;++i) if(!std::isfinite(out[i])) return 1;
 return 0;
}
'''


def compile_transpose(directory):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    key=hashlib.sha256(TRANSPOSE_SOURCE.encode()).hexdigest()
    source=directory/f'transpose_{key}.cpp';target=source.with_suffix('.so')
    if not target.exists():
        source.write_text(TRANSPOSE_SOURCE)
        subprocess.run(['g++','-std=c++17','-O2','-shared','-fPIC',
                        '-fno-fast-math','-ffp-contract=off',str(source),'-o',str(target)],check=True)
    lib=ct.CDLL(str(target));p=ct.POINTER(ct.c_double)
    lib.upper_residual.argtypes=[ct.c_int,ct.POINTER(ct.c_int32),p,p,p,ct.c_double,p]
    lib.upper_residual.restype=ct.c_int
    return lib


def refine_columns(inverse, upper_rhs, u, w, roots, row_upper, *,
                   directory, threads=8, outer_corrections=2,
                   residual_scratch=None, factor_rhs_scratch=None):
    """In-place fixed refinement of an existing two-pass structured solution.

    upper_rhs is already T' b. Interval evaluation uses zero physical load;
    the working upper load is added after the long-double component reduction.
    No inverse-transpose conversion of an arbitrary working load is required.
    """
    n=inverse.n;k=u.shape[1]
    if (outer_corrections!=2 or u.shape!=(n,k) or not 1<=k<=8
        or any(a.shape!=(n,k) or a.dtype!=np.float64 for a in (upper_rhs,u,w))
        or roots.shape!=(n,) or roots.dtype!=np.int32
        or not roots.flags.c_contiguous or np.any(roots[roots]!=roots)
        or any(np.shares_memory(a,b) for a,b in ((upper_rhs,u),(upper_rhs,w),(u,w)))):
        raise ValueError('fixed, distinct structured native batch required')
    inverse._bound();base=inverse.shear.base
    for lo in range(0,n,1_000_000):
        hi=min(n,lo+1_000_000)
        if not np.array_equal(roots[lo:hi],base.coords.roots[base.coords.labels[lo:hi]]):
            raise ValueError('root map differs from live component coordinates')
    lib=compile_evaluator(Path(directory)/'interval');trans=compile_transpose(Path(directory)/'transpose')
    zero=np.zeros(n,np.float64)
    du=np.empty_like(u);dw=np.empty_like(w);upper=np.empty_like(u);lower=np.empty_like(w)
    residual=(np.empty((2*n,k),np.float64) if residual_scratch is None
              else residual_scratch)
    factor_rhs=(np.empty((2*n,k),np.float64,order='F') if factor_rhs_scratch is None
                else factor_rhs_scratch)
    if (not isinstance(residual,np.ndarray) or residual.shape!=(2*n,k)
        or residual.dtype!=np.float64 or not residual.flags.writeable
        or not isinstance(factor_rhs,np.ndarray) or factor_rhs.ndim!=2
        or factor_rhs.shape[0]!=2*n or not k<=factor_rhs.shape[1]<=inverse.max_columns
        or factor_rhs.dtype!=np.float64 or not factor_rhs.flags.writeable
        or not factor_rhs.flags.f_contiguous):
        raise ValueError('distinct correctly shaped writable residual/factor scratch required')
    buffers=(upper_rhs,u,w,residual,factor_rhs)
    if any(np.shares_memory(a,b) for i,a in enumerate(buffers) for b in buffers[i+1:]):
        raise ValueError('refinement input/output/scratch must not alias')
    history=[];p=ct.POINTER(ct.c_double)
    for step in range(outer_corrections):
        peak=0.
        for j in range(k):
            intervals=sheared_residual_intervals(lib,base.M,base.S,base.R,roots,
                np.ascontiguousarray(u[:,j]),np.ascontiguousarray(w[:,j]),zero,row_upper,
                kappa=base.kappa,lam=base.lam,threads=threads,
                coefficient_witness=dict(stored_M_S_R_finite='bound',
                    mass_nonnegative_symmetric='bound',mass_row_upper='bound',stiffness_psd='bound'))
            rhs=np.ascontiguousarray(upper_rhs[:,j]);out=np.empty(n,np.float64)
            rc=trans.upper_residual(n,roots.ctypes.data_as(ct.POINTER(ct.c_int32)),
                rhs.ctypes.data_as(p),intervals['r1'].ctypes.data_as(p),
                intervals['r2'].ctypes.data_as(p),base.g*base.kappa**2,out.ctypes.data_as(p))
            if rc:raise FloatingPointError('nonfinite working residual')
            upper[:,j]=out
            lower[:,j]=-intervals['r2']
            peak=max(peak,float(np.max(np.abs(out))),float(np.max(np.abs(lower[:,j]))))
        solve=inverse.solve_working(upper,du,dw,residual,factor_rhs,
                                    passes=2,lower_rhs=lower)
        u+=du;w+=dw
        history.append(dict(outer=step+1,working_residual_max=peak,inner_solve=solve))
    return dict(schema='bodily_interval_refinement/1',outer_corrections=2,
                fixed_inner_passes=2,additional_factor_calls=4,
                caller_residual_scratch=residual_scratch is not None,
                caller_factor_rhs_scratch=factor_rhs_scratch is not None,
                lower_correction_sign='minus_s2',history=history,accuracy_admitted=False)


def _sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for x in iter(lambda:f.read(8<<20),b''):h.update(x)
    return h.hexdigest()


def _scalar_file(path,n):
    a=np.load(path,allow_pickle=False)
    if a.dtype!=np.float64 or a.shape not in ((n,),(n,1)):
        raise ValueError('bound scalar file must be float64 (n,) or (n,1)')
    return np.ascontiguousarray(a.reshape(n))


def run_resident(*,base,shear,factor,inverse,registration,output):
    reg=registration;start=time.monotonic()
    if (reg['action']!='refine_existing_H0_fixed_two_outer' or
        inverse.factor is not factor or inverse.shear is not shear or
        reg['kappa']!=base.kappa or reg['lambda']!=base.lam or
        int(factor.iparm[9])!=13 or reg['outer_corrections']!=2):
        raise ValueError('registered fixed correction differs')
    numeric_key='numeric_factor' if 'numeric_factor' in reg else 'numeric_refactor'
    for key in ('input_H0_receipt',numeric_key,'h0_rhs','mass_row_upper','input_u','input_w','roots'):
        spec=reg[key]
        if _sha(spec['path'])!=spec['sha256']:raise ValueError('changed '+key)
    receipt=json.loads(Path(reg['input_H0_receipt']['path']).read_text())
    numeric=json.loads(Path(reg[numeric_key]['path']).read_text())
    if numeric_key=='numeric_factor':
        if (numeric.get('schema')!='bodily_sheared_numeric_factor/1' or
            numeric['registration_sha256']!=reg['parent_registration_sha256'] or
            receipt.get('numeric_factor_sha256')!=reg[numeric_key]['sha256'] or
            receipt['registration_sha256']!=reg['parent_registration_sha256'] or
            (numeric['n'],numeric['kappa'],numeric['lambda'])!=(base.n,base.kappa,base.lam) or
            factor.phase_info[22]!=numeric['phase22'] or
            any(int(factor.iparm[int(i)])!=v for i,v in numeric['iparm'].items())):
            raise ValueError('direct numeric factor receipt differs')
    elif (receipt['refactor']!=numeric['refactor'] or
          factor.phase_info[22]!=numeric['refactor']['new_phase22']):
        raise ValueError('live refactored numeric factor differs')
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    u=_scalar_file(reg['input_u']['path'],base.n)[:,None]
    w=_scalar_file(reg['input_w']['path'],base.n)[:,None]
    b=_scalar_file(reg['h0_rhs']['path'],base.n);roots=np.load(reg['roots']['path'])
    rows=_scalar_file(reg['mass_row_upper']['path'],base.n);work=base.coords.transpose(b)[:,None]
    correction=refine_columns(inverse,work,u,w,roots,rows,directory=out/'native',threads=reg['threads'])
    lib=compile_evaluator(out/'native/interval')
    iv=sheared_residual_intervals(lib,base.M,base.S,base.R,roots,u[:,0],w[:,0],b,rows,
        kappa=base.kappa,lam=base.lam,threads=reg['threads'],coefficient_witness=dict(
            stored_M_S_R_finite='bound',mass_nonnegative_symmetric='bound',mass_row_upper='bound',stiffness_psd='bound'))
    hashes={}
    for key,a in dict(h0_u=u[:,0],h0_w=w[:,0],root_of_node=roots,
                     **{k:iv[k] for k in ('r1','r1_error','r2','r2_error')}).items():
        p=out/(key+'.npy');np.save(p,a,allow_pickle=False);hashes[key]=_sha(p)
    result=dict(schema='bodily_interval_refined_H0/1',status='pending_independent_accuracy',
        n=base.n,kappa=base.kappa,lambda_H=base.lam,correction=correction,
        original_factor_registration_sha256=reg['parent_registration_sha256'],
        input_H0_receipt_sha256=reg['input_H0_receipt']['sha256'],
        output_sha256=hashes,
        approximate_H_energy_squared_lower=iv['approximate_H_energy_squared_lower'],
        elapsed_seconds=time.monotonic()-start,selection_outcomes_read=False)
    result[numeric_key+'_sha256']=reg[numeric_key]['sha256']
    (out/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
