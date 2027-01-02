"""Stable residual intervals for the stored binary64 national mixed model.

The C++ evaluator encloses elementary operations in outward long-double
intervals. It never changes coefficients, solves a model, or admits accuracy.
The returned H-energy lower bound uses M <= diag(M*1) and thus needs the
caller's independently proved nonnegative/symmetric mass and row-sum witness.
"""
from __future__ import annotations
import ctypes as ct
import hashlib
from pathlib import Path
import subprocess
import numpy as np
import scipy.sparse as sp

SOURCE = Path(__file__).with_suffix('.cpp')
FLAGS = ['-std=c++17','-O2','-shared','-fPIC','-fopenmp',
         '-fno-fast-math','-ffp-contract=off','-frounding-math']
P32=ct.POINTER(ct.c_int32)
PD=ct.POINTER(ct.c_double)

def compile_evaluator(directory: Path):
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
    digest=hashlib.sha256(SOURCE.read_bytes()+repr(FLAGS).encode()).hexdigest()
    target=directory/f'interval_residual_{digest}.so'
    if not target.exists():
        temp=target.with_suffix('.tmp.so')
        subprocess.run(['g++',*FLAGS,str(SOURCE),'-o',str(temp)],check=True)
        temp.replace(target)
    lib=ct.CDLL(str(target)); lib.interval_mantissa.restype=ct.c_int
    if lib.interval_mantissa()<64:
        raise RuntimeError('requires >=64-bit long-double mantissa')
    csr=[P32,P32,PD]
    lib.residual_interval.argtypes=[ct.c_int,*csr,*csr,*csr,P32,PD,PD,PD,PD,
                                   ct.c_double,ct.c_double,PD,PD,ct.c_int]
    lib.residual_interval.restype=ct.c_int
    lib.bz_interval.argtypes=[ct.c_int,*csr,*csr,PD,ct.c_double,PD,ct.c_int]
    lib.bz_interval.restype=ct.c_int
    return lib

def _csr(a,n):
    if not sp.isspmatrix_csr(a) or a.shape!=(n,n) or a.dtype!=np.float64:
        raise ValueError('canonical float64 CSR required')
    if a.indptr.dtype!=np.int32 or a.indices.dtype!=np.int32 or not a.has_canonical_format:
        raise ValueError('canonical int32 CSR indices required')
    return [a.indptr.ctypes.data_as(P32),a.indices.ctypes.data_as(P32),a.data.ctypes.data_as(PD)]

def _v(a,n,positive=False):
    if (not isinstance(a,np.ndarray) or a.shape!=(n,) or a.dtype!=np.float64
        or not a.flags.c_contiguous or not np.isfinite(a).all()
        or (positive and np.any(a<=0))):
        raise ValueError('finite contiguous float64 vector required')
    return a.ctypes.data_as(PD)

def sheared_residual_intervals(lib,M,S,R,root_of_node,u,w,b,row_upper,
                               *,kappa,lam,coefficient_witness,threads=8):
    n=len(u)
    if not all(coefficient_witness.get(k) for k in
               ('stored_M_S_R_finite','mass_nonnegative_symmetric','mass_row_upper','stiffness_psd')):
        raise ValueError('independent coefficient witnesses required')
    if (root_of_node.shape!=(n,) or root_of_node.dtype!=np.int32
        or not root_of_node.flags.c_contiguous or np.any(root_of_node<0)
        or np.any(root_of_node>=n) or not 1<=threads<=64
        or not np.isfinite([kappa,lam]).all() or min(kappa,lam)<=0):
        raise ValueError('invalid roots, threads, or coefficients')
    if np.any(root_of_node[root_of_node]!=root_of_node):
        raise ValueError('roots must be idempotent')
    out=np.empty((4,n),dtype=np.float64); lower=ct.c_double()
    rc=lib.residual_interval(n,*_csr(M,n),*_csr(S,n),*_csr(R,n),
       root_of_node.ctypes.data_as(P32),_v(u,n),_v(w,n),_v(b,n),_v(row_upper,n,True),
       float(kappa),float(lam),out.ctypes.data_as(PD),ct.byref(lower),threads)
    if rc or not np.isfinite(lower.value): raise FloatingPointError('interval residual failed')
    return dict(r1=out[0],r1_error=out[1],r2=out[2],r2_error=out[3],
                approximate_H_energy_squared_lower=lower.value,
                witness='outward long-double elementary-operation intervals; unchanged stored coefficients')

def bz_intervals(lib,M,S,z,*,kappa,threads=8):
    n=len(z)
    if not 1<=threads<=64 or not np.isfinite(kappa) or kappa<=0:
        raise ValueError('invalid kappa or threads')
    out=np.empty((2,n),np.float64)
    rc=lib.bz_interval(n,*_csr(M,n),*_csr(S,n),_v(z,n),float(kappa),
                       out.ctypes.data_as(PD),threads)
    if rc: raise FloatingPointError('interval Bz failed')
    return out[0],out[1]
