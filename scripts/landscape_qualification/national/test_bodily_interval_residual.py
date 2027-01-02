"""Independent exact-coefficient reference for interval residual enclosures."""
import math
import mpmath as mp
import numpy as np
import scipy.sparse as sp
from bodily_interval_residual import compile_evaluator,sheared_residual_intervals,bz_intervals
from bodily_metric_operator import assemble_p1
WITNESS={k:'exact tiny P1 matrices plus outward row sum' for k in
         ('stored_M_S_R_finite','mass_nonnegative_symmetric','mass_row_upper','stiffness_psd')}

def test_intervals_enclose_original_mixed_and_energy(tmp_path):
    lib=compile_evaluator(tmp_path)
    with mp.workdps(100):
        for lengths in ([1.,2.,3.],[.0001,.00754,2.]):
            M,S=assemble_p1(np.array([0,1,2]),np.array([1,2,3]),np.array(lengths),4)
            R=sp.diags([1e-7,0,3e-7,0],format='csr')
            roots=np.zeros(4,np.int32)
            # A large constant and tiny deviations stress loss of local detail.
            u=np.array([100.,1e-10,1.001e-10,-1e-9])
            w=np.array([1e-5,-3e-5,1e-4,5e-5]); b=np.array([.3,0,.1,0])
            kappa=.001; lam=110.0333503301481
            row=np.nextafter(np.asarray(M.sum(axis=1)).ravel(),np.inf)
            rec=sheared_residual_intervals(lib,M,S,R,roots,u,w,b,row,kappa=kappa,lam=lam,threads=2,coefficient_witness=WITNESS)
            mat=lambda A:mp.matrix([[mp.mpf(float(t)) for t in r] for r in A.toarray()])
            m,r=mat(M),mat(R); s=mat(S)
            for i in range(4): s[i,i]=-sum(s[i,j] for j in range(4) if j!=i)
            col=lambda a:mp.matrix([mp.mpf(float(t)) for t in a])
            x=mp.matrix([mp.mpf(float(u[0]))+(0 if i==0 else mp.mpf(float(u[i]))) for i in range(4)])
            k=mp.mpf(kappa); l=mp.mpf(lam); g=mp.sqrt(l); B=s+k*k*m
            t=col(w)+g*k*k*x
            true1=col(b)-r*x-g*B*t; true2=g*B*x-m*t
            for key,true in [('r1',true1),('r2',true2)]:
                for i in range(4):
                    assert abs(mp.mpf(float(rec[key][i]))-true[i])<=mp.mpf(float(rec[key+'_error'][i]))
            H=r+l*B*mp.inverse(m)*B
            exact_energy=(x.T*H*x)[0]
            assert mp.mpf(rec['approximate_H_energy_squared_lower'])<=exact_energy
            assert rec['approximate_H_energy_squared_lower']>0
            # Bz interval is evaluated from original coefficients, not a rounded B.
            z=np.array([1e-6,1.0001e-6,4e-6,-1e-5])
            bz,err=bz_intervals(lib,M,S,z,kappa=kappa,threads=2)
            exact=B*col(z)
            for i in range(4): assert abs(mp.mpf(float(bz[i]))-exact[i])<=mp.mpf(float(err[i]))

def test_distinct_component_constants(tmp_path):
    lib=compile_evaluator(tmp_path)
    M,S=assemble_p1(np.array([0,2]),np.array([1,3]),np.array([.01,.00754]),4)
    R=sp.eye(4,format='csr')
    roots=np.array([0,0,2,2],np.int32);u=np.array([1e3,0.,-4e3,0.]);w=np.zeros(4)
    b=u[roots].copy();row=np.nextafter(np.asarray(M.sum(axis=1)).ravel(),np.inf)
    rec=sheared_residual_intervals(lib,M,S,R,roots,u,w,b,row,kappa=.01,lam=2.,threads=1,coefficient_witness=WITNESS)
    assert np.max(abs(rec['r2']))<1e-300
    assert rec['approximate_H_energy_squared_lower']>0
