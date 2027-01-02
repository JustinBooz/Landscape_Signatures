"""Dense high-precision, symmetry, batch and stable-action checks."""
from __future__ import annotations

import unittest

import mpmath as mp
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from scripts.landscape_qualification.national.bodily_mixed_direct import DirectStructuredMixed
from scripts.landscape_qualification.national.bodily_mixed_shear import ShearedStructuredMixed
from scripts.landscape_qualification.national.bodily_sheared_inverse import FixedShearedInverse


def _fixture(short: bool):
    n=6
    lengths=([1e-4,.25,1.] if short else [1.,.25,1.])
    edges=[(0,1,lengths[0]),(1,2,lengths[1]),(3,4,lengths[2])]
    M=np.zeros((n,n));S=np.zeros((n,n))
    for i,j,length in edges:
        mass=length/6;conductance=1/length
        M[i,i]+=2*mass;M[j,j]+=2*mass
        M[i,j]+=mass;M[j,i]+=mass
        S[i,i]+=conductance;S[j,j]+=conductance
        S[i,j]-=conductance;S[j,i]-=conductance
    M[5,5]=.6
    R=np.diag([.2,0.,.1,.3,0.,0.])
    def stiffness(x):
        out=np.zeros(n,dtype=np.float64)
        for i,j,length in edges:
            term=(x[i]-x[j])/length
            out[i]+=term;out[j]-=term
        return out
    base=DirectStructuredMixed(sp.csc_matrix(M),sp.csc_matrix(S),
                               sp.csc_matrix(R),stiffness,
                               kappa=.02,lam=3.5,factorize_now=False)
    shear=ShearedStructuredMixed(base)
    d=sp.diags(shear.equilibration)
    factor=splu((d@shear.K@d).tocsc(),permc_spec='MMD_AT_PLUS_A',
                diag_pivot_thresh=0.)
    return base,shear,FixedShearedInverse(shear,factor),M,S,R


def _buffers(n,k):
    return (np.empty((n,k)),np.empty((n,k)),np.empty((2*n,k)),
            np.empty((2*n,k),order='F'))


def _reference(shear,rhs):
    with mp.workdps(100):
        dense=shear.K.toarray()
        K=mp.matrix([[mp.mpf(float(v)) for v in row] for row in dense])
        b=mp.matrix([mp.mpf(float(v)) for v in rhs])
        result=mp.lu_solve(K,b)
        return np.array([float(v) for v in result])


class FixedShearedInverseTests(unittest.TestCase):
    def test_stable_action_matches_sheared_K(self):
        for short in (False,True):
            with self.subTest(short=short):
                base,shear,inverse,*_= _fixture(short)
                rng=np.random.default_rng(8)
                u=rng.normal(size=(base.n,2));w=rng.normal(size=(base.n,2))
                action=np.empty((2*base.n,2))
                inverse.action(u,w,action)
                exact=shear.K@np.r_[u,w]
                np.testing.assert_allclose(action,exact,rtol=1e-12,atol=1e-9)

    def test_high_precision_original_model_and_symmetry(self):
        for short in (False,True):
            with self.subTest(short=short):
                base,shear,inverse,M,S,R=_fixture(short)
                physical=np.column_stack((np.linspace(.5,1.1,base.n),
                                          np.linspace(-.3,.7,base.n)))
                working=np.column_stack([base.coords.transpose(physical[:,j])
                                         for j in range(2)])
                u,w,r,fr=_buffers(base.n,2)
                receipt=inverse.solve_working(working,u,w,r,fr,passes=2)
                self.assertEqual(receipt['factor_calls'],2)
                for j in range(2):
                    ref=_reference(shear,np.r_[working[:,j],np.zeros(base.n)])
                    np.testing.assert_allclose(np.r_[u[:,j],w[:,j]],ref,
                                               rtol=2e-9,atol=2e-9)
                physical_x=shear.T@u
                # The H inverse inherited from symmetric sheared K is symmetric.
                lhs=float(physical[:,0]@physical_x[:,1])
                rhs=float(physical[:,1]@physical_x[:,0])
                self.assertLess(abs(lhs-rhs),1e-8*max(1,abs(lhs),abs(rhs)))
                with mp.workdps(100):
                    MM=mp.matrix([[mp.mpf(float(v)) for v in row] for row in M])
                    SS=mp.matrix([[mp.mpf(float(v)) for v in row] for row in S])
                    RR=mp.matrix([[mp.mpf(float(v)) for v in row] for row in R])
                    B=SS+mp.mpf(base.kappa)**2*MM
                    lam=mp.mpf(base.lam);g=mp.sqrt(lam);k=mp.mpf(base.kappa)
                    H=RR+lam*B*mp.inverse(MM)*B
                    for j in range(2):
                        b=mp.matrix([mp.mpf(float(v)) for v in physical[:,j]])
                        xref=mp.lu_solve(H,b)
                        np.testing.assert_allclose(physical_x[:,j],
                            np.array([float(v) for v in xref]),rtol=2e-9,atol=2e-9)
                        # Explicit sign binding: r1=s1+g*kappa²*s2; the K
                        # lower RHS residual itself is -s2 when target is 0.
                        x=mp.matrix([mp.mpf(float(u[base.coords.roots[base.coords.labels[i]],j]))+
                                     (mp.mpf(float(u[i,j])) if i not in base.coords.roots else 0)
                                     for i in range(base.n)])
                        ww=mp.matrix([mp.mpf(float(v)) for v in w[:,j]])
                        t=ww+g*k*k*x
                        r1=b-RR*x-g*B*t
                        s1=b-(RR+lam*(2*k*k*SS+k**4*MM))*x-g*SS*ww
                        s2=g*SS*x-MM*ww
                        self.assertLess(max(abs(v) for v in r1-(s1+g*k*k*s2)),
                                        mp.mpf('1e-90'))

    def test_native_eight_matches_sequential_and_disconnected(self):
        base,shear,inverse,*_=_fixture(True)
        class CountingFactor:
            def __init__(self,wrapped):
                self.wrapped=wrapped;self.shape=wrapped.shape;self.calls=[]
            def solve(self,rhs):
                self.calls.append(rhs.shape)
                return self.wrapped.solve(rhs)
        counted=CountingFactor(inverse.factor)
        inverse=FixedShearedInverse(shear,counted)
        k=8
        physical=np.random.default_rng(13).normal(size=(base.n,k))
        working=np.column_stack([base.coords.transpose(physical[:,j])
                                 for j in range(k)])
        u,w,r,fr=_buffers(base.n,k)
        transformed=np.empty_like(working)
        inverse.solve_physical(physical,transformed,u,w,r,fr,passes=2)
        self.assertEqual(counted.calls,[(2*base.n,8)]*2)
        np.testing.assert_allclose(transformed,working,rtol=0,atol=0)
        self.assertEqual(base.coords.count,3)
        for j in range(k):
            us,ws,rs,fs=_buffers(base.n,1)
            inverse.solve_working(working[:,j:j+1],us,ws,rs,fs,passes=2)
            np.testing.assert_allclose(u[:,j],us[:,0],rtol=1e-11,atol=1e-11)
            np.testing.assert_allclose(w[:,j],ws[:,0],rtol=1e-11,atol=1e-11)

    def test_fail_closed_alias_and_variable_pass_count(self):
        base,_,inverse,*_=_fixture(False)
        rhs=np.ones((base.n,1))
        u,w,r,fr=_buffers(base.n,1)
        with self.assertRaisesRegex(ValueError,'1..4'):
            inverse.solve_working(rhs,u,w,r,fr,passes=0)
        with self.assertRaisesRegex(ValueError,'distinct'):
            inverse.solve_working(rhs,r[:base.n],w,r,fr,passes=2)


if __name__=='__main__':
    unittest.main()
