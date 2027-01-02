import unittest

import mpmath as mp
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, spsolve

from .bodily_certificate_bsolve import solve_chain_B, _existing_build_amg
from .bodily_stable_chain_preconditioner import StablePhysicalChainB


def graph(lengths, edges, n, kappa=.001):
    M=np.zeros((n,n));S=np.zeros((n,n))
    for length,(u,v) in zip(lengths,edges):
        M[u,u]+=length/3;M[v,v]+=length/3
        M[u,v]+=length/6;M[v,u]+=length/6
        S[u,u]+=1/length;S[v,v]+=1/length
        S[u,v]-=1/length;S[v,u]-=1/length
    return M,S,StablePhysicalChainB(sp.csr_matrix(M),sp.csr_matrix(S),
                                    np.zeros(n),kappa=kappa,lam=110.)


class CertificateBSolveTests(unittest.TestCase):
    def solve_case(self,lengths,edges,n,*,amg=False):
        kappa=.001
        M,S,chain=graph(lengths,edges,n,kappa)
        rhs=np.linspace(.4,1.3,n);rhs[::2]*=-1
        if amg:
            cycle,_=_existing_build_amg(chain.reduced_for_amg,11)
        else:
            A=chain.reduced_for_amg
            cycle=LinearOperator(A.shape,matvec=lambda v:spsolve(A,v),dtype=np.float64)
        z,report=solve_chain_B(chain,rhs,cycle,M.sum(axis=1),kappa=kappa,
            target_rtol=1e-10,reduced_rtol=1e-12,maxiter_per_pass=100,
            max_defect_corrections=2,max_seconds=10,
            max_rss_bytes=8<<30,host_floor_bytes=1)
        self.assertEqual(report['status']=='reached',
                         report['fresh_physical_relative_residual']<=1e-10)
        self.assertLessEqual(len(report['passes']),3)
        B=S+kappa*kappa*M
        mp.mp.dps=90
        Bref=mp.matrix([[mp.mpf(str(float(B[i,j]))) for j in range(n)] for i in range(n)])
        ref=mp.lu_solve(Bref,mp.matrix([mp.mpf(str(float(v))) for v in rhs]))
        relative=float(mp.sqrt(sum((mp.mpf(str(float(z[i])))-ref[i])**2 for i in range(n)) /
                               sum(ref[i]**2 for i in range(n))))
        self.assertLess(relative,1e-5)
        if report['status']=='reached':
            self.assertLess(np.linalg.norm(rhs-B@z)/np.linalg.norm(rhs),1e-9)

    def test_tiny_edge_line_and_disconnected(self):
        self.solve_case([.00754,1.2,.8],[(0,1),(1,2),(2,3)],4)
        self.solve_case([.00754,2.4],[(0,1),(2,3)],4)

    def test_non_m_matrix_long_edge_with_existing_amg(self):
        M,S,chain=graph([3000.],[(0,1)],2)
        self.assertGreater((S+1e-6*M)[0,1],0)
        self.assertEqual(chain.negative_pair_count,1)
        self.solve_case([3000.],[(0,1)],2,amg=True)

    def test_rejects_shifted_or_zero_mass_chain(self):
        M,S,chain=graph([1.],[(0,1)],2)
        A=chain.reduced_for_amg
        cycle=LinearOperator(A.shape,matvec=lambda v:spsolve(A,v),dtype=np.float64)
        with self.assertRaisesRegex(ValueError,'unshifted'):
            solve_chain_B(chain,np.ones(2),cycle,M.sum(axis=1),kappa=.002,
                          host_floor_bytes=1)
        with self.assertRaisesRegex(ValueError,'unshifted'):
            solve_chain_B(chain,np.ones(2),cycle,np.zeros(2),kappa=.001,
                          host_floor_bytes=1)

    def test_bounded_unmet_is_not_certified(self):
        M,_,chain=graph([1.,2.,3.,4.],[(0,1),(1,2),(2,3),(3,4)],5)
        A=chain.reduced_for_amg
        cycle=LinearOperator(A.shape,matvec=lambda v:v,dtype=np.float64)
        z,report=solve_chain_B(chain,np.array([1.,2.,-1.,.5,-.25]),cycle,
            M.sum(axis=1),kappa=.001,maxiter_per_pass=1,
            max_defect_corrections=0,host_floor_bytes=1)
        self.assertEqual(z.shape,(5,))
        self.assertEqual(report['status'],'unmet')
        self.assertGreater(report['fresh_physical_relative_residual'],1e-10)
        self.assertTrue(report['interval_Bz_still_required'])


if __name__=='__main__':
    unittest.main()
