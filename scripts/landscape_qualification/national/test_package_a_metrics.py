"""Synthetic numerical checks for Package A; no observed score reads."""
import math
import unittest

import numpy as np
from scipy.spatial.distance import cdist

from package_a_metrics import weighted_energy, _classification, pair_key


def independent_reference(x, wx, y, wy):
    def direct(a, b):
        return math.sqrt(sum((float(u)-float(v))**2 for u,v in zip(a,b)))
    cross=sum(float(wx[i]*wy[j])*direct(a,b) for i,a in enumerate(x) for j,b in enumerate(y))
    xx=sum(float(wx[i]*wx[j])*direct(a,b) for i,a in enumerate(x) for j,b in enumerate(x))
    yy=sum(float(wy[i]*wy[j])*direct(a,b) for i,a in enumerate(y) for j,b in enumerate(y))
    return 2*cross-xx-yy


class EnergyChecks(unittest.TestCase):
    def test_exact_self_and_point_masses(self):
        x=np.array([[1.,2.,3.],[-2.,1.,4.]])
        w=np.array([.2,.8])
        self.assertAlmostEqual(weighted_energy(x,w,x,w),0.,places=12)
        a=np.array([[0.,0.]])
        b=np.array([[3.,4.]])
        self.assertAlmostEqual(weighted_energy(a,np.array([1.]),b,np.array([1.])),10.)

    def test_same_mean_and_variance_different_joint_distribution(self):
        # Both laws have mean zero and unit variance in their first coordinate.
        x=np.array([[-1.,0.],[1.,0.]])
        wx=np.array([.5,.5])
        y=np.array([[-math.sqrt(2),0.],[0.,0.],[math.sqrt(2),0.]])
        wy=np.array([.25,.5,.25])
        self.assertTrue(np.allclose(wx@x,wy@y))
        self.assertTrue(np.allclose(wx@(x*x),wy@(y*y)))
        self.assertGreater(weighted_energy(x,wx,y,wy),.05)

    def test_same_marginals_and_covariance_different_joint_dependence(self):
        x=np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]],dtype=float)
        y=-x
        w=np.full(4,.25)
        self.assertTrue(np.allclose(w@x,w@y))
        self.assertTrue(np.allclose(np.einsum("i,ij,ik->jk",w,x,x),
                                    np.einsum("i,ij,ik->jk",w,y,y)))
        for j in range(3):
            self.assertEqual(sorted(x[:,j]),sorted(y[:,j]))
        self.assertGreater(weighted_energy(x,w,y,w),.01)

    def test_rotation_and_direct_reference(self):
        rng=np.random.default_rng(20261231)
        for dim in (2,7,31):
            x=rng.normal(size=(4,dim)); y=rng.normal(size=(5,dim))
            wx=rng.dirichlet(np.ones(4)); wy=rng.dirichlet(np.ones(5))
            got=weighted_energy(x,wx,y,wy)
            self.assertAlmostEqual(got,independent_reference(x,wx,y,wy),places=12)
            q,_=np.linalg.qr(rng.normal(size=(dim,dim)))
            self.assertAlmostEqual(got,weighted_energy(x@q,wx,y@q,wy),places=11)

    def test_weighted_not_uniform_and_diagonal_included(self):
        x=np.array([[0.],[10.]])
        y=np.array([[0.]])
        self.assertAlmostEqual(weighted_energy(x,np.array([.9,.1]),y,np.array([1.])),.2)
        self.assertAlmostEqual(weighted_energy(x,np.array([.5,.5]),y,np.array([1.])),5.)
        repeated=np.array([[0.],[0.],[10.]])
        self.assertAlmostEqual(weighted_energy(repeated,np.array([.45,.45,.1]),y,np.array([1.])),.2)

    def test_gpu1_matches_cpu_at_real_shape_when_available(self):
        try:
            import torch
            available=torch.cuda.is_available() and torch.cuda.device_count()>1
        except ImportError:
            available=False
        if not available:
            self.skipTest("GPU 1 unavailable")
        rng=np.random.default_rng(911)
        x=rng.normal(size=(128,2112)).astype(np.float32).astype(np.float64)
        y=rng.normal(size=(128,2112)).astype(np.float32).astype(np.float64)
        wx=rng.dirichlet(np.ones(128)); wy=rng.dirichlet(np.ones(128))
        cpu=weighted_energy(x,wx,y,wy)
        gpu=weighted_energy(x,wx,y,wy,device="gpu1")
        self.assertAlmostEqual(cpu,gpu,delta=1e-8*max(1.,abs(cpu)))

    def test_cases_include_middle(self):
        q=dict(local_q25=1.,local_q75=3.,context_q25=2.,context_q75=4.)
        self.assertEqual(_classification(1.,4.,q),"lower_local_upper_context")
        self.assertEqual(_classification(2.,3.,q),"middle_local_middle_context")
        self.assertEqual(pair_key(9,3),(3,9))


if __name__ == "__main__": unittest.main()
