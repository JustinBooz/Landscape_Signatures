import numpy as np
from bodily_fixed_pcg import fixed_pcg


def test_fresh_residual_controls_acceptance():
    a=np.array([[4.,1.,0.],[1.,3.,.5],[0.,.5,2.]])
    target=np.array([.3,-.9,1.4]);b=a@target
    x,r=fixed_pcg(lambda x:a@x,lambda r:r/np.diag(a),b,lambda x:a@x,maxiter=10,check_every=2)
    assert r['converged'] and np.allclose(x,target,rtol=1e-10,atol=1e-10)
    assert r['minimum_operator_curvature']>0
    _,wrong=fixed_pcg(lambda x:a@x,lambda r:r/np.diag(a),b,lambda x:1.01*(a@x),maxiter=3,check_every=1)
    assert not wrong['converged'] and wrong['fresh_relative_residual']>.009
