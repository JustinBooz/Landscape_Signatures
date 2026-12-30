"""Known-answer arithmetic checks for the changed Step 9 adequacy path."""
import unittest

import numpy as np
from scipy.sparse.linalg import LinearOperator

from scripts.landscape_qualification.national.step9_contribution_adequacy import (
    BlockKernel, control_rows, error_from_coeff, k2_rows, psd_inverse, solve_cg,
)


class AdequacyTests(unittest.TestCase):
    def test_streamed_kernel_and_oracle_projection(self):
        # Three explicit target features in R2, expressed as a Gram kernel.
        x=np.array([[1.,0.],[0.,1.],[1.,1.]])
        features=(x,np.zeros_like(x))
        kernel=BlockKernel(features,k2_rows,block=1)
        full=np.abs(x@x.T)**2
        np.testing.assert_allclose(kernel.matvec(np.array([2.,-1.,3.])),full@np.array([2.,-1.,3.]))
        y=np.array([[1.,2.]])
        cross=k2_rows((x[:2],np.zeros_like(x[:2])),(y,np.zeros_like(y)))[:,0]
        inv,_,_=psd_inverse(full[:2,:2])
        coeff=inv@cross
        floor=k2_rows((y,np.zeros_like(y)),(y,np.zeros_like(y)))[0,0]-cross@coeff
        # In this target RKHS the third feature is outside the two basis monomials.
        self.assertAlmostEqual(floor,8)
        self.assertLess(floor,error_from_coeff(25.,cross,np.zeros(2),BlockKernel((x[:2],np.zeros_like(x[:2])),k2_rows)))

    def test_centered_intercept_and_polynomial_reconstruction(self):
        z=np.array([[-2.],[-1.],[0.],[1.],[2.]])
        scale=float(np.mean(z*z))
        k=control_rows(z,z,scale)
        n=len(z);ones=np.ones(n)/n
        colmean=k@ones;grand=float(ones@colmean)
        kc=k-colmean[:,None]-colmean[None,:]+grand
        # Constant output: centered kernel ridge must preserve it for any penalty.
        const=np.full(n,7.)
        rhs=kc@np.ones(n)*0
        op=LinearOperator((n,n),matvec=lambda v:kc@v+n*.3*v,dtype=float)
        alpha,_=solve_cg(op,rhs,'constant-intercept')
        beta=ones+alpha-ones*np.sum(alpha)
        self.assertAlmostEqual(beta@const,7.)
        # Degree-two target lies in the input polynomial RKHS; with zero penalty,
        # full-rank three training points reconstruct its held-out value exactly.
        train=np.array([0,2,4]);test=np.array([1])
        xt=z[train];q=control_rows(xt,xt,scale)
        qtest=control_rows(z[test],xt,scale)
        ytrain=(xt[:,0]**2+2*xt[:,0]+3)
        prediction=float((qtest@np.linalg.solve(q,ytrain))[0])
        self.assertAlmostEqual(prediction,float((z[test,0]**2+2*z[test,0]+3)[0]),places=11)


if __name__=='__main__':unittest.main()
