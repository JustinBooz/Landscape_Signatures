"""Dense independent oracles for full Q64 and H/Q attachment actions."""
import unittest

import numpy as np

from scripts.landscape_qualification.national.bodily_q_action import AttachmentChunk, QObservationOperator


def interval_moments(lo, hi):
    # Independent three-point Gaussian quadrature; exact for all P1 products.
    x, w = np.polynomial.legendre.leggauss(3)
    t = (lo+hi)/2 + (hi-lo)*x/2
    phi = np.column_stack((1-t,t))
    first = np.einsum('k,ki->i',w/2,phi)
    second = np.einsum('k,ki,kj->ij',w/2,phi,phi)
    return first, second


def fixture():
    rng=np.random.default_rng(2481)
    B=rng.normal(size=(64,5,64))/8
    cells=rng.uniform(size=(4,64));cells/=cells.sum(axis=1,keepdims=True)
    g=np.array([2.,1.5,3.,0.])
    ptr=np.array([0,2,3,4,4],np.int64)
    u=np.array([0,0,1,2],np.int64)
    v=np.array([1,1,2,2],np.int64)  # duplicated endpoint pair and self-loop
    intervals=[(0.,1.,.6),(.2,.8,.4),(.1,.9,1.),(.3,.7,1.)]
    first=[];second=[]
    for lo,hi,p in intervals:
        f,s=interval_moments(lo,hi)
        first.append(p*f)
        second.append(p*np.array([s[0,0],s[0,1],s[1,1]]))
    chunk=AttachmentChunk(ptr,u,v,np.array(first),np.array(second),cells,g)
    q=rng.normal(size=(4,64))
    h=rng.normal(size=(4,5))
    return B,chunk,q,h


def dense_actions(B,chunk,q,h):
    n,H=q.shape[0],B.shape[1]
    rq=np.zeros((n*64,n*64));rhq=np.zeros((n*H,n*64))
    G=float(chunk.g.sum())
    for i in range(len(chunk.g)):
        C=sum(chunk.cells[i,c]*(B[c].T@B[c]) for c in range(64))
        bar=sum(chunk.cells[i,c]*B[c] for c in range(64))
        for j in range(chunk.candidate_ptr[i],chunk.candidate_ptr[i+1]):
            a,b=int(chunk.u[j]),int(chunk.v[j])
            s00,s01,s11=chunk.second[j]
            for x,y,s in ((a,a,s00),(a,b,s01),(b,a,s01),(b,b,s11)):
                rq[x*64:(x+1)*64,y*64:(y+1)*64]+=chunk.g[i]/G*s*C
                rhq[x*H:(x+1)*H,y*64:(y+1)*64]+=chunk.g[i]/G*s*bar
    return (rq@q.reshape(-1)).reshape(n,64),(rhq@q.reshape(-1)).reshape(n,H),(
        rhq.T@h.reshape(-1)).reshape(n,64),rq,rhq


class QActionTest(unittest.TestCase):
    def check_backend(self,backend):
        B,chunk,q,h=fixture()
        qq,qh,hq,rq,rhq=dense_actions(B,chunk,q,h)
        op=QObservationOperator(B,4,float(chunk.g.sum()),backend=backend,
                                capture_tile=2,candidate_tile=1)
        np.testing.assert_allclose(op.action_q(q,[chunk]),qq,rtol=2e-12,atol=2e-12)
        np.testing.assert_allclose(op.action_q_to_h_block(q,B,[chunk]),qh,rtol=2e-12,atol=2e-12)
        out=np.zeros_like(q)
        op.action_h_block_to_q(h[:,:2],B[:,:2,:],[chunk],out=out)
        op.action_h_block_to_q(h[:,2:],B[:,2:,:],[chunk],out=out)
        np.testing.assert_allclose(out,hq,rtol=2e-12,atol=2e-12)
        self.assertAlmostEqual(float(np.sum(h*qh)),float(np.sum(q*hq)),places=10)
        self.assertGreaterEqual(float(q.reshape(-1)@rq@q.reshape(-1)),-1e-10)
        # Mean-attachment substitution discards interval variance.
        s=chunk.second[0];f=chunk.first[0]
        self.assertGreater(abs(s[0]-f[0]**2/.6),1e-3)
        self.assertEqual(op.last_action_diagnostics['unresolved_positive_rows'],0)
        self.assertTrue(op.last_action_diagnostics['full_model_treatment_complete'])

    def test_cpu_full_q64_and_cross(self):
        self.check_backend('cpu')

    def test_cuda_full_q64_and_cross(self):
        try:
            import torch
        except ImportError:
            self.skipTest('torch absent')
        if not torch.cuda.is_available():self.skipTest('CUDA absent')
        self.check_backend('cuda')

    def test_unresolved_is_explicit_network_block_only(self):
        B,chunk,q,_=fixture()
        g=chunk.g.copy();g[-1]=.5
        bad=AttachmentChunk(chunk.candidate_ptr,chunk.u,chunk.v,chunk.first,chunk.second,
                            chunk.cells,g)
        with self.assertRaisesRegex(ValueError,'unresolved connector'):
            QObservationOperator(B,4,float(g.sum())).action_q(q,[bad])
        op=QObservationOperator(B,4,float(g.sum()),allow_unresolved_network_block=True)
        out=op.action_q(q,[bad])
        self.assertEqual(out.shape,(4,64))
        self.assertEqual(op.last_action_diagnostics['unresolved_positive_rows'],1)
        self.assertEqual(op.last_action_diagnostics['unresolved_g_mass'],.5)
        self.assertEqual(op.last_action_diagnostics['known_mass_full_original'],float(g.sum()))
        self.assertFalse(op.last_action_diagnostics['full_model_treatment_complete'])

    def test_explicit_national_output_boundary(self):
        B,chunk,q,_=fixture()
        op=QObservationOperator(B,4,float(chunk.g.sum()),max_auto_output_bytes=0)
        with self.assertRaisesRegex(MemoryError,'explicit host output'):
            op.action_q(q,[chunk])


if __name__=='__main__':unittest.main()
