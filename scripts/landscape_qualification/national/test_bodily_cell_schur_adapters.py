"""Independent dense coupled-H/Q fixture; no national arrays or capture replay."""
import hashlib
import unittest

import numpy as np
import scipy.sparse as sp

from scripts.landscape_qualification.national.bodily_cell_schur_adapters import (
    CellObservationAdapter,CellCrossAdapter)
from scripts.landscape_qualification.national.bodily_compact_schur import CompactSchur
from scripts.landscape_qualification.national.bodily_mixed_direct import DirectStructuredMixed
from scripts.landscape_qualification.national.bodily_structured_q import StructuredQAction


class DenseCellResident:
    def __init__(self,Rc,B,nodes,n):
        self.Rc=Rc;self.B=B;self.n=len(nodes);self.global_n=n
        self.H=B.shape[1];self.max_h_block=self.H
        self.B_sha256=hashlib.sha256(np.ascontiguousarray(B).tobytes()).hexdigest()
        self.support_sha256=hashlib.sha256(np.ascontiguousarray(nodes).tobytes()).hexdigest()
        self.source_binding={'cache_payload_sha256':'a'*64,
                             'fit_binding_sha256':'b'*64,
                             'cache_complete_sha256':'c'*64,
                             'full_fit_G':1.}

    def action_q(self,q,out):
        for c in range(64):
            out+=self.Rc[c]@q@(self.B[c].T@self.B[c])

    def action_q_to_h_block(self,q,B,out):
        for c in range(64):
            out+=self.Rc[c]@q@B[c].T

    def action_h_block_to_q(self,h,B,out):
        for c in range(64):
            out+=self.Rc[c]@h@B[c]

    def memory_contract(self,width): return {'fixture':True,'width':width}


class DenseMetric:
    def __init__(self,mixed,S):
        self.M=mixed.M;self.S=mixed.S;self.n=mixed.n
        self.kappa=mixed.kappa;self._S=S
        self.last_mass_solve=None
    def stiffness(self,v): return self._S@v
    def solve_mass(self,v,**_):
        self.last_mass_solve={'relative_residual':0.}
        return v.copy()  # M=I in this fixture.


def fixture():
    n=5;nodes=np.array([0,1,3],np.int64)
    # Two disconnected graph components; nodes 2 and 4 have no direct fit.
    S=sp.csc_matrix(np.array([[1,-1,0,0,0],[-1,2,-1,0,0],
         [0,-1,1,0,0],[0,0,0,1,-1],[0,0,0,-1,1.]],float))
    M=sp.eye(n,format='csc')
    Rc=np.zeros((64,3,3),np.float64)
    Rc[0]=np.array([[1.2,-.1,0],[-.1,.8,0],[0,0,.4]])
    Rc[1]=np.array([[.5,.07,0],[.07,.7,0],[0,0,.6]])
    R=np.zeros((n,n),float)
    R[np.ix_(nodes,nodes)]=Rc.sum(axis=0)
    B=np.zeros((64,2,64),np.float64)
    B[0,0,0]=1.;B[0,0,1]=.2;B[0,1,1]=.6
    B[1,0,0]=-.4;B[1,0,1]=1.3;B[1,1,0]=.8;B[1,1,2]=-.3
    mixed=DirectStructuredMixed(M,S,sp.csc_matrix(R),lambda v:S@v,
        kappa=.4,lam=1.7,factorize_now=False)
    metric=DenseMetric(mixed,S)
    resident=DenseCellResident(Rc,B,nodes,n)
    obs=CellObservationAdapter(resident,B,1.,nodes,np.empty((3,64)),np.empty((3,64)),
        fit_binding_sha256='b'*64,cache_complete_sha256='c'*64)
    # The factory may be called by StructuredQAction, but it never opens or
    # yields capture data. CellObservationAdapter never consumes its result.
    action=StructuredQAction(obs,lambda:None,metric,mixed,np.empty((n,64)),
        lambda_q=.8,tile_rows=2)
    cross=CellCrossAdapter(action,np.empty((3,64)),max_h_block=2,tile_rows=2)
    T=np.zeros((n,n))
    for i in range(n):
        root=mixed.coords.roots[mixed.coords.labels[i]]
        T[i,root]=1.
        if i!=root:T[i,i]=1.
    A2=.4**4*np.eye(n)+2*.4**2*S.toarray()+S.toarray()@S.toarray()
    AH=R+1.7*A2
    OQ=np.zeros((n*64,n*64))
    for c in range(64):
        full=np.zeros((n,n));full[np.ix_(nodes,nodes)]=Rc[c]
        OQ+=np.kron(full,B[c].T@B[c])
    AQphysical=OQ+.8*np.kron(A2,np.eye(64))
    TQ=np.kron(T,np.eye(64))
    AQ=TQ.T@AQphysical@TQ
    J=np.zeros((n*2,n*64))
    for c in range(64):
        full=np.zeros((n,n));full[np.ix_(nodes,nodes)]=Rc[c]
        J+=np.kron(full,B[c])
    Jwork=J@TQ
    HH=np.kron(AH,np.eye(2))
    full_hessian=np.block([[HH,Jwork],[Jwork.T,AQ]])
    return action,cross,obs,nodes,AH,AQ,Jwork,full_hessian


class CellSchurAdaptersTest(unittest.TestCase):
    def test_complete_hessian_with_unseen_nodes_changed_cells_and_schur(self):
        action,cross,obs,nodes,AH,AQ,J,complete=fixture()
        self.assertEqual(complete.shape,(5*2+5*64,)*2)
        rng=np.random.default_rng(1802)
        q=rng.normal(size=(5,64));h=rng.normal(size=(5,2))
        out=np.empty_like(q);action.action(q,out)
        np.testing.assert_allclose(out.ravel(),AQ@q.ravel(),rtol=2e-12,atol=2e-12)
        self.assertEqual(obs.last_action_diagnostics['capture_chunks_consumed'],0)
        physical=np.empty_like(q);action._reconstruct(q)
        physical[:]=action.physical
        compact_h=np.empty((3,2));cross.j_compact(q,0,2,compact_h)
        np.testing.assert_allclose(compact_h,(J@q.ravel()).reshape(5,2)[nodes],rtol=1e-12,atol=1e-12)
        jt=np.zeros_like(q);cross.jt_compact(h[nodes],0,2,jt)
        np.testing.assert_allclose(jt.ravel(),J.T@h.ravel(),rtol=1e-12,atol=1e-12)
        self.assertAlmostEqual(np.vdot(compact_h,h[nodes]),np.vdot(q,jt),places=11)
        def inverse(b,out):
            embedded=np.zeros((5,b.shape[1]));embedded[nodes]=b
            out[:]=np.linalg.solve(AH,embedded)[nodes]
        schur=CompactSchur(2,2,3,action.action,cross.j_compact,cross.jt_compact,
                            inverse,lambda lo,hi,out:out.fill(0.))
        observed=np.zeros_like(q);work=np.zeros_like(q)
        schur.action(q,observed,work,np.empty((3,2)),np.empty((3,2)))
        dense_schur=AQ-J.T@np.linalg.solve(complete[:10,:10],J)
        np.testing.assert_allclose(observed.ravel(),dense_schur@q.ravel(),rtol=2e-11,atol=2e-11)
        # A false all-zero observed support would incorrectly erase this term.
        self.assertGreater(np.linalg.norm(J@q.ravel()),1e-3)

    def test_cache_binding_and_no_capture_stream(self):
        action,cross,obs,nodes,*_=fixture()
        obs.B[0,0,0]+=1
        with self.assertRaisesRegex(ValueError,'frozen B'):
            CellObservationAdapter(cross.resident,obs.B,1.,nodes,np.empty((3,64)),
                np.empty((3,64)),fit_binding_sha256='b'*64,cache_complete_sha256='c'*64)
        with self.assertRaisesRegex(ValueError,'alias'):
            obs.action_q(action.physical,None,out=action.physical)


if __name__=='__main__':unittest.main()
