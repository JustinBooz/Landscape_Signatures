"""Tiny original-capture versus resident H8 coupling gate fixture."""
import hashlib
import os
import unittest
from dataclasses import replace

import numpy as np
import scipy.sparse as sp

from scripts.landscape_qualification.national.bodily_cell_schur_adapters import (
    CellObservationAdapter,CellCrossAdapter)
from scripts.landscape_qualification.national.bodily_metric_operator import Alpha2Action
from scripts.landscape_qualification.national.bodily_mixed_direct import DirectStructuredMixed
from scripts.landscape_qualification.national.bodily_pardiso64 import Pardiso64
from scripts.landscape_qualification.national.bodily_q_action import AttachmentChunk,QObservationOperator
from scripts.landscape_qualification.national.bodily_scalar_factor_adapter import (
    ScalarFactorAdapter,PARDISO_BACKEND,COORDINATE_RULE)
from scripts.landscape_qualification.national.bodily_schur_integration_gate import (
    LiveH8SchurGate,seeded_probe_rows)
from scripts.landscape_qualification.national.bodily_structured_q import StructuredQAction


class TinyResident:
    def __init__(self,Rc,B,nodes,n):
        self.Rc=Rc;self.n=len(nodes);self.global_n=n;self.H=B.shape[1]
        self.max_h_block=8
        self.B_sha256=hashlib.sha256(np.ascontiguousarray(B).tobytes()).hexdigest()
        self.support_sha256=hashlib.sha256(np.ascontiguousarray(nodes).tobytes()).hexdigest()
        self.source_binding={'cache_payload_sha256':'a'*64,
            'fit_binding_sha256':'b'*64,'cache_complete_sha256':'c'*64,'full_fit_G':1.}
    def action_q(self,q,out):
        for c in range(64):out+=self.Rc[c]@q@(self.B[c].T@self.B[c])
    def action_q_to_h_block(self,q,B,out):
        for c in range(64):out+=self.Rc[c]@q@B[c].T
    def action_h_block_to_q(self,h,B,out):
        for c in range(64):out+=self.Rc[c]@h@B[c]
    def memory_contract(self,width):return {'fixture_width':width}


def build_fixture():
    n=5;nodes=np.array([0,1,3],np.int64)
    S=sp.csc_matrix(np.array([[1,-1,0,0,0],[-1,2,-1,0,0],
        [0,-1,1,0,0],[0,0,0,1,-1],[0,0,0,-1,1]],np.float64))
    M=sp.eye(n,format='csc');kappa=.4;lam=1.7
    cells=np.zeros((3,64),np.float64)
    cells[0,0]=1;cells[1,1]=1;cells[2,0]=.25;cells[2,1]=.75
    g=np.array([.3,.4,.3],np.float64)
    # Same-node candidates encode exact point attachments. The two components
    # include unseen nodes 2 and 4 but remain in every spatial inverse.
    chunk=AttachmentChunk(np.arange(4,dtype=np.int64),nodes.copy(),nodes.copy(),
        np.tile([1.,0.],(3,1)),np.tile([1.,0.,0.],(3,1)),cells,g)
    Rc=np.zeros((64,3,3),np.float64)
    for i in range(3):
        for c in range(64):Rc[c,i,i]+=g[i]*cells[i,c]
    R=np.zeros((n,n),np.float64);R[np.ix_(nodes,nodes)]=Rc.sum(axis=0)
    B=np.zeros((64,8,64),np.float64)
    rng=np.random.default_rng(99)
    B[0,:,:5]=rng.normal(scale=.3,size=(8,5))
    B[1,:,:5]=rng.normal(scale=.3,size=(8,5))
    mixed=DirectStructuredMixed(M,S,sp.csc_matrix(R),lambda v:S@v,
        kappa=kappa,lam=lam,factorize_now=False)
    D=sp.diags(mixed.equilibration,format='csc')
    upper=sp.triu(D@mixed.K@D,format='csr')
    upper.setdiag(upper.diagonal());upper.sort_indices()
    factor=Pardiso64(upper,threads=1)
    factor.analyze();factor.factorize();mixed.factor=factor
    binding=dict(n=n,kappa=kappa,**{'lambda':lam},M_sha256='1'*64,
        S_sha256='2'*64,R_sha256='3'*64,
        factor_backend=PARDISO_BACKEND,coordinate_rule=COORDINATE_RULE)
    scalar=ScalarFactorAdapter(mixed,binding,max_columns=8,tile_rows=2)
    resident=TinyResident(Rc,B,nodes,n)
    obs=CellObservationAdapter(resident,B,1.,nodes,np.empty((3,64)),np.empty((3,64)),
        fit_binding_sha256='b'*64,cache_complete_sha256='c'*64)
    metric=Alpha2Action(mixed.M,mixed.S,kappa)
    qa=StructuredQAction(obs,lambda:None,metric,mixed,np.empty((n,64)),
        lambda_q=2.,mass_rtol=1e-13,tile_rows=2)
    cross=CellCrossAdapter(qa,np.empty((3,64)),max_h_block=8,tile_rows=2)
    original=QObservationOperator(B,n,1.,backend='cpu',capture_tile=2,candidate_tile=2)
    counter={'calls':0}
    def chunks():
        counter['calls']+=1
        return iter((chunk,))
    T=np.zeros((n,n))
    for i in range(n):
        root=mixed.coords.roots[mixed.coords.labels[i]]
        T[i,root]=1.
        if i!=root:T[i,i]=1.
    A2=kappa**4*np.eye(n)+2*kappa**2*S.toarray()+S.toarray()@S.toarray()
    AH=R+lam*A2
    def original_h(u,out):
        physical=T@u
        out[:]=AH@physical
    OQ=np.zeros((n*64,n*64));J=np.zeros((n*8,n*64))
    for c in range(64):
        full=np.zeros((n,n));full[np.ix_(nodes,nodes)]=Rc[c]
        OQ+=np.kron(full,B[c].T@B[c])
        J+=np.kron(full,B[c])
    TQ=np.kron(T,np.eye(64))
    AQ=TQ.T@(OQ+2*np.kron(A2,np.eye(64)))@TQ
    Jwork=J@TQ
    HH=np.kron(AH,np.eye(8))
    C=Jwork.T@np.linalg.solve(HH,Jwork)
    def aq_action(q,out):out[:]=(AQ@q.ravel()).reshape(n,64)
    gate=LiveH8SchurGate(cross,scalar,original,chunks,original_h,
                        fit_binding_sha256='b'*64,tile_rows=2)
    return gate,factor,counter,C,aq_action


@unittest.skipUnless(os.environ.get('MKL_NUM_THREADS')=='1','MKL_NUM_THREADS=1 required')
class LiveH8GateTest(unittest.TestCase):
    def test_original_fullgraph_coupling_dense_oracle_and_curvature(self):
        gate,factor,counter,C,aq=build_fixture()
        try:
            n=gate.n;o=gate.o
            q=np.empty((n,64));cached=np.empty_like(q);ref=np.empty_like(q)
            hr=np.empty((n,8));hu=np.empty_like(hr);he=np.empty_like(hr)
            cr=np.empty((o,8));cs=np.empty_like(cr)
            report=gate.run(q,cached,ref,hr,hu,he,cr,cs,
                            seeds=(113,271),full_aq_action=aq)
            self.assertEqual(report['status'],'passed_h8_coupling_gate')
            self.assertEqual(counter['calls'],4)
            self.assertEqual(report['original_capture_actions'],4)
            self.assertEqual(report['scalar_h8_solves'],4)
            self.assertEqual(factor.state,'factorized')
            self.assertEqual(gate.memory_contract()['full_q_arrays_caller_owned'],3)
            for rec in report['probe_records']:
                self.assertLess(rec['array_parity']['relative_l2'],1e-8)
                self.assertLess(rec['cached_h_original_residual'],1e-8)
                self.assertLess(rec['reference_h_original_residual'],1e-8)
            self.assertTrue(all(v['schur_energy']>0 for v in report['full_schur_curvature']))
            q2=seeded_probe_rows(0,n,64,271)
            np.testing.assert_allclose(cached.ravel(),C@q2.ravel(),rtol=1e-8,atol=1e-10)
        finally:factor.free()

    def test_fresh_original_h_residual_rejects_wrong_operator(self):
        gate,factor,_,_,_=build_fixture()
        try:
            gate.original_h_action=lambda u,out:out.fill(0.)
            n=gate.n;o=gate.o
            with self.assertRaisesRegex(RuntimeError,'fresh original H residual'):
                gate.run(np.empty((n,64)),np.empty((n,64)),np.empty((n,64)),
                    np.empty((n,8)),np.empty((n,8)),np.empty((n,8)),
                    np.empty((o,8)),np.empty((o,8)),seeds=(113,271))
        finally:factor.free()

    def test_changed_capture_cells_fail_array_parity(self):
        gate,factor,_,_,_=build_fixture()
        try:
            original_chunks=gate.chunks
            def changed_chunks():
                for chunk in original_chunks():
                    cells=chunk.cells.copy()
                    cells[:,0],cells[:,1]=chunk.cells[:,1],chunk.cells[:,0]
                    yield replace(chunk,cells=cells)
            gate.chunks=changed_chunks
            n=gate.n;o=gate.o
            with self.assertRaisesRegex(RuntimeError,'coupling arrays differ'):
                gate.run(np.empty((n,64)),np.empty((n,64)),np.empty((n,64)),
                    np.empty((n,8)),np.empty((n,8)),np.empty((n,8)),
                    np.empty((o,8)),np.empty((o,8)),seeds=(113,271))
        finally:factor.free()


if __name__=='__main__':unittest.main()
