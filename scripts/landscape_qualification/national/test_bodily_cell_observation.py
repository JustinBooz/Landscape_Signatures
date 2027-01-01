"""Tiny capture-moment oracle for the exact cell-separated representation."""
import unittest

import numpy as np
import scipy.sparse as sp

from scripts.landscape_qualification.national.bodily_cell_observation import (
    CellMomentBuilder,CellObservationOperator,pattern_from_endpoint_pairs)
from scripts.landscape_qualification.national.bodily_q_action import QObservationOperator
from scripts.landscape_qualification.national.bodily_q_action import AttachmentChunk
from scripts.landscape_qualification.national.test_bodily_q_action import fixture


class CellObservationTest(unittest.TestCase):
    def setUp(self):
        self.B,self.chunk,self.q,self.h=fixture()
        self.n=len(self.q)
        self.G=float(self.chunk.g.sum())
        self.ptr,self.cols=pattern_from_endpoint_pairs(self.n,self.chunk.u,self.chunk.v)
        self.values=np.zeros((len(self.cols),64),np.float64)
        self.builder=CellMomentBuilder(self.ptr,self.cols,self.values,self.n,self.G,
                                       source_binding={'fixture':'random_multigraph_2481'})
        self.builder.add_chunk(self.chunk)
        self.report=self.builder.finish()
        self.op=CellObservationOperator(self.B,self.ptr,self.cols,self.values,self.n,
                source_binding={'fixture':'random_multigraph_2481'},row_block=2,max_block_nnz=5)
        self.old=QObservationOperator(self.B,self.n,self.G,capture_tile=2,candidate_tile=1)

    def test_three_actions_capture_oracle_and_adjoint(self):
        qout=np.zeros_like(self.q)
        hout=np.zeros_like(self.h)
        qback=np.zeros_like(self.q)
        self.op.action_q(self.q,qout)
        self.op.action_q_to_h_block(self.q,self.B,hout)
        self.op.action_h_block_to_q(self.h,self.B,qback)
        np.testing.assert_allclose(qout,self.old.action_q(self.q,[self.chunk]),rtol=2e-12,atol=2e-12)
        np.testing.assert_allclose(hout,self.old.action_q_to_h_block(self.q,self.B,[self.chunk]),rtol=2e-12,atol=2e-12)
        np.testing.assert_allclose(qback,self.old.action_h_block_to_q(self.h,self.B,[self.chunk]),rtol=2e-12,atol=2e-12)
        np.testing.assert_allclose(np.sum(self.h*hout),np.sum(self.q*qback),rtol=2e-12,atol=2e-12)
        self.assertTrue(self.report['full_model_treatment_complete'])
        self.assertEqual(self.report['processed_mass'],self.G)

    def test_split_H_blocks_and_deterministic_build(self):
        qback=np.zeros_like(self.q)
        for a,b in ((0,2),(2,self.B.shape[1])):
            self.op.action_h_block_to_q(self.h[:,a:b],self.B[:,a:b,:],qback)
        np.testing.assert_allclose(qback,self.old.action_h_block_to_q(self.h,self.B,[self.chunk]),
                                   rtol=2e-12,atol=2e-12)
        other=np.zeros_like(self.values)
        builder=CellMomentBuilder(self.ptr,self.cols,other,self.n,self.G,
                                  source_binding={'fixture':'random_multigraph_2481'})
        builder.add_chunk(self.chunk);builder.finish()
        self.assertTrue(np.array_equal(self.values,other))
        self.assertEqual(self.values.nbytes,8*len(self.cols)*64)

    def test_compact_observed_support_preserves_global_action(self):
        support=np.unique(np.r_[self.chunk.u,self.chunk.v])
        self.assertLess(len(support),self.n)
        cu=np.searchsorted(support,self.chunk.u)
        cv=np.searchsorted(support,self.chunk.v)
        ptr,cols=pattern_from_endpoint_pairs(len(support),cu,cv)
        values=np.zeros((len(cols),64),np.float64)
        builder=CellMomentBuilder(ptr,cols,values,self.n,self.G,
            source_binding={'fixture':'compact'},global_nodes=support)
        builder.add_chunk(self.chunk);builder.finish()
        compact=CellObservationOperator(self.B,ptr,cols,values,self.n,
            source_binding={'fixture':'compact'},global_nodes=support,
            row_block=2,max_block_nnz=5)
        qout=np.zeros_like(self.q);hout=np.zeros_like(self.h);qback=np.zeros_like(self.q)
        compact.action_q(self.q,qout)
        compact.action_q_to_h_block(self.q,self.B,hout)
        compact.action_h_block_to_q(self.h,self.B,qback)
        np.testing.assert_allclose(qout,self.old.action_q(self.q,[self.chunk]),rtol=2e-12,atol=2e-12)
        np.testing.assert_allclose(hout,self.old.action_q_to_h_block(self.q,self.B,[self.chunk]),rtol=2e-12,atol=2e-12)
        np.testing.assert_allclose(qback,self.old.action_h_block_to_q(self.h,self.B,[self.chunk]),rtol=2e-12,atol=2e-12)

    def test_missing_pattern_and_row_bound_fail_closed(self):
        ptr=np.array([0,0,0,0,0],np.int64)
        builder=CellMomentBuilder(ptr,np.empty(0,np.int64),np.zeros((0,64)),self.n,self.G,
                                  source_binding={'fixture':'missing'})
        with self.assertRaisesRegex(ValueError,'omits'):
            builder.add_chunk(self.chunk)
        op=CellObservationOperator(self.B,self.ptr,self.cols,self.values,self.n,
            source_binding={'fixture':'bounded'},row_block=1,max_block_nnz=1)
        with self.assertRaisesRegex(MemoryError,'single CSR row'):
            op.action_q(self.q,np.zeros_like(self.q))

    def test_snapped_endpoint_matches_original_sparse_R_and_support(self):
        # The original sparse R construction eliminates the exactly zero
        # uv/vu/vv moments, leaving only node 0 directly supported.
        cells=np.zeros((1,64),np.float64);cells[0,7]=1.
        chunk=AttachmentChunk(np.array([0,1],np.int64),
            np.array([0],np.int64),np.array([1],np.int64),
            np.array([[1.,0.]]),np.array([[1.,0.,0.]]),cells,np.array([2.]))
        original=sp.coo_matrix((np.array([1.,0.,0.,0.]),
            (np.array([0,0,1,1]),np.array([0,1,0,1]))),shape=(2,2)).tocsr()
        original.eliminate_zeros()
        supported=np.flatnonzero(np.asarray(original.sum(axis=1)).ravel()>0)
        self.assertEqual(supported.tolist(),[0])
        ptr=np.array([0,1],np.int64);cols=np.array([0],np.int64)
        values=np.zeros((1,64),np.float64)
        builder=CellMomentBuilder(ptr,cols,values,2,2.,
            source_binding={'fixture':'snapped'},global_nodes=supported)
        builder.add_chunk(chunk);builder.finish()
        reconstructed=sp.csr_matrix((values.sum(axis=1),cols,ptr),shape=(1,1))
        np.testing.assert_array_equal(reconstructed.toarray(),original[supported][:,supported].toarray())
        self.assertEqual(np.flatnonzero(values.sum(axis=1)).tolist(),[0])
        self.assertEqual(values[0,7],1.)

    def test_cuda_optional(self):
        try:
            import torch
            if not torch.cuda.is_available():self.skipTest('CUDA unavailable')
        except ImportError:
            self.skipTest('torch unavailable')
        op=CellObservationOperator(self.B,self.ptr,self.cols,self.values,self.n,
            source_binding={'fixture':'cuda'},row_block=2,max_block_nnz=5,backend='cuda')
        out=np.zeros_like(self.q)
        op.action_q(self.q,out)
        np.testing.assert_allclose(out,self.old.action_q(self.q,[self.chunk]),rtol=2e-12,atol=2e-12)


if __name__=='__main__':unittest.main()
