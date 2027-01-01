"""Tiny deterministic adjoint fixture; no national arrays or CUDA."""
import unittest

import numpy as np

from scripts.landscape_qualification.national.bodily_joint_cost_probe import (
    action_pair, deterministic_tile)
from scripts.landscape_qualification.national.bodily_q_action import (
    AttachmentChunk, QObservationOperator)


class JointCostFixtureTest(unittest.TestCase):
    def chunks(self):
        moments=dict(candidate_ptr=np.array([0,1,2],np.int64),
            u=np.array([0,1],np.int64),v=np.array([1,2],np.int64),
            first=np.full((2,2),.5),
            second=np.tile(np.array([1/3,1/6,1/3]),(2,1)))
        cells=np.zeros((2,64));cells[0,1]=1.;cells[1,13]=1.
        yield AttachmentChunk.from_mapping(moments,cells,np.array([1.,2.]))

    def test_cross_adjoint_and_regenerated_input(self):
        rng=np.random.default_rng(102)
        B=rng.normal(size=(64,8,64)).astype(np.float64)
        op=QObservationOperator(B,4,3.,backend='cpu')
        q=deterministic_tile(0,4,64,kind='q')
        h=deterministic_tile(0,4,8,kind='h')
        expected=q.copy()
        hout=np.zeros_like(h)
        report=action_pair(op,self.chunks,B,q,h,hout,row_tile=2)
        self.assertTrue(report['passed'],report)
        self.assertLessEqual(report['scaled_relative_difference'],1e-10)
        self.assertFalse(np.array_equal(q,expected))
        np.testing.assert_allclose(expected,deterministic_tile(0,4,64,kind='q'),rtol=0,atol=0)

    def test_zero_signal_is_indeterminate(self):
        B=np.zeros((64,8,64),np.float64)
        op=QObservationOperator(B,4,3.,backend='cpu')
        q=deterministic_tile(0,4,64,kind='q')
        h=deterministic_tile(0,4,8,kind='h')
        report=action_pair(op,self.chunks,B,q,h,np.zeros_like(h),row_tile=2)
        self.assertFalse(report['passed'])
        self.assertEqual(report['status'],'adjoint_indeterminate_near_zero')


if __name__=='__main__': unittest.main()
