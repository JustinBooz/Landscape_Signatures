import unittest

import numpy as np

from .bodily_selection_inputs import _map_selection, _oracle_update


class SelectionInputsTests(unittest.TestCase):
    def fixture(self):
        capture=np.array([10,20,30],np.int64)
        ptr=np.array([0,2,3,5],np.int64)
        u=np.array([0,1,1,0,2],np.int32)
        v=np.array([1,2,2,2,3],np.int32)
        first=np.array([[.25,.25],[.25,.25],[.5,.5],[.25,.25],[.25,.25]])
        second=np.array([[.125,.125,.125]]*5)
        return capture,ptr,u,v,first,second

    def test_capture_identity_and_original_candidate_moments(self):
        capture,ptr,u,v,first,second=self.fixture()
        sorted_ids=np.array([10,30],np.int64)
        sorted_index=np.array([1,0],np.int64)  # selection cache order is 30,10
        seen=np.zeros(2,bool)
        selected=_map_selection(capture,ptr,u,v,first,second,
                                sorted_ids,sorted_index,seen,100)
        np.testing.assert_array_equal(selected['selection_index'],[1,0])
        np.testing.assert_array_equal(selected['release_row'],[100,102])
        np.testing.assert_array_equal(selected['candidate_ptr'],[0,2,4])
        np.testing.assert_array_equal(selected['u'],u[[0,1,3,4]])
        np.testing.assert_array_equal(selected['first'],first[[0,1,3,4]])
        np.testing.assert_array_equal(selected['second'],second[[0,1,3,4]])
        self.assertTrue(seen.all())
        with self.assertRaises(ValueError):
            _map_selection(capture,ptr,u,v,first,second,sorted_ids,sorted_index,seen,100)

    def test_independent_original_moment_rhs_scatter(self):
        _,ptr,u,v,first,_=self.fixture()
        fitmap=np.array([0,-1,1],np.int32)
        fit_h8=np.array([[2.,-1.]+[0.]*6,[4.,3.]+[0.]*6],np.float64)
        weights=np.array([.5,1.],np.float64)
        delta=np.array([True,True])
        oracle=np.zeros((2,8),np.float64)
        _oracle_update(oracle,np.array([0,2]),fitmap,ptr,u,v,first,
                       fit_h8,weights,delta,1.)
        expected=np.zeros_like(oracle)
        # Row 10 contributes to node 0 through candidate 0 only; row 30
        # contributes to nodes 0 and 2 through two distinct candidates.
        expected[0]=.5*.25*fit_h8[0]+1.*.25*fit_h8[1]
        expected[1]=.5*.25*fit_h8[0]+1.*(.25+.25)*fit_h8[1]
        np.testing.assert_array_equal(oracle,expected)


if __name__=='__main__':unittest.main()
