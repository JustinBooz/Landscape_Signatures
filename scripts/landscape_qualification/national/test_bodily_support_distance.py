"""Analytical continuous-attachment distance fixtures; no national payloads."""
import unittest

import numpy as np

from scripts.landscape_qualification.national.bodily_support_distance import (
    INTERVAL_DTYPE,endpoint_seeds,virtual_source_distances,query_interval_distance,
    verify_bellman_distances)


SEG_DTYPE=np.dtype([('u','<i4'),('v','<i4'),('length_m','<f8')])


class SupportDistanceTest(unittest.TestCase):
    def test_long_interior_parallel_multiple_and_disconnected(self):
        seg=np.array([(0,1,1000.),(1,2,100.),(1,2,10.),
                      (2,3,20.),(4,5,5.)],dtype=SEG_DTYPE)
        support=np.array([(0,.4,.6),(0,.9,.95)],dtype=INTERVAL_DTYPE)
        seed=endpoint_seeds(6,seg,support)
        np.testing.assert_allclose(seed[:2],[400.,50.],rtol=0,atol=1e-12)
        self.assertTrue(np.isinf(seed[2:]).all())
        self.assertTrue(np.isinf(seed[4:]).all())
        dist=virtual_source_distances(6,seg,seed)
        np.testing.assert_allclose(dist[:4],[400.,50.,60.,80.],rtol=0,atol=1e-12)
        self.assertTrue(np.isinf(dist[4:]).all())
        certified=verify_bellman_distances(seg,seed,dist,tile=2)
        self.assertEqual(certified['checked_segments'],5)
        self.assertEqual(certified['infinite_nodes'],2)
        bad=dist.copy();bad[2]+=1.
        with self.assertRaisesRegex(ValueError,'Bellman optimality failed'):
            verify_bellman_distances(seg,seed,bad,tile=2)
        bad=dist.copy();bad[4]=0.
        with self.assertRaisesRegex(ValueError,'Bellman finite/infinite'):
            verify_bellman_distances(seg,seed,bad,tile=2)
        ptr=np.array([0,2,2,2,2,2],np.int64)
        self.assertAlmostEqual(query_interval_distance(0,.7,.7,seg,dist,support,ptr),100.,places=12)
        self.assertEqual(query_interval_distance(0,.92,.92,seg,dist,support,ptr),0.)
        self.assertAlmostEqual(query_interval_distance(0,.1,.1,seg,dist,support,ptr),300.,places=12)
        self.assertAlmostEqual(query_interval_distance(3,.5,.5,seg,dist,support,ptr),70.,places=12)
        self.assertTrue(np.isinf(query_interval_distance(4,.5,.5,seg,dist,support,ptr)))

    def test_atomic_mid_edge_is_not_zero_at_endpoints(self):
        seg=np.array([(0,1,1000.)],dtype=SEG_DTYPE)
        support=np.array([(0,.25,.25)],dtype=INTERVAL_DTYPE)
        seed=endpoint_seeds(2,seg,support)
        np.testing.assert_array_equal(seed,[250.,750.])
        dist=virtual_source_distances(2,seg,seed)
        np.testing.assert_array_equal(dist,[250.,750.])
        self.assertEqual(query_interval_distance(0,.8,.8,seg,dist,support,
                                                np.array([0,1])),550.)

    def test_empty_support_and_invalid_interval_fail_closed(self):
        seg=np.array([(0,1,10.)],dtype=SEG_DTYPE)
        self.assertTrue(np.isinf(virtual_source_distances(2,seg,
            endpoint_seeds(2,seg,np.empty(0,dtype=INTERVAL_DTYPE)))).all())
        with self.assertRaisesRegex(ValueError,'invalid physical support interval'):
            endpoint_seeds(2,seg,np.array([(0,.9,.1)],dtype=INTERVAL_DTYPE))


if __name__=='__main__':unittest.main()
