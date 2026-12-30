import unittest
import numpy as np

from biel_additive_context import moments


class AdditiveContextTest(unittest.TestCase):
    def test_nested_full_pool_population_sd_and_missingness(self):
        values=np.array([[2.,8.],[4.,4.],[8.,0.]])
        distances=np.array([2.,6.,30.])
        means,sds,counts=moments(values,distances,(1,5,10,50))
        np.testing.assert_array_equal(counts,[0,1,2,3])
        self.assertTrue(np.isnan(means[0]).all())
        self.assertTrue(np.isnan(sds[0]).all())
        np.testing.assert_array_equal(means[1],[2,8])
        np.testing.assert_array_equal(means[2],[3,6])
        np.testing.assert_array_equal(sds[2],[1,2])
        np.testing.assert_allclose(means[3],[14/3,4])

    def test_network_censoring_is_absence_not_zero(self):
        v=np.array([[1.],[5.]])
        m,s,n=moments(v,np.array([np.inf,np.inf]),(10,3200))
        np.testing.assert_array_equal(n,[0,0])
        self.assertTrue(np.isnan(m).all())
        self.assertTrue(np.isnan(s).all())


if __name__=="__main__": unittest.main()
