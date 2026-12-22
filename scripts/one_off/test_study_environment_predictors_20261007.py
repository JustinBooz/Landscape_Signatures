import unittest,numpy as np
from derive_study_environment_predictors_20261007 import ratio_bounds,mix_entropy,PERIODS
class Tests(unittest.TestCase):
 def test_ratio_enclosure(self):
  lo,mid,hi=ratio_bounds(np.array([2.,0]),np.array([3.,0]),np.array([4.,1]),np.array([5.,0]),np.array([6.,0]),np.array([7.,2]));self.assertAlmostEqual(lo[0],2/7);self.assertEqual(mid[0],.5);self.assertEqual(hi[0],.8);self.assertTrue(np.isnan(mid[1]));self.assertEqual(hi[1],1)
 def test_exact_entropy(self):
  a=np.array([[1.,1.,1.],[0.,0.,0.]]);lo,mid,hi=mix_entropy(a,a,a);self.assertAlmostEqual(mid[0],np.log(3));self.assertAlmostEqual(lo[0],mid[0]);self.assertAlmostEqual(hi[0],mid[0]);self.assertTrue(np.isnan(mid[1]))
 def test_empty_centre_possible_mass(self):
  lo,mid,hi=mix_entropy(np.zeros((1,2)),np.zeros((1,2)),np.ones((1,2)));self.assertEqual(lo[0],0);self.assertTrue(np.isnan(mid[0]));self.assertEqual(hi[0],np.log(2))
 def test_period_support(self):
  self.assertEqual(PERIODS[2],(1946,1960));self.assertEqual(PERIODS[-1][0],2016);self.assertTrue(np.isinf(PERIODS[-1][1]))
if __name__=='__main__':unittest.main()
