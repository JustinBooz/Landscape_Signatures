import unittest
import numpy as np
from derive_study_composition_20261007 import share_bounds
class Tests(unittest.TestCase):
 def test_subset_ratios_against_all_integer_counts(self):
  for dlo,dhi in [(0,0),(0,4),(2,5)]:
   for nlo,nhi in [(0,0),(0,3),(1,4)]:
    lo,hi=share_bounds(np.array([float(nlo)]),np.array([float(nhi)]),np.array([float(dlo)]),np.array([float(dhi)]))
    if dhi==0:self.assertTrue(np.isnan(lo[0]) and np.isnan(hi[0]));continue
    for d in range(max(1,dlo),dhi+1):
     for n in range(nlo,min(nhi,d)+1):self.assertLessEqual(lo[0],n/d);self.assertGreaterEqual(hi[0],n/d)
if __name__=='__main__':unittest.main()
