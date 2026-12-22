import unittest,itertools
import numpy as np
from national_study_social_20261007 import ratio_extreme,education_bounds
from national_study_terrain_20261007 import quantile_bounds,histogram_grid
class Tests(unittest.TestCase):
 def test_ratio_against_corners(self):
  rng=np.random.default_rng(7);v=np.arange(5)/5;lo=rng.uniform(1,10,5);hi=lo+rng.uniform(1,15,5);truth=[]
  for bits in itertools.product([0,1],repeat=5):
   w=np.where(bits,hi,lo);truth.append(np.dot(w,v)/w.sum())
  self.assertAlmostEqual(ratio_extreme(v,lo,hi,True),min(truth));self.assertAlmostEqual(ratio_extreme(v,lo,hi,False),max(truth))
 def test_infinite_population_class(self):
  v=np.array([0.,1.]);self.assertEqual(ratio_extreme(v,np.ones(2),np.array([np.inf,1]),True),0.)
 def test_education_classes(self):
  lo=np.zeros((1,177));lo[0,0]=1;hi=lo.copy();out=education_bounds(lo,hi);self.assertEqual(out[0,0],0.);self.assertAlmostEqual(out[0,1],.2);self.assertTrue(np.isnan(out[0,2]))
 def test_quantile_enclosures_all_subsets(self):
  mandatory=np.array([1,0,1,0]);optional=np.array([1,1,0,1]);edges=np.arange(5.)
  for q in [.05,.5,.95]:
   lo,hi=quantile_bounds(mandatory[None,:].astype(float),(mandatory+optional)[None,:].astype(float),edges,q)
   for bits in itertools.product([0,1],repeat=3):
    counts=mandatory.copy();counts[np.flatnonzero(optional)]+=bits;sample=np.repeat(edges[:-1]+.3,counts);value=np.quantile(sample,q,method='inverted_cdf');self.assertLessEqual(lo[0],value);self.assertGreaterEqual(hi[0],value)
 def test_histogram(self):
  a=np.arange(100,dtype=float).reshape(10,10);g,e=histogram_grid(a);self.assertEqual(g.sum(),100);self.assertEqual(g.shape,(1,1,10));self.assertEqual(e[-1],100)
if __name__=='__main__':unittest.main()
