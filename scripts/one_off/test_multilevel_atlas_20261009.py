"""Known-answer measurement checks, independent of production data."""
import unittest
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
class AtlasMeasurements(unittest.TestCase):
 def test_equal_capture_moments(self):
  x=np.array([[1.,2.],[3,6],[8,10]]);g=np.array([0,0,1]);a=csr_matrix((np.ones(3),(g,np.arange(3))),shape=(2,3));n=np.bincount(g)
  mean=a@x/n[:,None];variance=a@(x*x)/n[:,None]-mean*mean
  np.testing.assert_allclose(mean,[[2,4],[8,10]]);np.testing.assert_allclose(variance,[[1,4],[0,0]])
 def test_pooled_neighborhood_variance(self):
  # Cell 0 has observations 1 and 3; cell 1 has only 8.
  mass=np.array([2,1]);mean=np.array([2.,8.]);var=np.array([1.,0.])
  result=np.average(var+mean**2,weights=mass)-np.average(mean,weights=mass)**2
  self.assertAlmostEqual(result,np.var([1.,3.,8.]))
 def test_distant_nearest_full_coordinates(self):
  import faiss
  x=np.array([[0,0],[.1,0],[1,1],[3,0]],np.float32);xy=np.array([[0,0],[1,0],[100,0],[200,0]])
  index=faiss.IndexFlatL2(2);index.add(x);d,i=index.search(x[:1],4)
  allowed=np.linalg.norm(xy[0]-xy[i[0]],axis=1)>=50
  first=np.flatnonzero(allowed)[0]
  self.assertEqual(i[0,first],2);self.assertAlmostEqual(float(d[0,first]),2)
 def test_exact_radius_grid_neighbor_boundary(self):
  t=cKDTree([[0,0],[2000,0],[2001,0]])
  self.assertEqual(t.query_ball_point([0,0],2000),[0,1])
if __name__=='__main__':unittest.main()
