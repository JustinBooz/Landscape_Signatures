import unittest
import numpy as np,shapely
from national_study_point_context_20261007 import walkable_mask,measure_nearest,branch_nodes
class Tests(unittest.TestCase):
 def test_accessibility_filter(self):
  codes=np.array([0,10,100,110,101,111,102,112]);np.testing.assert_array_equal(walkable_mask(codes),[0,0,1,1,1,1,1,1]);np.testing.assert_array_equal(walkable_mask(codes,True),[0,0,0,1,0,1,0,1])
 def test_nearest_and_count(self):
  g=np.array([shapely.LineString([(0,-10),(0,10)]),shapely.LineString([(7,-10),(7,10)])]);q=shapely.points([1.,9.],[0.,0.]);r=measure_nearest(shapely.STRtree(g),q,np.array(['a','b']),[2,10]);np.testing.assert_allclose(r['distance_m'],[1,2]);np.testing.assert_array_equal(r['geometry_intersection_count_2m'],[1,1]);self.assertEqual(r['source_label'],['a','b'])
 def test_branch_levels_and_duplicate_records(self):
  geoms=np.array([shapely.LineString([(0,0),(1,0)]),shapely.LineString([(0,0),(-1,0)]),shapely.LineString([(0,0),(0,1)])]);nodes,n=branch_nodes(np.r_[geoms,geoms[:1]],['0','0','0','0']);self.assertEqual(nodes.tolist(),[[0.,0.]])
  nodes,n=branch_nodes(geoms,['0','0','1']);self.assertEqual(len(nodes),0)
 def test_tie_is_explicit(self):
  r=measure_nearest(shapely.STRtree(shapely.points([-1,1],[0,0])),shapely.points([0],[0]),np.array(['a','b']));self.assertEqual(r['nearest_geometry_tie_count'][0],2);self.assertEqual(r['source_label'],[None])
if __name__=='__main__':unittest.main()
