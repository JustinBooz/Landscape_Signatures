import unittest,numpy as np,shapely,pandas as pd
from national_study_cultural_context_20261007 import point_counts,entropy_enclosure,Cultural
from derive_environment_supplements_20261007 import Layer
class Tests(unittest.TestCase):
 def test_empty_records(self):
  counts,d=point_counts(np.empty(0,object),np.array([[1.,2.]]),[100.]);self.assertEqual(counts[100.][0],0);self.assertTrue(np.isnan(d[0]))
 def test_entropy_bounds_against_exact(self):
  rng=np.random.default_rng(3);xy=rng.uniform(0,500,(400,2));labels=np.array(['a','b','c','d'])[rng.integers(0,4,400)];g=shapely.points(xy);points=rng.uniform(0,500,(30,2));counts,_=point_counts(g,points,[80.]);estimate,lo,hi=entropy_enclosure(g,labels,points,80.,counts[80.],4)
  for j,p in enumerate(points):
   inside=np.linalg.norm(xy-p,axis=1)<=80;count=np.unique(labels[inside],return_counts=True)[1];proportion=count/count.sum();truth=-np.sum(proportion*np.log(proportion));self.assertLessEqual(lo[j],truth+1e-12);self.assertGreaterEqual(hi[j],truth-1e-12)
 def test_one_category(self):
  g=shapely.points([[0,0],[1,1]]);v,l,u=entropy_enclosure(g,np.array(['x','x']),np.array([[0.,0.]]),30,np.array([2]),1);self.assertEqual(l[0],0);self.assertEqual(u[0],0)
 def test_stl_neighborhood_differs_from_point_label(self):
  engine=object.__new__(Cultural);g=np.array([shapely.box(-200,-200,0,200),shapely.box(0,-200,200,200)],object);engine.layers={'stl':Layer(g,pd.DataFrame(dict(category=['a','b'])),'polygons')};point=np.array([[10.,10.]]);r=80.;result=engine.measure(point,(-200,-200,200,200),[r],1)[r]
  for label,geom in zip(['a','b'],g):
   exact=geom.intersection(shapely.Point(point[0]).buffer(r,quad_segs=1024)).area/(np.pi*r*r)
   self.assertLessEqual(result[f'stl__class_{label}__area_fraction_lower'][0],exact);self.assertGreaterEqual(result[f'stl__class_{label}__area_fraction_upper'][0],exact)
if __name__=='__main__':unittest.main()
