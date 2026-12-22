import unittest
import numpy as np
from national_study_neighborhoods_20261007 import circle_sums,prefix_grid,lattice_counts
class Tests(unittest.TestCase):
 def test_native_circle(self):
  x,y=np.meshgrid(np.arange(2400000,2401100,100),np.arange(1100000,1101100,100));xy=np.column_stack([x.ravel(),y.ravel()]);rng=np.random.default_rng(1);values=rng.integers(0,7,(len(xy),5),dtype=np.int32);p,o=prefix_grid(xy,values,100,0)
  q=rng.uniform([2399900,1099900],[2401200,1101200],(30,2));radius=317.;actual=circle_sums(p,q,radius,*o,100)
  expect=np.array([values[np.linalg.norm(xy-z,axis=1)<=radius].sum(axis=0) for z in q]);np.testing.assert_array_equal(actual,expect)
 def test_boundary_and_outside(self):
  xy=np.array([[0.,0.],[100.,0.],[0.,100.],[100.,100.]]);p,o=prefix_grid(xy,np.ones((4,1),dtype=np.int32),100.,0.);v=circle_sums(p,np.array([[0.,0.],[9999.,9999.]]),100.,*o,100.);np.testing.assert_array_equal(v[:,0],[3,0])
 def test_binned_bounds(self):
  rng=np.random.default_rng(3);xy=rng.uniform(0,2000,(1000,2));binned=np.floor(xy/100)*100+50;val=rng.uniform(0,10,(1000,3));p,o=prefix_grid(binned,val,100,50);q=rng.uniform(0,2000,(40,2));r=500.;delta=50*2**.5
  lo=circle_sums(p,q,r-delta,*o,100);hi=circle_sums(p,q,r+delta,*o,100);truth=np.array([val[np.linalg.norm(xy-z,axis=1)<=r].sum(axis=0) for z in q]);self.assertTrue(np.all(lo<=truth+1e-9));self.assertTrue(np.all(hi>=truth-1e-9))
 def test_expected_support(self):
  self.assertEqual(lattice_counts(np.array([[0.,0.]]),100.,100.)[0],5)
 def test_reject_off_lattice(self):
  with self.assertRaises(ValueError):prefix_grid(np.array([[1.,0.]]),np.ones((1,1)),100.,0.)
if __name__=='__main__':unittest.main()
