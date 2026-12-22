import unittest
import pyarrow as pa
from assemble_study_population_20261007 import merge, flatten
class Tests(unittest.TestCase):
 def base(self):return pa.table(dict(capture_id=[0,1],capture_e=[2600000.,2600001.],capture_n=[1200000.,1200001.],outside_zone_distance_status=['ok','ok'],outside_zone_nearest_building_distance_m=[2.,3.]))
 def test_precedence(self):
  b=self.base(); side=b.select(['capture_id']); final=side.append_column('outside_zone_distance_status',pa.array(['uncertain','ok'])).append_column('outside_zone_nearest_building_distance_m',pa.array([None,3.]))
  t,_=merge([b,side,side,final]);self.assertEqual(t['outside_zone_nearest_building_distance_m'].to_pylist(),[None,3.]);self.assertEqual(len(t),2)
 def test_identity_failure(self):
  with self.assertRaises(ValueError):merge([self.base(),pa.table(dict(capture_id=[1,0]))])
 def test_coordinate_failure(self):
  with self.assertRaises(ValueError):merge([self.base(),pa.table(dict(capture_id=[0,1],capture_e=[2600001.,2600000.]))])
 def test_conflict(self):
  with self.assertRaises(ValueError):merge([self.base(),pa.table(dict(capture_id=[0,1],outside_zone_distance_status=['bad','bad']))])
 def test_flatten(self):self.assertEqual(flatten({'x':{'value':3,'support':None}}),{'x__value':3,'x__support':None})
if __name__=='__main__':unittest.main()
