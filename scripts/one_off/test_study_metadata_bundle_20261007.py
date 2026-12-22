import unittest,numpy as np,pyarrow as pa
from study_metadata_bundle_20261007 import identity_check,bounds_checks
class Tests(unittest.TestCase):
 def test_identity_permutation(self):
  t=pa.table(dict(capture_id=[2,0,1],capture_e=[2.,0.,1.],capture_n=[4.,0.,2.]));seen=np.zeros(3,bool);identity_check(t,seen,np.array([[0,0],[1,2],[2,4]]));self.assertTrue(seen.all())
 def test_duplicate_within_part_refused(self):
  with self.assertRaises(ValueError):identity_check(pa.table(dict(capture_id=[0,0])),np.zeros(2,bool),np.zeros((2,2)))
 def test_wrong_coordinates_refused(self):
  with self.assertRaises(ValueError):identity_check(pa.table(dict(capture_id=[0],capture_e=[1.])),np.zeros(1,bool),np.zeros((1,2)))
 def test_bounds(self):
  self.assertEqual(bounds_checks(pa.table(dict(x_lower=[0.,1.],x_upper=[2.,3.]))),1)
  with self.assertRaises(ValueError):bounds_checks(pa.table(dict(x_lower=[3.],x_upper=[2.])))
 def test_unit_suffix_and_infinite_bounds(self):
  self.assertEqual(bounds_checks(pa.table(dict(relief_lower_m=[0.,np.nan],relief_upper_m=[np.inf,np.nan]))),1)
  with self.assertRaises(ValueError):bounds_checks(pa.table(dict(relief_lower_m=[3.],relief_upper_m=[2.])))
  with self.assertRaises(ValueError):bounds_checks(pa.table(dict(x_lower=[np.inf],x_upper=[2.])))
 def test_projection_preserves_identity_missingness_and_hashes(self):
  import tempfile,json
  from pathlib import Path
  import pyarrow.parquet as pq
  import study_metadata_bundle_20261007 as module
  from assemble_study_population_20261007 import dump,digest
  with tempfile.TemporaryDirectory() as temporary:
   root=Path(temporary);(root/'captures').mkdir();(root/'geometry').mkdir();v=root/'verified_bundle';v.mkdir()
   cp=root/'captures/part-0.parquet';gp=root/'geometry/part-0.parquet';gp2=root/'geometry/part-1.parquet'
   pq.write_table(pa.table(dict(capture_id=[0,1,2],capture_e=[10.,20.,30.],capture_n=[40.,50.,60.])),cp)
   pq.write_table(pa.table(dict(capture_id=[2,0],value=[3.,np.nan],road_length=[7.,1.])),gp);pq.write_table(pa.table(dict(capture_id=[1],value=[2.])),gp2)
   dump(v/'DONE.json',dict(rows=3,radii=[1024.]));dump(v/'FIELDS.json',{c:dict(source='geometry',type='double',missing_field_value='zero mapped measure' if c=='road_length' else 'missing') for c in ['value','road_length']})
   dump(v/'captures.json',dict(outputs=[dict(path=str(cp),sha256=digest(cp))]));dump(v/'geometry__r1024.json',dict(outputs=[dict(path=str(p),sha256=digest(p)) for p in [gp,gp2]]))
   original=module.source_sets;module.source_sets=lambda root,r: [('captures',root/'captures',[cp],False),('geometry',root/'geometry',[gp,gp2],True)]
   try:
    module.project(root,1024.,['value','road_length'],root/'projection');t=pq.read_table(root/'projection/part-000000.parquet');np.testing.assert_array_equal(t['capture_id'].to_numpy(),[0,1,2]);np.testing.assert_allclose(t['capture_e'].to_numpy(),[10.,20.,30.]);np.testing.assert_allclose(t['value'].to_numpy(),[np.nan,2.,3.],equal_nan=True);np.testing.assert_array_equal(t['road_length'].to_numpy(),[1.,0.,7.])
    pq.write_table(pa.table(dict(capture_id=[1],value=[8.])),gp2)
    with self.assertRaisesRegex(ValueError,'Source changed'):module.project(root,1024.,['value'],root/'changed')
   finally:module.source_sets=original
if __name__=='__main__':unittest.main()
