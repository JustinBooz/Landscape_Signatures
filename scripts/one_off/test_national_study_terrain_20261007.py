import unittest,tempfile
from pathlib import Path
import numpy as np,rasterio
from rasterio.transform import from_origin
from national_study_terrain_20261007 import measure,quantile_bounds
class Tests(unittest.TestCase):
 def test_native_plane_and_quantiles(self):
  with tempfile.TemporaryDirectory() as directory:
   p=Path(directory)/'tile.tif';x=np.arange(500)*2+1.;y=999-np.arange(500)*2.;a=(3*x[None,:]+4*y[:,None]).astype(np.float32)
   with rasterio.open(p,'w',driver='GTiff',width=500,height=500,count=1,dtype='float32',crs='EPSG:2056',transform=from_origin(2600000,1201000,2,2)) as ds:ds.write(a,1)
   q=np.array([[2600500.,1200500.]]);values,source=measure(q,(2600000,1200000,2601000,1201000),[100.],{(2600,1200):dict(path=str(p),year=2025)},2);r=values[100.]
   self.assertAlmostEqual(r['canonical_slope_central_difference_deg'][0],np.degrees(np.arctan(5)),places=4);self.assertAlmostEqual(r['canonical_aspect_sin'][0],-.6,places=6);self.assertAlmostEqual(r['canonical_aspect_cos'][0],-.8,places=6)
   inside=(x[None,:]-500)**2+(y[:,None]-500)**2<=100**2;sample=a[inside];self.assertEqual(r['terrain_native_valid_pixels'][0],len(sample));self.assertAlmostEqual(r['terrain_elevation_mean_m'][0],float(sample.mean()),places=4)
   for percentile in [5,95]:
    truth=np.quantile(sample,percentile/100,method='inverted_cdf');self.assertLessEqual(r[f'terrain_elevation_p{percentile:02d}_lower_m'][0],truth);self.assertGreaterEqual(r[f'terrain_elevation_p{percentile:02d}_upper_m'][0],truth)
 def test_zero_support(self):
  v,s=measure(np.array([[50.,50.]]),(0,0,100,100),[20.],{},1);self.assertEqual(v[20.]['terrain_native_valid_pixels'][0],0);self.assertTrue(np.isnan(v[20.]['canonical_elevation_m'][0]))
 def test_optional_only_upper_finite(self):
  a,b=quantile_bounds(np.zeros((1,3)),np.array([[0.,2.,0.]]),np.arange(4.),.95);self.assertLessEqual(a[0],1.5);self.assertGreaterEqual(b[0],1.5)
if __name__=='__main__':unittest.main()
