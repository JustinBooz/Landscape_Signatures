import unittest,tempfile
from pathlib import Path
import numpy as np
import shapely
import rasterio
from rasterio.transform import from_origin
from national_study_geometry_20261007 import raster_area_grid,bounded_sums,line_grid,RasterWindow,integral
from national_study_neighborhoods_20261007 import circle_sums
class Tests(unittest.TestCase):
 def test_area_bounds_union_and_overlap(self):
  g=np.array([shapely.box(20.3,13.7,120.4,132.8),shapely.Point(119.2,125.8).buffer(41)],dtype=object);points=np.array([[100.,100.],[54.9,67.2],[0.,0.]])
  for records in [False,True]:
   grid=raster_area_grid(g,(-100,-100,300,300),records=records);answer=bounded_sums(grid,points,[73.],(-90.,-90.),20.,10*2**.5)[73.]
   true=[]
   for point in points:
    circle=shapely.Point(point).buffer(73,quad_segs=1024)
    true.append(sum(shapely.area(shapely.intersection(g,circle))) if records else shapely.intersection(shapely.union_all(g),circle).area)
   self.assertTrue(np.all(answer[0]<=np.array(true)+1e-7));self.assertTrue(np.all(answer[2]>=np.array(true)-1e-7))
 def test_line_bound_and_deduplication(self):
  line=shapely.LineString([(0.3,20),(180.5,120),(230,90)]);g=np.array([line,line],dtype=object);grid=line_grid(g,(-100,-100,300,300));q=np.array([[100.,100.],[30.,20.]])
  lo,mid,hi=bounded_sums(grid,q,[63.],(-90.,-90.),20.,10*2**.5+1)[63.];true=np.array([line.intersection(shapely.Point(p).buffer(63,quad_segs=1024)).length for p in q]);self.assertTrue(np.all(lo<=true));self.assertTrue(np.all(hi>=true))
 def test_native_mask_and_circle(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'a.tif';a=np.arange(100,dtype=np.float32).reshape(10,10);a[4,4]=-9999
   with rasterio.open(p,'w',driver='GTiff',width=10,height=10,count=1,dtype='float32',crs='EPSG:2056',transform=from_origin(2600000,1200100,10,10),nodata=-9999) as ds:ds.write(a,1)
   r=RasterWindow(p);grid,o,step=r.grid((2600000,1200000,2600100,1200100));r.ds.close();s=circle_sums(integral(grid),np.array([[2600050.,1200050.]]),100,*o,step)[0];self.assertEqual(s[0],99);self.assertEqual(s[1],float(a[a!=-9999].sum()))
 def test_empty_geometry(self):self.assertEqual(raster_area_grid(np.empty(0,object),(0,0,100,100)).sum(),0)
if __name__=='__main__':unittest.main()
