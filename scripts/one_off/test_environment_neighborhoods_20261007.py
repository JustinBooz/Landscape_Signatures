#!/usr/bin/env python3
import unittest,tempfile,sqlite3
from pathlib import Path
import numpy as np,pandas as pd,rasterio,shapely
from rasterio.transform import from_origin
import derive_environment_neighborhoods_20261007 as m

class NeighborhoodAnswers(unittest.TestCase):
    def test_boundary_and_disclosure_intervals(self):
        d=m.interval_total(np.array([3.,10.]),np.array([1.,.5]),3)
        self.assertEqual(d['observed_uniform_cell_estimate'],8);self.assertEqual(d['disclosure_uniform_cell_lower'],6);self.assertEqual(d['disclosure_uniform_cell_upper'],8)
        self.assertEqual(d['location_and_disclosure_lower'],1);self.assertEqual(d['location_and_disclosure_upper'],13)
        self.assertEqual(m.composition_bounds(d,d),{'lower':.75,'upper':1.})

    def test_weighted_class_intervals(self):
        self.assertAlmostEqual(m.weighted_interval_extreme([.2,.6],[10,10],[10,10],True),.4)
        self.assertAlmostEqual(m.weighted_interval_extreme([.2,.6],[10,10],[np.inf,10],True),.2)
        self.assertAlmostEqual(m.weighted_interval_extreme([.2,.6],[10,10],[np.inf,10],False),.4)
        d=pd.DataFrame(dict(BBTOT25_64_C=[1.],COMPULSORY_C=[2.],SECONDARYII_C=[3.],TERTIARY_C=[1.],IMPUTATION=[25.]))
        s=m.education_summary(d,np.array([1.]));self.assertAlmostEqual(s['COMPULSORY_C_share_lower'],.2);self.assertAlmostEqual(s['COMPULSORY_C_share_upper'],.4);self.assertAlmostEqual(s['imputation_fraction_lower'],.25)

    def test_grade_separation_and_no_crossing_junction(self):
        poly=shapely.box(-2,-2,2,2)
        lines=[shapely.LineString([(-1,0),(0,0)]),shapely.LineString([(0,0),(1,0)]),shapely.LineString([(0,0),(0,1)])]
        self.assertEqual(m.endpoint_branches(lines,['0','0','0'],poly),(1,0))
        self.assertEqual(m.endpoint_branches(lines,['0','0','1'],poly),(0,0))
        self.assertEqual(m.endpoint_branches(lines,['0','0','k_W'],poly),(0,1))
        cross=[shapely.LineString([(-1,0),(1,0)]),shapely.LineString([(0,-1),(0,1)])]
        self.assertEqual(m.endpoint_branches(cross,['0','0'],poly),(0,0))

    def test_indexed_gpkg_query(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'test.gpkg';db=sqlite3.connect(p)
            db.execute('create table gpkg_geometry_columns(table_name text)');db.execute("insert into gpkg_geometry_columns values('fixture')")
            db.execute('create table fixture(id integer,geom blob,objektart text)');db.execute('create virtual table rtree_fixture_geom using rtree(id,minx,maxx,miny,maxy)')
            for i,g in enumerate([shapely.box(0,0,1,1),shapely.box(5,5,6,6)]):
                db.execute('insert into fixture values(?,?,?)',(i,b'GP'+bytes([0,1])+bytes(4)+shapely.to_wkb(g),'category'))
                x0,y0,x1,y1=g.bounds;db.execute('insert into rtree_fixture_geom values(?,?,?,?,?)',(i,x0,x1,y0,y1))
            db.commit();db.close();reader=m.GeoPackage(p);g,d=reader.query('fixture',shapely.box(.5,.5,2,2));self.assertEqual(d.id.tolist(),[0]);self.assertEqual(g[0].area,1)
            g,d=reader.query('fixture',shapely.box(20,20,21,21));self.assertEqual(len(g),0)

    def test_terrain_plane_and_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'dem.tif';arr=np.tile(np.arange(5,dtype=np.float32),(5,1))*2
            with rasterio.open(p,'w',driver='GTiff',width=5,height=5,count=1,dtype='float32',crs=2056,transform=from_origin(2600000,1200010,2,2),nodata=-9999) as ds:ds.write(arr,1)
            d=m.terrain_summary(shapely.box(2600000,1200000,2600010,1200010),[str(p)])
            self.assertAlmostEqual(d['slope_mean_deg'],45);self.assertEqual(d['valid_pixels'],25);self.assertEqual(d['elevation_relief_p95_p05_m'],8)
            d=m.terrain_summary(shapely.box(2600000,1200000,2600020,1200010),[str(p)])
            self.assertEqual(d['tile_coverage_fraction'],.5);self.assertEqual(d['valid_fraction_within_supplied_tiles'],1);self.assertEqual(d['valid_area_fraction_pixel_centre_estimate'],.5)
            with self.assertRaises(ValueError):m.terrain_summary(shapely.box(2600000,1200000,2600010,1200010),[str(p),str(p)])
            d=m.terrain_summary(shapely.box(0,0,1,1),[str(p)]);self.assertIsNone(d['slope_mean_deg'])

if __name__=='__main__':unittest.main(verbosity=2)
