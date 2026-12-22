#!/usr/bin/env python3
import unittest,tempfile
from pathlib import Path
import numpy as np,pandas as pd,rasterio,shapely
from rasterio.transform import from_origin
import environment_measurements_20261007 as em
import complete_environment_metadata_20261007 as run

class KnownAnswers(unittest.TestCase):
    def test_nullable_historical_boundary_keys(self):
        import pyarrow as pa
        jan,stable=run.stable_municipality_keys(pa.array([1,None,3,4]),pa.array([1,2,None,5]))
        self.assertEqual(stable.tolist(),[True,False,False,False]);self.assertTrue(np.isnan(jan[1]))
    def test_native_survey_group_keys(self):
        import pyreadstat
        p=next((em.ROOT/'geodata/LABES').rglob('LABES_Rep_2020.sav'));df,meta=pyreadstat.read_sav(p)
        g=run.survey_groups(df);regions=[r for r in g if r[0]=='biogeoregion']
        self.assertEqual(sorted(r[1] for r in regions),list(range(1,7)))
        self.assertEqual(sum(len(r[2]) for r in regions),len(df))
        self.assertIn('national',meta.column_names_to_labels['gewicht1'])
    def test_internal_mask_is_not_a_zero_category(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'mask.tif'
            with rasterio.open(p,'w',driver='GTiff',width=2,height=2,count=1,dtype='uint8',crs=2056,transform=from_origin(2600000,1200200,100,100)) as s:
                s.write(np.array([[1,0],[3,4]],dtype='uint8'),1);s.write_mask(np.array([[255,0],[255,255]],dtype='uint8'))
            for resident in [False,True]:
                s=em.Raster(p,resident=resident);v,ok,inside=s.sample(np.array([2600050,2600150,2599900]),np.array([1200150]*3))
                np.testing.assert_allclose(v,[1,np.nan,np.nan],equal_nan=True);self.assertEqual(ok.tolist(),[True,False,False]);self.assertEqual(inside.tolist(),[True,True,False]);s.close()

    def test_raster_crs_and_area_support(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'lv03.tif'
            with rasterio.open(p,'w',driver='GTiff',width=2,height=2,count=1,dtype='float32',crs=21781,transform=from_origin(600000,200200,100,100),nodata=-9999) as s:s.write(np.array([[1,2],[3,-9999]],dtype='float32'),1)
            r=em.Raster(p);forward=em.pyproj.Transformer.from_crs(21781,2056,always_xy=True);e,n=forward.transform([600050,600150],[200150,200050]);v,ok,_=r.sample(e,n)
            np.testing.assert_allclose(v,[1,np.nan],equal_nan=True)
            from shapely.ops import transform
            polygon=transform(forward.transform,shapely.box(600001,200001,600199,200199));s=r.summarize(polygon)
            self.assertEqual(s['valid_pixels'],3);self.assertEqual(s['domain_pixels'],4);self.assertAlmostEqual(s['mean'],2);r.close()

    def test_classification_domains(self):
        v,valid=em.class_membership([1,2,3,np.nan],[2]);self.assertEqual(v.to_pylist(),[False,True,False,None]);self.assertEqual(valid.tolist(),[True,True,True,False])
        lo,hi=em.disclosure_bounds([3,7,np.nan],3);np.testing.assert_allclose(lo,[1,7,np.nan],equal_nan=True)

    def test_weighted_inference_and_singletons(self):
        s=em.weighted_summary([1,5,np.nan],[1,3,1],seed=3);self.assertEqual(s['weighted_mean'],4);self.assertEqual(s['unweighted_mean'],3);self.assertEqual(s['effective_n'],1.6);self.assertEqual(s['n_valid'],2)
        self.assertLessEqual(s['bootstrap_lower'],4);self.assertGreaterEqual(s['bootstrap_upper'],4)
        self.assertEqual(s,em.weighted_summary([1,5,np.nan],[1,3,1],seed=3))
        self.assertIsNone(em.weighted_summary([4],[1])['bootstrap_lower']);self.assertIsNone(em.weighted_summary([np.nan],[1])['weighted_mean'])

    def test_missing_item_and_item_mean(self):
        spec={'indicators':[{'category':'perception','column_name':'changes','source':{'element_map':{'x':'one'},'binarize_rule':'likert_ge4'}}]}
        d=dict(run.items_from_survey(pd.DataFrame({'x':[1.,5.,np.nan,9.]}),spec))
        np.testing.assert_allclose(d['changes__one__mean'],[1,5,np.nan,np.nan],equal_nan=True)
        np.testing.assert_allclose(d['changes__one__share_ge4'],[0,1,np.nan,np.nan],equal_nan=True)

    def test_prepared_polygon_ambiguity(self):
        t=em.prepared_tree([shapely.box(0,0,1,1),shapely.box(1,0,2,1)]);ix,n=em.membership(t,shapely.points([[.5,.5],[1,.5],[3,3]]))
        self.assertEqual(ix.tolist(),[0,-1,-1]);self.assertEqual(n.tolist(),[1,2,0])

    def test_union_vs_record_area_and_age_bounds(self):
        g=[shapely.box(0,0,2,2),shapely.box(1,0,3,2),shapely.box(4,0,5,2)]
        d=pd.DataFrame(dict(contained_existing_gwr_count=[1,1,0],GBAUP=[8012,8013,np.nan],period_lower=[1919,1946,np.nan],period_upper=[1945,1960,np.nan]))
        m=em.building_metrics(g,d,shapely.box(0,0,5,2),[1950])
        self.assertEqual(m['footprint_record_clipped_area_m2'],10);self.assertEqual(m['footprint_union_area_m2'],8);self.assertEqual(m['building_footprint_fraction'],.8)
        self.assertEqual(m['overlapping_record_area_m2'],2);self.assertEqual(m['period_record_area_share_unmatched'],.2)
        self.assertEqual(m['built_before_1950_record_area_share_lower'],.4);self.assertEqual(m['built_before_1950_record_area_share_upper'],1)
        empty=em.building_metrics(g,d,shapely.box(10,10,11,11),[1950]);self.assertEqual(empty['building_footprint_fraction'],0);self.assertIsNone(empty['footprint_area_median_m2']);self.assertIsNone(empty['built_before_1950_record_area_share_lower'])

    def test_visual_dispersion_and_geographic_exclusion(self):
        x=np.array([[0.,0.],[2.,0.],[.1,0.],[3.,0.]]);xy=np.array([[0,0],[1,0],[100,0],[200,0]])
        m=em.profile_metrics(x,xy,0,2,50,weights=[1,1,1,1],axis_scale=[1,1]);self.assertEqual(m['local_dispersion'],1);self.assertEqual(m['local_support'],2);self.assertEqual(m['distant_analogue_index'],2);self.assertEqual(m['distant_analogue_distance'],.1)
        m=em.profile_metrics(x,xy,0,2,500,weights=[1,1,1,1],axis_scale=[1,1]);self.assertIsNone(m['distant_analogue_index'])
        with self.assertRaises(ValueError):em.profile_metrics(x,xy,0,2,50)

if __name__=='__main__':unittest.main(verbosity=2)
