#!/usr/bin/env python3
"""Known-answer certification for environmental preparation, no production writes."""
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import shapely

sp=importlib.util.spec_from_file_location('environment_prep',Path(__file__).with_name('build_environment_metadata_cpu_20261007.py'))
m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)

class KnownAnswers(unittest.TestCase):
    def test_disclosure_and_subset_bounds(self):
        lo,hi=m.statpop_bounds([0,1,2,3,4,np.nan,-1,1.5])
        np.testing.assert_allclose(lo,[0,1,2,1,4,np.nan,np.nan,np.nan],equal_nan=True)
        np.testing.assert_allclose(hi,[0,1,2,3,4,np.nan,np.nan,np.nan],equal_nan=True)
        lo,hi=m.ratio_bounds([3,3,0,3,8,np.nan],[10,3,0,0,5,8])
        np.testing.assert_allclose(lo,[.1,1/3,np.nan,np.nan,np.nan,np.nan],equal_nan=True)
        np.testing.assert_allclose(hi,[.3,1,np.nan,np.nan,np.nan,np.nan],equal_nan=True)

    def test_missing_survey_responses_are_not_false(self):
        x=pd.Series([0,1,2,np.nan,-9])
        np.testing.assert_allclose(m.valid_response(x,'yes_1'),[0,1,np.nan,np.nan,np.nan],equal_nan=True)
        x=pd.Series([1,3,4,5,np.nan,9])
        got=m.valid_response(x,'likert_ge4')
        np.testing.assert_allclose(got,[0,0,1,1,np.nan,np.nan],equal_nan=True)
        self.assertEqual(got.count(),4);self.assertEqual(got.mean(),.5)

    def test_cell_boundaries_and_missing(self):
        e=np.array([2600049,2600050,2600051,2600099.9,2600100]);n=np.full(5,1200000)
        floor=m.cell_key(e,n);rounded=m.cell_key(e,n,'round')
        self.assertEqual(floor[0],floor[3]);self.assertNotEqual(floor[3],floor[4])
        self.assertEqual(rounded[0],rounded[1]);self.assertEqual(rounded[2],rounded[4])
        ix,ok=m.lookup_index(np.array([0,2,4,5,9]),np.array([2,4,6]))
        self.assertEqual(ix.to_pylist(),[None,0,1,None,None])
        self.assertEqual(ok.tolist(),[False,True,True,False,False])

    def test_polygon_ambiguity_and_gpkg_geometry(self):
        polygons=shapely.box([0,1],[0,0],[1,2],[1,1]);tree=shapely.STRtree(polygons)
        pts=shapely.points([[.5,.5],[1,.5],[3,3],[0,.5]])
        ix,count=m.unique_polygon_matches(tree,pts,None)
        self.assertEqual(ix.tolist(),[0,-1,-1,0]);self.assertEqual(count.tolist(),[1,2,0,1])
        raw=shapely.to_wkb(polygons[0])
        for code,nbytes in [(0,0),(1,32),(2,48),(3,48),(4,64)]:
            blob=b'GP'+bytes([0,(code<<1)|1])+bytes(4+nbytes)+raw
            self.assertEqual(shapely.area(shapely.from_wkb(m.gpkg_wkb(blob))),1)
        with self.assertRaises(AssertionError):m.gpkg_wkb(b'bad')

    def test_registry_periods_and_year_flags(self):
        # Official codebook is a small source fixture; synthetic records isolate validity.
        with zipfile.ZipFile(m.PROXY/'gwr_regbl_bulk/gwr_regbl_ch.zip') as z:
            codebook=z.read('kodes_codes_codici.csv');periods=m.period_mapping(z)
        self.assertEqual(next(p for p in periods if p['code']==8023)['lower'],2016)
        self.assertIsNone(next(p for p in periods if p['code']==8023)['upper'])
        self.assertEqual(next(p for p in periods if p['code']==8011)['upper'],1918)
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);zpath=base/'proxy/gwr_regbl_bulk/gwr_regbl_ch.zip';zpath.parent.mkdir(parents=True)
            d=pd.DataFrame(dict(EGID=[1,2,3,4],GKODE=[2600000]*4,GKODN=[1200000]*4,GSTAT=[1004,1004,1004,1007],
                GBAUJ=[1900,2040,1980,np.nan],GBAUP=[8011,8023,8012,8023],GAREA=[100,0,-1,20],GASTW=[2]*4,
                GANZWHG=[1]*4,GKAT=[1020]*4,GKLAS=[1110]*4,GEXPDAT=['2026-08-04']*4))
            with zipfile.ZipFile(zpath,'w') as z:
                z.writestr('kodes_codes_codici.csv',codebook);z.writestr('gebaeude_batiment_edificio.csv',d.to_csv(sep='\t',index=False))
            with patch.multiple(m,OUT=base/'out',PROXY=base/'proxy'),patch.object(m,'guard'):
                m.prepare_gwr();t=m.read_source('gwr')
                self.assertEqual(t['year_valid'].to_pylist(),[True,False,True,False])
                self.assertEqual(t['year_period_conflict'].to_pylist(),[False,False,True,False])
                self.assertEqual(t['ground_area_valid'].to_pylist(),[True,False,False,True])
                self.assertEqual(len(m.load_gwr()),3)
                m.prepare_gwr()  # Complete resume is a no-op with identical source identity.

    def test_collection_cells_do_not_become_local_jobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=root/'sources/statent_noloc';p.mkdir(parents=True)
            pq.write_table(pa.table(dict(E_KOORD=[2600000.,2600000.,2600100.],N_KOORD=[1200000.]*3,B08T=[4.,4.,9.])),p/'part-00000.parquet')
            with patch.object(m,'OUT',root):
                s=m.CellSource('statent_noloc',['collection_record_count']);t,ok=s.query([2600001,2600101,2600201],[1200001]*3)
                self.assertEqual(t['collection_record_count'].to_pylist(),[2,1,None])
                self.assertNotIn('B08T',t.column_names)

    def test_atomic_resume_rejects_changed_input(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(m,'guard'):
            with patch.object(m,'OUT',Path(tmp)):
                inp={'fixture':1};m.bind_stage('check',inp);m.write_part(m.OUT/'check',0,pa.table({'id':[1,2]}))
                m.bind_stage('check',inp)
                with self.assertRaises(AssertionError):m.bind_stage('check',{'fixture':2})
                m.finish('check',inp,2);self.assertTrue(m.done('check',inp))
                with self.assertRaises(AssertionError):m.done('check',{'fixture':2})

    def test_actual_small_context_sources(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(m,'guard'),patch.object(m,'OUT',Path(tmp)):
            m.source_contexts();t=pq.read_table(m.parts('sources/labes_context')[0]).to_pandas()
            self.assertTrue((t.n_valid+t.n_missing==t.n_respondents).all())
            shares=t[t.item.str.contains('__share_')].value.dropna()
            self.assertTrue(shares.between(0,1).all());self.assertTrue((t.n_missing>0).any())
            self.assertTrue(t.item.str.endswith('__mean').any());self.assertFalse(t.fallback_used.any())
            ag=pq.read_table(m.OUT/'sources/labes_context/agricultural_use_counts_2018.parquet').to_pandas()
            self.assertTrue((ag.agricultural_use_categories_67_scheme+ag.other_use_categories_35_scheme==ag.all_recorded_use_categories).all())

    def test_footprint_exact_registry_matches(self):
        import sqlite3
        with tempfile.TemporaryDirectory() as tmp,patch.object(m,'guard'):
            root=Path(tmp);(root/'geodata').mkdir();out=root/'out';(out/'sources/gwr').mkdir(parents=True)
            (out/'sources/gwr/DONE.json').write_text(json.dumps({'inputs':{'fixture':True}}))
            gwr=pa.table(dict(EGID=[11,12,13],GKODE=[.5,2.2,2.8],GKODN=[.5,.5,.5],GBAUP=[8011]*3,GBAUJ=[1900]*3,
                period_lower=pa.array([None]*3,type=pa.float64()),period_upper=[1918.]*3,year_valid=[True]*3,year_period_conflict=[False]*3))
            con=sqlite3.connect(root/'geodata/SWISSTLM3D_2026_LV95_LN02.gpkg')
            con.execute('create table tlm_bauten_gebaeude_footprint(id integer,geom blob,uuid text)')
            polys=[shapely.box(0,0,1,1),shapely.box(2,0,3,1),shapely.box(4,0,5,1)]
            con.executemany('insert into tlm_bauten_gebaeude_footprint values(?,?,?)',[(i,b'GP'+bytes([0,1])+bytes(4)+shapely.to_wkb(g),str(i)) for i,g in enumerate(polys)])
            con.commit();con.close()
            with patch.multiple(m,ROOT=root,OUT=out),patch.object(m,'load_gwr',return_value=gwr):
                m.native_footprints();t=pq.read_table(m.parts('sources/footprint_features')[0])
                self.assertEqual(t['footprint_area_m2'].to_pylist(),[1.,1.,1.])
                self.assertEqual(t['contained_existing_gwr_count'].to_pylist(),[1,2,0])
                self.assertEqual(t['egid_unique_match'].to_pylist(),[11,None,None])
                self.assertEqual(t['year_valid'].to_pylist(),[True,None,None])

    def test_image_aliases_alignment_and_aspect(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(m,'guard'):
            root=Path(tmp);src=root/'graph_pipeline/outputs_v2_vitl';(src/'labes').mkdir(parents=True)
            ids=[0,1,2];uid=['a','b','c']
            man=pa.table(dict(global_index=ids,image_uid=uid,lv95_easting=[2600000.]*3,lv95_northing=[1200000.]*3))
            geo=pa.table(dict(global_index=ids,image_uid=uid,aspect_deg=[90.,180.,-1.],slope_deg=[1.,0.,1.],road_density_100m=[3,4,5]))
            lab=pa.table(dict(global_index=ids,labes_ind9_zerschneidung=[2.,None,4.]))
            pq.write_table(man,src/'manifest.parquet');pq.write_table(geo,src/'geodata_enriched.parquet');pq.write_table(lab,src/'labes/labes_enriched.parquet')
            audit=root/'audit';audit.mkdir();(audit/'column_readiness.json').write_text(json.dumps({'existing_columns':[{'column':'slope_deg','status':'usable'}]}))
            with patch.multiple(m,ROOT=root,AUDIT=audit,OUT=root/'out'):
                m.corrected_images();out=pq.read_table(m.parts('image_adjustments')[0])
                self.assertEqual(out['road_segment_intersection_count_100m'].to_pylist(),[3,4,5])
                self.assertEqual(out['aspect_defined'].to_pylist(),[True,False,False])
                self.assertAlmostEqual(out['aspect_sin'][0].as_py(),1)
                self.assertIsNone(out['containing_fragment_area_km2'][1].as_py())
            # Deliberately mismatched UID must fail before any output is accepted.
            pq.write_table(geo.set_column(1,'image_uid',pa.array(['wrong','b','c'])),src/'geodata_enriched.parquet')
            with patch.multiple(m,ROOT=root,AUDIT=audit,OUT=root/'out-bad'):
                with self.assertRaises(AssertionError):m.corrected_images()

if __name__=='__main__':unittest.main(verbosity=2)
