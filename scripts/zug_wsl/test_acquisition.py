"""Offline checks for polygon/identity and durable request+image reuse."""
import importlib.util
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('zug_acquisition',Path(__file__).with_name('acquisition.py'))
A=importlib.util.module_from_spec(spec); spec.loader.exec_module(A)


import requests

class Response(requests.Response):
    def __init__(self):
        super().__init__(); self.status_code=200; self.headers.update({'ETag':'"123"','Content-Type':'application/json'})
    status_code=200
    headers={'ETag':'"123"','Content-Type':'application/json'}
    def iter_content(self,n): yield b'{"ok":true}'


class Offline(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name)
        import geopandas as gpd
        from shapely.geometry import box
        self.aoi=self.root/'aoi.geojson'
        gpd.GeoDataFrame({'geometry':[box(2670000,1220000,2671000,1221000)]},crs=2056).to_file(self.aoi,driver='GeoJSON')
        self.args=A.parse_args(['--aoi',str(self.aoi),'--work',str(self.root/'work'),'--bulk',str(self.root/'bulk'),'--min-free-gib','0','--response-mib','1','--rps','100000'])
        self.app=A.Acquisition(self.args)
    def tearDown(self):
        self.app.db.close(); self.app.lock.close(); self.tmp.cleanup()
    def position(self,e=2670500,n=1220500):
        from pyproj import Transformer
        return Transformer.from_crs(2056,4326,always_xy=True).transform(e,n)
    def test_exact_polygon_and_google_id(self):
        lon,lat=self.position(); pid='abc_def_ghi-12345678901'
        self.app.held={('google',pid)}
        self.assertTrue(self.app.add('google',pid,lon,lat,{}))
        self.assertFalse(self.app.add('google','outside',*self.position(2675000,1225000),{}))
        row=self.app.db.execute('select * from candidates').fetchone()
        self.assertEqual(row['provider_id'],pid); self.assertEqual(row['held'],1)
    def test_apple_build_matches_existing_capture(self):
        self.app.held={('apple','1234')}
        self.app.add('apple','1234_56',*self.position(),{})
        self.assertEqual(self.app.db.execute('select held from candidates').fetchone()[0],1)
    def test_cache_reuse_and_corruption_refusal(self):
        with patch.object(self.app.session.client,'get',return_value=Response()) as remote:
            a=self.app.session.get('https://example.test/x?access_token=SECRET')
            b=self.app.session.get('https://example.test/x?access_token=ROTATED')
            self.assertEqual(a.content,b.content); self.assertEqual(remote.call_count,1)
            row=self.app.db.execute('select * from requests').fetchone()
            self.assertNotIn('SECRET',row['url']); self.assertEqual(row['charged_bytes'],11)
            (self.app.bulk/row['path']).write_bytes(b'broken')
            with self.assertRaises(A.Stop): self.app.session.get('https://example.test/x?access_token=SECRET')
    def test_http_asset_reuses_exact_physical_original(self):
        with patch.object(self.app.session.client,'get',return_value=Response()):
            response=self.app.session.get('https://example.test/original')
        self.app.add('mapillary','1234',*self.position(),{})
        row=self.app.db.execute('select * from candidates').fetchone()
        self.app.asset(row,'original',response.content,'bin')
        asset=self.app.db.execute('select * from assets').fetchone()
        self.assertEqual(self.app.bulk/asset['path'],self.app.session.last_path)
        self.assertEqual(asset['sha256'],A.digest(response.content))
        self.assertFalse((self.app.bulk/'images').exists())
    def test_attempt_reserved_before_network_failure(self):
        import requests
        with patch.object(self.app.session.client,'get',side_effect=requests.ConnectionError('secret URL')):
            with self.assertRaisesRegex(RuntimeError,'ConnectionError'): self.app.session.get('https://example.test/fail')
        row=self.app.db.execute('select * from requests').fetchone()
        self.assertEqual(row['status'],0); self.assertEqual(row['charged_bytes'],2**20)
        self.args.max_requests=1
        with self.assertRaises(A.Stop): self.app.session.get('https://example.test/other')
    def test_original_asset_authenticated(self):
        self.app.add('google','a_b_c',*self.position(),{})
        row=self.app.db.execute('select * from candidates').fetchone()
        self.app.asset(row,'test',b'original','bin')
        self.assertTrue(self.app.verify_assets(row))
        asset=self.app.db.execute('select * from assets').fetchone()
        (self.app.bulk/asset['path']).write_bytes(b'changed')
        with self.assertRaises(A.Stop): self.app.verify_assets(row)
    def test_exact_geometry_updates_and_rejects_outside(self):
        self.app.add('google','id_with_underscore',*self.position(),{'original_tile':'preserved'})
        row=self.app.db.execute('select * from candidates').fetchone()
        lon,lat=self.position(2670600,1220600)
        self.app.update_exact_position(row,lon,lat)
        actual=self.app.db.execute('select * from candidates').fetchone()
        self.assertAlmostEqual(actual['e'],2670600,places=2)
        self.assertAlmostEqual(actual['n'],1220600,places=2)
        with self.assertRaises(RuntimeError): self.app.update_exact_position(row,*self.position(2680000,1230000))
        self.assertEqual(self.app.db.execute('select count(*) from source_records').fetchone()[0],1)
    def test_source_versions_preserved(self):
        self.app.add('apple','123_456',*self.position(),{'camera':[1,2,3]})
        self.app.add('apple','123_456',*self.position(),{'camera':[4,5,6]})
        self.assertEqual(self.app.db.execute('select count(*) from source_records').fetchone()[0],2)
    def test_exact_mapillary_panorama_flag(self):
        self.assertTrue(A.mapillary_pano_flag({'camera_type':'spherical'}))
        self.assertFalse(A.mapillary_pano_flag({'camera_type':'perspective'}))
        self.assertTrue(A.mapillary_pano_flag({'is_pano':True,'camera_type':'perspective'}))
        self.assertTrue(A.mapillary_pano_flag({'is_pano':False,'camera_type':'spherical'}))
        self.assertIsNone(A.mapillary_pano_flag({}))
    def test_capture_date(self):
        self.assertEqual(A.capture_date(1609459200000),'2021-01-01T00:00:00+00:00')
        from streetlevel.streetview.panorama import CaptureDate
        self.assertEqual(A.capture_date(CaptureDate(year=2021,month=9)),'2021-09')
    def test_changed_aoi_refused(self):
        self.app.lock.close()
        import geopandas as gpd
        from shapely.geometry import box
        other=self.root/'other.geojson'
        gpd.GeoDataFrame({'geometry':[box(2670000,1220000,2672000,1222000)]},crs=2056).to_file(other,driver='GeoJSON')
        self.args.aoi=str(other)
        with self.assertRaises(A.Stop): A.Acquisition(self.args)

if __name__=='__main__': unittest.main()
