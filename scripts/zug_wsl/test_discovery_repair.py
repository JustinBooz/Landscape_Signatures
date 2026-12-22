"""Offline regressions for actual Google/Commons discovery failures."""
import json
import unittest
from unittest.mock import patch
import mercantile
from test_acquisition import A, Offline, Response

class BodyResponse(Response):
    def __init__(self,body): super().__init__(); self.body=body
    def iter_content(self,n): yield self.body

class DiscoveryRepair(unittest.TestCase):
    setUp=Offline.setUp
    tearDown=Offline.tearDown
    def test_none_headers_are_valid_requests_argument(self):
        with patch.object(self.app.session.client,'get',return_value=Response()) as remote:
            self.app.session.get('https://example.test/coverage',headers=None)
        self.assertEqual(remote.call_count,1)
    def test_cyclic_google_links_serialize_with_exact_references(self):
        from streetlevel.streetview.panorama import StreetViewPanorama
        from streetlevel.dataclasses import Link
        p=StreetViewPanorama('a_b',47.1,8.5); q=StreetViewPanorama('c_d',47.1,8.6)
        p.links=[Link(q,1)];q.links=[Link(p,2)]
        data=A.google_record(p)
        self.assertEqual(data['links'][0]['pano']['id'],'c_d')
        self.assertTrue(data['links'][0]['pano']['record_reference'])
        self.assertIn('a_b',A.dumps(data))
    def test_semantic_failure_keeps_original_and_consumes_new_attempt(self):
        bad=b'{"error":{"code":"cirrussearch-too-busy-error"}}'; good=b'{"query":{"geosearch":[]}}'
        self.app.session.provider='commons'
        with patch.object(self.app.session.client,'get',side_effect=[BodyResponse(bad),BodyResponse(good)]) as remote, patch.object(A.time,'sleep'):
            with patch.object(A.time,'time',return_value=1000):
                with self.assertRaises(A.Deferred): self.app.commons_request(dict(action='query',list='geosearch'))
            with patch.object(A.time,'time',return_value=1040):
                result=self.app.commons_request(dict(action='query',list='geosearch'))
                again=self.app.commons_request(dict(action='query',list='geosearch'))
        self.assertEqual(remote.call_count,2);self.assertEqual(result,again)
        rows=self.app.db.execute('select * from requests order by attempt').fetchall()
        self.assertEqual([r['status'] for r in rows],[200,200])
        self.assertNotEqual(rows[0]['path'],rows[1]['path'])
        self.assertEqual((self.app.bulk/rows[0]['path']).read_bytes(),bad)
        self.assertEqual((self.app.bulk/rows[1]['path']).read_bytes(),good)
        self.assertEqual(self.app.db.execute('select count(*) from application_errors').fetchone()[0],1)
        self.assertEqual(self.app.session.budget_attempts,2)
        self.assertEqual(self.app.session.budget_bytes,len(bad)+len(good))
    def test_tile_failure_propagates_and_bounded_progress_is_explicit(self):
        from streetlevel import streetview
        tiles=[mercantile.Tile(1,1,17),mercantile.Tile(1,2,17)]
        with patch.object(self.app,'tiles',return_value=tiles), patch.object(streetview,'get_coverage_tile',side_effect=TypeError('fixture parser failure')):
            with self.assertRaises(A.Stop): self.app.inventory('google')
        state=json.loads(self.app.db.execute("select value from state where key='discovery:google:inventory'").fetchone()[0])
        self.assertFalse(state['complete']);self.assertEqual(state['status'],'failed')
        self.args.inventory_limit=1
        with patch.object(self.app,'tiles',return_value=tiles), patch.object(streetview,'get_coverage_tile',return_value=[]): self.app.inventory('google')
        state=json.loads(self.app.db.execute("select value from state where key='discovery:google:inventory'").fetchone()[0])
        self.assertFalse(state['complete']);self.assertEqual(state['status'],'partial_limit');self.assertEqual(state['completed'],1)
        self.args.inventory_limit=0
        with patch.object(self.app,'tiles',return_value=tiles), patch.object(streetview,'get_coverage_tile',return_value=[]): self.app.inventory('google')
        state=json.loads(self.app.db.execute("select value from state where key='discovery:google:inventory'").fetchone()[0])
        self.assertTrue(state['complete']);self.assertEqual(state['completed'],2)
    def test_history_cannot_hide_absent_current_inventory(self):
        with self.assertRaises(A.Stop): self.app.history('google')

if __name__=='__main__': unittest.main()
