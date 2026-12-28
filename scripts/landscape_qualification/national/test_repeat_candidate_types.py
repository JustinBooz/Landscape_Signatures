"""Generated oracle for exact candidate type and strict descriptive buffer joins."""
import io
import unittest

import numpy as np
import geopandas as gpd
from shapely.geometry import box, Polygon

from repeat_candidate_types import Meter, assign_types, edge_types, polygon_records, select_coordinates, summarize


class CandidateTypeTest(unittest.TestCase):
    def test_exact_large_id_and_missing_refusal(self):
        ids=np.array([2**53+3,2**53+5,2**53+7],dtype=np.int64)
        b=io.BytesIO();np.savez(b,id=ids,e=np.array([1.,2.,3.]),n=np.array([4.,5.,6.]))
        got=select_coordinates(b.getvalue(),ids[[2,0]],Meter())
        self.assertEqual(got[int(ids[2])],(3.,6.))
        self.assertEqual(got[int(ids[0])],(1.,4.))
        with self.assertRaisesRegex(RuntimeError,'absent'):
            select_coordinates(b.getvalue(),np.array([2**53+9],dtype=np.int64),Meter())
    def test_all_boundary_hits_and_same_type_multipolygon(self):
        poly=[{'feature_index':0,'row_id':10,'type_nr':7,'geometry':box(0,0,1,1)},
              {'feature_index':1,'row_id':11,'type_nr':7,'geometry':box(1,0,2,1)},
              {'feature_index':2,'row_id':12,'type_nr':8,'geometry':box(2,0,3,1)}]
        got=assign_types({1:(1,0.5),2:(2,0.5),3:(5,5),4:(0.5,0.5)},poly)
        self.assertEqual([h['row_id'] for h in got[1]['polygon_hits']],[10,11])
        self.assertEqual(got[1]['unique_type_id'],7)
        self.assertEqual(got[2]['distinct_type_ids'],[7,8])
        self.assertEqual(got[2]['type_status'],'multiple_distinct_types')
        self.assertEqual(got[3]['type_status'],'no_match')
        self.assertEqual(got[4]['unique_type_id'],7)
    def test_invalid_bbox_unresolved_including_boundary_and_valid_overlap(self):
        bowtie=Polygon([(0,0),(2,2),(0,2),(2,0),(0,0)])
        frame=gpd.GeoDataFrame({'ROW_ID':[10,11],'TYP_NR':[26,7]},
                               geometry=[bowtie,box(-1,-1,3,3)],crs='EPSG:2056')
        valid,invalid=polygon_records(frame,list(frame.geometry))
        self.assertEqual(len(invalid),1)
        self.assertFalse(invalid[0]['source_valid'])
        self.assertFalse(invalid[0]['transformed_valid'])
        got=assign_types({1:(1,1),2:(0,1),3:(2,2),4:(-0.1,1),5:(4,4)},valid,invalid)
        for cid in (1,2,3):
            self.assertEqual(got[cid]['type_status'],'unresolved_invalid_polygon')
            self.assertIsNone(got[cid]['unique_type_id'])
            self.assertEqual(got[cid]['distinct_type_ids'],[7])
            self.assertEqual(got[cid]['invalid_bbox_candidates'][0]['row_id'],10)
        self.assertEqual(got[4]['type_status'],'unique')
        self.assertEqual(got[5]['type_status'],'no_match')
    def test_edges_scope_and_strict_buffer_equality(self):
        ids=[2**53+3,2**53+5,2**53+7]
        ep={i:{'unique_type_id':7,'type_status':'unique'} for i in ids}
        dtype=np.dtype([('id_a','<i8'),('id_b','<i8'),('distance_m','<f8')])
        edges=np.array([(ids[0],ids[1],5.),(ids[0],ids[2],15.)],dtype=dtype)
        roles=[]; funnel=[]
        for e in edges:
            roles.append({'id_a':int(e['id_a']),'id_b':int(e['id_b']),'distance_m':float(e['distance_m']),
             'capture_track_a':0,'capture_track_b':0,'territory_role_a':'train','territory_role_b':'train',
             'group_all_in_train_a':True,'group_all_in_train_b':True,
             'group_unknown_member_coordinate_a':False,'group_unknown_member_coordinate_b':False,
             'group_min_dist_reserved_m_a':1000.,'group_min_dist_reserved_m_b':2500.})
            funnel.append({'id_a':int(e['id_a']),'id_b':int(e['id_b']),'distance_m':float(e['distance_m']),
             'four_views_native_exact_both':True,'train_track_both':True,'measured_intersection':True})
        got=edge_types(edges,roles,ep,funnel)
        self.assertTrue(got[0]['same_unique_type'])
        self.assertTrue(got[0]['strict_buffer_pass']['0'])
        self.assertFalse(got[0]['strict_buffer_pass']['1000'])
        self.assertEqual(summarize(got,ep,True)['radii']['5']['strict_buffer_pass']['1000'],0)
        funnel[0]['measured_intersection']=False
        with self.assertRaisesRegex(RuntimeError,'scope mismatch'):
            edge_types(edges,roles,ep,funnel)
        roles[0]['distance_m']=6.
        with self.assertRaisesRegex(RuntimeError,'distance_m mismatch'):
            edge_types(edges,roles,ep)
    def test_out_of_scope_missing_distance_is_diagnostic(self):
        ep={11:{'unique_type_id':7,'type_status':'unique'},12:{'unique_type_id':7,'type_status':'unique'}}
        dtype=np.dtype([('id_a','<i8'),('id_b','<i8'),('distance_m','<f8')])
        edge=np.array([(11,12,4.)],dtype=dtype)
        role={'id_a':11,'id_b':12,'distance_m':4.,'capture_track_a':1,'capture_track_b':0,
          'territory_role_a':'train','territory_role_b':'train',
          'group_all_in_train_a':True,'group_all_in_train_b':True,
          'group_unknown_member_coordinate_a':False,'group_unknown_member_coordinate_b':False,
          'group_min_dist_reserved_m_a':None,'group_min_dist_reserved_m_b':1000.}
        funnel={'id_a':11,'id_b':12,'distance_m':4.,'four_views_native_exact_both':True,
                'train_track_both':False,'measured_intersection':False}
        rec=edge_types(edge,[role],ep,[funnel])[0]
        self.assertEqual(rec['reserved_distance_status'],'unavailable_out_of_scope')
        self.assertIsNone(rec['strict_buffer_pass']['0'])
        self.assertEqual(summarize([rec],ep,True)['radii']['5']['reserved_distance_status_counts']['unavailable_out_of_scope'],1)
        role['capture_track_a']=0;funnel['train_track_both']=True;funnel['measured_intersection']=True
        with self.assertRaisesRegex(RuntimeError,'nonfinite in-scope'):
            edge_types(edge,[role],ep,[funnel])
    def test_edge_identity_and_type_ambiguity(self):
        ids=[11,12]
        ep={11:{'unique_type_id':None,'type_status':'multiple_distinct_types'},12:{'unique_type_id':7,'type_status':'unique'}}
        dtype=np.dtype([('id_a','<i8'),('id_b','<i8'),('distance_m','<f8')])
        e=np.array([(11,12,10.)],dtype=dtype)
        r=[{'id_a':11,'id_b':12,'distance_m':10.}]
        self.assertFalse(edge_types(e,r,ep)[0]['same_unique_type'])
        r[0]['id_b']=13
        with self.assertRaisesRegex(RuntimeError,'edge/role ID mismatch'):
            edge_types(e,r,ep)


if __name__=='__main__': unittest.main()
