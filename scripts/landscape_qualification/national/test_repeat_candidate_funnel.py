"""Generated known-answer checks for the finite metadata funnel."""
import unittest

import numpy as np

from repeat_candidate_funnel import CAP_READ, _date, build_capture_views, funnel, summarize


def fixtures():
    large = 2**53 + 77
    ids = (large, large + 2, large + 4)
    rows=[]; views=[]
    for cid, ms in ((ids[0], '1577836800000'), (ids[1], '1609459200000'), (ids[2], '1609459200000')):
        for slot in range(4):
            uid=f'{cid}:{slot}'
            view_slot=('0_180|img1','180_360|img1','0_180|img2','180_360|img2')[slot]
            gi=large+100+len(rows)
            rows.append({'capture_id':cid,'global_index':gi,'view_slot':view_slot,'row_role':0,'support_status':0,
                         'original_capture_date':ms,'original_image_uid':uid,'is_supported_population_view':True})
            views.append({'capture_id':cid,'global_index':gi,'view_slot':view_slot,'view_in_capture':slot,'image_uid':uid,
                          'original_metadata':{'capture_date':ms},
                          'banks':{b:{'image_uid':uid,'global_index':gi+slot,'embedding_file':f'{b}.npy',
                                       'file_index':0,'row_index_in_file':slot} for b in ('7b','aim','vjepa2')}})
    dtype=np.dtype([('id_a','<i8'),('id_b','<i8'),('distance_m','<f8'),('seq_a','<i4'),('seq_b','<i4'),
                    ('creator_id','<i8'),('track_a','i1'),('track_b','i1'),('dev_a','i1'),('dev_b','i1')])
    edges=np.array([(ids[0],ids[1],4.99,3,8,123,0,0,0,0),
                    (ids[0],ids[2],10.01,3,9,123,0,0,0,0)],dtype=dtype)
    role=[]
    for e in edges:
        role.append({'id_a':int(e['id_a']),'id_b':int(e['id_b']),
                     'distance_m':float(e['distance_m']),'seq_a':int(e['seq_a']),
                     'seq_b':int(e['seq_b']),'creator_id':int(e['creator_id']),
                     'group_id_a':10,'group_id_b':20,'same_dependence_group':False,
                     'capture_track_a':0,'capture_track_b':0,
                     'territory_role_a':'train','territory_role_b':'train',
                     'panel_a':False,'panel_b':False,'development_only_a':False,'development_only_b':False,
                     'dev_sample_a':False,'dev_sample_b':False,'group_all_in_train_a':True,'group_all_in_train_b':True,
                     'group_unknown_member_coordinate_a':False,'group_unknown_member_coordinate_b':False,
                     'group_min_dist_reserved_m_a':5000.,'group_min_dist_reserved_m_b':5000.})
    endpoints=[{'capture_id':x,'group_id':10 if x==ids[0] else 20,'capture_track':0,
                'territory_role':'train','group_all_in_train':True,'group_unknown_member_coordinate':False,
                'panel':False,'development_only':False,'dev_sample':False} for x in ids]
    return ids,rows,views,edges,role,endpoints


class FunnelTest(unittest.TestCase):
    def test_known_answer_and_large_ids(self):
        ids,rows,views,edges,roles,endpoints=fixtures()
        captures=build_capture_views(rows,views)
        records=funnel(edges,roles,endpoints,captures)
        self.assertEqual(records[0]['id_a'],ids[0])
        self.assertEqual(records[0]['capture_track_a'],0)
        self.assertTrue(all(r['train_track_both'] for r in records))
        self.assertTrue(all(r['measured_intersection'] for r in records))
        self.assertTrue(all(r['chronological_a_before_b'] and r['same_calendar_month'] and r['separation_at_least_365_days'] for r in records))
        s=summarize(records,3,12,12)
        self.assertEqual([s['radii'][str(x)]['edges'] for x in (5,10,20)],[1,1,2])
        self.assertEqual(s['radii']['20']['unique_endpoints'],3)
        self.assertEqual(s['radii']['20']['edges_with_reused_endpoint'],2)
        self.assertEqual(s['radii']['20']['active_sequence_pairs'],2)
    def test_missing_native_uid_closes_only_view_stage(self):
        ids,rows,views,edges,roles,endpoints=fixtures()
        views[-1]['banks']['aim']['image_uid']='wrong'
        records=funnel(edges,roles,endpoints,build_capture_views(rows,views))
        self.assertTrue(records[0]['measured_intersection'])
        self.assertFalse(records[1]['four_views_native_exact_both'])
        self.assertFalse(records[1]['measured_intersection'])
    def test_duplicate_slot_and_missing_endpoint_refuse(self):
        ids,rows,views,edges,roles,endpoints=fixtures()
        with self.assertRaisesRegex(RuntimeError,'duplicate canonical slot'):
            build_capture_views(rows+[rows[0]],views)
        with self.assertRaisesRegex(RuntimeError,'missing endpoint'):
            funnel(edges,roles,endpoints[:-1],build_capture_views(rows,views))
    def test_role_order_refuses(self):
        _,rows,views,edges,roles,endpoints=fixtures()
        with self.assertRaisesRegex(RuntimeError,'identity mismatch'):
            funnel(edges,roles[::-1],endpoints,build_capture_views(rows,views))
    def test_integer_track_enum_and_endpoint_identity(self):
        _,rows,views,edges,roles,endpoints=fixtures()
        roles[0]['capture_track_a']='fit'
        with self.assertRaisesRegex(RuntimeError,'track enum mismatch'):
            funnel(edges,roles,endpoints,build_capture_views(rows,views))
        _,rows,views,edges,roles,endpoints=fixtures()
        roles[0]['capture_track_a']=4
        with self.assertRaisesRegex(RuntimeError,'track enum mismatch'):
            funnel(edges,roles,endpoints,build_capture_views(rows,views))
        _,rows,views,edges,roles,endpoints=fixtures()
        endpoints[0]['capture_track']=1
        with self.assertRaisesRegex(RuntimeError,'track identity mismatch'):
            funnel(edges,roles,endpoints,build_capture_views(rows,views))
    def test_literal_slot_date_and_native_bank_semantics(self):
        _,rows,views,_,_,_=fixtures()
        self.assertEqual(CAP_READ,64*1024*1024)
        self.assertEqual(_date('1577836800000'),(1577836800000,2020,1))
        self.assertIsNone(_date('2020-01-01'))
        self.assertIsNone(_date('946684799999'))
        self.assertIsNone(_date(1577836800000))
        views[0]['banks']['aim']=None
        captures=build_capture_views(rows,views)
        self.assertFalse(captures[rows[0]['capture_id']]['four_views_native_exact'])
        _,rows,views,_,_,_=fixtures()
        views[0]['global_index']+=1
        captures=build_capture_views(rows,views)
        self.assertFalse(captures[rows[0]['capture_id']]['four_views_native_exact'])


if __name__=='__main__': unittest.main()
