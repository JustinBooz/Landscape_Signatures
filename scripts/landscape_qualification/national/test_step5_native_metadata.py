"""Generated-only checks for the outcome-blind Step 5 metadata adapter."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa

from . import capture_availability as A
from . import step5_native_metadata as M


class Step5MetadataTests(unittest.TestCase):
    def test_lattice_and_fixed_hash(self):
        self.assertEqual(M.cell_key(2483000,1072000),(0,0))
        self.assertEqual(M.cell_key(2483999.9,1072999.9),(0,0))
        self.assertEqual(M.cell_key(2484000,1073000),(1,1))
        self.assertEqual(M.block_label(2483000,1072000,3),0)
        self.assertEqual(M.block_label(2503000,1072000,3),1000003%3)

    def test_rank_rule(self):
        x=np.eye(40,dtype=np.float64)
        self.assertEqual(M.numerical_rank(x),39)
        self.assertEqual(M.numerical_rank(np.ones((40,40))),0)

    def test_whole_group_and_member_distance(self):
        # Unit centroids are far apart, but one contributing member is 1 km
        # from an evaluation member. Its whole group and unit are removed.
        e={'cell':(0,0),'cell_center':(2483500,1072500),
           'members':[(1,1,2483500,1072500)]}
        t={'cell':(20,0),'cell_center':(2503500,1072500),
           'members':[(2,2,2503500,1072500),(3,2,2484500,1072500)]}
        row=M._fold_side('test',[t],[e],2000)
        self.assertEqual(row['training_units'],0)
        self.assertEqual(row['excluded_training_groups'],2)
        far=M._fold_side('test',[t],[e],500)
        self.assertEqual(far['training_units'],1)

    def test_null_and_duplicate_uid_closed(self):
        self.assertTrue(M._same(pa.array([None,'x']),pa.array([None,'x'])))
        self.assertFalse(M._same(pa.array([None,'x']),pa.array(['y','x'])))
        with self.assertRaises(A.Refusal):
            M._unique_uid(pa.table({'image_uid':['a','a']}),'generated')

    def test_admission_radius_binding(self):
        bindings={'x':{'path':'/x','sha256':'a','bytes':1,'mtime_ns':2,'device':3,'inode':4}}
        forecast={'read_cap_pass':True}
        old_code=M.V.sha256
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'admission.json';out=Path(tmp)/'out'
            data={'schema':'step5_native_metadata_admission/1',
                  'code_sha256':old_code(M.__file__),
                  'protocol_sha256':old_code(M.PROTOCOL),'output_dir':str(out),
                  'metadata_scope_sha256':M.SCOPE_SHA,
                  'protection_binding_sha256':M.PROTECTION_SHA,
                  'source_paths':{'x':'/x'},'source_sha256':{'x':'a'},
                  'source_stats':{'x':{'bytes':1,'mtime_ns':2,'device':3,'inode':4}},
                  'inherited_protection_radius_m':None}
            path.write_text(json.dumps(data))
            with patch.object(M,'COLS',{'x':()}), patch.object(M,'BANKS',()):
                self.assertIsNone(M._admission(path,bindings,forecast,out)['inherited_protection_radius_m'])
                data['inherited_protection_radius_m']=2000
                path.write_text(json.dumps(data))
                with self.assertRaises(A.Refusal):
                    M._admission(path,bindings,forecast,out)

    def test_generated_identity_run_keeps_protected_outcomes_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);out=root/'out'
            source={
                'captures':{'capture_id':[0,1],'group_id':[0,1],'source_code':[0,0],
                            'sequence_id':['s0','s1'],'creator_id':[1,2],
                            'capture_track':[0,0],'development_only':[False,False],
                            'capture_supported':[True,True],'population':[True,True],
                            'capture_e':[2483500.0,2484500.0],'capture_n':[1072500.0,1073500.0],
                            'coord_basis':[0,0],'date_resolution':[0,0],
                            'year':[2021,2022],'season':[0,1],
                            'n_supported_views':[1,1]},
                'capture_territory':{'capture_id':[0,1],'territory':[2,2],'role':['train','train']},
                'group_territory':{'group_id':[0,1],'territory_mask':[4,4],
                                   'all_in_train':[True,True],
                                   'unknown_member_coordinate':[False,False],
                                   'min_dist_reserved_m':[100.0,100.0],
                                   'capture_track':[0,0]},
                'views':{'global_index':[0,1],'capture_id':[0,1],'group_id':[0,1],
                         'capture_track':[0,0],'n_usable':[64,64],
                         'usable_bits':pa.array([2**64-1,2**64-1],type=pa.uint64()),
                         'view_in_capture':[0,0],'n_views_capture':[1,1],
                         'capture_e':[2483500.0,2484500.0],
                         'capture_n':[1072500.0,1073500.0],'source_code':[0,0]},
                'original':{'global_index':[0,1],'image_uid':['u0','u1'],
                            'source':['x','x'],'image_type':['pano','pano'],
                            'crop_version':[0,0],'fov':[90.0,90.0],
                            'fov_variant':['v','v']},
            }
            for bank in M.BANKS:
                source[bank]={'global_index':[0,1],'image_uid':['u1','u0'],
                              'embedding_file':['f','f'],'row_index_in_file':[0,1],
                              'is_zero_vector':[False,False],'is_low_norm':[False,False],
                              'source':['x','x'],'crop_version':[0,0],
                              'fov':[90.0,90.0],'fov_variant':['v','v']}
            bindings={};headers={}
            for name,columns in source.items():
                table=pa.table(columns)
                path=root/f'{name}.parquet'
                M.pq.write_table(table,path)
                st=path.stat()
                bindings[name]={'path':str(path),'sha256':M.V.sha256(path),
                                'bytes':st.st_size,'mtime_ns':st.st_mtime_ns,
                                'device':st.st_dev,'inode':st.st_ino,
                                'rows':len(table),'columns':M.COLS[name]}
                if name in M.BANKS:
                    bindings[name]['sha256']=None
                    bindings[name]['footer_sha256']='generated'
                    bindings[name]['marker_sha256']='generated'
                headers[name]={'rows':len(table),
                               'column_types':{c:str(table.schema.field(c).type) for c in M.COLS[name]}}
            forecast={'read_cap_pass':True}
            admission={'schema':'step5_native_metadata_admission/1',
                       'code_sha256':M.V.sha256(M.__file__),
                       'protocol_sha256':M.V.sha256(M.PROTOCOL),'output_dir':str(out),
                       'metadata_scope_sha256':M.SCOPE_SHA,
                       'protection_binding_sha256':M.PROTECTION_SHA,
                       'source_paths':{k:v['path'] for k,v in bindings.items()},
                       'source_sha256':{k:v['sha256'] for k,v in bindings.items()},
                       'source_stats':{k:{n:v.get(n) for n in ('bytes','mtime_ns','device','inode')}
                                       for k,v in bindings.items()},
                       'inherited_protection_radius_m':None}
            admission_path=root/'admission.json';admission_path.write_text(json.dumps(admission))
            with patch.object(M,'source_bindings',return_value=bindings), \
                 patch.object(M,'headers_and_forecast',return_value=(headers,forecast)):
                result=M.run(admission_path,out)
            self.assertEqual(result['common_uid_supported_views_before_radius'],2)
            self.assertEqual(result['common_uid_supported_distinct_captures_before_radius'],2)
            self.assertEqual(result['common_eligible_views'],0)
            table=M.pq.read_table(out/'membership.parquet')
            self.assertEqual(table['7b_row_index'].to_pylist(),[1,0])
            self.assertEqual(table['common_eligible'].to_pylist(),[False,False])
            self.assertEqual(table.schema.metadata[b'feature_access'],b'false')


if __name__=='__main__':
    unittest.main()
