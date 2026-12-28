"""Generated-only checks for capture/view/native UID identity joins."""
from __future__ import annotations

import copy
import gzip
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from scripts.landscape_qualification.national import repeat_candidate_views as V
from scripts.landscape_qualification.national import capture_availability as A


BIG = (1<<53)+123


def generated():
    captures={BIG:{'capture_id':BIG,'n_rows':3,'n_canonical_views':2,
                   'n_supported_views':2,'capture_supported':True,'group_id':BIG+20,
                   'capture_track':0,'development_only':True,'dev_sample':False}}
    rows=[{'global_index':BIG+i,'capture_id':BIG,'view_slot':slot,'row_role':role,
           'retained_bits':bits,'zero_code_bits':zero,'usable_bits':bits&~zero,
           'n_usable':(bits&~zero).bit_count(),'support_status':status}
          for i,(slot,role,bits,zero,status) in enumerate([
              ('0',0,0b1111,0b1000,0),('90',0,0b11,0,0),('0',1,0b1111,0b1111,3)])]
    views=[{'global_index':BIG+i,'capture_id':BIG,'group_id':BIG+20,'capture_track':0,
            'n_usable':rows[i]['n_usable'],'usable_bits':rows[i]['usable_bits'],
            'view_in_capture':i,'n_views_capture':2,'development_only':True,'dev_sample':False}
           for i in range(2)]
    originals={BIG+i:{'global_index':BIG+i,'image_uid':f'uid-{i}',
                      'source':'mapillary_pano_ch','image_type':'pano_crop',
                      'suffix':['0_180','90_270','0_180'][i],
                      'fov':90.0,'fov_variant':'fov90','camera_type':None,
                      'camera_make':None,'camera_model':None,'pano_id':'p',
                      'mapillary_image_id':'m','capture_date':'2024-01-01',
                      'sample_key':f'key{i}'} for i in range(3)}
    banks={}
    for bank,jump in [('7b',900),('aim',1000),('vjepa2',1100)]:
        banks[bank]={f'uid-{i}':[{'image_uid':f'uid-{i}','global_index':BIG+jump+i,
                                 'embedding_file':f'{bank}.pt','file_index':0,
                                 'row_index_in_file':i}] for i in range(2)}
    return captures,rows,views,originals,banks


class CandidateViewsGenerated(unittest.TestCase):
    def test_exact_large_ids_and_separate_bank_indices(self):
        data=generated();out=V.join_generated(*data)
        self.assertEqual(out['diagnostics']['supported_canonical_views'],2)
        self.assertEqual(len(out['rows']),3)
        self.assertEqual(out['views'][0]['capture_id'],BIG)
        self.assertEqual(out['views'][0]['banks']['aim']['global_index'],BIG+1000)
        self.assertNotEqual(out['views'][0]['banks']['aim']['global_index'],out['views'][0]['global_index'])
        self.assertEqual(out['rows'][2]['row_role'],1)
        self.assertFalse(out['rows'][2]['is_supported_population_view'])
        self.assertEqual(out['rows'][0]['usable_bits'],0b111)
        self.assertEqual(out['rows'][0]['original_suffix'],'0_180')

    def test_missing_uid_reported_without_spurious_index_alignment(self):
        data=generated();data[4]['aim'].pop('uid-1')
        out=V.join_generated(*data)
        self.assertEqual(out['diagnostics']['banks']['aim']['missing_uid_count'],1)
        self.assertIsNone(out['views'][1]['banks']['aim'])
        self.assertEqual(out['views'][1]['banks']['7b']['image_uid'],'uid-1')

    def test_duplicate_and_conflicting_native_uid_refused(self):
        data=generated();data[4]['7b']['uid-0'].append(copy.deepcopy(data[4]['7b']['uid-0'][0]))
        with self.assertRaisesRegex(Exception,'duplicate/ambiguous'):
            V.join_generated(*data)
        data=generated();data[4]['7b']['uid-0'][0]['image_uid']='wrong'
        with self.assertRaisesRegex(Exception,'UID/key conflict'):
            V.join_generated(*data)
        data=generated();data[4]['aim']['uid-1'][0]['global_index']=data[4]['aim']['uid-0'][0]['global_index']
        with self.assertRaisesRegex(Exception,'conflicting native global_index'):
            V.join_generated(*data)
        data=generated();data[4]['vjepa2']['uid-1'][0]['row_index_in_file']=0
        with self.assertRaisesRegex(Exception,'conflicting native encoder row'):
            V.join_generated(*data)

    def test_duplicate_and_missing_original_rows_refused(self):
        data=generated();data[3][BIG+1]['image_uid']='uid-0'
        with self.assertRaisesRegex(Exception,'duplicate original image_uid'):
            V.join_generated(*data)
        data=generated();data[3].pop(BIG+2)
        with self.assertRaisesRegex(Exception,'original manifest row missing'):
            V.join_generated(*data)

    def test_every_supported_view_and_archive_row_count_checked(self):
        data=generated();data[2].pop()
        with self.assertRaisesRegex(Exception,'canonical supported views missing'):
            V.join_generated(*data)
        data=generated();data[0][BIG]['n_supported_views']=1
        with self.assertRaisesRegex(Exception,'supported-view accounting conflict'):
            V.join_generated(*data)
        data=generated();data[1][0]['usable_bits']=0b1111
        with self.assertRaisesRegex(Exception,'support bit identity conflict'):
            V.join_generated(*data)
        data=generated();data[1].pop()
        with self.assertRaisesRegex(Exception,'archive-row accounting conflict'):
            V.join_generated(*data)

    def test_role_and_view_identity_conflicts_refused(self):
        data=generated();data[2][0]['global_index']=BIG+2
        with self.assertRaisesRegex(Exception,'not supported canonical row'):
            V.join_generated(*data)
        data=generated();data[2][0]['development_only']=False
        with self.assertRaisesRegex(Exception,'view/capture development_only conflict'):
            V.join_generated(*data)

    def test_generated_pinned_native_scan_establishes_current_sha(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'bank.parquet'
            pq.write_table(pa.table({'global_index':pa.array([0,1],type=pa.int64()),
                                     'image_uid':['wanted','other'],
                                     'embedding_file':['x.pt','x.pt'],
                                     'file_index':pa.array([0,0],type=pa.int64()),
                                     'row_index_in_file':pa.array([0,1],type=pa.int64())}),path)
            blob=path.read_bytes();s=path.stat()
            binding={'path':str(path),'bytes':s.st_size,'mtime_ns':s.st_mtime_ns,
                     'sha256':None,'columns':V.SOURCE_COLUMNS['bank']}
            guard=A.Guard(SimpleNamespace(**V.HARD))
            selected,digest=V._read_projected('7b',binding,{'rows':2},guard,{'wanted'},'image_uid')
            self.assertEqual(len(selected),1)
            self.assertEqual(selected[0]['image_uid'],'wanted')
            self.assertEqual(digest,hashlib.sha256(blob).hexdigest())
            self.assertEqual(guard.hash_bytes,len(blob))
            binding['sha256']='0'*64
            with self.assertRaisesRegex(Exception,'full SHA mismatch'):
                V._read_projected('7b',binding,{'rows':2},A.Guard(SimpleNamespace(**V.HARD)),{'wanted'},'image_uid')

    def test_deterministic_gzip_roundtrip_and_completion_cap(self):
        result={'rows':[{'capture_id':BIG,'usable_bits':(1<<64)-1,'fov':90.0}],
                'views':[{'image_uid':'uid-a','native_row':BIG+1000,'score':0.125}]}
        with tempfile.TemporaryDirectory() as td:
            caps=SimpleNamespace(**V.HARD)
            first=Path(td)/'first';second=Path(td)/'second'
            a=V._publish_outputs(first,result,{'schema':'generated'},A.Guard(caps),caps)
            b=V._publish_outputs(second,result,{'schema':'generated'},A.Guard(caps),caps)
            self.assertEqual(a['output_sha256'],b['output_sha256'])
            self.assertEqual(a['output_bytes'],sum(p.stat().st_size for p in first.iterdir()))
            self.assertTrue((first/'completion.json').is_file())
            for name,records in [('candidate_rows.jsonl.gz',result['rows']),
                                 ('candidate_views.jsonl.gz',result['views'])]:
                self.assertEqual((first/name).read_bytes(),(second/name).read_bytes())
                with gzip.open(first/name,'rt') as f:
                    self.assertEqual([json.loads(line) for line in f],records)
            self.assertFalse((first/'candidate_rows.jsonl').exists())
            compressed=sum((first/name).stat().st_size for name in
                           ('candidate_rows.jsonl.gz','candidate_views.jsonl.gz'))
            small=SimpleNamespace(**{**V.HARD,'max_output_bytes':compressed+1})
            failed=Path(td)/'cap_failure'
            with self.assertRaisesRegex(Exception,'total output including completion exceeds cap'):
                V._publish_outputs(failed,result,{'schema':'generated'},A.Guard(small),small)
            self.assertFalse((failed/'completion.json').exists())
            self.assertTrue((failed/'candidate_rows.jsonl.gz').exists())


if __name__=='__main__':unittest.main()
