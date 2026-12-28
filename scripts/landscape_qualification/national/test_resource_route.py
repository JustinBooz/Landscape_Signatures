"""Generated-only integration tests. No model, image source, weights or GPU."""
import hashlib
import importlib.util
import json
import tempfile
from pathlib import Path
import unittest

import numpy as np

from resource_route import FAMILIES, _admission_has_exact_binding, _decode_bound_crop, _replay_differences, _retain_verification, _row_from_manifest, digest, main, read_one, run_one, write_one


class FakeTower:
    def __init__(self,fw): self.fw=fw;self.calls=0;self.checks=[]
    def forward(self,x,check=False):
        self.calls+=1;self.checks.append(check)
        return self.fw


class FakeEngine:
    def __init__(self,fw,measured=True,counts_override=None):
        self.tower=FakeTower(fw);self.measured=measured;self.calls=0;self.counts_override=counts_override
    def batch(self,chws,rows,check_hooks=False):
        self.calls+=1
        assert check_hooks is True
        assert chws.shape==(1,3,518,518)
        fw=self.tower.forward(chws,check=check_hooks)
        if not self.measured:
            return [{'status':'mask_excluded','observation_id':rows[0]['observation_id'],
                     'pixel_sha256':rows[0]['pixel_sha256'],'E':np.zeros(64,bool)}]
        labels=np.full((4,1089),255,np.uint8)
        for i in range(4): labels[i,:24]=(np.arange(24)+i)%3
        counts=np.stack([np.count_nonzero(labels==j,axis=1) for j in range(8)],axis=1).astype(np.uint16)
        if self.counts_override is not None: counts=self.counts_override
        return [{'status':'measured','observation_id':rows[0]['observation_id'],
                 'pixel_sha256':rows[0]['pixel_sha256'],'labels':labels,'counts':counts,
                 'pp':np.ones((4,8,8),np.float32)/8,
                 'mask_atom_ids':np.arange(8,dtype=np.int32),
                 'mask_atom_values':np.arange(8,dtype=np.float32),
                 'biel_atom_ids':np.arange(8,dtype=np.int32),
                 'biel_atom_values':np.arange(8,dtype=np.float32),
                 'cell_depth':np.ones((33,33),np.float32),
                 'cell_valid':np.ones((33,33),np.float32),
                 'node_dist':np.ones((4,8),np.float32),
                 'part_al_q':np.zeros((4,8,1024),np.int8),
                 'part_raw_q':np.zeros((4,8,1024),np.int8),
                 'global_al':np.zeros(2048,np.float16),
                 'camera':{'crop_hfov_deg':None,'gravity_source':'unavailable'}}]


def fixture():
    chw=np.zeros((3,518,518),np.uint8)
    row={'observation_id':'generated:1','pixel_sha256':hashlib.sha256(chw.tobytes()).hexdigest()}
    base=np.arange(1089,dtype=np.float32)[:,None]*.001+np.arange(1024,dtype=np.float32)[None,:]*.00001
    tokens={layer:(base+layer*.1)[None].copy() for layer in (6,12,18,24)}
    fw={'tokens':tokens,'pt_raw':tokens[24].copy(),'pt_al':(base+.25)[None].copy(),
        'global':np.arange(2048,dtype=np.float32)[None]*.01,
        'cls_raw':np.arange(1024,dtype=np.float32)[None]*.02,
        'hook_rel_err':{layer:0. for layer in tokens}}
    return chw,row,fw


class ResourceRouteTest(unittest.TestCase):
    def test_fixed_four_verification_selection_and_exact_admission(self):
        indices=(0,1,2,3)
        self.assertEqual([_retain_verification(i,0,False) for i in indices],
                         [True,False,False,False])
        self.assertEqual([_retain_verification(i,0,True) for i in indices],
                         [True,True,True,True])
        chw,row,fw=fixture()
        excluded=run_one(FakeEngine(fw,measured=False),chw,row,retain_verification_tokens=True)
        self.assertFalse(any(k.startswith('verification_') for k in excluded))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);admission_path=root/'admission.json'
            asset=root/'assets';receipt=root/'assets_receipt.json'
            cache=root/'cache';manifest=root/'manifest.jsonl';output=root/'output'
            bound={'schema':'resource_route_startup_admission_v1',
                   'implementation_sha256':digest(Path(__file__).with_name('resource_route.py')),
                   'asset_root':str(asset),'assets_receipt':str(receipt),
                   'cache_root':str(cache),'manifest':str(manifest),
                   'card':1,'indices':list(indices),'row_limit':4,
                   'retain_verification_index':0,'retain_verification_all':True,
                   'replay_index':0,'output':str(output)}
            self.assertTrue(_admission_has_exact_binding(bound,bound))
            old=dict(bound);old.pop('retain_verification_all')
            self.assertFalse(_admission_has_exact_binding(old,bound))
            self.assertFalse(_admission_has_exact_binding(dict(bound,retain_verification_all=1),bound))
            admission_path.write_text(json.dumps(old))
            args=['--run','--card','1','--admission',str(admission_path),
                  '--asset-root',str(asset),'--assets-receipt',str(receipt),
                  '--cache-root',str(cache),'--manifest',str(manifest),
                  '--indices','0,1,2,3','--row-limit','4',
                  '--retain-verification-all','--output',str(output)]
            with self.assertRaisesRegex(SystemExit,'admission binding mismatch'):main(args)
            self.assertFalse(output.exists())
            admission_path.write_text(json.dumps(bound))
            self.assertFalse(_admission_has_exact_binding(bound,dict(bound,retain_verification_all=False)))
            args[args.index('0,1,2,3')]='0,1,3,2'
            with self.assertRaisesRegex(SystemExit,'fixed indices'):main(args)
    def test_authentic_attention_counts_adapter_and_refusals(self):
        import torch
        torch.set_num_threads(1)
        path=Path(__file__).resolve().parents[2]/'cloud/biel/teacher_core.py'
        spec=importlib.util.spec_from_file_location('teacher_core_count_fixture',path)
        core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
        chw,row,fw=fixture()
        labels=FakeEngine(fw).batch(chw[None],[row],check_hooks=True)[0]['labels']
        qk=torch.zeros((1,5+1089,1),dtype=torch.float32)
        produced=np.stack([
            core.reduce_attention(qk,qk,1.0,np.where(lab==255,-1,lab.astype(np.int64)))['counts'].numpy()
            for lab in labels
        ])
        self.assertEqual(produced.dtype,np.float32)
        original_bytes=produced.tobytes()
        expected=np.stack([np.count_nonzero(labels==j,axis=1) for j in range(8)],axis=1)
        np.testing.assert_array_equal(produced,expected)
        result=run_one(FakeEngine(fw,counts_override=produced),chw,row)
        self.assertEqual(result['counts'].dtype,np.float32)
        self.assertEqual(result['counts'].tobytes(),original_bytes)
        np.testing.assert_array_equal(result['true_layer_counts'],expected)
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)/'authentic-counts';write_one(result,dest)
            with np.load(dest/'arrays.npz',allow_pickle=False) as z:
                self.assertEqual(z['counts'].dtype,np.float32)
                self.assertEqual(z['counts'].tobytes(),original_bytes)
        for bad,pattern in (
            (lambda x: x.__setitem__((0,0),8.5),'exact integers'),
            (lambda x: x.__setitem__((0,0),np.nan),'finite exact integers'),
            (lambda x: x.__setitem__((0,0),x[0,0]+1),'Part counts disagree'),
        ):
            changed=produced.copy();bad(changed)
            with self.assertRaisesRegex(ValueError,pattern):
                run_one(FakeEngine(fw,counts_override=changed),chw,row)
    def test_one_forward_all_products_and_closed_file_family_check(self):
        chw,row,fw=fixture();engine=FakeEngine(fw)
        result=run_one(engine,chw,row)
        self.assertEqual(engine.calls,1)
        self.assertEqual(engine.tower.calls,1)
        self.assertEqual(engine.tower.checks,[True])
        self.assertEqual(result['dense_global_al_fp32'].dtype,np.float32)
        self.assertEqual(result['dense_cls_raw_fp32'].dtype,np.float32)
        self.assertEqual(result['dense_aligned_part_fp32'].dtype,np.float32)
        self.assertEqual(result['true_layer_part_means'].dtype,np.float32)
        np.testing.assert_array_equal(result['part_al_q'],np.zeros((4,8,1024),np.int8))
        self.assertFalse(np.array_equal(result['dense_raw_part_fp32'][0,0],result['true_layer_part_means'][0,0]))
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)/'one'
            completion,summary=write_one(result,dest)
            reopened,checked=read_one(dest)
            self.assertEqual(completion,reopened)
            self.assertEqual(summary,checked)
            self.assertEqual(set(summary['family_status']),set(FAMILIES))
            self.assertEqual(summary['present_families'],4)
            self.assertEqual(summary['family_status']['ordered_content_configuration'],'missing_national_2112_coordinate_consumer')
            self.assertEqual(summary['true_layer_check']['valid_parts'],12)
            with np.load(dest/'arrays.npz',allow_pickle=False) as z:
                np.testing.assert_array_equal(z['dense_global_al_fp32'],fw['global'][0],strict=True)
                np.testing.assert_array_equal(z['true_layer_part_means'],result['true_layer_part_means'],strict=True)
            with (dest/'metadata.json').open('ab') as f:f.write(b' ')
            with self.assertRaisesRegex(ValueError,'hash mismatch'):read_one(dest)
    def test_mask_excluded_and_forward_restoration(self):
        chw,row,fw=fixture();engine=FakeEngine(fw,measured=False)
        original=engine.tower.forward
        result=run_one(engine,chw,row)
        self.assertEqual(engine.tower.forward,original)
        self.assertEqual(engine.tower.calls,1)
        self.assertEqual(result['engineering_route_status'],'mask_excluded')
        self.assertNotIn('true_layer_part_means',result)
        with tempfile.TemporaryDirectory() as tmp:
            _,summary=write_one(result,Path(tmp)/'excluded')
            self.assertEqual(summary['present_families'],0)
            self.assertTrue(all(v.startswith('missing') for v in summary['family_status'].values()))
    def test_identity_and_output_cap_refusal(self):
        chw,row,fw=fixture();engine=FakeEngine(fw)
        bad=dict(row,pixel_sha256='0'*64)
        with self.assertRaisesRegex(ValueError,'pixel identity'):
            run_one(engine,chw,bad)
        self.assertEqual(engine.tower.calls,0)
        result=run_one(engine,chw,row)
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)/'refused'
            with self.assertRaisesRegex(ValueError,'cap'):
                write_one(result,dest,cap=1)
            self.assertFalse(dest.exists())
            self.assertFalse(any(Path(tmp).glob('*/completion.json')))
    def test_same_forward_verification_tokens_and_replay_gate(self):
        chw,row,fw=fixture();engine=FakeEngine(fw)
        first=run_one(engine,chw,row,retain_verification_tokens=True)
        second=run_one(engine,chw,row)
        self.assertEqual(engine.tower.calls,2)
        self.assertEqual(len([k for k in first if k.startswith('verification_')]),6)
        np.testing.assert_array_equal(first['verification_tokens_l6_fp32'],fw['tokens'][6][0],strict=True)
        differences=_replay_differences(first,second)
        self.assertTrue(differences['dense_global_al_fp32']['bitwise_equal'])
        second['labels']=second['labels'].copy();second['labels'][0,0]=1
        with self.assertRaisesRegex(ValueError,'support/partition'):_replay_differences(first,second)
    def test_bound_crop_hash_before_decode_and_square_crop_fov(self):
        from PIL import Image
        chw,row,fw=fixture()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'crop.jpg'
            Image.fromarray(chw.transpose(1,2,0)).save(path,'JPEG')
            stat=path.stat()
            entry={'crop_path':str(path),'crop_stat_bytes':stat.st_size,
                   'crop_mtime_ns':stat.st_mtime_ns,'crop_inode':stat.st_ino,
                   'crop_sha256_recorded':hashlib.sha256(path.read_bytes()).hexdigest(),
                   'source':'apple','crop_pixels':[518,518],'fov_deg_recorded':66.5,
                   'capture_face_id':'generated:face0','face':0}
            decoded=_decode_bound_crop(entry)
            np.testing.assert_array_equal(decoded,chw)
            converted=_row_from_manifest(entry,decoded)
            self.assertEqual(converted['stored_hfov_deg'],66.5)
            self.assertEqual((converted['stored_width'],converted['stored_height']),(518,518))
            self.assertEqual(converted['fov_source'],'archive_manifest')
            self.assertEqual(converted['metadata_json'],'{}')
            entry['crop_sha256_recorded']='0'*64
            with self.assertRaisesRegex(ValueError,'before decode'):_decode_bound_crop(entry)
    def test_actual_cli_closed_without_admission(self):
        from resource_route import main
        with self.assertRaisesRegex(SystemExit,'all bound arguments required'):
            main(['--run'])


if __name__=='__main__':unittest.main()
