"""Generated runner contracts; no actual arrays, assets, or GPU imports."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import national_ordered_parity as parity


class ParityTests(unittest.TestCase):
    def test_comparison_known_answers_and_support_gate(self):
        reference=dict(scores=np.ones((3,2112),np.float32),
                       support_bits=np.array([1,2,3],np.uint64),
                       supported=np.array([0,1,2]))
        computed=dict(scores=reference['scores'].copy(),
                      support_bits=reference['support_bits'].copy(),
                      supported=reference['supported'].copy())
        exact=parity.compare_scores(computed,reference)
        self.assertTrue(exact['passed'])
        self.assertTrue(all(row['bitwise_equal'] for row in exact['rows']))
        self.assertIn('not supplied',exact['excluded_face_0'])
        computed['scores'][0,0]+=np.float32(5e-7)
        self.assertTrue(parity.compare_scores(computed,reference)['passed'])
        computed['scores'][0,0]=np.float32(1.01)
        self.assertFalse(parity.compare_scores(computed,reference)['passed'])
        computed['scores']=reference['scores'].copy()
        computed['support_bits'][1]=4
        self.assertFalse(parity.compare_scores(computed,reference)['passed'])
        computed['support_bits']=reference['support_bits'].copy()
        computed['supported']=np.array([0,2])
        self.assertFalse(parity.compare_scores(computed,reference)['passed'])
        computed['supported']=reference['supported'].copy()
        computed['scores'][2,5]=np.nan
        self.assertFalse(parity.compare_scores(computed,reference)['passed'])

    def test_exact_admission_and_canonical_role_order(self):
        parity.exact_admission({'flag':True,'count':3,'extra':'bound'},
                               {'flag':True,'count':3})
        with self.assertRaisesRegex(ValueError,'flag'):
            parity.exact_admission({'flag':1,'count':3},{'flag':True})
        with self.assertRaisesRegex(ValueError,'actual_authorized'):
            parity.exact_admission({'actual_authorized':False},
                                   {'actual_authorized':True})
        with self.assertRaisesRegex(ValueError,'purpose'):
            parity.exact_admission({'actual_authorized':True,'purpose':'scientific_evidence'},
                                   {'actual_authorized':True,
                                    'purpose':'development_resource_timing_only'})
        atom=np.arange(32768,dtype=np.int64)
        names=np.full(32768,parity.ROLE_NAMES[0],dtype=object)
        names[0]=parity.ROLE_NAMES[4]
        role=parity.role_vector({'atom':atom,'corrected_role':names})
        self.assertEqual(role.dtype,np.uint8)
        self.assertEqual(role[[0,1]].tolist(),[4,0])
        with self.assertRaisesRegex(ValueError,'atom identities'):
            parity.role_vector({'atom':atom[::-1],'corrected_role':names})
        names[1]='unknown'
        with self.assertRaisesRegex(ValueError,'unknown canonical role'):
            parity.role_vector({'atom':atom,'corrected_role':names})

    def test_bound_fixed_rows_and_closed_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            crop_dir=root/'receipts';crop_dir.mkdir()
            crop_path=crop_dir/'crop.json'
            crop={'endpoint_id':'generated:endpoint',
                  'faces':[{'face':i,'crop':f'crops/face{i}.jpg',
                            'crop_sha256':str(i)*64} for i in range(4)]}
            crop_path.write_text(json.dumps(crop))
            crop_sha=parity.digest(crop_path)
            score_receipt={'supported_views':4,'crop_receipt_sha256':crop_sha,
                           'endpoint_id':crop['endpoint_id']}
            receipt=root/'score.json';receipt.write_text(json.dumps(score_receipt))
            source_rows=[dict(index=0,status='mask_excluded')]
            manifest=[dict(capture_face_id='excluded',face=0)]
            rows=[]
            for face in parity.FACES:
                folder=root/f'view_{face}';folder.mkdir()
                np.savez(folder/'arrays.npz',verification_pt_al_fp32=np.zeros(1,np.float32))
                identity=f'generated:face{face}';pixel=str(face)*64
                metadata={'observation_id':identity,'pixel_sha256':pixel}
                (folder/'metadata.json').write_text(json.dumps(metadata))
                array_sha=parity.digest(folder/'arrays.npz')
                metadata_sha=parity.digest(folder/'metadata.json')
                completion={'source_status':'measured',
                            'files_sha256':{'arrays.npz':array_sha,'metadata.json':metadata_sha}}
                (folder/'completion.json').write_text(json.dumps(completion))
                completion_sha=parity.digest(folder/'completion.json')
                source_rows.append(dict(index=face,status='measured',observation_id=identity,
                                        pixel_sha256=pixel,completion_sha256=completion_sha))
                manifest.append(dict(capture_face_id=identity,face=face,
                                     endpoint_id=crop['endpoint_id'],
                                     score_receipt_sha256=parity.digest(receipt),
                                     crop_receipt_sha256=crop_sha,
                                     crop_receipt_path=str(crop_path),
                                     crop_sha256_recorded=str(face)*64,
                                     crop_path=str(root/f'crops/face{face}.jpg')))
                rows.append(dict(manifest_index=face,face_index=face,observation_id=identity,
                                 pixel_sha256=pixel,directory=str(folder),
                                 completion_sha256=completion_sha,
                                 metadata_sha256=metadata_sha,
                                 array_path=str(folder/'arrays.npz'),
                                 array_bytes=(folder/'arrays.npz').stat().st_size,
                                 array_sha256=array_sha,member='verification_pt_al_fp32'))
                rows[-1].update(crop_receipt_path=str(crop_path),
                                crop_receipt_sha256=crop_sha,
                                crop_file_sha256=str(face)*64)
            manifest_path=root/'manifest.jsonl'
            manifest_path.write_text(''.join(json.dumps(x)+'\n' for x in manifest))
            binding={'rows':rows,'score_receipt_path':str(receipt),
                     'score_receipt_sha256':parity.digest(receipt)}
            source_completion={'schema':'resource_route_startup_v1','rows':source_rows}
            self.assertEqual(parity._read_bound_inputs(binding,source_completion,
                                                       manifest_path,score_receipt,crop_path),rows)
            old=rows[0]['crop_file_sha256'];rows[0]['crop_file_sha256']='x'*64
            with self.assertRaisesRegex(ValueError,'per-face crop identity'):
                parity._read_bound_inputs(binding,source_completion,manifest_path,
                                          score_receipt,crop_path)
            rows[0]['crop_file_sha256']=old
            old=rows[0]['crop_receipt_path'];rows[0]['crop_receipt_path']=str(root/'stale.json')
            with self.assertRaisesRegex(ValueError,'per-face crop identity'):
                parity._read_bound_inputs(binding,source_completion,manifest_path,
                                          score_receipt,crop_path)
            rows[0]['crop_receipt_path']=old
            with self.assertRaisesRegex(ValueError,'retained aligned tensor invalid'):
                parity._load_aligned(rows)
            comparison={'passed':False,'rows':[{'face_index':1,'passed':False}]}
            arrays={'computed_scores':np.array([[np.nan,1.]],np.float32),
                    'computed_bits':np.array([1],np.uint64)}
            output=root/'result'
            completion=parity._write_closed(output,arrays,comparison,{'fixture':'generated'})
            self.assertFalse(completion['comparison_passed'])
            self.assertEqual(parity.digest(output/'arrays.npz'),
                             completion['files_sha256']['arrays.npz'])
            rows[1]['pixel_sha256']='bad'
            with self.assertRaisesRegex(ValueError,'fixed observation/pixel identity'):
                parity._read_bound_inputs(binding,source_completion,manifest_path,
                                          score_receipt,crop_path)


if __name__=='__main__':unittest.main()
