"""Generated runner contracts; no actual arrays, assets, or GPU imports."""
import json
import hashlib
from pathlib import Path
import sys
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
        self.assertIn('four-face numerical batch context',
                      parity.compare_scores(computed,reference,face0_context=True)['excluded_face_0'])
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

    def test_same_jpeg_bytes_do_not_establish_decoded_pixel_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            crop=root/'crop.json'
            crop.write_text(json.dumps(dict(endpoint_id='endpoint',faces=[
                dict(face=i,crop_sha256=f'{i}'*64) for i in range(4)])))
            score=root/'score.json'
            score_body=dict(endpoint_id='endpoint',crop_receipt_sha256=parity.digest(crop))
            score.write_text(json.dumps(score_body))
            decoded=root/'decoded.json'
            decoded.write_text(json.dumps(dict(rows=[dict(face=i,file_sha256=f'{i}'*64,
                pixel_sha256=f'{i}'*64) for i in parity.FACES])))
            reference=root/'reference_pixels.json'
            reference.write_text(json.dumps(dict(
                schema='national_ordered_reference_pixels_v1',
                provenance='retrospective_canonical_decode',endpoint_id='endpoint',
                score_receipt_sha256=parity.digest(score),
                crop_receipt_sha256=parity.digest(crop),
                decoder_receipt_path=str(decoded),decoder_receipt_sha256=parity.digest(decoded),
                rows=[dict(face_index=i,crop_file_sha256=f'{i}'*64,pixel_sha256=f'{i}'*64)
                      for i in parity.FACES])))
            rows=[dict(face_index=i,crop_file_sha256=f'{i}'*64,pixel_sha256=f'{i}'*64)
                  for i in parity.FACES]
            binding=dict(score_receipt_path=str(score),rows=rows,
                reference_pixels=dict(schema='national_ordered_reference_pixels_v1',
                                      path=str(reference),sha256=parity.digest(reference)))
            parity._check_reference_pixels(binding,reference,score_body,crop)
            # JPEG bytes still match exactly, but face 2 was decoded to different
            # RGB pixels in the aligned-patch producer runtime.
            rows[1]['pixel_sha256']='f'*64
            with self.assertRaisesRegex(ValueError,'differs from reference decoded pixels'):
                parity._check_reference_pixels(binding,reference,score_body,crop)

    def test_corrected_b4_archive_requires_exact_source_and_indices(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);run=root/'run';run.mkdir()
            crop=root/'crop.json';crop.write_text(json.dumps(dict(endpoint_id='endpoint',
                faces=[dict(face=i,crop_sha256=f'{i}'*64) for i in range(4)])))
            scores=root/'score.npz';np.savez(scores,scores=np.zeros((4,2112),np.float32))
            score=root/'score.json';score_body=dict(endpoint_id='endpoint',
                crop_receipt_sha256=parity.digest(crop),scores_sha256=parity.digest(scores))
            score.write_text(json.dumps(score_body))
            decoder=root/'decoder.json';decoder.write_text(json.dumps(dict(rows=[
                dict(face=i,file_sha256=f'{i}'*64,pixel_sha256=f'{i}'*64)
                for i in parity.FACES])))
            reference=root/'reference.json';reference.write_text(json.dumps(dict(
                schema='national_ordered_reference_pixels_v1',
                provenance='retrospective_canonical_decode',endpoint_id='endpoint',
                score_receipt_sha256=parity.digest(score),crop_receipt_sha256=parity.digest(crop),
                decoder_receipt_path=str(decoder),decoder_receipt_sha256=parity.digest(decoder),
                rows=[dict(face_index=i,crop_file_sha256=f'{i}'*64,pixel_sha256=f'{i}'*64)
                      for i in parity.FACES])))
            patches=np.zeros((4,1089,1024),np.float32)
            for i in parity.FACES:patches[i,0,0]=i
            arrays=run/'arrays.npz';np.savez(arrays,original_b4_patches=patches)
            result=run/'result.json';result.write_text(json.dumps(dict(
                schema='task7_original_tower_diagnostic_result_v1',
                arrays_sha256=parity.digest(arrays))))
            script=root/'diagnostic.py';script.write_text('pass\n')
            admission=root/'admission.json';admission.write_text(json.dumps(dict(
                runtime_python=str(Path(sys.executable).resolve()),script_sha256=parity.digest(script),
                output=str(run),input_sha256={str(crop):parity.digest(crop),
                    str(scores):parity.digest(scores),str(decoder):parity.digest(decoder)})))
            command=[sys.executable,str(script),'--admission',str(admission)]
            monitor=root/'monitor.json';monitor.write_text(json.dumps(dict(
                operation_directory=str(root),command=command,
                source_sha256={str(script):parity.digest(script)})))
            start=root/'start.json';start.write_text(json.dumps(dict(
                admission_sha256=parity.digest(monitor),command=command)))
            end=root/'end.json';end.write_text(json.dumps(dict(
                exit_code=0,stop_reason=None,complete_command_measured=True)))
            source=dict(schema='task7_original_b4_archive_v1',batch_faces=[0,1,2,3],
                member='original_b4_patches',diagnostic_script_path=str(script),
                context_face_0=dict(face_index=0,observation_id='endpoint:face0',
                    crop_file_sha256='0'*64,
                    patch_sha256=hashlib.sha256(patches[0].tobytes()).hexdigest()),
                diagnostic_script_sha256=parity.digest(script),
                diagnostic_admission_path=str(admission),
                diagnostic_admission_sha256=parity.digest(admission),
                monitor_admission_path=str(monitor),
                monitor_admission_sha256=parity.digest(monitor),
                arrays=dict(path=str(arrays),sha256=parity.digest(arrays)),
                result=dict(path=str(result),sha256=parity.digest(result)),
                operation_start=dict(path=str(start),sha256=parity.digest(start)),
                operation_end=dict(path=str(end),sha256=parity.digest(end)))
            rows=[dict(face_index=i,member_index=i,observation_id=f'endpoint:face{i}',
                pixel_sha256=f'{i}'*64,crop_file_sha256=f'{i}'*64,
                array_path=str(arrays),member='original_b4_patches',
                patch_sha256=hashlib.sha256(patches[i].tobytes()).hexdigest())
                for i in parity.FACES]
            binding=dict(schema='national_ordered_parity_input_v2',
                score_receipt_path=str(score),score_receipt_sha256=parity.digest(score),
                crop_receipt_sha256=parity.digest(crop),
                reference_pixels=dict(schema='national_ordered_reference_pixels_v1',
                                      path=str(reference),sha256=parity.digest(reference)),
                diagnostic_script_sha256=parity.digest(script),
                diagnostic_admission_sha256=parity.digest(admission),
                source_archive=source,rows=rows)
            parity._check_reference_pixels(binding,reference,score_body,crop)
            self.assertEqual(parity._read_corrected_inputs(binding,score_body,crop),rows)
            np.testing.assert_array_equal(parity._load_corrected_aligned(binding),patches)
            rows[0]['member_index']=0
            with self.assertRaisesRegex(ValueError,'corrected three-view indices'):
                parity._read_corrected_inputs(binding,score_body,crop)
            rows[0]['member_index']=1;rows[0]['patch_sha256']='f'*64
            with self.assertRaisesRegex(ValueError,'corrected patch digest'):
                parity._load_corrected_aligned(binding)

    def test_b4_scoring_context_is_sliced_only_for_primary_comparison(self):
        full=dict(scores=np.zeros((4,2112),np.float32),
                  native_scores=np.zeros((4,2112),np.float64),
                  support_bits=np.array([1,2,3,4],np.uint64),
                  evidence=np.zeros((4,64,2),np.float16),
                  supported=np.array([0,1,2,3],np.int64),
                  aligned_patch_sha256=('a','b','c','d'),
                  view_ids=('face0','face1','face2','face3'))
        primary=parity._primary_from_b4(full)
        self.assertEqual(primary['scores'].shape,(3,2112))
        self.assertEqual(primary['support_bits'].tolist(),[2,3,4])
        self.assertEqual(primary['supported'].tolist(),[0,1,2])
        self.assertEqual(primary['aligned_patch_sha256'],('b','c','d'))
        self.assertEqual(full['supported'].tolist(),[0,1,2,3])


if __name__=='__main__':unittest.main()
