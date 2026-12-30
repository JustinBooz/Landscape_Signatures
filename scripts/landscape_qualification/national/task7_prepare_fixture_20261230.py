#!/usr/bin/env python3
"""Bind an observed B4 diagnostic archive to a new, retrospective parity fixture.

This creates input provenance only. It neither computes nor declares parity.
The original October score and the failed teacher-token fixture remain intact.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

REPO=Path('/home/jubooz/landscape_signatures')
ROOT=Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task7_repair_20261230')
CROP=Path('/media/jubooz/EXTERNAL_3/human_study_options_20261009/temporal/receipts/7e510b2a45cec97fef45cd56.json')
SCORE=CROP.parent.parent/'scores/7e510b2a45cec97fef45cd56.json'
DECODER=ROOT/'decoder_standard/receipt.json'
FACES=(1,2,3)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()


def read(path):return json.loads(Path(path).read_text())


def require(ok,message):
    if not ok:raise ValueError(message)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--diagnostic-script',type=Path,required=True)
    p.add_argument('--diagnostic-admission',type=Path,required=True)
    p.add_argument('--monitor-admission',type=Path,required=True)
    p.add_argument('--diagnostic-operation',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    require(not a.output.exists(),'new output directory required')
    admission=read(a.diagnostic_admission)
    monitor=read(a.monitor_admission)
    operation=a.diagnostic_operation
    arrays=operation/'run/arrays.npz';result_path=operation/'run/result.json'
    start_path=operation/'start.json';end_path=operation/'end.json'
    result=read(result_path);start=read(start_path);end=read(end_path)
    require(end.get('exit_code')==0 and end.get('stop_reason') is None and
            end.get('complete_command_measured') is True,'diagnostic did not finish successfully')
    require(admission.get('script_sha256')==sha(a.diagnostic_script),'diagnostic script changed')
    require(admission.get('output')==str(arrays.parent),'diagnostic output changed')
    require(start.get('admission_sha256')==sha(a.monitor_admission) and
            monitor.get('operation_directory')==str(operation) and
            monitor.get('command')==start.get('command') and
            monitor.get('source_sha256',{}).get(str(a.diagnostic_script))==sha(a.diagnostic_script),
            'diagnostic monitor admission changed')
    require(result.get('schema')=='task7_original_tower_diagnostic_result_v1' and
            result.get('arrays_sha256')==sha(arrays),'diagnostic arrays/result mismatch')
    crop=read(CROP);score=read(SCORE);decoder=read(DECODER)
    require(score.get('crop_receipt_sha256')==sha(CROP) and
            score.get('endpoint_id')==crop.get('endpoint_id'),'original score/crop receipt mismatch')
    require([r.get('face') for r in decoder.get('rows',[])]==list(FACES),
            'canonical decoder face set mismatch')
    source_inputs=admission.get('input_sha256',{})
    require(source_inputs.get(str(CROP))==sha(CROP) and
            source_inputs.get(str(SCORE.with_suffix('.npz')))==score.get('scores_sha256') and
            source_inputs.get(str(DECODER))==sha(DECODER),
            'diagnostic source inputs do not bind original score/crop/decoded pixels')
    faces={f['face']:f for f in crop['faces']}
    require(set(faces)=={0,1,2,3},'original four-face crop receipt invalid')
    with np.load(arrays,allow_pickle=False) as opened:
        require('original_b4_patches' in opened.files,'B4 diagnostic member absent')
        patches=opened['original_b4_patches']
    require(patches.shape==(4,1089,1024) and patches.dtype==np.float32 and
            np.isfinite(patches).all(),'B4 diagnostic member shape/dtype invalid')
    pixel_rows=[];binding_rows=[]
    for decoded in decoder['rows']:
        i=decoded['face']
        require(decoded['file_sha256']==faces[i]['crop_sha256'],
                f'same JPEG identity changed in decoder: face {i}')
        pixel_rows.append(dict(face_index=i,crop_file_sha256=decoded['file_sha256'],
                               pixel_sha256=decoded['pixel_sha256']))
        binding_rows.append(dict(face_index=i,member_index=i,
            observation_id=f"{crop['endpoint_id']}:face{i}",
            pixel_sha256=decoded['pixel_sha256'],crop_file_sha256=decoded['file_sha256'],
            array_path=str(arrays),member='original_b4_patches',
            patch_sha256=hashlib.sha256(np.ascontiguousarray(patches[i]).tobytes()).hexdigest()))
    a.output.mkdir(parents=True)
    pixel_path=a.output/'reference_pixels.json'
    pixel_packet=dict(schema='national_ordered_reference_pixels_v1',
        provenance='retrospective_canonical_decode',
        limitation='Reconstructed under the present standard runtime; October score receipt did not record decoded CHW hashes.',
        endpoint_id=score['endpoint_id'],score_receipt_sha256=sha(SCORE),
        crop_receipt_sha256=sha(CROP),decoder_receipt_path=str(DECODER),
        decoder_receipt_sha256=sha(DECODER),rows=pixel_rows)
    pixel_path.write_text(json.dumps(pixel_packet,indent=2,sort_keys=True)+'\n')
    source=dict(schema='task7_original_b4_archive_v1',batch_faces=[0,1,2,3],
        member='original_b4_patches',
        context_face_0=dict(face_index=0,observation_id=f"{crop['endpoint_id']}:face0",
            crop_file_sha256=faces[0]['crop_sha256'],
            patch_sha256=hashlib.sha256(np.ascontiguousarray(patches[0]).tobytes()).hexdigest()),
        arrays=dict(path=str(arrays),sha256=sha(arrays)),
        result=dict(path=str(result_path),sha256=sha(result_path)),
        operation_start=dict(path=str(start_path),sha256=sha(start_path)),
        operation_end=dict(path=str(end_path),sha256=sha(end_path)),
        diagnostic_script_path=str(a.diagnostic_script),diagnostic_script_sha256=sha(a.diagnostic_script),
        diagnostic_admission_path=str(a.diagnostic_admission),
        diagnostic_admission_sha256=sha(a.diagnostic_admission),
        monitor_admission_path=str(a.monitor_admission),
        monitor_admission_sha256=sha(a.monitor_admission))
    binding=dict(schema='national_ordered_parity_input_v2',
        score_receipt_path=str(SCORE),score_receipt_sha256=sha(SCORE),score_receipt=score,
        crop_receipt_sha256=sha(CROP),
        reference_pixels=dict(schema='national_ordered_reference_pixels_v1',
                              path=str(pixel_path),sha256=sha(pixel_path)),
        diagnostic_script_sha256=sha(a.diagnostic_script),
        diagnostic_admission_sha256=sha(a.diagnostic_admission),
        source_archive=source,rows=binding_rows)
    binding_path=a.output/'parity_input_binding_v2.json'
    binding_path.write_text(json.dumps(binding,indent=2,sort_keys=True)+'\n')
    completion=dict(schema='task7_corrected_fixture_preparation_v1',
        source_operation=str(operation),reference_pixels_sha256=sha(pixel_path),
        input_binding_sha256=sha(binding_path),
        claim='New input lineage only; no parity result or October decoded-pixel certificate.')
    (a.output/'preparation.json').write_text(json.dumps(completion,indent=2,sort_keys=True)+'\n')
    print(json.dumps(dict(output=str(a.output),input_binding=str(binding_path),
                          reference_pixels=str(pixel_path)),sort_keys=True),flush=True)


if __name__=='__main__':main()
