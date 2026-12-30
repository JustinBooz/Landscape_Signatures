#!/usr/bin/env python3
"""Root-admitted, bounded parity of three retained aligned views and cached scores.

This module never decodes an image or builds a vision tower. The actual CLI is
closed unless a root admission binds its code, exact source files and output.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from national_ordered_from_tokens import score_from_aligned_patches

FACES=(1,2,3)
ROLE_NAMES=('landscape-consistent','capture-consistent','mixed',
            'tunnel-associated','weak or uncertain')
OUTPUT_CAP=16<<20
_CARD_LOCKS=[]  # Keep the shared GPU lock until interpreter/CUDA process exit.
SOURCE_MODULES=(
    'scripts/landscape_qualification/national/national_ordered_from_tokens.py',
    'scripts/biel_visual_graph/teacher_local.py',
    'scripts/one_off/score_study_temporal_images_20261009.py',
    'scripts/archive_ingestion/extract_vitl_patch_stream.py',
    'graph_pipeline/s36_region_sae.py',
    'graph_pipeline/explanatory_axes/multilevel/model.py',
    'graph_pipeline/explanatory_axes/multilevel/schema.py',
    'scripts/one_off/build_exterior_mask_v1.py',
    'scripts/one_off/build_exterior_part_evidence_ledger.py',
    'scripts/one_off/diagnose_exterior_region_atom_roles.py',
)


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()


def read_json(path, cap=1<<20):
    path=Path(path)
    if path.stat().st_size>cap:raise ValueError(f'oversize JSON: {path}')
    return json.loads(path.read_text())


def exact_admission(admission, expected):
    """All required values, including booleans, must be exact; extra policy is okay."""
    if not isinstance(admission,dict):raise ValueError('root admission object required')
    for key,value in expected.items():
        if key not in admission or type(admission[key]) is not type(value) or admission[key]!=value:
            raise ValueError(f'root admission mismatch: {key}')


def _stat_record(path):
    path=Path(path)
    st=path.stat()
    return dict(resolved_path=str(path.resolve()),size=st.st_size,inode=st.st_ino,
                mtime_ns=st.st_mtime_ns,ctime_ns=st.st_ctime_ns)


def check_asset_stats(binding):
    """The seven hashes were established in the retained receipt; guard bytes on load."""
    entries=binding.get('entries')
    if not isinstance(entries,list) or len(entries)!=7:
        raise ValueError('seven bound canonical assets required')
    for entry in entries:
        if (entry.get('match') is not True or
                entry.get('observed_sha256')!=entry.get('declared_sha256') or
                _stat_record(entry['path'])!=entry.get('post_stat')):
            raise ValueError(f'canonical asset identity changed: {entry.get("path")}')
    return {Path(e['path']).name:e for e in entries}


def _asset(entries, suffix, purpose=None):
    hits=[e for e in entries if str(e['path']).endswith(suffix)
          and (purpose is None or e.get('purpose')==purpose)]
    if len(hits)!=1:raise ValueError(f'canonical asset not uniquely bound: {suffix}')
    return Path(hits[0]['path'])


def role_vector(table):
    """Canonical NAMES order; no anchor table or atom_fields side read."""
    atom=np.asarray(table['atom'])
    label=np.asarray(table['corrected_role'])
    if (atom.shape!=(32768,) or label.shape!=(32768,) or
            atom.dtype.kind not in 'iu' or
            not np.array_equal(atom,np.arange(32768))):
        raise ValueError('canonical atom identities not exactly 0..32767')
    try:return np.asarray([ROLE_NAMES.index(x) for x in label],np.uint8)
    except ValueError as exc:raise ValueError('unknown canonical role') from exc


def compare_scores(computed, reference, faces=FACES, face0_context=False):
    """Fixed engineering gate and diagnostics, with support checked first."""
    faces=tuple(faces)
    got=np.asarray(computed['scores'])
    ref=np.asarray(reference['scores'])
    bits=np.asarray(computed['support_bits'])
    rbits=np.asarray(reference['support_bits'])
    supported=set(int(i) for i in np.asarray(computed['supported']))
    rsupported=set(int(i) for i in np.asarray(reference['supported']))
    if (got.shape!=(len(faces),2112) or ref.shape!=got.shape or
            got.dtype!=np.float32 or ref.dtype!=np.float32 or
            bits.shape!=(len(faces),) or rbits.shape!=bits.shape or
            bits.dtype!=np.uint64 or rbits.dtype!=np.uint64):
        raise ValueError('score/reference shape or dtype mismatch')
    if any(i<0 or i>=len(faces) for i in supported|rsupported):
        raise ValueError('support indices outside compared faces')
    rows=[]
    for i,face in enumerate(faces):
        g,r=got[i],ref[i]
        finite_match=bool(np.array_equal(np.isfinite(g),np.isfinite(r)))
        support_match=(i in supported)==(i in rsupported)
        bits_match=bool(bits[i]==rbits[i])
        both_finite=bool(np.isfinite(g).all() and np.isfinite(r).all())
        if both_finite:
            delta=g.astype(np.float64)-r.astype(np.float64)
            maxerr=float(np.max(np.abs(delta)))
            magnitude=float(np.max(np.abs(r)))
            rel=float(np.linalg.norm(delta)/max(np.linalg.norm(r.astype(np.float64)),
                                                np.finfo(np.float64).tiny))
            bitwise=bool(g.tobytes()==r.tobytes())
            threshold=1e-6*max(1.0,magnitude)
            numerical_pass=maxerr<=threshold
        else:
            maxerr=magnitude=rel=threshold=None
            bitwise=False
            numerical_pass=False
        passed=bool(finite_match and support_match and bits_match and both_finite and numerical_pass)
        rows.append(dict(face_index=face,computed_supported=i in supported,
                         reference_supported=i in rsupported,
                         support_bits_match=bits_match,finite_pattern_match=finite_match,
                         bitwise_equal=bitwise,max_abs_error=maxerr,
                         reference_max_abs=magnitude,relative_l2=rel,
                         threshold=threshold,passed=passed))
    return dict(schema='national_ordered_parity_comparison_v1',faces=list(faces),
                excluded_face_0=('supplied as original four-face numerical batch context; excluded from primary evaluation'
                                 if face0_context else 'not supplied to bridge; no all-four parity claim'),
                tolerance_rule='max_abs_error <= 1e-6 * max(1, reference_max_abs)',
                rows=rows,passed=all(x['passed'] for x in rows))


def _read_bound_inputs(binding, source_completion, manifest_path, score_receipt,
                       crop_receipt_path):
    """Verify every retained row and archive before decoding any aligned tensor."""
    rows=binding.get('rows')
    if (not isinstance(rows,list) or len(rows)!=3 or
            tuple(r.get('manifest_index') for r in rows)!=FACES or
            tuple(r.get('face_index') for r in rows)!=FACES):
        raise ValueError('fixed three-view binding mismatch')
    if source_completion.get('schema')!='resource_route_startup_v1':
        raise ValueError('source completion schema mismatch')
    by_index={r['index']:r for r in source_completion['rows']}
    if (len(source_completion['rows'])!=4 or set(by_index)!={0,1,2,3} or
            by_index[0]['status']!='mask_excluded'):
        raise ValueError('source four-view status mismatch')
    # Four bound lines only; manifest hash has already been checked in admission.
    with Path(manifest_path).open() as stream:
        selected=[json.loads(next(stream)) for _ in range(4)]
    score_path=Path(binding['score_receipt_path'])
    if digest(score_path)!=binding['score_receipt_sha256'] or read_json(score_path)!=score_receipt:
        raise ValueError('cached score receipt changed')
    if score_receipt.get('supported_views')!=4:
        raise ValueError('cached four-face receipt changed')
    crop_receipt_path=Path(crop_receipt_path)
    crop_sha=digest(crop_receipt_path)
    crop=read_json(crop_receipt_path)
    faces=crop.get('faces')
    if (crop_sha!=score_receipt.get('crop_receipt_sha256') or
            crop.get('endpoint_id')!=score_receipt.get('endpoint_id') or
            not isinstance(faces,list) or len(faces)!=4 or
            {f.get('face') for f in faces}!={0,1,2,3}):
        raise ValueError('cached crop receipt identity mismatch')
    by_face={f['face']:f for f in faces}
    for row in rows:
        i=row['manifest_index'];src=by_index[i];m=selected[i];face=by_face[i]
        if (src.get('status')!='measured' or
                src.get('observation_id')!=row['observation_id'] or
                src.get('pixel_sha256')!=row['pixel_sha256'] or
                src.get('completion_sha256')!=row['completion_sha256'] or
                m.get('capture_face_id')!=row['observation_id'] or
                m.get('face')!=i or
                m.get('endpoint_id')!=crop['endpoint_id'] or
                m.get('score_receipt_sha256')!=binding['score_receipt_sha256'] or
                m.get('crop_receipt_sha256')!=score_receipt['crop_receipt_sha256']):
            raise ValueError(f'fixed observation/pixel identity mismatch: {i}')
        if (row.get('crop_receipt_path')!=str(crop_receipt_path) or
                m.get('crop_receipt_path')!=str(crop_receipt_path) or
                row.get('crop_receipt_sha256')!=crop_sha or
                m.get('crop_receipt_sha256')!=crop_sha or
                row.get('crop_file_sha256')!=face.get('crop_sha256') or
                m.get('crop_sha256_recorded')!=face.get('crop_sha256') or
                m.get('crop_path')!=str(crop_receipt_path.parent.parent/face.get('crop',''))):
            raise ValueError(f'fixed per-face crop identity mismatch: {i}')
        directory=Path(row['directory'])
        if (directory/'arrays.npz'!=Path(row['array_path']) or
                digest(directory/'completion.json')!=row['completion_sha256'] or
                digest(directory/'metadata.json')!=row['metadata_sha256'] or
                Path(row['array_path']).stat().st_size!=row['array_bytes'] or
                digest(row['array_path'])!=row['array_sha256']):
            raise ValueError(f'fixed archive identity mismatch: {i}')
        completion=read_json(directory/'completion.json')
        metadata=read_json(directory/'metadata.json')
        if (completion.get('source_status')!='measured' or
                completion['files_sha256'].get('arrays.npz')!=row['array_sha256'] or
                completion['files_sha256'].get('metadata.json')!=row['metadata_sha256'] or
                metadata.get('observation_id')!=row['observation_id'] or
                metadata.get('pixel_sha256')!=row['pixel_sha256']):
            raise ValueError(f'fixed row completion mismatch: {i}')
    return rows


def _load_aligned(rows):
    arrays=[]
    for row in rows:
        if row.get('member')!='verification_pt_al_fp32':
            raise ValueError('wrong retained tensor member')
        with np.load(row['array_path'],allow_pickle=False) as opened:
            if row['member'] not in opened.files:raise ValueError('retained tensor absent')
            a=opened[row['member']]
        if a.shape!=(1089,1024) or a.dtype!=np.float32 or not np.isfinite(a).all():
            raise ValueError('retained aligned tensor invalid')
        arrays.append(a)
    return np.stack(arrays)


def _check_reference_pixels(binding, reference_pixels_path, score_receipt, crop_receipt_path):
    """Bind retrospective canonical CHW identities, without decoding in scorer.

    The October score receipt binds JPEG files, not decoded pixels. This receipt
    records a later canonical decode and must not be described as an October
    producer record. A matching JPEG hash alone cannot establish pixel identity.
    """
    declared=binding.get('reference_pixels')
    if not isinstance(declared,dict) or declared.get('schema')!='national_ordered_reference_pixels_v1':
        raise ValueError('reference pixel binding required')
    path=Path(reference_pixels_path)
    if str(path)!=declared.get('path') or digest(path)!=declared.get('sha256'):
        raise ValueError('reference pixel receipt identity mismatch')
    packet=read_json(path)
    decoder_path=packet.get('decoder_receipt_path')
    if (not isinstance(decoder_path,str) or
            digest(decoder_path)!=packet.get('decoder_receipt_sha256')):
        raise ValueError('reference decoder receipt identity mismatch')
    decoded=read_json(decoder_path)
    crop=read_json(crop_receipt_path)
    crop_sha=digest(crop_receipt_path)
    score_path=Path(binding['score_receipt_path'])
    if (packet.get('schema')!='national_ordered_reference_pixels_v1' or
            packet.get('provenance')!='retrospective_canonical_decode' or
            packet.get('score_receipt_sha256')!=digest(score_path) or
            packet.get('crop_receipt_sha256')!=crop_sha or
            score_receipt.get('crop_receipt_sha256')!=crop_sha or
            packet.get('endpoint_id')!=score_receipt.get('endpoint_id')):
        raise ValueError('reference pixel score/crop lineage mismatch')
    entries=packet.get('rows')
    faces=crop.get('faces')
    if (not isinstance(entries,list) or len(entries)!=3 or
            [x.get('face_index') for x in entries]!=list(FACES) or
            not isinstance(faces,list) or len(faces)!=4 or
            {x.get('face') for x in faces}!={0,1,2,3}):
        raise ValueError('reference pixel face set mismatch')
    crop_by_face={x['face']:x for x in faces}
    for entry in entries:
        i=entry['face_index']
        pixel=entry.get('pixel_sha256')
        decoder_row=next((r for r in decoded.get('rows',[]) if r.get('face')==i),None)
        if (not isinstance(pixel,str) or len(pixel)!=64 or
                entry.get('crop_file_sha256')!=crop_by_face[i].get('crop_sha256') or
                not isinstance(decoder_row,dict) or
                decoder_row.get('pixel_sha256')!=pixel or
                decoder_row.get('file_sha256')!=entry['crop_file_sha256']):
            raise ValueError(f'reference pixel/crop identity mismatch: {i}')
    rows=binding.get('rows')
    if not isinstance(rows,list) or len(rows)!=3:
        raise ValueError('fixed three-view binding mismatch')
    for entry,row in zip(entries,rows):
        if (row.get('face_index')!=entry['face_index'] or
                row.get('pixel_sha256')!=entry['pixel_sha256'] or
                row.get('crop_file_sha256')!=entry['crop_file_sha256']):
            raise ValueError(f'bound aligned input differs from reference decoded pixels: {entry["face_index"]}')
    return packet


def _read_corrected_inputs(binding, score_receipt, crop_receipt_path):
    """Verify a new B4 original-tower archive before decoding its FP32 member."""
    if binding.get('schema')!='national_ordered_parity_input_v2':
        raise ValueError('corrected input schema mismatch')
    rows=binding.get('rows')
    if (not isinstance(rows,list) or len(rows)!=3 or
            [r.get('face_index') for r in rows]!=list(FACES) or
            [r.get('member_index') for r in rows]!=list(FACES)):
        raise ValueError('corrected three-view indices mismatch')
    source=binding.get('source_archive')
    if (not isinstance(source,dict) or source.get('schema')!='task7_original_b4_archive_v1' or
            source.get('batch_faces')!=[0,1,2,3] or
            source.get('member')!='original_b4_patches'):
        raise ValueError('original four-face tower context required')
    context=source.get('context_face_0')
    if (not isinstance(context,dict) or context.get('face_index')!=0 or
            not isinstance(context.get('patch_sha256'),str) or
            len(context['patch_sha256'])!=64):
        raise ValueError('original face-0 scoring context required')
    for key in ('arrays','result','operation_start','operation_end'):
        record=source.get(key)
        if (not isinstance(record,dict) or not isinstance(record.get('path'),str) or
                digest(record['path'])!=record.get('sha256')):
            raise ValueError(f'corrected source {key} identity mismatch')
    result=read_json(source['result']['path'])
    start=read_json(source['operation_start']['path'])
    end=read_json(source['operation_end']['path'])
    script_path=source.get('diagnostic_script_path')
    admission_path=source.get('diagnostic_admission_path')
    monitor_path=source.get('monitor_admission_path')
    if (not isinstance(script_path,str) or not isinstance(admission_path,str) or
            not isinstance(monitor_path,str) or
            digest(script_path)!=source.get('diagnostic_script_sha256') or
            digest(admission_path)!=source.get('diagnostic_admission_sha256') or
            digest(monitor_path)!=source.get('monitor_admission_sha256')):
        raise ValueError('corrected source script/admission identity mismatch')
    diagnostic_admission=read_json(admission_path)
    monitor_admission=read_json(monitor_path)
    command=start.get('command')
    command_ok=(isinstance(command,list) and len(command)==4 and
                str(Path(command[0]).resolve())==diagnostic_admission.get('runtime_python') and
                command[1:]==[script_path,'--admission',admission_path])
    pixel_packet=read_json(binding['reference_pixels']['path'])
    source_inputs=diagnostic_admission.get('input_sha256',{})
    original_scores=Path(binding['score_receipt_path']).with_suffix('.npz')
    if (result.get('schema')!='task7_original_tower_diagnostic_result_v1' or
            result.get('arrays_sha256')!=source['arrays']['sha256'] or
            end.get('exit_code')!=0 or end.get('stop_reason') is not None or
            end.get('complete_command_measured') is not True or
            start.get('admission_sha256')!=source['monitor_admission_sha256'] or
            not command_ok or
            monitor_admission.get('command')!=command or
            monitor_admission.get('source_sha256',{}).get(script_path)!=source['diagnostic_script_sha256'] or
            monitor_admission.get('operation_directory')!=str(Path(source['operation_start']['path']).parent) or
            diagnostic_admission.get('script_sha256')!=source['diagnostic_script_sha256'] or
            diagnostic_admission.get('output')!=str(Path(source['arrays']['path']).parent) or
            source_inputs.get(str(crop_receipt_path))!=digest(crop_receipt_path) or
            source_inputs.get(str(original_scores))!=score_receipt.get('scores_sha256') or
            source_inputs.get(pixel_packet.get('decoder_receipt_path'))!=pixel_packet.get('decoder_receipt_sha256') or
            source.get('diagnostic_script_sha256')!=binding.get('diagnostic_script_sha256') or
            source.get('diagnostic_admission_sha256')!=binding.get('diagnostic_admission_sha256')):
        raise ValueError('corrected source diagnostic provenance mismatch')
    if (binding.get('score_receipt_sha256')!=digest(binding['score_receipt_path']) or
            read_json(binding['score_receipt_path'])!=score_receipt or
            binding.get('crop_receipt_sha256')!=digest(crop_receipt_path) or
            score_receipt.get('crop_receipt_sha256')!=binding['crop_receipt_sha256']):
        raise ValueError('corrected original score/crop identity mismatch')
    crop=read_json(crop_receipt_path)
    faces={f['face']:f for f in crop['faces']}
    if set(faces)!={0,1,2,3} or crop.get('endpoint_id')!=score_receipt.get('endpoint_id'):
        raise ValueError('corrected original four-face crop identity mismatch')
    if (context.get('observation_id')!=f"{crop['endpoint_id']}:face0" or
            context.get('crop_file_sha256')!=faces[0]['crop_sha256']):
        raise ValueError('original face-0 crop context mismatch')
    for row in rows:
        i=row['face_index']
        if (row.get('observation_id')!=f"{crop['endpoint_id']}:face{i}" or
                row.get('crop_file_sha256')!=faces[i]['crop_sha256'] or
                row.get('array_path')!=source['arrays']['path'] or
                row.get('member')!='original_b4_patches' or
                not isinstance(row.get('patch_sha256'),str) or len(row['patch_sha256'])!=64):
            raise ValueError(f'corrected row identity mismatch: {i}')
    return rows


def _load_corrected_aligned(binding):
    source=binding['source_archive'];rows=binding['rows']
    with np.load(source['arrays']['path'],allow_pickle=False) as opened:
        if source['member'] not in opened.files:raise ValueError('corrected aligned tensor absent')
        all_patches=opened[source['member']]
    if (all_patches.shape!=(4,1089,1024) or all_patches.dtype!=np.float32 or
            not np.isfinite(all_patches).all()):
        raise ValueError('corrected B4 aligned tensor invalid')
    patches=all_patches.copy()
    if hashlib.sha256(np.ascontiguousarray(patches[0]).tobytes()).hexdigest()!=source['context_face_0']['patch_sha256']:
        raise ValueError('corrected face-0 patch digest mismatch')
    for row,patch in zip(rows,patches[1:]):
        if hashlib.sha256(np.ascontiguousarray(patch).tobytes()).hexdigest()!=row['patch_sha256']:
            raise ValueError(f'corrected patch digest mismatch: {row["face_index"]}')
    return patches


def _primary_from_b4(result):
    """Slice only after the original four-face scoring call has completed."""
    if (np.asarray(result['scores']).shape!=(4,2112) or
            np.asarray(result['support_bits']).shape!=(4,) or
            np.asarray(result['evidence']).shape!=(4,64,2) or
            np.asarray(result['native_scores']).shape!=(4,2112)):
        raise ValueError('four-face scoring result required')
    out=dict(result)
    for key in ('scores','native_scores','support_bits','evidence'):
        out[key]=np.asarray(result[key])[1:].copy()
    out['aligned_patch_sha256']=tuple(result['aligned_patch_sha256'][1:])
    out['supported']=np.asarray([int(i)-1 for i in result['supported'] if int(i)>0],np.int64)
    return out


def _write_closed(output, arrays, comparison, metadata):
    writer_start=time.monotonic()
    output=Path(output)
    if output.exists():raise FileExistsError('new output directory required')
    if any(v.dtype.hasobject for v in arrays.values()):raise ValueError('object output refused')
    output.mkdir(parents=True)
    np.savez(output/'arrays.npz',**arrays)
    for name,obj in (('comparison.json',comparison),('metadata.json',metadata)):
        (output/name).write_text(json.dumps(obj,sort_keys=True,allow_nan=False)+'\n')
    if sum(p.stat().st_size for p in output.iterdir())>OUTPUT_CAP:
        raise ValueError('parity output cap exceeded before completion')
    with np.load(output/'arrays.npz',allow_pickle=False) as opened:
        if set(opened.files)!=set(arrays):raise ValueError('closed-file keys mismatch')
        for name,value in arrays.items():
            got=opened[name]
            if got.dtype!=value.dtype or got.shape!=value.shape or got.tobytes()!=value.tobytes():
                raise ValueError('closed-file array mismatch')
    if read_json(output/'comparison.json')!=comparison or read_json(output/'metadata.json')!=metadata:
        raise ValueError('closed-file JSON mismatch')
    hashes={name:digest(output/name) for name in ('arrays.npz','comparison.json','metadata.json')}
    completion=dict(schema='national_ordered_parity_v1',files_sha256=hashes,
                    comparison_passed=comparison['passed'],
                    writer_and_readback_seconds=time.monotonic()-writer_start)
    # Completion is published only after the final total size is known.
    body=json.dumps(completion,sort_keys=True)+'\n'
    if sum(p.stat().st_size for p in output.iterdir())+len(body.encode())>OUTPUT_CAP:
        raise ValueError('parity output cap exceeded incl completion')
    (output/'completion.json').write_text(body)
    return completion


def _load_reference(path):
    with np.load(path,allow_pickle=False) as opened:
        if not {'scores','support_bits','evidence','supported'}<=set(opened.files):
            raise ValueError('cached score members absent')
        scores=opened['scores'];bits=opened['support_bits']
        evidence=opened['evidence'];supported=opened['supported']
    if (scores.shape!=(4,2112) or scores.dtype!=np.float32 or
            bits.shape!=(4,) or bits.dtype!=np.uint64 or
            evidence.shape!=(4,64,2) or evidence.dtype!=np.float16 or
            supported.shape!=(4,) or supported.dtype.kind not in 'iu' or
            not np.array_equal(supported,np.arange(4))):
        raise ValueError('cached score shape/dtype mismatch')
    return dict(scores=scores[list(FACES)].copy(),support_bits=bits[list(FACES)].copy(),
                evidence=evidence[list(FACES)].copy(),
                supported=np.asarray([j for j,i in enumerate(FACES) if i in set(supported)],np.int64))


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',action='store_true')
    p.add_argument('--admission',type=Path)
    p.add_argument('--design',type=Path)
    p.add_argument('--input-binding',type=Path)
    p.add_argument('--asset-binding',type=Path)
    p.add_argument('--source-completion',type=Path)
    p.add_argument('--source-manifest',type=Path)
    p.add_argument('--score-inputs',type=Path)
    p.add_argument('--crop-receipt',type=Path)
    p.add_argument('--reference-pixels',type=Path)
    p.add_argument('--cache-root',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--card',type=int,default=1)
    a=p.parse_args(argv)
    if not a.run:
        print('actual closed: --run requires exact root admission and all named paths');return 0
    paths=('admission','design','input_binding','asset_binding','score_inputs',
           'crop_receipt','reference_pixels','cache_root','output')
    if any(getattr(a,k) is None for k in paths):raise ValueError('all bound paths required')
    if a.card!=1 or a.output.exists() or a.cache_root.exists():
        raise ValueError('fixed card 1 and new output/private cache required')
    started=time.monotonic()
    admission=read_json(a.admission)
    binding=read_json(a.input_binding)
    corrected=binding.get('schema')=='national_ordered_parity_input_v2'
    if not corrected and (a.source_completion is None or a.source_manifest is None):
        raise ValueError('legacy source completion and manifest required')
    repo=Path(__file__).resolve().parents[3]
    expected=dict(schema='national_ordered_parity_admission_v2',
                  actual_authorized=True,purpose='development_resource_timing_only',
                  runner_sha256=digest(__file__),
                  design_path=str(a.design),design_sha256=digest(a.design),
                  input_binding_path=str(a.input_binding),input_binding_sha256=digest(a.input_binding),
                  asset_binding_path=str(a.asset_binding),asset_binding_sha256=digest(a.asset_binding),
                  score_inputs_path=str(a.score_inputs),score_inputs_sha256=digest(a.score_inputs),
                  crop_receipt_path=str(a.crop_receipt),crop_receipt_sha256=digest(a.crop_receipt),
                  reference_pixel_receipt_path=str(a.reference_pixels),
                  reference_pixel_receipt_sha256=digest(a.reference_pixels),
                  cache_root=str(a.cache_root),output=str(a.output),card=a.card,
                  runtime_python=str(Path(sys.executable).resolve()))
    if not corrected:
        expected.update(source_completion_path=str(a.source_completion),
                        source_completion_sha256=digest(a.source_completion),
                        source_manifest_path=str(a.source_manifest),
                        source_manifest_sha256=digest(a.source_manifest))
    exact_admission(admission,expected)
    sources={name:digest(repo/name) for name in SOURCE_MODULES}
    exact_admission(admission,{'source_sha256':sources})
    design=read_json(a.design);assets=read_json(a.asset_binding)
    if design.get('actual_authorized') is not False or design.get('attempt_limit')!=1:
        raise ValueError('frozen design status changed')
    entries=assets['entries'];check_asset_stats(assets)
    score_receipt=read_json(binding['score_receipt_path'])
    if (digest(binding['score_receipt_path'])!=binding['score_receipt_sha256'] or
            score_receipt!=binding['score_receipt'] or
            score_receipt.get('binding_sha256')!=digest(a.score_inputs) or
            score_receipt.get('crop_receipt_sha256')!=digest(a.crop_receipt)):
        raise ValueError('cached score/crop binding mismatch')
    _check_reference_pixels(binding,a.reference_pixels,score_receipt,a.crop_receipt)
    if corrected:
        rows=_read_corrected_inputs(binding,score_receipt,a.crop_receipt)
    else:
        rows=_read_bound_inputs(binding,read_json(a.source_completion),a.source_manifest,
                                score_receipt,a.crop_receipt)
    score_path=_asset(entries,'.npz','opaque_cached_score_integrity_only_no_array_decode')
    if digest(score_path)!=score_receipt['scores_sha256']:
        raise ValueError('cached score bytes changed')
    reference=_load_reference(score_path)
    preflight_seconds=time.monotonic()-started
    decode_start=time.monotonic()
    patches=_load_corrected_aligned(binding) if corrected else _load_aligned(rows)
    decode_seconds=time.monotonic()-decode_start

    # Card lock precedes torch import, CUDA probe, or any model allocation.
    a.cache_root.mkdir(parents=True)
    for key,name in (('CUDA_CACHE_PATH','cuda'),('TORCH_EXTENSIONS_DIR','torch_extensions'),
                     ('XDG_CACHE_HOME','xdg'),('TRITON_CACHE_DIR','triton')):
        path=a.cache_root/name;path.mkdir();os.environ[key]=str(path)
    sys.path.insert(0,str(repo/'scripts/biel_visual_graph'))
    import teacher_local as TL
    lockfile,card=TL.admit(a.card)
    _CARD_LOCKS.append(lockfile)
    os.environ['CUDA_DEVICE_ORDER']='PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES']=card['uuid']
    try:
        import torch
        import pandas as pd
        sys.path.insert(0,str(repo/'graph_pipeline'))
        from explanatory_axes.multilevel import model as M
        from s36_region_sae import load_params
        torch.set_num_threads(2)
        torch.cuda.set_per_process_memory_fraction(.8,device='cuda:0')
        torch.cuda.reset_peak_memory_stats()
        load_start=time.monotonic()
        state,_,_=M.load_checkpoint(_asset(entries,'patch_state.pt'),device='cuda')
        with np.load(_asset(entries,'axes.npz'),allow_pickle=False) as opened:
            mean=opened['scene_mean'];V=opened['scene_V']
        params=load_params(_asset(entries,'params.pt'),'cuda')
        table=pd.read_parquet(_asset(entries,'atom_roles.parquet'),columns=['atom','corrected_role'])
        roles=role_vector(table.sort_values('atom'))
        torch.cuda.synchronize()
        load_seconds=time.monotonic()-load_start
        load_peak=dict(allocated=torch.cuda.max_memory_allocated(),
                       reserved=torch.cuda.max_memory_reserved())
        check_asset_stats(assets)
        torch.cuda.reset_peak_memory_stats()
        score_start=time.monotonic()
        score_ids=((binding['source_archive']['context_face_0']['observation_id'],)
                   +tuple(r['observation_id'] for r in rows)) if corrected else tuple(r['observation_id'] for r in rows)
        result=score_from_aligned_patches(patches,
            view_ids=score_ids,sae_params=params,
            roles=roles,visual_state=state,scene_mean=mean,scene_V=V,
            source_bindings=dict(input_binding_sha256=expected['input_binding_sha256'],
                                 asset_binding_sha256=expected['asset_binding_sha256']))
        if corrected:
            # Preserve the original B4 pooling/quantization/SAE/solve context.
            # Face 0 remains outside the frozen comparison and is discarded
            # only after every original scoring stage has completed.
            result=_primary_from_b4(result)
        torch.cuda.synchronize()
        score_seconds=time.monotonic()-score_start
        score_peak=dict(allocated=torch.cuda.max_memory_allocated(),
                        reserved=torch.cuda.max_memory_reserved())
        check_asset_stats(assets)
    finally:
        # The live CUDA process holds this descriptor through output readback.
        pass
    compare_start=time.monotonic()
    comparison=compare_scores(result,reference,face0_context=corrected)
    compare_seconds=time.monotonic()-compare_start
    arrays=dict(computed_scores=result['scores'],computed_native=result['native_scores'],
                computed_bits=result['support_bits'],computed_evidence=result['evidence'],
                computed_supported=result['supported'],reference_scores=reference['scores'],
                reference_bits=reference['support_bits'],reference_evidence=reference['evidence'],
                reference_supported=reference['supported'])
    metadata=dict(schema='national_ordered_parity_metadata_v1',
                  input_binding_schema=binding.get('schema','legacy_teacher_fixture'),
                  reference_pixel_receipt_sha256=digest(a.reference_pixels),
                  extraction_batch_faces=([0,1,2,3] if corrected else [1,2,3]),
                  source_context_face_0_patch_sha256=(binding['source_archive']['context_face_0']['patch_sha256']
                                                       if corrected else None),
                  score_call_view_ids=list(score_ids),compared_faces=list(FACES),
                  observation_ids=[r['observation_id'] for r in rows],
                  pixel_sha256=[r['pixel_sha256'] for r in rows],
                  aligned_patch_sha256=list(result['aligned_patch_sha256']),
                  source_archive_sha256=([binding['source_archive']['arrays']['sha256']]*3 if corrected
                                         else [r['array_sha256'] for r in rows]),
                  admission_sha256=digest(a.admission),source_sha256=sources,
                  gpu_admission=card,asset_binding_sha256=expected['asset_binding_sha256'],
                  timing_seconds=dict(preflight=preflight_seconds,decode=decode_seconds,
                                      asset_load=load_seconds,bridge_score=score_seconds,
                                      compare=compare_seconds),
                  cuda_peaks_bytes=dict(load=load_peak,score=score_peak,
                                        overall_allocated=max(load_peak['allocated'],score_peak['allocated']),
                                        overall_reserved=max(load_peak['reserved'],score_peak['reserved'])))
    _write_closed(a.output,arrays,comparison,metadata)
    print(json.dumps(dict(output=str(a.output),passed=comparison['passed'],
                          faces=list(FACES)),sort_keys=True),flush=True)
    return 0 if comparison['passed'] else 2


if __name__=='__main__':raise SystemExit(main())
