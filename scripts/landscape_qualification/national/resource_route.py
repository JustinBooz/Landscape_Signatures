#!/usr/bin/env python3
"""Bounded engineering adapter around frozen TeacherEngine, one crop per call.

A same-forward capture supplies FP32 dense/true-layer products after the frozen
teacher has computed its own mask, sparse, attention and spatial primitives.
This is not a national five-family scientific consumer or an inference launcher
without an exact root admission.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

try:
    from .true_layer_pooling import pool_forward
except ImportError:
    from true_layer_pooling import pool_forward

OUTPUT_CAP = 16 << 20
MAX_ROW_CAP = 64 << 20
LAYERS = (6, 12, 18, 24)
FAMILIES = ('dense_scene_regional', 'genuine_sparse_sae',
            'ordered_content_configuration', 'attention_true_layers',
            'spatial_relationships_graphs')


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''): h.update(chunk)
    return h.hexdigest()


def _numpy(value, shape):
    if hasattr(value,'detach'): value=value.detach().cpu().numpy()
    value=np.asarray(value)
    if value.shape!=shape or value.dtype!=np.dtype('float32') or not np.isfinite(value).all():
        raise ValueError(f'expected finite native FP32 tensor {shape}')
    return value


def _fp32_dense(fw, labels):
    """Fresh same-forward dense values before TeacherEngine archival casts."""
    al=_numpy(fw['pt_al'],(1,1089,1024))[0]
    raw=_numpy(fw['pt_raw'],(1,1089,1024))[0]
    global_al=_numpy(fw['global'],(1,2048))[0].copy()
    cls_raw=_numpy(fw['cls_raw'],(1,1024))[0].copy()
    out={'dense_global_al_fp32':global_al,'dense_cls_raw_fp32':cls_raw}
    for name,patches in (('aligned',al),('raw',raw)):
        means=np.full((4,8,1024),np.nan,np.float32)
        for li in range(4):
            for part in range(8):
                selected=labels[li]==part
                if selected.any(): means[li,part]=patches[selected].mean(axis=0,dtype=np.float64)
        out[f'dense_{name}_part_fp32']=means
    return out


def _counts_for_pool(original):
    """Losslessly adapt TeacherEngine's FP32 attention counts for pure pooling.

    The original producer array is retained in the result; only this temporary
    adapter argument is integral. ``pool_forward`` verifies it against labels.
    """
    counts=np.asarray(original)
    if counts.shape!=(4,8) or counts.dtype.kind not in 'iuf':
        raise ValueError('teacher counts must be numeric (4,8)')
    if (not np.isfinite(counts).all() or np.any(counts<0) or np.any(counts>1089)
            or not np.array_equal(counts,np.floor(counts))):
        raise ValueError('teacher counts must be finite exact integers in [0,1089]')
    return counts.astype(np.uint16)


def run_one(engine, chw, row, *, retain_verification_tokens=False):
    """One engine batch/one Tower.forward; return unchanged teacher fields plus FP32 supplements."""
    chw=np.asarray(chw)
    if chw.shape!=(3,518,518) or chw.dtype!=np.dtype('uint8'):
        raise ValueError('one exact uint8 CHW 518 crop required')
    if not isinstance(row,dict) or row.get('pixel_sha256')!=hashlib.sha256(chw.tobytes()).hexdigest():
        raise ValueError('crop/row pixel identity mismatch')
    tower=engine.tower
    original=tower.forward
    captured=[]
    def same_forward(*args,**kwargs):
        if captured or kwargs.get('check') is not True:
            raise ValueError('one checked Tower.forward required')
        fw=original(*args,**kwargs)
        captured.append(fw)
        return fw
    tower.forward=same_forward
    try:
        results=engine.batch(chw[None],[row],check_hooks=True)
    finally:
        tower.forward=original
    if len(captured)!=1 or len(results)!=1:
        raise ValueError('teacher forward/result cardinality mismatch')
    result=results[0]
    if not isinstance(result,dict) or result.get('pixel_sha256')!=row['pixel_sha256']:
        raise ValueError('teacher row identity mismatch')
    if result.get('status')!='measured':
        reasons=[]
        if 'E' in result and int(np.asarray(result['E']).sum())<8:
            reasons.append('fewer_than_8_landscape_consistent_8x8_cells')
        if 'U' in result and int(np.asarray(result['U']).sum())>8:
            reasons.append('more_than_8_uncertain_8x8_cells')
        if not reasons: reasons.append('teacher_mask_excluded_other')
        return dict(result,engineering_route_status='mask_excluded',
                    engineering_missing='no partition, true-layer or spatial graph measurements',
                    engineering_exclusion_reasons=reasons)
    labels=np.asarray(result.get('labels'))
    counts=np.asarray(result.get('counts'))
    true=pool_forward(captured[0],labels,_counts_for_pool(counts))
    dense=_fp32_dense(captured[0],labels)
    supplemental={'true_layer_'+key:value for key,value in true.items()}
    supplemental.update(dense)
    if retain_verification_tokens:
        for layer in LAYERS:
            supplemental[f'verification_tokens_l{layer}_fp32']=_numpy(captured[0]['tokens'][layer],(1,1089,1024))[0].copy()
        for name in ('pt_raw','pt_al'):
            supplemental[f'verification_{name}_fp32']=_numpy(captured[0][name],(1,1089,1024))[0].copy()
    supplemental['engineering_route_status']='measured_local_teacher_fixture'
    supplemental['engineering_missing']='ordered national content-configuration consumer; national family joins and derived graph consumer'
    # Existing teacher arrays and scalar evidence are copied without recoding.
    return dict(result,**supplemental)


def _jsonable(value):
    if isinstance(value,np.generic): return _jsonable(value.item())
    if isinstance(value,float):
        if np.isnan(value): return {'__float__':'nan'}
        if np.isposinf(value): return {'__float__':'+inf'}
        if np.isneginf(value): return {'__float__':'-inf'}
        return value
    if isinstance(value,(str,int,bool)) or value is None: return value
    if isinstance(value,dict): return {str(k):_jsonable(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)): return [_jsonable(v) for v in value]
    raise TypeError(f'unsupported scalar metadata type {type(value).__name__}')


def _check_arrays(expected, opened):
    if set(opened.files)!=set(expected): raise ValueError('closed-file array key mismatch')
    for key,value in expected.items():
        actual=opened[key]
        if actual.dtype!=value.dtype or actual.shape!=value.shape or actual.tobytes()!=value.tobytes():
            raise ValueError(f'closed-file array mismatch: {key}')


def _family_summary(arrays, metadata):
    measured=metadata.get('status')=='measured' and metadata.get('engineering_route_status')=='measured_local_teacher_fixture'
    true=arrays.get('true_layer_part_means')
    dense_names=('dense_global_al_fp32','dense_cls_raw_fp32','dense_aligned_part_fp32','dense_raw_part_fp32')
    dense=measured and all(k in arrays and arrays[k].dtype==np.float32 for k in dense_names)
    sparse=measured and all(k in arrays for k in ('mask_atom_ids','mask_atom_values','biel_atom_ids','biel_atom_values'))
    attention=measured and true is not None and true.dtype==np.float32 and all(k in arrays for k in ('pp','counts','labels'))
    spatial=measured and all(k in arrays for k in ('cell_depth','cell_valid','node_dist'))
    family={
        'dense_scene_regional': 'local_teacher_dense_fp32_available' if dense else 'missing',
        'genuine_sparse_sae': 'local_national_mask_and_biel_native_codes_available_dictionary_limits' if sparse else 'missing',
        'ordered_content_configuration':'missing_national_2112_coordinate_consumer',
        'attention_true_layers':'local_attention_and_true_parts_available' if attention else 'missing',
        'spatial_relationships_graphs':'local_depth_node_primitives_graph_consumer_missing' if spatial else 'missing',
    }
    if true is not None:
        counts=arrays.get('true_layer_counts');valid=arrays.get('true_layer_valid')
        if true.shape!=(4,8,1024) or counts is None or valid is None or counts.shape!=(4,8) or valid.shape!=(4,8):
            raise ValueError('true-layer shape closure failed')
        if not np.array_equal(valid,counts>0) or not np.isfinite(true[valid]).all() or not np.isnan(true[~valid]).all():
            raise ValueError('true-layer valid/empty closure failed')
        energy=np.sum(true[valid].astype(np.float64)**2,dtype=np.float64)
        true_stats={'valid_parts':int(valid.sum()),'empty_parts':int((~valid).sum()),'sum_squared_fp32_means':float(energy)}
    else: true_stats=None
    return {'family_status':family,'present_families':sum(not value.startswith('missing') for value in family.values()),
            'true_layer_check':true_stats,'status':metadata.get('status'),
            'national_five_family_qualification':False}


def write_one(result, output, *, cap=OUTPUT_CAP):
    """Write one immutable row, close/reopen/check exact arrays, then publish completion."""
    output=Path(output)
    if not isinstance(cap,int) or cap<1 or cap>MAX_ROW_CAP:
        raise ValueError('row output cap outside admitted range')
    if output.exists(): raise FileExistsError('output row already exists')
    stage=output.parent/(output.name+'.incomplete.'+str(os.getpid()))
    if stage.exists(): raise FileExistsError('staging row already exists')
    stage.mkdir(parents=True)
    arrays={k:v for k,v in result.items() if isinstance(v,np.ndarray)}
    if any(v.dtype.hasobject for v in arrays.values()): raise ValueError('object arrays refused')
    metadata=_jsonable({k:v for k,v in result.items() if k not in arrays})
    # Fail before disk allocation when raw array bytes alone cannot fit.
    if sum(v.nbytes for v in arrays.values())>cap: raise ValueError('row array bytes exceed cap')
    np.savez(stage/'arrays.npz',**arrays)
    (stage/'metadata.json').write_text(json.dumps(metadata,sort_keys=True,allow_nan=False)+'\n')
    # Include durable data flush in the measured writer, before readback.
    for name in ('arrays.npz','metadata.json'):
        with (stage/name).open('rb') as stream: os.fsync(stream.fileno())
    if sum(p.stat().st_size for p in stage.iterdir())>cap: raise ValueError('row output cap exceeded')
    reopened_metadata=json.loads((stage/'metadata.json').read_text())
    if reopened_metadata!=metadata: raise ValueError('closed-file metadata mismatch')
    with np.load(stage/'arrays.npz',allow_pickle=False) as opened:
        _check_arrays(arrays,opened)
        summary=_family_summary({key:opened[key] for key in opened.files},reopened_metadata)
    (stage/'summary.json').write_text(json.dumps(summary,sort_keys=True,allow_nan=False)+'\n')
    hashes={p.name:digest(p) for p in stage.iterdir()}
    completion={'schema':'resource_route_row_v1','files_sha256':hashes,'source_status':metadata.get('status'),
                'array_count':len(arrays),'writer':'lossless_npz_closed_file_readback'}
    (stage/'completion.json').write_text(json.dumps(completion,sort_keys=True)+'\n')
    if sum(p.stat().st_size for p in stage.iterdir())>cap: raise ValueError('row output cap exceeded incl completion')
    for name in ('summary.json','completion.json'):
        with (stage/name).open('rb') as stream: os.fsync(stream.fileno())
    directory_fd=os.open(stage,os.O_RDONLY|os.O_DIRECTORY)
    try: os.fsync(directory_fd)
    finally: os.close(directory_fd)
    os.replace(stage,output)
    directory_fd=os.open(output.parent,os.O_RDONLY|os.O_DIRECTORY)
    try: os.fsync(directory_fd)
    finally: os.close(directory_fd)
    return completion,summary


def read_one(output):
    output=Path(output)
    completion=json.loads((output/'completion.json').read_text())
    if completion.get('schema')!='resource_route_row_v1': raise ValueError('completion schema mismatch')
    if {p.name for p in output.iterdir()}!=set(completion['files_sha256'])|{'completion.json'}:
        raise ValueError('closed-file set mismatch')
    for name,expected in completion['files_sha256'].items():
        if digest(output/name)!=expected: raise ValueError('closed-file hash mismatch')
    metadata=json.loads((output/'metadata.json').read_text())
    with np.load(output/'arrays.npz',allow_pickle=False) as opened:
        summary=_family_summary({key:opened[key] for key in opened.files},metadata)
    if summary!=json.loads((output/'summary.json').read_text()): raise ValueError('closed-file summary mismatch')
    return completion,summary


def _decode_bound_crop(entry):
    """Freshly hash the exact saved JPEG before decoding its 518-square pixels."""
    from io import BytesIO
    from PIL import Image
    path=Path(entry['crop_path'])
    st=path.stat()
    if (not path.is_file() or path.is_symlink() or st.st_size!=int(entry['crop_stat_bytes'])
            or st.st_mtime_ns!=int(entry['crop_mtime_ns']) or st.st_ino!=int(entry['crop_inode'])):
        raise ValueError('crop stat/identity changed')
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=entry['crop_sha256_recorded']:
        raise ValueError('crop byte hash mismatch before decode')
    with Image.open(BytesIO(raw)) as im:
        if im.size!=(518,518) or im.mode!='RGB':
            raise ValueError('recorded exact 518 RGB crop mismatch')
        chw=np.ascontiguousarray(np.asarray(im,dtype=np.uint8).transpose(2,0,1))
    st2=path.stat()
    if (st.st_size,st.st_mtime_ns,st.st_ino)!=(st2.st_size,st2.st_mtime_ns,st2.st_ino):
        raise ValueError('crop changed during decode')
    return chw


def _row_from_manifest(entry,chw):
    if entry.get('source')!='apple' or entry.get('crop_pixels')!=[518,518]:
        raise ValueError('startup manifest source/crop contract mismatch')
    fov=entry.get('fov_deg_recorded')
    if not isinstance(fov,(float,int)) or not np.isfinite(fov) or not 0<float(fov)<180:
        raise ValueError('exact square-crop FOV missing')
    return {'observation_id':entry['capture_face_id'],
            'pixel_sha256':hashlib.sha256(chw.tobytes()).hexdigest(),
            'generation':'engineering_crop', 'source':'apple',
            'fov_source':'archive_manifest', 'stored_hfov_deg':float(fov),
            'stored_width':518,'stored_height':518,'metadata_json':'{}',
            'image_type':f"face{int(entry['face'])}"}


def _replay_differences(first,again):
    for name in ('status','pixel_sha256','observation_id'):
        if first.get(name)!=again.get(name): raise ValueError(f'replay {name} changed')
    for name in ('E','U','C','invalid','support33','labels','counts',
                 'true_layer_counts','true_layer_valid','true_layer_excluded_mask',
                 'true_layer_part_status'):
        if name in first or name in again:
            if name not in first or name not in again or not np.array_equal(first[name],again[name]):
                raise ValueError(f'replay support/partition changed: {name}')
    diagnostics={}
    for name in sorted(set(first)&set(again)):
        a,b=first[name],again[name]
        if not isinstance(a,np.ndarray) or not isinstance(b,np.ndarray):continue
        if a.shape!=b.shape or a.dtype!=b.dtype: raise ValueError(f'replay array schema changed: {name}')
        bitwise=a.tobytes()==b.tobytes()
        entry={'bitwise_equal':bitwise,'dtype':str(a.dtype),'shape':list(a.shape)}
        if a.dtype.kind=='f':
            finite=np.isfinite(a)&np.isfinite(b)
            entry['finite_pattern_equal']=bool(np.array_equal(np.isfinite(a),np.isfinite(b)))
            entry['max_abs_finite_difference']=float(np.max(np.abs(a[finite].astype(np.float64)-b[finite].astype(np.float64)))) if finite.any() else None
        diagnostics[name]=entry
    return diagnostics


def _retain_verification(index, retain_index, retain_all):
    return bool(retain_all or index==retain_index)


def _admission_has_exact_binding(admission, expected):
    return all(k in admission and admission[k]==v
               and (not isinstance(v,bool) or type(admission[k]) is bool)
               for k,v in expected.items())


def main(argv=None):
    command_start=time.monotonic()
    command_cpu_start=time.process_time()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',action='store_true')
    p.add_argument('--card',type=int,default=1)
    p.add_argument('--admission',type=Path)
    p.add_argument('--asset-root',type=Path)
    p.add_argument('--assets-receipt',type=Path)
    p.add_argument('--cache-root',type=Path)
    p.add_argument('--manifest',type=Path)
    p.add_argument('--indices',default='0,1,2,3')
    p.add_argument('--row-limit',type=int,default=4)
    p.add_argument('--retain-verification-index',type=int,default=0)
    p.add_argument('--retain-verification-all',action='store_true')
    p.add_argument('--replay-index',type=int,default=0)
    p.add_argument('--output',type=Path)
    a=p.parse_args(argv)
    if not a.run:
        print(json.dumps({'status':'actual_closed','cli':'--run --card 1 --admission JSON --asset-root DIR --assets-receipt JSON --cache-root PRIVATE_DIR --manifest JSONL --indices 0,1,2,3 --row-limit 4 --retain-verification-index 0 [--retain-verification-all] --replay-index 0 --output NEW_DIR',
                          'row_count_cap':4,'ordinary_row_output_cap_bytes':OUTPUT_CAP,
                          'verification_row_output_cap_bytes':MAX_ROW_CAP,'families':FAMILIES},indent=2));return 0
    if not all((a.admission,a.asset_root,a.assets_receipt,a.cache_root,a.manifest,a.output)):
        raise SystemExit('actual route refused: all bound arguments required')
    if not a.admission.is_file(): raise SystemExit('actual route refused: root admission required')
    indices=tuple(int(v) for v in a.indices.split(','))
    if (not 1<=len(indices)<=4 or len(set(indices))!=len(indices)
            or a.row_limit!=len(indices) or a.retain_verification_index not in indices
            or a.replay_index not in indices
            or (a.retain_verification_all and indices!=(0,1,2,3))):
        raise SystemExit('actual route refused: fixed indices/row limit mismatch')
    admission=json.loads(a.admission.read_text())
    expected={'schema':'resource_route_startup_admission_v1','implementation_sha256':digest(__file__),
              'asset_root':str(a.asset_root),'assets_receipt':str(a.assets_receipt),
              'cache_root':str(a.cache_root),'manifest':str(a.manifest),
              'card':a.card,'indices':list(indices),'row_limit':a.row_limit,
              'retain_verification_index':a.retain_verification_index,
              'retain_verification_all':a.retain_verification_all,
              'replay_index':a.replay_index,'output':str(a.output)}
    if not _admission_has_exact_binding(admission,expected):
        raise SystemExit('actual route refused: admission binding mismatch')
    if (admission.get('manifest_sha256')!=digest(a.manifest) or
            admission.get('assets_receipt_sha256')!=digest(a.assets_receipt) or
            admission.get('assets_manifest_sha256')!=digest(a.asset_root/'assets.json')):
        raise SystemExit('actual route refused: input binding mismatch')
    repo=Path(__file__).resolve().parents[3]
    helper_paths={
        'true_layer_pooling.py':Path(__file__).with_name('true_layer_pooling.py'),
        'teacher_local.py':repo/'scripts/biel_visual_graph/teacher_local.py',
        'teacher_engine.py':repo/'scripts/cloud/biel/teacher_engine.py',
        'teacher_core.py':repo/'scripts/cloud/biel/teacher_core.py',
    }
    if admission.get('helper_sha256')!={name:digest(path) for name,path in helper_paths.items()}:
        raise SystemExit('actual route refused: helper source binding mismatch')
    if admission.get('runtime_python')!=str(Path(sys.executable).resolve()):
        raise SystemExit('actual route refused: runtime binding mismatch')
    if a.output.exists() or a.cache_root.exists():
        raise SystemExit('actual route refused: output/private cache already exists')
    entries=[json.loads(line) for line in a.manifest.read_text().splitlines() if line.strip()]
    if len(entries)!=432 or any(i<0 or i>=len(entries) for i in indices):
        raise SystemExit('actual route refused: 432-row manifest closure mismatch')
    runtime_start=time.monotonic()
    a.output.mkdir(parents=True)
    a.cache_root.mkdir(parents=True)
    for key,name in (('CUDA_CACHE_PATH','cuda'),('TORCH_EXTENSIONS_DIR','torch_extensions'),
                     ('XDG_CACHE_HOME','xdg')):
        path=a.cache_root/name;path.mkdir();os.environ[key]=str(path)
    sys.path.insert(0,str(repo/'scripts/biel_visual_graph'))
    import teacher_local as TL
    lockfile,card_admission=TL.admit(a.card)
    os.environ['CUDA_DEVICE_ORDER']='PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES']=card_admission['uuid']
    import torch
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.8,device='cuda:0')
    runtime_setup_seconds=time.monotonic()-runtime_start
    torch.cuda.reset_peak_memory_stats()
    load_start=time.monotonic()
    engine=TL.load_assets(a.asset_root,device='cuda:0',cpu_workers=2,
                          cache_root=a.cache_root,assets_receipt=a.assets_receipt,admission=card_admission)
    torch.cuda.synchronize()
    load_seconds=time.monotonic()-load_start
    load_gpu_peak_allocated=int(torch.cuda.max_memory_allocated())
    load_gpu_peak_reserved=int(torch.cuda.max_memory_reserved())
    phase_seconds=runtime_setup_seconds+load_seconds
    overall_gpu_peak_allocated=load_gpu_peak_allocated
    overall_gpu_peak_reserved=load_gpu_peak_reserved
    completed=[];replay_input=None;replay_first=None
    try:
        for index in indices:
            entry=entries[index]
            decode_start=time.monotonic()
            chw=_decode_bound_crop(entry)
            row=_row_from_manifest(entry,chw)
            decode_seconds=time.monotonic()-decode_start
            phase_seconds+=decode_seconds
            torch.cuda.reset_peak_memory_stats()
            engine_start=time.monotonic()
            retain=_retain_verification(index,a.retain_verification_index,a.retain_verification_all)
            result=run_one(engine,chw,row,retain_verification_tokens=retain)
            torch.cuda.synchronize()
            engine_seconds=time.monotonic()-engine_start
            phase_seconds+=engine_seconds
            gpu_allocated=int(torch.cuda.max_memory_allocated())
            gpu_reserved=int(torch.cuda.max_memory_reserved())
            overall_gpu_peak_allocated=max(overall_gpu_peak_allocated,gpu_allocated)
            overall_gpu_peak_reserved=max(overall_gpu_peak_reserved,gpu_reserved)
            result['engineering_elapsed_seconds']=engine_seconds
            result['engineering_gpu_peak_allocated_bytes']=gpu_allocated
            result['engineering_gpu_peak_reserved_bytes']=gpu_reserved
            cap=MAX_ROW_CAP if retain and result['status']=='measured' else OUTPUT_CAP
            dest=a.output/f'view_{index}'
            writer_start=time.monotonic()
            write_one(result,dest,cap=cap)
            writer_seconds=time.monotonic()-writer_start
            phase_seconds+=writer_seconds
            consumer_start=time.monotonic()
            read_one(dest)
            consumer_seconds=time.monotonic()-consumer_start
            phase_seconds+=consumer_seconds
            completed.append({'index':index,'observation_id':row['observation_id'],
                              'pixel_sha256':row['pixel_sha256'],
                              'completion_sha256':digest(dest/'completion.json'),
                              'status':result['status'],
                              'phase_seconds':{'decode':decode_seconds,'engine':engine_seconds,
                                               'writer_and_first_closed_file_check':writer_seconds,
                                               'separate_consumer_read_one':consumer_seconds},
                              'gpu_peak_allocated_bytes':gpu_allocated,
                              'gpu_peak_reserved_bytes':gpu_reserved})
            if index==a.replay_index:
                replay_input=(chw,row)
                replay_first={k:v for k,v in result.items() if isinstance(v,np.ndarray) or k in ('status','pixel_sha256','observation_id')}
        if replay_input is not None:
            chw,row=replay_input
            torch.cuda.reset_peak_memory_stats()
            replay_engine_start=time.monotonic()
            again=run_one(engine,chw,row)
            torch.cuda.synchronize()
            replay_engine_seconds=time.monotonic()-replay_engine_start
            phase_seconds+=replay_engine_seconds
            replay_gpu_allocated=int(torch.cuda.max_memory_allocated())
            replay_gpu_reserved=int(torch.cuda.max_memory_reserved())
            overall_gpu_peak_allocated=max(overall_gpu_peak_allocated,replay_gpu_allocated)
            overall_gpu_peak_reserved=max(overall_gpu_peak_reserved,replay_gpu_reserved)
            comparison_start=time.monotonic()
            differences=_replay_differences(replay_first,again)
            comparison_seconds=time.monotonic()-comparison_start
            phase_seconds+=comparison_seconds
            again['engineering_gpu_peak_allocated_bytes']=replay_gpu_allocated
            again['engineering_gpu_peak_reserved_bytes']=replay_gpu_reserved
            replay_writer_start=time.monotonic()
            write_one(again,a.output/f'replay_{a.replay_index}')
            replay_writer_seconds=time.monotonic()-replay_writer_start
            phase_seconds+=replay_writer_seconds
            replay_consumer_start=time.monotonic()
            read_one(a.output/f'replay_{a.replay_index}')
            replay_consumer_seconds=time.monotonic()-replay_consumer_start
            phase_seconds+=replay_consumer_seconds
            replay={'index':a.replay_index,'array_differences':differences,
                    'phase_seconds':{'engine':replay_engine_seconds,'comparison':comparison_seconds,
                                     'writer_and_first_closed_file_check':replay_writer_seconds,
                                     'separate_consumer_read_one':replay_consumer_seconds},
                    'gpu_peak_allocated_bytes':replay_gpu_allocated,
                    'gpu_peak_reserved_bytes':replay_gpu_reserved,
                    'completion_sha256':digest(a.output/f'replay_{a.replay_index}'/'completion.json')}
            (a.output/'replay_comparison.json').write_text(json.dumps(replay,sort_keys=True,allow_nan=False)+'\n')
    finally:
        close_start=time.monotonic()
        engine.close()
        close_seconds=time.monotonic()-close_start
        phase_seconds+=close_seconds
    command_elapsed_before_completion=time.monotonic()-command_start
    final={'schema':'resource_route_startup_v1','implementation_sha256':digest(__file__),
           'admission_sha256':digest(a.admission),'manifest_sha256':digest(a.manifest),
           'card_admission':card_admission,
           'timing':{'runtime_setup_seconds':runtime_setup_seconds,'load_assets_seconds':load_seconds,
                     'engine_close_seconds':close_seconds,
                     'command_elapsed_before_completion_seconds':command_elapsed_before_completion,
                     'command_cpu_before_completion_seconds':time.process_time()-command_cpu_start,
                     'classified_phase_seconds':phase_seconds,
                     'unclassified_python_overhead_seconds':max(0.0,command_elapsed_before_completion-phase_seconds),
                     'scope':'in-process timer excludes final completion write/print; root whole-command wrapper is authoritative'},
           'gpu_memory':{'load_peak_allocated_bytes':load_gpu_peak_allocated,
                         'load_peak_reserved_bytes':load_gpu_peak_reserved,
                         'overall_max_phase_peak_allocated_bytes':overall_gpu_peak_allocated,
                         'overall_max_phase_peak_reserved_bytes':overall_gpu_peak_reserved},
           'rows':completed,'replay_comparison_sha256':digest(a.output/'replay_comparison.json')}
    (a.output/'completion.json').write_text(json.dumps(final,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps({'output':str(a.output),'completion_sha256':digest(a.output/'completion.json')}))
    return 0


if __name__=='__main__': raise SystemExit(main())
