#!/usr/bin/env python3
"""Outcome-blind CPU direct-gather check of one retained engineering row.

This script never opens source images, assets or models. Root must separately
admit its exact row directory and read/CPU/output budget before execution.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np

LAYERS=(6,12,18,24)
NPATCH=1089
WIDTH=1024

def validate_stored_counts(counts,literal_counts):
    """Accept exact producer FP32 counts or integers without changing stored values."""
    counts=np.asarray(counts)
    if counts.shape!=(4,8) or counts.dtype.kind not in 'iuf':raise ValueError('counts')
    if (not np.isfinite(counts).all() or np.any(counts<0) or np.any(counts>NPATCH)
            or not np.array_equal(counts,np.floor(counts))):
        raise ValueError('counts must be finite exact integers in [0,1089]')
    if not np.array_equal(counts,literal_counts):raise ValueError('count closure')

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda:file.read(1<<20),b''): h.update(block)
    return h.hexdigest()

def check(row_dir,expected_completion_sha256,expected_observation_id,max_read_bytes):
    start=time.monotonic();read=0
    cp=row_dir/'completion.json';raw=cp.read_bytes();read+=len(raw)
    if hashlib.sha256(raw).hexdigest()!=expected_completion_sha256:
        raise ValueError('completion binding mismatch')
    complete=json.loads(raw)
    if complete.get('schema')!='resource_route_row_v1':raise ValueError('row schema mismatch')
    files=complete.get('files_sha256')
    if not isinstance(files,dict) or set(files)!={'arrays.npz','metadata.json','summary.json'}:
        raise ValueError('retained file set mismatch')
    if {p.name for p in row_dir.iterdir()}!=set(files)|{'completion.json'}:
        raise ValueError('extra or absent retained file')
    for name,expected in files.items():
        p=row_dir/name;read+=p.stat().st_size
        if read>max_read_bytes:raise ValueError('hash-pass read cap')
        if sha(p)!=expected:raise ValueError(f'file hash mismatch: {name}')
    mp=row_dir/'metadata.json';raw=mp.read_bytes();read+=len(raw)
    meta=json.loads(raw)
    if meta.get('observation_id')!=expected_observation_id or meta.get('status')!='measured':
        raise ValueError('observation/status mismatch')
    if meta.get('engineering_route_status')!='measured_local_teacher_fixture':
        raise ValueError('engineering status mismatch')
    sp=row_dir/'summary.json';raw=sp.read_bytes();read+=len(raw);summary=json.loads(raw)
    if summary.get('national_five_family_qualification') is not False:
        raise ValueError('summary overstates national qualification')
    # np.savez is uncompressed. Charge a second complete container read as a
    # conservative cap before extraction; no source or asset payload is opened.
    ap=row_dir/'arrays.npz';read+=ap.stat().st_size
    if read>max_read_bytes:raise ValueError('decode read cap')
    with np.load(ap,allow_pickle=False) as archive:
        keys=set(archive.files)
        required={'labels','counts','true_layer_part_means','true_layer_counts',
                  'true_layer_valid','true_layer_excluded_mask','true_layer_excluded_patch_counts',
                  'dense_aligned_part_fp32','dense_raw_part_fp32','dense_global_al_fp32',
                  'dense_cls_raw_fp32','verification_pt_raw_fp32','verification_pt_al_fp32'}
        required|={f'verification_tokens_l{layer}_fp32' for layer in LAYERS}
        if not required<=keys:raise ValueError('first-view verification arrays absent')
        a={k:archive[k] for k in required}
    labels=a['labels'];counts=a['counts']
    if labels.shape!=(4,NPATCH) or labels.dtype.kind not in 'ui':raise ValueError('labels')
    support=labels!=255
    if not np.all(support==support[0]) or int(support[0].sum())<8:
        raise ValueError('support closure')
    if np.any((labels[support]<0)|(labels[support]>7)):
        raise ValueError('unknown supported label')
    literal_counts=np.stack([(labels==part).sum(axis=1) for part in range(8)],axis=1)
    validate_stored_counts(counts,literal_counts)
    if not np.array_equal(literal_counts.sum(axis=1),support.sum(axis=1)):
        raise ValueError('supported patch accounting')
    if not np.array_equal(a['true_layer_counts'],literal_counts):raise ValueError('true count closure')
    if not np.array_equal(a['true_layer_valid'],literal_counts>0):raise ValueError('valid closure')
    if not np.array_equal(a['true_layer_excluded_mask'],~support):raise ValueError('exclusion closure')
    if not np.array_equal(a['true_layer_excluded_patch_counts'],(~support).sum(axis=1)):
        raise ValueError('excluded count closure')
    for name in ('true_layer_part_means','dense_aligned_part_fp32','dense_raw_part_fp32'):
        if a[name].shape!=(4,8,WIDTH) or a[name].dtype!=np.float32:
            raise ValueError(f'{name} schema')
    if a['dense_global_al_fp32'].shape!=(2048,) or a['dense_cls_raw_fp32'].shape!=(WIDTH,):
        raise ValueError('dense global schema')
    if (a['dense_global_al_fp32'].dtype!=np.float32 or a['dense_cls_raw_fp32'].dtype!=np.float32
            or not np.isfinite(a['dense_global_al_fp32']).all()
            or not np.isfinite(a['dense_cls_raw_fp32']).all()):
        raise ValueError('dense global dtype/nonfinite')
    errors={};compared=0
    for li,layer in enumerate(LAYERS):
        sources=(('true_layer_part_means',a[f'verification_tokens_l{layer}_fp32']),
                 ('dense_aligned_part_fp32',a['verification_pt_al_fp32']),
                 ('dense_raw_part_fp32',a['verification_pt_raw_fp32']))
        for name,source in sources:
            if source.shape!=(NPATCH,WIDTH) or source.dtype!=np.float32 or not np.isfinite(source).all():
                raise ValueError(f'{name} source schema/nonfinite')
            maximum=0.0
            for part in range(8):
                actual=a[name][li,part]
                selected=source[labels[li]==part]
                if selected.shape[0]:
                    independent=np.mean(selected.astype(np.float64),axis=0).astype(np.float32)
                    if not np.array_equal(independent,actual):
                        maximum=max(maximum,float(np.max(np.abs(independent.astype(np.float64)-actual.astype(np.float64)))))
                        raise ValueError(f'direct-gather mismatch: {name} L{layer} part{part}, max={maximum}')
                    compared+=1
                elif not np.isnan(actual).all():raise ValueError(f'empty part not NaN: {name}')
            errors[f'{name}_L{layer}']=maximum
    if not np.allclose(a['verification_tokens_l24_fp32'],a['verification_pt_raw_fp32'],rtol=1e-5,atol=1e-6):
        raise ValueError('final block/raw verification mismatch')
    return {'schema':'resource_route_independent_direct_gather_v1',
            'row_dir':str(row_dir),'completion_sha256':expected_completion_sha256,
            'observation_id':expected_observation_id,'compared_nonempty_means':compared,
            'max_abs_errors':errors,'conservative_logical_read_bytes':read,
            'wall_seconds':time.monotonic()-start,
            'scope':'retained first-view FP32 tensors and metadata only; no image, asset, model or national replay'}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--row-dir',type=Path,required=True)
    parser.add_argument('--expected-completion-sha256',required=True)
    parser.add_argument('--expected-observation-id',required=True)
    parser.add_argument('--max-read-bytes',type=int,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError('review output exists')
    if args.max_read_bytes<1:raise ValueError('invalid read cap')
    result=check(args.row_dir,args.expected_completion_sha256,args.expected_observation_id,args.max_read_bytes)
    raw=(json.dumps(result,sort_keys=True,allow_nan=False)+'\n').encode()
    if len(raw)>1<<20:raise ValueError('review output cap')
    temp=args.output.with_name(args.output.name+'.tmp.'+str(os.getpid()))
    temp.write_bytes(raw);temp.replace(args.output)
    print(json.dumps({'status':'direct_gather_pass','result_sha256':hashlib.sha256(raw).hexdigest()}))

if __name__=='__main__':main()
