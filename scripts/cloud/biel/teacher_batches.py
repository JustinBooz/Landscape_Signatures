"""Dependency-bound teacher checkpoints and a bounded H100 probe entry point.

No production launch switch until real-model parity and the downstream token /
relation adapter are certified. This module never rents a GPU or runs a fit.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import time

import numpy as np
import pandas as pd

from common import digest, save_json, sha
from pixels import safe_relative,json_clean as clean,decode


def read_image(root,row):
    path=Path(root)/safe_relative(row['payload_archive'])
    with path.open('rb') as f:
        f.seek(int(row['payload_offset']));jpeg=f.read(int(row['payload_size']))
    if hashlib.sha256(jpeg).hexdigest()!=row['jpeg_sha256']:
        raise ValueError('JPEG payload differs from transfer manifest')
    chw,w,h=decode(jpeg)
    if hashlib.sha256(chw.tobytes()).hexdigest()!=row['pixel_sha256']:
        raise ValueError('canonical decode differs from verified pixel identity')
    if (w,h)!=(int(row['stored_width']),int(row['stored_height'])):
        raise ValueError('stored image dimensions differ')
    return chw


def checkpoint_batch(engine,images_root,rows,out,binding,decoded_images=None,writer=None):
    ids=[r['observation_id'] for r in rows]
    if len(ids)!=len(set(ids)):raise ValueError('duplicate observation in a batch')
    key=digest(ids);path=out/f'{key}.npz';receipt=out/f'{key}.json'
    dep=dict(binding=binding,observations=ids)
    if receipt.exists():
        rec=json.loads(receipt.read_text())
        if rec['dependencies']!=dep:raise ValueError('stale teacher checkpoint')
        if sha(path)!=rec['sha256']:raise ValueError('corrupt teacher checkpoint')
        return rec
    start=time.monotonic()
    images=np.stack([read_image(images_root,r) for r in rows]) if decoded_images is None else decoded_images
    if len(images)!=len(rows):raise ValueError('decoded image count differs from rows')
    results=engine.batch(images,rows,check_hooks=True)
    if [r['observation_id'] for r in results]!=ids:raise ValueError('teacher returned a broken image join')
    if writer is not None:
        return writer.submit(write_checkpoint,path,receipt,dep,results,start)
    return write_checkpoint(path,receipt,dep,results,start)


def write_checkpoint(path,receipt,dep,results,start):
    """CPU-only atomic writer; may overlap the next GPU batch."""
    arrays={};metadata=[]
    for i,result in enumerate(results):
        scalars={}
        for name,value in result.items():
            if isinstance(value,np.ndarray):arrays[f'{i}/{name}']=value
            else:scalars[name]=value
        metadata.append(clean(scalars))
    tmp=path.with_suffix('.tmp.npz');np.savez(tmp,**arrays);os.replace(tmp,path)
    rec=dict(status='teacher_batch_measured',dependencies=dep,sha256=sha(path),rows=metadata,
             seconds=round(time.monotonic()-start,3),bytes=path.stat().st_size,
             empirical_validation='not_run',human_validation='not_run')
    save_json(receipt,rec)
    return rec


def probe(args):
    if not os.environ.get('RUNPOD_POD_ID'):raise ValueError('probe runs on the selected Runpod H100, not local GPUs')
    if not 1<=args.limit<=64:raise ValueError('bounded probe requires 1..64 images')
    manifest=json.loads((args.images/'images.json').read_text())
    if manifest['status']!='image_payload_complete':raise ValueError('image payload incomplete')
    if sha(args.images/'images.parquet')!=manifest['files']['images.parquet']['sha256']:
        raise ValueError('image metadata changed')
    rows=pd.read_parquet(args.images/'images.parquet');rows=rows[rows.pixel_status.eq('decoded')]
    # Deterministic round-robin by source, neither hand-picked outcomes nor one
    # contiguous sequence. This is engineering coverage, not a scientific sample.
    rows=rows.sort_values('observation_id')
    rows['probe_rank']=rows.groupby('source').cumcount()
    selected=rows.sort_values(['probe_rank','source','observation_id']).head(args.limit).to_dict('records')
    binding=dict(images_sha256=sha(args.images/'images.json'),assets_sha256=sha(args.assets/'assets.json'),
        batch=args.batch,moge_batch=args.moge_batch,cpu_workers=args.workers,layers=[6,12,18,24],
        code={name:sha(Path(__file__).with_name(name)) for name in ('teacher_batches.py','teacher_engine.py',
               'teacher_core.py','pixels.py','common.py')})
    from teacher_engine import load_assets
    import torch
    startup=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    engine=load_assets(args.assets,moge_batch=args.moge_batch,cpu_workers=args.workers)
    torch.cuda.synchronize();startup_seconds=time.monotonic()-startup
    measured_start=time.monotonic()
    completed=[]
    try:
        for start in range(0,len(selected),args.batch):
            rec=checkpoint_batch(engine,args.images,selected[start:start+args.batch],args.out,binding)
            completed.append(rec)
            print(f'probe {min(start+args.batch,len(selected))}/{len(selected)} observations',flush=True)
    finally:engine.close()
    torch.cuda.synchronize()
    save_json(args.out/'probe.json',dict(status='bounded_probe_completed',binding=binding,
        measured=sum(r['status']=='measured' for c in completed for r in c['rows']),
        excluded=sum(r['status']=='mask_excluded' for c in completed for r in c['rows']),
        startup_seconds=round(startup_seconds,3),batch_loop_seconds=round(time.monotonic()-measured_start,3),
        checkpoint_recorded_seconds=[r['seconds'] for r in completed],
        checkpoint_bytes=sum(r['bytes'] for r in completed),
        max_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),max_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
        process_max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        gpu=torch.cuda.get_device_name(0),torch=torch.__version__,
        decomposition_checks=engine.tower.decomp_checked,
        real_model_equivalence='not_certified_by_completion',production_extract='not_armed',training='not_run'))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--images',type=Path,required=True)
    ap.add_argument('--assets',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--limit',type=int,default=16);ap.add_argument('--batch',type=int,default=8)
    ap.add_argument('--moge-batch',type=int,default=1);ap.add_argument('--workers',type=int,default=4)
    a=ap.parse_args()
    if a.batch<1 or a.moge_batch<1:ap.error('positive batch sizes required')
    a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/'.probe.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);probe(a)
