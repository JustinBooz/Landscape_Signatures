#!/usr/bin/env python3
"""Fixed off-grid seam panel; reuses the checked whole-frame encoder path."""
import argparse
import hashlib
import importlib.util
import json
import os
import resource
import time
from pathlib import Path
import numpy as np

ROOT = Path('/home/jubooz/landscape_signatures')
F = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/panorama_repeat_expansion_20261229/whole_panorama_fallback')
ADAPTER = ROOT/'scripts/landscape_qualification/national/panorama_whole_fallback_extract.py'
OFFSETS = [6, 16, 28]
ROLLS = [offset + k * 56 for offset in OFFSETS for k in range(8)]

def load_adapter():
    spec=importlib.util.spec_from_file_location('whole_frame_adapter',ADAPTER)
    a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a);return a

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',required=True,choices=['dino','aim','vjepa2'])
    ap.add_argument('--weights',type=Path);args=ap.parse_args()
    import torch
    a=load_adapter();native=a.parent_module()
    manifest=json.loads((F/'prepare/manifest.json').read_text())
    quartets=sorted(manifest['quartets'],key=lambda q:q['quartet_id'])[:12]
    keys=[k for q in quartets for k in q['keys']];assert len(set(keys))==48
    frames={r['capture_key']:r for r in manifest['frames']}
    baseline=F/'features'/args.model/'run.json'
    base=json.loads(baseline.read_text());assert base['status']=='complete' and base['completed_rows']==2560
    assert a.sha_file(ADAPTER)==next(x['sha256'] for x in base['source_bindings'] if x['path']==str(ADAPTER))
    accepted_sources={x['path']:x for x in base['source_bindings']}
    actual_model_sources=[a.binding(p) for p in native.model_sources(args.model,args.weights)]
    for source in actual_model_sources:
        assert accepted_sources.get(source['path'])==source, 'Actual model source/checkpoint differs from accepted baseline'
    sources=[a.binding(__file__),a.binding(ADAPTER),a.binding(baseline)]
    for b in base['source_bindings']:
        assert a.binding(b['path'])==b, 'Frozen implementation or weight file changed'
    payload={'model':args.model,'sources':sources,'actual_model_sources':actual_model_sources,
             'baseline_source_bindings':base['source_bindings'],
             'prepared_manifest':a.binding(F/'prepare/manifest.json'),'quartet_ids':[q['quartet_id'] for q in quartets],
             'capture_keys':keys,'roll_px':ROLLS,'offset_px':OFFSETS,'canvas_wh':[448,224],
             'actual_offset_degrees':[x*360/448 for x in OFFSETS]}
    version=a.sha_bytes(json.dumps(payload,sort_keys=True).encode())
    out=F/'heading_panel'/args.model;out.mkdir(parents=True,exist_ok=True)
    state=out/'run.json'
    if state.exists():assert json.loads(state.read_text())['version_key']==version
    dev=torch.device('cuda:0');props=torch.cuda.get_device_properties(dev)
    assert '4090' in props.name and os.environ.get('CUDA_VISIBLE_DEVICES')=='GPU-bfdab0cf-4304-7dd7-249f-c0be6e58f310'
    info={'status':'in_progress','version_key':version,**payload,'gpu_name':props.name,
          'gpu_uuid':os.environ['CUDA_VISIBLE_DEVICES'],'completed_captures':0}
    a.atomic_json(state,info);start=time.monotonic();model,production=native.load_encoder(args.model,dev,args.weights)
    torch.cuda.synchronize(dev);load_time=time.monotonic()-start;torch.cuda.reset_peak_memory_stats(dev)
    for n,key in enumerate(keys):
        frame=frames[key];stem=hashlib.sha256(key.encode()).hexdigest()[:24]
        fp=out/(stem+'.npy');side=out/(stem+'.json')
        if fp.exists() and side.exists():
            old=json.loads(side.read_text())
            if old.get('version_key')==version and old.get('feature_sha256')==a.sha_file(fp):
                info['completed_captures']=n+1;continue
        rgb=a.exact_rgb(frame['file'],(frame['width'],frame['height']));values=[];rgb_hashes=[]
        for first in range(0,len(ROLLS),4):
            images=[a.roll_rgb(rgb,r) for r in ROLLS[first:first+4]]
            x=torch.stack([a.preprocess(args.model,r,production,dev) for r in images])
            assert x.shape==(4,3,224,448)
            with torch.inference_mode():
                if args.model=='dino':y=torch.nn.functional.normalize(model(x),p=2,dim=-1)
                elif args.model=='aim':y=production.embed_pooled(model,x)
                else:y=production.embed_image_path(model,x)
            assert y.shape==(4,a.DIMS[args.model]) and torch.isfinite(y).all()
            z=y.detach().float().cpu().numpy();assert np.all(abs(np.linalg.norm(z,axis=1)-1)<.01)
            values.extend(z.copy());rgb_hashes.extend(a.sha_bytes(r.tobytes()) for r in images)
        matrix=np.stack(values).astype(np.float32);tmp=fp.with_suffix('.tmp')
        with tmp.open('wb') as f:np.save(f,matrix,allow_pickle=False)
        os.replace(tmp,fp)
        a.atomic_json(side,{'capture_key':key,'version_key':version,'feature_sha256':a.sha_file(fp),
                            'source_sha256':frame['file']['sha256'],'shape':list(matrix.shape),
                            'dtype':'float32','roll_px':ROLLS,'rgb_sha256_rows':rgb_hashes})
        info.update(completed_captures=n+1,elapsed_seconds=time.monotonic()-start,load_seconds=load_time,
                    process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(dev))
        a.atomic_json(state,info)
    info['status']='complete';a.atomic_json(state,info);print(json.dumps({'model':args.model,'status':'complete','state':str(state)}))

if __name__=='__main__':main()
