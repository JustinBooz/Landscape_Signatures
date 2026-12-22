#!/usr/bin/env python3
"""Supplementary standard-geometry sensitivity, not a replacement panorama.

Four horizontal 90-degree rectilinear views per endpoint omit zenith/nadir.
They test projection/coverage sensitivity in the same frozen visual model.
"""
from pathlib import Path
import json
import os
import sys
import subprocess
import argparse
import time
import hashlib

ROOT=Path(__file__).resolve().parents[2]
OUT=Path('/media/jubooz/EXTERNAL_2/human_study_joint_audit_20261202')
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import human_study_joint_audit_20261202_images as common
TARGET=OUT/'rectilinear'


def prepare():
    manifest=json.loads((OUT/'INPUTS.json').read_text())
    TARGET.mkdir(exist_ok=True)
    common.write(TARGET/'INPUTS.json',manifest)
    common.write(TARGET/'RECIPE.json',dict(scope='Supplemental common rectilinear view-mean sensitivity. Not the primary whole-panorama analysis.',
        views=4,horizontal_fov_deg=90,vertical_fov_deg=90,headings_deg=common.YAWS,pitch_deg=0,
        geometry=[528,528],resize='Exact rigid spherical-to-rectilinear projection using FFmpeg v360 Lanczos.',
        coverage='Full azimuth around the horizon; zenith and nadir are omitted. Differences from whole-panorama scores include both projection and coverage.',
        compatibility='Standard square input geometry, but not the exact original provider-camera crops. No independent human validation.'))


def features():
    from teacher_local import admit
    lock,admission=admit(1,reserve_gib=32)
    os.environ['CUDA_VISIBLE_DEVICES']=admission['uuid']
    import numpy as np
    import torch
    from PIL import Image
    import unseen as U
    from extract_vitl_patch_stream import pool_operator,quantize_int8_np,dequantize_np
    torch.set_num_threads(4);torch.set_float32_matmul_precision('high')
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    torch.cuda.set_per_process_memory_fraction(.75)
    manifest=json.loads((TARGET/'INPUTS.json').read_text());target=TARGET/'images';target.mkdir(exist_ok=True)
    prov=U.provenance();bound=prov['assets']
    binding=dict(model=U.MODEL,assets=bound,code_sha256=common.sha(__file__),recipe_sha256=common.sha(TARGET/'RECIPE.json'),
        precision='CUDA TF32-enabled visual tower; fp16 native-token roundtrip; fp32 area pool; int8 region roundtrip')
    bp=target/'FEATURE_BINDING.json'
    if bp.exists():assert json.loads(bp.read_text())==binding
    else:common.write(bp,binding)
    vm=U._visual_tower(bound).cuda();pool=pool_operator()
    mean=torch.tensor([.485,.456,.406],device='cuda').reshape(1,3,1,1)
    std=torch.tensor([.229,.224,.225],device='cuda').reshape(1,3,1,1)
    done=[];started=time.time()
    for e in manifest['endpoints']:
        source=Path(e['image_file']);digest=common.sha(source)
        for yaw in common.YAWS:
            key=f"{e['endpoint_id']}_yaw{yaw}";dest=target/f'{key}.npz';receipt=dest.with_suffix('.json')
            if receipt.exists():
                r=json.loads(receipt.read_text());assert r['source_sha256']==digest and r['binding_sha256']==common.sha(bp) and r['array_sha256']==common.sha(dest)
                done.append(key);continue
            face=target/f'{key}.png'
            ffmpeg_yaw=yaw if yaw<=180 else yaw-360
            vf=f'v360=input=e:output=flat:w=528:h=528:h_fov=90:v_fov=90:yaw={ffmpeg_yaw}:pitch=0:roll=0:rorder=ypr:interp=lanc'
            subprocess.run(['ffmpeg','-y','-v','error','-threads','2','-filter_threads','2','-i',str(source),'-vf',vf,'-frames:v','1',str(face)],check=True)
            with Image.open(face) as im:chw=np.ascontiguousarray(np.asarray(im.convert('RGB')).transpose(2,0,1))
            assert chw.shape==(3,528,528)
            x=torch.from_numpy(chw[None]).to('cuda').float()/255
            with torch.inference_mode():
                _,aligned,_=vm((x-mean)/std)
                assert tuple(aligned.shape)==(1,1089,1024)
                native=aligned[0].half().cpu().numpy()
            region=pool@native.astype(np.float32);q,scale=quantize_int8_np(region);token=dequantize_np(q,scale);norms=np.linalg.norm(token,axis=1).astype(np.float16)
            with dest.with_suffix('.tmp').open('wb') as f:np.savez(f,aligned=native,region=region,q=q,scale=scale,norms=norms)
            dest.with_suffix('.tmp').replace(dest)
            common.write(receipt,dict(endpoint_id=e['endpoint_id'],yaw=yaw,source=str(source),source_sha256=digest,
                face_sha256=common.sha(face),rgb_sha256=hashlib.sha256(chw.tobytes()).hexdigest(),
                binding_sha256=common.sha(bp),array_sha256=common.sha(dest),tensor_shape=list(x.shape)))
            done.append(key);print('Rectilinear',key,flush=True)
    del vm;torch.cuda.empty_cache();lock.close()
    common.write(target/'FEATURE_COMPLETE.json',dict(complete=len(done)==40,done=done,seconds=time.time()-started))


def score():
    common.OUT=TARGET
    common.score()


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','features','score']);args=ap.parse_args()
    globals()[args.stage]()
