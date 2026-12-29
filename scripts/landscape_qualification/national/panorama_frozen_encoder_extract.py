#!/usr/bin/env python3
"""Resumable one-model extraction for an already-frozen 518x518 view manifest.

Inputs are rendered views supplied by the caller; this file does not render,
fetch, resample, or fit. It reuses the production frozen encoder forward paths.
Run exactly one model per process. Checkpoint paths are explicit and must be
locally present; this program never permits weight downloads.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, os, re, sys, time, resource
from pathlib import Path

ROOT=Path('/home/jubooz/landscape_signatures')
ARCHIVE=ROOT/'scripts/archive_ingestion'
DINO_WEIGHTS=ROOT/'models/weights/dinov3_vit7b16_pretrain_lvd1689m-a955f4ea.pth'
VJEPA_WEIGHTS=ROOT/'models/weights/vjepa2_1_vitG_384_encoder.pt'
DINOV3_HUB=Path('/home/jubooz/.cache/torch/hub/facebookresearch_dinov3_main')

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<22),b''):h.update(b)
    return h.hexdigest()
def sha_bytes(b):return hashlib.sha256(b).hexdigest()
def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,str(path)); mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod);return mod
def atomic_json(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n');os.replace(tmp,path)
def atomic_torch(path,obj,torch):
    tmp=path.with_suffix(path.suffix+'.tmp');torch.save(obj,tmp);os.replace(tmp,path)
def model_sources(name,aim_weights):
    if name=='dino':return [ARCHIVE/'extract_7b_embeddings.py',DINOV3_HUB/'hubconf.py',DINOV3_HUB/'dinov3/hub/backbones.py',DINO_WEIGHTS]
    if name=='aim':
        if aim_weights is None:raise RuntimeError('--weights is required for AIM; no cache file is selected by guess')
        pkg=Path('/home/jubooz/anaconda3/envs/baukultur_vpr/lib/python3.11/site-packages/aim/v1')
        return [ARCHIVE/'extract_aim_embeddings.py',pkg/'constants.py',pkg/'torch/models.py',Path(aim_weights)]
    return [ARCHIVE/'extract_vjepa2_embeddings.py',ROOT/'tools/vjepa2_repo/app/vjepa_2_1/models/vision_transformer.py',VJEPA_WEIGHTS]
def load_encoder(name,device,weights):
    import torch
    if name=='dino':
        if not DINOV3_HUB.is_dir():raise RuntimeError(f'missing local DINOv3 hub: {DINOV3_HUB}')
        d=load_module('production_dino_extractor',ARCHIVE/'extract_7b_embeddings.py')
        model=torch.hub.load(str(DINOV3_HUB),'dinov3_vit7b16',source='local',pretrained=False)
        model.load_state_dict(torch.load(str(DINO_WEIGHTS),map_location='cpu',weights_only=True),strict=True)
        model=model.to(device=device,dtype=torch.bfloat16).eval()
        return model,d
    if name=='aim':
        a=load_module('production_aim_extractor',ARCHIVE/'extract_aim_embeddings.py')
        a.COMPILE=False;a._AUTOCAST_BF16=False;a._POOLING='mean';a._POOL_BLOCKS=(14,15,16,17,18,19);a._STOP_AT_BLOCK=19
        model=a.build_model(device,weights=str(weights),dtype='bf16',need_head=False)
        return model,a
    v=load_module('production_vjepa_extractor',ARCHIVE/'extract_vjepa2_embeddings.py')
    v.COMPILE=False
    model=v.build_model(device)
    return model,v

def preprocess(name,blob,mod,device):
    import torch
    from PIL import Image
    import io
    with Image.open(io.BytesIO(blob)) as im:
        im.load(); im=im.convert('RGB')
        if im.size!=(518,518):raise ValueError(f'expected caller-rendered 518x518 view, got {im.size}')
        if name=='dino':return mod.adaptive_transform(im)
    if name=='aim':
        # Match extract_aim_embeddings.py's production gpu_normalize path:
        # uint8 resize/crop -> BF16 cast -> /255 and ImageNet normalization
        # in BF16. The model is loaded with BF16 weights and no autocast.
        u=mod.aim_transform(blob).unsqueeze(0)
        return mod.gpu_normalize(u,device,torch.bfloat16)[0]
    u=mod.fast_draft_transform(blob).unsqueeze(0)
    return mod.gpu_normalize(u,device)[0]

def forward_batch(name,model,mod,items,device):
    import torch
    tensors=[preprocess(name,x['blob'],mod,device) for x in items]
    x=torch.stack(tensors).to(device)
    with torch.inference_mode():
        if name=='dino':
            x=x.to(dtype=torch.bfloat16); y=model(x); y=torch.nn.functional.normalize(y,p=2,dim=-1)
        elif name=='aim': y=mod.embed_pooled(model,x)
        else: y=mod.embed_image_path(model,x)
    if y.ndim!=2 or not bool(torch.isfinite(y).all()):raise RuntimeError('invalid/nonfinite feature output')
    return y.detach().cpu().contiguous()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',required=True,choices=['dino','aim','vjepa2']);ap.add_argument('--manifest',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--device',default='cuda:0');ap.add_argument('--weights',type=Path,help='explicit local AIM backbone checkpoint only');ap.add_argument('--batch',type=int,default=8)
    a=ap.parse_args()
    if not a.device.startswith('cuda'):raise SystemExit('GPU device required for this frozen extraction')
    if a.batch<1 or a.batch>16:raise SystemExit('--batch must be 1..16; use one small fixed bounded batch')
    if not a.manifest.is_file():raise SystemExit('manifest not found')
    raw=a.manifest.read_bytes();manifest=json.loads(raw);items=manifest.get('items')
    if not isinstance(items,list) or not items:raise SystemExit('manifest must contain nonempty items[]')
    if len({r.get('uid') for r in items})!=len(items) or any(not r.get('uid') for r in items):raise SystemExit('uid missing/duplicate')
    sources=model_sources(a.model,a.weights); bindings=[]
    for p in sources:
        if not p.is_file():raise SystemExit(f'missing frozen source/checkpoint: {p}')
        bindings.append({'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)})
    script=Path(__file__).resolve(); script_sha=sha(script); manifest_sha=sha_bytes(raw)
    version=hashlib.sha256(json.dumps({'model':a.model,'manifest_sha256':manifest_sha,'sources':bindings,'script_sha256':script_sha},sort_keys=True).encode()).hexdigest()
    out=a.output/a.model; feature_dir=out/'features';feature_dir.mkdir(parents=True,exist_ok=True)
    state=out/'run.json'
    if state.exists():
        old=json.loads(state.read_text())
        if old.get('version_key')!=version:raise SystemExit('output is bound to different input/model/source; choose a new output directory')
    else:atomic_json(state,{'schema':'panorama_frozen_encoder_run_v1','version_key':version,'model':a.model,'manifest':str(a.manifest),'manifest_sha256':manifest_sha,'source_bindings':bindings,'script_sha256':script_sha,'status':'in_progress'})
    import torch
    device=torch.device(a.device)
    load_started=time.monotonic(); model,mod=load_encoder(a.model,device,a.weights)
    if device.type=='cuda': torch.cuda.synchronize(device)
    load_seconds=time.monotonic()-load_started
    if device.type=='cuda': torch.cuda.reset_peak_memory_stats(device)
    done=0; started=time.monotonic(); forward_seconds=0.0; validated_resume=0
    for start in range(0,len(items),a.batch):
        batch=[]; rows=[]
        for row in items[start:start+a.batch]:
            p=Path(row['path']);blob=p.read_bytes();h=sha_bytes(blob)
            if h!=row.get('sha256'):raise RuntimeError(f'input hash changed: {p}')
            safe=re.sub(r'[^A-Za-z0-9_.-]+','_',row['uid']); fp=feature_dir/(safe+'.pt'); side=feature_dir/(safe+'.json')
            if fp.exists() and side.exists():
                sc=json.loads(side.read_text())
                if (sc.get('version_key')==version and sc.get('input_sha256')==h
                        and sc.get('feature_sha256')==sha(fp)):
                    validated_resume+=1;done+=1;continue
            batch.append({'uid':row['uid'],'path':str(p),'blob':blob,'input_sha256':h});rows.append(row)
        if batch:
            f0=time.monotonic(); feats=forward_batch(a.model,model,mod,batch,device)
            if device.type=='cuda': torch.cuda.synchronize(device)
            forward_seconds+=time.monotonic()-f0
            for i,b in enumerate(batch):
                safe=re.sub(r'[^A-Za-z0-9_.-]+','_',b['uid']); fp=feature_dir/(safe+'.pt');side=feature_dir/(safe+'.json')
                stored=feats[i].to(dtype=torch.float32).contiguous()
                atomic_torch(fp,{'uid':b['uid'],'feature':stored,'dtype':str(stored.dtype),'dim':int(stored.shape[0])},torch)
                atomic_json(side,{'uid':b['uid'],'input_path':b['path'],'input_sha256':b['input_sha256'],'version_key':version,'model':a.model,'feature_sha256':sha(fp),'feature_bytes':fp.stat().st_size,'inference_dtype':str(feats.dtype),'stored_dtype':str(stored.dtype),'dim':int(stored.shape[0])})
            done+=len(batch)
        atomic_json(state,{'schema':'panorama_frozen_encoder_run_v1','version_key':version,'model':a.model,'manifest':str(a.manifest),'manifest_sha256':manifest_sha,'source_bindings':bindings,'script_sha256':script_sha,'status':'in_progress','completed_rows':done,'total_rows':len(items),'elapsed_seconds':time.monotonic()-started,'load_seconds':load_seconds,'forward_seconds':forward_seconds,'validated_resume_rows':validated_resume})
    rss_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    gpu_peak={'allocated_bytes':int(torch.cuda.max_memory_allocated(device)),'reserved_bytes':int(torch.cuda.max_memory_reserved(device))} if device.type=='cuda' else None
    atomic_json(state,{'schema':'panorama_frozen_encoder_run_v1','version_key':version,'model':a.model,'manifest':str(a.manifest),'manifest_sha256':manifest_sha,'source_bindings':bindings,'script_sha256':script_sha,'status':'complete','completed_rows':done,'total_rows':len(items),'elapsed_seconds':time.monotonic()-started,'load_seconds':load_seconds,'forward_seconds':forward_seconds,'validated_resume_rows':validated_resume,'peak_rss_platform_units':rss_peak,'gpu_peak':gpu_peak})
    print(json.dumps({'model':a.model,'rows':done,'dim':int(feats.shape[1]) if 'feats' in locals() else None,'seconds':time.monotonic()-started,'load_seconds':load_seconds,'forward_seconds':forward_seconds,'peak_rss_platform_units':rss_peak,'gpu_peak':gpu_peak,'output':str(out)}))
if __name__=='__main__':main()
