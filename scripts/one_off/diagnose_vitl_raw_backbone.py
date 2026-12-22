#!/usr/bin/env python3
"""One original, raw ViT-L CLS only; capped original-device reproduction check."""
import argparse
import glob
import hashlib
import json
import os
import subprocess
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image

REPO=Path(__file__).resolve().parents[2]
ROOT=REPO/'graph_pipeline/outputs_v2_7b/landscape_content_separation_20260923'
sys.path[:0]=[str(REPO/'graph_pipeline'),str(REPO/'scripts/archive_ingestion'),str(REPO/'tools/dinov3')]


def sha(path,kind='sha256'):
    h=hashlib.new(kind)
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def write(path,obj):
    temp=path.with_suffix('.tmp.json');temp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');temp.replace(path)


def preflight(out):
    protocol=ROOT/'local_perturbation_baseline_generation_01/protocol.json'
    x=json.loads(protocol.read_text())['examples'][0]
    r=json.loads(Path(x['patch_receipt']['path']).read_text());hs=r['model_shas']
    paths=glob.glob('/media/jubooz/DISK_2/hf_cache/hub/models--PIA-SPACE-LAB--*/snapshots/*/'+hs['backbone_file'])
    assert len(paths)==1;backbone=paths[0];assert sha(backbone,'sha1')==hs['backbone_sha1']
    audit=json.loads((ROOT/'local_perturbation_pixel_audit/audit.json').read_text())
    assert audit['raw_bytes_equal'] and audit['producer_decode_vs_staged_png']['equal']
    assert sha(x['canonical_crop']['path'])==x['canonical_crop']['sha256']
    with Image.open(x['canonical_crop']['path']) as im:arr=np.ascontiguousarray(np.asarray(im.convert('RGB')).transpose(2,0,1))[None].copy()
    import torch
    cls_path=Path(x['patch_path']).with_name(x['stem']+'.vitl.cls.pt')
    sh=torch.load(cls_path,map_location='cpu',weights_only=False,mmap=True)
    stored=sh['cls_raw'][x['local_row']].numpy().astype(np.float32);del sh
    assert arr.shape==(1,3,518,518) and stored.shape==(1024,)
    assert not torch.cuda.is_initialized()
    out.mkdir(exist_ok=True)
    data=dict(image_uid=x['image_uid'],native_row=x['native_row'],original_precision=r['precision'],
        original_protocol_sha256=sha(protocol),script_sha256=sha(__file__),checkpoint_path=backbone,
        checkpoint_sha1=hs['backbone_sha1'],historical_checkpoint_exact=True,
        input_pixel_sha256=hashlib.sha256(arr.tobytes()).hexdigest(),input_strides=list(arr.strides),
        original_crop_path=x['canonical_crop']['path'],cuda_initialized_during_preflight=False)
    return data,arr,stored


def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('command',choices=['preflight','run'])
    a.add_argument('--out',type=Path,default=ROOT/'local_perturbation_raw_backbone_5090')
    a.add_argument('--memory-gib',type=float,default=1.30)
    args=a.parse_args();receipt,arr,stored=preflight(args.out)
    write(args.out/'preflight.json',receipt)
    if args.command=='preflight':print(json.dumps(receipt));return
    import torch
    from dinov3.hub.backbones import dinov3_vitl16
    from extract_vitl_patch_stream import Tower
    from ws3d_causal_ablation import IMAGENET_MEAN,IMAGENET_STD
    torch.set_num_threads(2);torch.manual_seed(20260923)
    free_mib=int(subprocess.check_output(['nvidia-smi','-i','GPU-61309012-c7a0-80d7-a6cf-9e2fdc232bef',
        '--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
    if free_mib<1880:
        write(args.out/'result.json',dict(outcome='insufficient_free_before_cuda',free_mib=free_mib,required_mib=1880))
        print('Deferred: actual NVML free below1880MiB before CUDA initialization');return
    prop=torch.cuda.get_device_properties(0)
    expected='61309012-c7a0-80d7-a6cf-9e2fdc232bef'
    assert expected in str(prop.uuid),'This diagnostic is specifically the original physical5090'
    torch.cuda.set_per_process_memory_fraction(args.memory_gib*2**30/prop.total_memory)
    torch.cuda.reset_peak_memory_stats()
    receipt.update(device_name=prop.name,device_uuid=str(prop.uuid),total_gib=prop.total_memory/2**30,
        visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),torch=torch.__version__,
        cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),allocator_cap_gib=args.memory_gib,
        nvml_free_before_cuda_mib=free_mib)
    write(args.out/'runtime.json',receipt)
    start=time.monotonic()
    try:
        model=dinov3_vitl16(pretrained=True,weights=receipt['checkpoint_path']).eval().cuda()
        prep=SimpleNamespace(torch=torch,P_patch=16,
            mean=torch.tensor(np.array(IMAGENET_MEAN,np.float32).reshape(1,3,1,1)).cuda(),
            std=torch.tensor(np.array(IMAGENET_STD,np.float32).reshape(1,3,1,1)).cuda())
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.set_float32_matmul_precision('highest')
        x=Tower._pre(prep,torch.from_numpy(arr))
        with torch.no_grad(),torch.autocast('cuda',enabled=False):
            tokens=model.get_intermediate_layers(x,n=1,return_class_token=True,return_extra_tokens=True)
        raw=tokens[-1][1][0].float().cpu().numpy()
        cosine=float(raw@stored/(np.linalg.norm(raw)*np.linalg.norm(stored)))
        rel=float(np.linalg.norm(raw-stored)/np.linalg.norm(stored))
        prior=np.load(ROOT/'local_perturbation_one_photo_diagnostic/vectors.npz')['fp32_b1_cls']
        result=dict(outcome='measured',seconds=time.monotonic()-start,cosine_vs_stored=cosine,
            relative_l2_vs_stored=rel,max_absolute_error_vs_stored=float(abs(raw-stored).max()),
            cosine_vs_current_4090=float(raw@prior/(np.linalg.norm(raw)*np.linalg.norm(prior))),
            relative_l2_vs_current_4090=float(np.linalg.norm(raw-prior)/np.linalg.norm(prior)))
        np.savez(args.out/'vectors.npz',current_5090_cls=raw,stored_cls=stored,current_4090_cls=prior)
    except torch.OutOfMemoryError as e:
        result=dict(outcome='self_allocator_oom',seconds=time.monotonic()-start,error=str(e)[:1500])
    result.update(peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,runtime_sha256=sha(args.out/'runtime.json'))
    write(args.out/'result.json',result);print(json.dumps(result))


if __name__=='__main__':main()
