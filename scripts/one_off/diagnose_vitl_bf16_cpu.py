#!/usr/bin/env python3
"""Bounded one-photo BF16 GPU and FP32 CPU forensic checks; no threshold changes."""
import argparse
import gc
import glob
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

from diagnose_region_atom_reproduction import hashfile,measure,write,REPO,ROOT

sys.path[:0]=[str(REPO/'graph_pipeline'),str(REPO/'scripts/archive_ingestion')]


def prepare(out):
    import torch
    p=ROOT/'local_perturbation_baseline_generation_01/protocol.json'
    x=json.loads(p.read_text())['examples'][0];receipt=json.loads(Path(x['patch_receipt']['path']).read_text())
    weights=[]
    for key,sha_key in [('backbone_file','backbone_sha1'),('head_file','head_sha1')]:
        paths=glob.glob('/media/jubooz/DISK_2/hf_cache/hub/models--PIA-SPACE-LAB--*/snapshots/*/'+receipt['model_shas'][key]);assert len(paths)==1
        local=Path(paths[0]);cached=Path(torch.hub.get_dir())/'checkpoints'/local.resolve().name
        assert hashfile(local,'sha1')==receipt['model_shas'][sha_key]
        assert cached.exists() and hashfile(cached,'sha1')==receipt['model_shas'][sha_key]
        weights.append(dict(local=str(local),actual_hub_cache=str(cached),sha1=receipt['model_shas'][sha_key],both_match_historical=True))
    assert hashfile(x['canonical_crop']['path'])==x['canonical_crop']['sha256']
    with Image.open(x['canonical_crop']['path']) as im:arr=np.ascontiguousarray(np.asarray(im.convert('RGB')).transpose(2,0,1))[None].copy()
    sh=torch.load(x['patch_path'],map_location='cpu',weights_only=False,mmap=True)
    q=sh['q'][x['local_row']].numpy().copy();scale=sh['scale'][x['local_row']].numpy().copy();del sh
    cls=torch.load(Path(x['patch_path']).with_name(x['stem']+'.vitl.cls.pt'),map_location='cpu',weights_only=False,mmap=True)
    raw=cls['cls_raw'][x['local_row']].numpy().astype(np.float32);global0=cls['global'][x['local_row']].numpy().astype(np.float32);del cls
    assert arr.shape==(1,3,518,518) and q.shape==(64,1024) and raw.shape==(1024,)
    assert not torch.cuda.is_initialized()
    out.mkdir(exist_ok=True)
    write(out/'protocol.json',dict(image_uid=x['image_uid'],cases=['GPU4090 BF16 batch1; rawCLS/global/regions','CPU FP32 rawCLS using exactly the same GPU-preprocessed tensor'],
        historical_precision=x['precision'],weights=weights,original_protocol_sha256=hashfile(p),script_sha256=hashfile(__file__),
        guard='Original baseline tolerance unchanged; these are forensic alternatives, not a reinterpretation of precision receipts.'))
    return x,arr,q,scale,raw,global0


def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('command',choices=['preflight','run'])
    a.add_argument('--out',type=Path,default=ROOT/'local_perturbation_bf16_cpu_diagnostic');args=a.parse_args()
    x,arr,q,scale,raw0,g0=prepare(args.out)
    if args.command=='preflight':print('Preflight PASS: actual torch.hub cache hashes, pixels, shapes; CUDA uninitialized.');return
    import torch
    import dinotxt_bridge
    from extract_vitl_patch_stream import Tower,quantize_int8_np,dequantize_np
    torch.set_num_threads(8);torch.manual_seed(20260923)
    prop=torch.cuda.get_device_properties(0);assert 'bfdab0cf-4304-7dd7-249f-c0be6e58f310' in str(prop.uuid)
    torch.cuda.set_per_process_memory_fraction(2.65*2**30/prop.total_memory);torch.cuda.reset_peak_memory_stats()
    original=dinotxt_bridge._model
    def loader():
        old=torch.nn.Module.cuda
        try:
            torch.nn.Module.cuda=lambda m,*a,**k:m;model,tok,meta=original()
        finally:torch.nn.Module.cuda=old
        del model.text_model
        return model.cuda(),tok,meta
    try:dinotxt_bridge._model=loader;tower=Tower(precision='bf16')
    finally:dinotxt_bridge._model=original
    start=time.monotonic();inp=torch.from_numpy(arr)
    pre=tower._pre(inp).cpu()
    val=tower.forward(inp,precision='bf16');regs=val['regions_al'][0].float().cpu().numpy().copy()
    cr=val['cls_raw'][0].float().cpu().numpy().copy();g=val['global'][0].float().cpu().numpy().copy()
    qi,sc=quantize_int8_np(regs);deq=dequantize_np(qi,sc);stored=dequantize_np(q,scale)
    gpu=dict(device_name=prop.name,device_uuid=str(prop.uuid),torch=torch.__version__,precision='bf16',batch=1,
        seconds=time.monotonic()-start,regions_vs_stored=measure(deq,stored),raw_cls_vs_stored=measure(cr,raw0),
        global_vs_stored=measure(g,g0),raw_cls_dtype=str(val['cls_raw'].dtype),regions_dtype=str(val['regions_al'].dtype),
        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
    write(args.out/'gpu_bf16.json',gpu)
    np.savez(args.out/'gpu_vectors.npz',regions=deq,cls=cr,global_tokens=g)
    # CPU comparison keeps the exact normalized/resized tensor fixed and moves only backbone runtime.
    backbone=tower.vm.backbone.cpu().eval()
    del val,tower,inp;gc.collect();torch.cuda.empty_cache()
    start=time.monotonic()
    with torch.no_grad(),torch.autocast('cpu',enabled=False):
        t=backbone.get_intermediate_layers(pre,n=1,return_class_token=True,return_extra_tokens=True)
    cpu=t[-1][1][0].float().cpu().numpy().copy()
    ref=np.load(ROOT/'local_perturbation_one_photo_diagnostic/vectors.npz')['fp32_b1_cls']
    cpu_result=dict(device='CPU',threads=torch.get_num_threads(),seconds=time.monotonic()-start,
        raw_cls_vs_stored=measure(cpu,raw0),raw_cls_vs_current_gpu_fp32=measure(cpu,ref),
        same_preprocessed_tensor=True)
    write(args.out/'cpu_fp32.json',cpu_result);np.save(args.out/'cpu_cls.npy',cpu)
    write(args.out/'complete.json',dict(protocol_sha256=hashfile(args.out/'protocol.json'),gpu=gpu,cpu=cpu_result))
    print(json.dumps(dict(gpu=gpu,cpu=cpu_result)))


if __name__=='__main__':main()
