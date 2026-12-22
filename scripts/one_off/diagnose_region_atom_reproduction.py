#!/usr/bin/env python3
"""One byte-verified original, six bounded GPU precision/batch diagnostics.

No perturbations, guard relaxation, fitting, or full-panel rerun. Historical
producer/checkpoint identities and actual CUDA UUID are part of the receipt.
"""
import argparse
import glob
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import PIL
from PIL import Image

REPO=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(REPO/'graph_pipeline'),str(REPO/'scripts/archive_ingestion')]
ROOT=REPO/'graph_pipeline/outputs_v2_7b/landscape_content_separation_20260923'


def hashfile(path,kind='sha256'):
    h=hashlib.new(kind)
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def write(path,obj):
    t=path.with_suffix('.tmp.json');t.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');t.replace(path)


def measure(a,b):
    a=np.asarray(a,np.float32).reshape(-1,a.shape[-1]);b=np.asarray(b,np.float32).reshape(a.shape)
    norm=lambda x:np.linalg.norm(x,axis=1)
    c=(a*b).sum(1)/(norm(a)*norm(b)).clip(1e-12)
    rel=norm(a-b)/norm(b).clip(1e-12)
    return dict(min_cosine=float(c.min()),median_cosine=float(np.median(c)),max_relative_l2=float(rel.max()),
        median_relative_l2=float(np.median(rel)),max_absolute_error=float(abs(a-b).max()),bitwise_equal=bool(np.array_equal(a,b)))


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--allow-gpu',action='store_true')
    ap.add_argument('--out',type=Path,default=ROOT/'local_perturbation_one_photo_diagnostic')
    ap.add_argument('--memory-gib',type=float,default=2.65);args=ap.parse_args()
    assert args.allow_gpu,'Root coordination required'
    args.out.mkdir(exist_ok=True)
    assert not (args.out/'complete.json').exists(),'Completed diagnostic already exists'
    protocol=ROOT/'local_perturbation_baseline_generation_01/protocol.json'
    p=json.loads(protocol.read_text());x=p['examples'][0]
    audit=ROOT/'local_perturbation_pixel_audit/audit.json';au=json.loads(audit.read_text())
    assert au['image_uid']==x['image_uid'] and au['raw_bytes_equal'] and au['producer_decode_vs_staged_png']['equal']
    receipt=json.loads(Path(x['patch_receipt']['path']).read_text())
    sources={Path(v['path']).resolve() for v in p['sources']}
    historical=receipt['model_shas'];checks={}
    for name,sha_name in [('backbone_file','backbone_sha1'),('head_file','head_sha1')]:
        candidates=glob.glob('/media/jubooz/DISK_2/hf_cache/hub/models--PIA-SPACE-LAB--*/snapshots/*/'+historical[name])
        assert len(candidates)==1
        file=Path(candidates[0]);assert file.resolve() in sources
        got=hashfile(file,'sha1')
        assert got==historical[sha_name];checks[name]={'path':str(file),'sha1':got,'historical_match':True}
    bridge=REPO/'graph_pipeline/dinotxt_bridge.py';assert hashfile(bridge,'sha1')==historical['bridge_module_sha1']
    frozen=dict(version=1,image_uid=x['image_uid'],native_row=x['native_row'],local_row=x['local_row'],
        cases=[dict(precision=precision,batch=batch,layout='nchw') for precision in ('fp32','tf32') for batch in (1,2,4)]+
              [dict(precision=precision,batch=1,layout='channels_last') for precision in ('fp32','tf32')],
        historical_precision=receipt['precision'],historical_batch=32,historical_gpu='W3, PCI-order GPU0 / RTX5090, extraction log 2026-09-02 20:39:57',
        historical_weight_identity=checks,bridge_sha1=hashfile(bridge,'sha1'),
        original_protocol_sha256=hashfile(protocol),pixel_audit_sha256=hashfile(audit),
        script_sha256=hashfile(__file__),memory_allocator_cap_gib=args.memory_gib,
        note='Diagnostic only. Frozen original reproduction guard remains unchanged.')
    write(args.out/'diagnostic_protocol.json',frozen)
    import torch
    import dinotxt_bridge
    from extract_vitl_patch_stream import Tower,quantize_int8_np,dequantize_np
    torch.set_num_threads(2);torch.manual_seed(20260923);np.random.seed(20260923)
    prop=torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(args.memory_gib*2**30/prop.total_memory)
    torch.cuda.reset_peak_memory_stats()
    runtime=dict(torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
        pillow=PIL.__version__,numpy=np.__version__,python=platform.python_version(),
        device_name=prop.name,device_uuid=str(getattr(prop,'uuid','unavailable')),
        device_total_gib=prop.total_memory/2**30,visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        cuda_device_order=os.environ.get('CUDA_DEVICE_ORDER'),
        nvidia_inventory=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,pci.bus_id','--format=csv,noheader'],text=True).splitlines())
    write(args.out/'runtime.json',runtime)
    original_loader=dinotxt_bridge._model
    def loader():
        old=torch.nn.Module.cuda
        try:
            torch.nn.Module.cuda=lambda module,*a,**kw:module
            model,tok,meta=original_loader()
        finally:torch.nn.Module.cuda=old
        del model.text_model
        return model.cuda(),tok,meta
    try:
        dinotxt_bridge._model=loader;tower=Tower(precision='fp32',compile=False)
    finally:dinotxt_bridge._model=original_loader
    assert not any(m.training for m in tower.model.modules())
    with Image.open(x['canonical_crop']['path']) as im:original_pixels=np.asarray(im.convert('RGB')).copy()
    arr=original_pixels.transpose(2,0,1).copy()
    sh=torch.load(x['patch_path'],map_location='cpu',mmap=True,weights_only=False);lr=x['local_row']
    stored=dequantize_np(sh['q'][lr].numpy(),sh['scale'][lr].numpy()).copy();del sh
    cls_path=Path(x['patch_path']).with_name(x['stem']+'.vitl.cls.pt')
    cls=torch.load(cls_path,map_location='cpu',mmap=True,weights_only=False)
    stored_cls=cls['cls_raw'][lr].numpy().astype(np.float32);stored_global=cls['global'][lr].numpy().astype(np.float32);del cls
    results=[];arrays=dict(stored_regions=stored,stored_cls=stored_cls,stored_global=stored_global)
    start=time.monotonic()
    for c in frozen['cases']:
        tag=c['precision']+'_b'+str(c['batch'])+('_channels_last' if c['layout']=='channels_last' else '');t=time.monotonic()
        try:
            batch_pixels=(np.stack([original_pixels.transpose(2,0,1)]*c['batch']) if c['layout']=='channels_last'
                          else np.repeat(arr[None],c['batch'],axis=0))
            inp=torch.from_numpy(batch_pixels)
            val=tower.forward(inp,precision=c['precision'])
            allregions=val['regions_al'].cpu().numpy();first=allregions[0].copy()
            g=val['global'][0].cpu().numpy().copy();cr=val['cls_raw'][0].cpu().numpy().copy()
            q,sc=quantize_int8_np(first);deq=dequantize_np(q,sc)
            r=dict(**c,tag=tag,seconds=time.monotonic()-t,
                input_strides=list(inp.stride()),
                quantized_regions_vs_stored=measure(deq,stored),raw_cls_vs_stored=measure(cr,stored_cls),
                projected_global_vs_stored=measure(g,stored_global),
                duplicate_rows_max_absolute_difference=float(abs(allregions-allregions[0]).max()))
            for name,v in [('regions',first),('dequantized',deq),('cls',cr),('global',g)]:arrays[tag+'_'+name]=v
            if tag!='fp32_b1':r['unquantized_regions_vs_fp32_b1']=measure(first,arrays['fp32_b1_regions'])
            del val,inp,allregions
        except torch.OutOfMemoryError as e:
            r=dict(**c,tag=tag,error='own_allocator_oom',details=str(e)[:700]);torch.cuda.empty_cache()
        results.append(r);write(args.out/'results.json',dict(runtime=runtime,cases=results))
    np.savez_compressed(args.out/'vectors.npz',**arrays)
    write(args.out/'complete.json',dict(cases=len(results),seconds=time.monotonic()-start,
        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
        runtime_sha256=hashfile(args.out/'runtime.json'),results_sha256=hashfile(args.out/'results.json'),
        vectors_sha256=hashfile(args.out/'vectors.npz')))
    print(json.dumps(results))


if __name__=='__main__':main()
