#!/usr/bin/env python3
"""Lossless-dtype canary conversion from BF16 extracted features to FP32 storage.

This performs no encoder inference. It preserves each BF16 value exactly in an
FP32 container and binds every output to its source run, feature bytes and code.
"""
from __future__ import annotations
import argparse, hashlib, json, os, time
from pathlib import Path
import torch

def sha(p: Path) -> str:
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''): h.update(block)
    return h.hexdigest()
def jwrite(p: Path, obj):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n');os.replace(tmp,p)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source-run',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    src=a.source_run.resolve(); statep=src/'run.json'
    state=json.loads(statep.read_text())
    if state.get('status')!='complete' or state.get('model')!='dino': raise SystemExit('source must be a complete DINO run')
    if a.output.exists() and any(a.output.iterdir()): raise SystemExit('output exists and is not empty')
    t0=time.monotonic(); items=[]
    for fp in sorted((src/'features').glob('*.pt')):
        sidep=fp.with_suffix('.json'); side=json.loads(sidep.read_text())
        source_hash=sha(fp)
        if source_hash!=side.get('feature_sha256'): raise SystemExit(f'source feature hash mismatch: {fp.name}')
        x=torch.load(fp,map_location='cpu',weights_only=True);f=x['feature']
        if f.dtype!=torch.bfloat16 or f.ndim!=1 or f.numel()!=4096 or not torch.isfinite(f).all(): raise SystemExit(f'bad source feature tensor: {fp.name}')
        norm=float(f.float().norm())
        if abs(norm-1.0)>0.01: raise SystemExit(f'nonunit source feature: {fp.name}: {norm}')
        outf=f.to(torch.float32).contiguous()
        if not torch.equal(outf.to(torch.bfloat16),f): raise SystemExit(f'FP32 conversion changed BF16 values: {fp.name}')
        outp=a.output/'features'/fp.name;outp.parent.mkdir(parents=True,exist_ok=True)
        tmp=outp.with_suffix(outp.suffix+'.tmp');torch.save({'uid':x['uid'],'feature':outf,'dtype':'torch.float32','dim':4096},tmp);os.replace(tmp,outp)
        items.append({'uid':x['uid'],'source_path':str(fp),'source_sha256':source_hash,'output_path':str(outp),'output_sha256':sha(outp),'shape':[4096],'inference_dtype':'torch.bfloat16','stored_dtype':'torch.float32','source_norm':norm})
    if len(items)!=int(state['total_rows']): raise SystemExit('source feature count differs from source run total')
    jwrite(a.output/'storage_cast_receipt.json',{'schema':'panorama_feature_storage_cast_v1','operation':'BF16-to-FP32 container conversion; values round-trip exactly to original BF16','source_run':str(src),'source_run_json_sha256':sha(statep),'source_version_key':state['version_key'],'converter_path':str(Path(__file__).resolve()),'converter_sha256':sha(Path(__file__).resolve()),'items':items,'count':len(items),'elapsed_seconds':time.monotonic()-t0})
    print(json.dumps({'count':len(items),'output':str(a.output),'elapsed_seconds':time.monotonic()-t0}))
if __name__=='__main__':main()
