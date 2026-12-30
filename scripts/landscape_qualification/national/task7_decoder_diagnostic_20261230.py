#!/usr/bin/env python3
"""One admitted Task 7 localization: original four-face tower versus retained B1.

This writes new diagnostic evidence only. It does not replace the original score
file, the failed parity fixture, or the fixed acceptance criterion.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

ROOT = Path('/home/jubooz/landscape_signatures')
EVIDENCE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task7_repair_20261230/implementation')
SNAP = Path('/media/jubooz/DISK_2/hf_cache/hub/models--PIA-SPACE-LAB--dinov3_vitl16_dinotxt_vision_head_and_text_encoder/snapshots/182463bf05a7b7ecb3bd9b4bf2a026ccb4054931')
HEAD = SNAP/'dinov3_vitl16_dinotxt_vision_head_and_text_encoder-a442d8f5.pth'
BACKBONE = SNAP/'dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth'
BPE = SNAP/'bpe_simple_vocab_16e6.txt.gz'
STATE = ROOT/'graph_pipeline/outputs_v2_vitl_multilevel_axes_20261002/production/axes/9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475/patch_state.pt'
AXES = STATE.parent/'axes.npz'
SAE = ROOT/'graph_pipeline/outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv/params.pt'
ROLES = ROOT/'graph_pipeline/outputs_v2_vitl_tunnel_filtered_20260924/atom_roles.parquet'
CROP_RECEIPT = Path('/media/jubooz/EXTERNAL_3/human_study_options_20261009/temporal/receipts/7e510b2a45cec97fef45cd56.json')
CROP_ROOT = CROP_RECEIPT.parent.parent
REFERENCE = CROP_ROOT/'scores/7e510b2a45cec97fef45cd56.npz'
INPUT_BINDING = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/national_ordered_bridge_20261228/parity_input_binding.json')
OLD_RUN = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task7_ordered_parity_20261230/operation_runtime_correction/run/arrays.npz')
STANDARD_DECODER_RECEIPT = EVIDENCE.parent/'decoder_standard/receipt.json'
TEACHER_DECODER_RECEIPT = EVIDENCE.parent/'decoder_teacher/receipt.json'
TEACHER_PIXELS = EVIDENCE.parent/'decoder_teacher/pixels.npy'
OUTPUT = EVIDENCE/'operation_decoder_boundcache/run'
ASSETS = (HEAD,BACKBONE,BPE,STATE,AXES,SAE,ROLES,CROP_RECEIPT,REFERENCE,INPUT_BINDING,OLD_RUN,
          STANDARD_DECODER_RECEIPT,TEACHER_DECODER_RECEIPT,TEACHER_PIXELS)
SOURCES = (ROOT/'scripts/archive_ingestion/extract_vitl_patch_stream.py',
           ROOT/'scripts/one_off/score_study_temporal_images_20261009.py',
           ROOT/'scripts/landscape_qualification/national/national_ordered_from_tokens.py',
           ROOT/'graph_pipeline/s36_region_sae.py',
           ROOT/'graph_pipeline/explanatory_axes/multilevel/model.py',
           ROOT/'graph_pipeline/dinotxt_bridge.py')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()


def require(condition, message):
    if not condition:raise ValueError(message)


def compare(got, ref):
    a=np.asarray(got);b=np.asarray(ref)
    require(a.shape==b.shape and a.dtype==b.dtype,'comparison shape/dtype mismatch')
    d=a.astype(np.float64)-b.astype(np.float64)
    finite=np.isfinite(a)&np.isfinite(b)
    return dict(shape=list(a.shape),dtype=str(a.dtype),bitwise_equal=bool(a.tobytes()==b.tobytes()),
                finite_pattern_match=bool(np.array_equal(np.isfinite(a),np.isfinite(b))),
                max_abs_error=float(np.max(np.abs(d[finite]))) if finite.any() else None,
                changed_values=int(np.count_nonzero(a!=b)))


def main():
    p=argparse.ArgumentParser();p.add_argument('--admission',type=Path,required=True);a=p.parse_args()
    admission=json.loads(a.admission.read_text())
    require(admission['schema']=='task7_original_tower_diagnostic_v1' and admission['authorized'] is True,'admission invalid')
    require(admission['script_sha256']==sha(__file__),'script changed')
    require(admission['runtime_python']==str(Path(sys.executable).resolve()),'runtime changed')
    require(admission['output']==str(OUTPUT) and not OUTPUT.exists(),'output not new')
    for path in ASSETS:
        require(path.is_file() and sha(path)==admission['input_sha256'][str(path)],f'asset changed: {path}')
    for path in SOURCES:
        require(sha(path)==admission['source_sha256'][str(path)],f'source changed: {path}')
    binding=json.loads(INPUT_BINDING.read_text())
    rows=binding['rows'];require([r['face_index'] for r in rows]==[1,2,3],'retained face set changed')
    receipt=json.loads(CROP_RECEIPT.read_text())
    require([r['face'] for r in receipt['faces']]==[0,1,2,3],'crop face set changed')
    for r,face in zip(rows,receipt['faces'][1:]):
        require(r['crop_file_sha256']==face['crop_sha256'],'retained and original crop identity differs')
    images=[]
    for face in receipt['faces']:
        path=CROP_ROOT/face['crop'];require(sha(path)==face['crop_sha256'],'crop bytes changed')
        images.append(np.asarray(Image.open(path).convert('RGB')).transpose(2,0,1))
    images=np.stack(images);require(images.shape==(4,3,518,518) and images.dtype==np.uint8,'crop shape changed')
    standard_receipt=json.loads(STANDARD_DECODER_RECEIPT.read_text())
    teacher_receipt=json.loads(TEACHER_DECODER_RECEIPT.read_text())
    require([x['face'] for x in standard_receipt['rows']]==[1,2,3],
            'standard decoder receipt faces changed')
    require([x['face'] for x in teacher_receipt['rows']]==[1,2,3],
            'teacher decoder receipt faces changed')
    teacher_pixels=np.load(TEACHER_PIXELS,allow_pickle=False)
    require(teacher_pixels.shape==(3,3,518,518) and teacher_pixels.dtype==np.uint8,
            'teacher decoder pixel array changed')
    for row,standard_row,teacher_row,pixels in zip(rows,standard_receipt['rows'],
                                                    teacher_receipt['rows'],teacher_pixels):
        face=row['face_index']
        require(hashlib.sha256(images[face].tobytes()).hexdigest()==standard_row['pixel_sha256'],
                f'standard decoded pixel identity changed: face {face}')
        require(hashlib.sha256(pixels.tobytes()).hexdigest()==teacher_row['pixel_sha256']
                ==row['pixel_sha256'],f'teacher decoded pixel identity changed: face {face}')
        require(standard_row['file_sha256']==teacher_row['file_sha256']==receipt['faces'][face]['crop_sha256'],
                f'crop bytes disagree across decoder receipts: face {face}')
    retained=[]
    for row in rows:
        require(sha(row['array_path'])==row['array_sha256'],'retained archive changed')
        with np.load(row['array_path'],allow_pickle=False) as z:retained.append(z['verification_pt_al_fp32'])
    retained=np.stack(retained)
    with np.load(REFERENCE,allow_pickle=False) as z:
        ref={k:z[k].copy() for k in ('scores','support_bits','evidence','supported')}
    with np.load(OLD_RUN,allow_pickle=False) as z:
        old={k:z[k].copy() for k in ('computed_scores','computed_bits','computed_evidence')}

    # No CUDA import or allocation before the shared card admission.
    sys.path.insert(0,str(ROOT/'scripts/biel_visual_graph'))
    import teacher_local as TL
    lock,card=TL.admit(1)
    os.environ['CUDA_DEVICE_ORDER']='PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES']=card['uuid']
    os.environ['HF_HUB_OFFLINE']='1'
    cache=EVIDENCE/'operation_decoder_boundcache/cache'
    cache.mkdir(parents=True,exist_ok=False)
    for key,subdir in (('CUDA_CACHE_PATH','cuda'),('TORCH_EXTENSIONS_DIR','torch_extensions'),
                       ('XDG_CACHE_HOME','xdg'),('TRITON_CACHE_DIR','triton')):
        path=cache/subdir;path.mkdir()
        os.environ[key]=str(path)
    sys.path[:0]=[str(ROOT/'graph_pipeline'),str(ROOT/'scripts/one_off'),
                  str(ROOT/'scripts/archive_ingestion'),str(ROOT/'scripts/landscape_qualification/national'),
                  str(ROOT/'tools/dinov3')]
    # Only text-tokenizer dependencies; never expose a second runtime's numerical/image modules.
    sys.path.insert(0,str(EVIDENCE/'tokenizer_dependencies'))
    import torch
    import pandas as pd
    checkpoints=cache/'xdg/torch/hub/checkpoints'
    checkpoints.mkdir(parents=True)
    for weight in (HEAD,BACKBONE):
        for name in {weight.name,weight.resolve().name}:
            (checkpoints/name).symlink_to(weight.resolve())
    require(Path(torch.hub.get_dir())==cache/'xdg/torch/hub','unexpected hub cache')
    import dinotxt_bridge
    import extract_vitl_patch_stream as X
    from s36_region_sae import load_params,encode_rows
    from score_study_temporal_images_20261009 import make_batch
    from national_ordered_from_tokens import score_from_aligned_patches
    from explanatory_axes.multilevel import model as M
    from dinov3.hub.dinotxt import dinov3_vitl16_dinotxt_tet1280d20h24l as build
    torch.set_num_threads(2);torch.manual_seed(20261009)
    require(torch.cuda.is_available() and torch.cuda.device_count()==1,'wrong card visibility')
    torch.cuda.set_per_process_memory_fraction(.8)
    state,_,_=M.load_checkpoint(STATE,device='cuda')
    with np.load(AXES,allow_pickle=False) as z:
        mean=torch.as_tensor(z['scene_mean'],dtype=torch.float64,device='cuda')
        V=torch.as_tensor(z['scene_V'],dtype=torch.float64,device='cuda')
        mean_np=z['scene_mean'].copy();V_np=z['scene_V'].copy()
    with torch.no_grad():tabs=M._tables(state,M.GEMM)
    params=load_params(SAE,'cuda')
    table=pd.read_parquet(ROLES,columns=['atom','corrected_role']).sort_values('atom')
    names=('landscape-consistent','capture-consistent','mixed','tunnel-associated','weak or uncertain')
    require(np.array_equal(table.atom.to_numpy(),np.arange(32768)),'role identities invalid')
    roles=np.array([names.index(v) for v in table.corrected_role],np.uint8)

    def visual_only():
        old_cuda=torch.nn.Module.cuda
        try:
            torch.nn.Module.cuda=lambda module,*args,**kwargs:module
            model,tok=build(pretrained=True,weights=str(HEAD),backbone_weights=str(BACKBONE),bpe_path_or_url=str(BPE))
        finally:torch.nn.Module.cuda=old_cuda
        del model.text_model
        return model.eval().cuda(),tok,dict(head=HEAD.name,backbone=BACKBONE.name)
    old_model=dinotxt_bridge._model
    try:
        dinotxt_bridge._model=visual_only
        tower=X.Tower(precision='tf32',compile=False)
    finally:dinotxt_bridge._model=old_model
    require(tower.meta['head']==HEAD.name and tower.meta['backbone']==BACKBONE.name,'tower weight metadata changed')

    captured=[];base_pool=X.pool_regions
    def capture_pool(tokens,P):
        out=base_pool(tokens,P)
        captured.append((tokens.detach().cpu().numpy().copy(),out.detach().cpu().numpy().copy()))
        return out
    X.pool_regions=capture_pool
    try:
        with torch.no_grad():b4=tower.forward(torch.from_numpy(images))['regions_al'].cpu().numpy()
        require(len(captured)==1,'unexpected B4 pooling calls')
        patch4,pool4=captured.pop();require(np.array_equal(pool4,b4),'B4 capture mismatch')
        singles=[];patch1=[];pool1=[]
        for face in (1,2,3):
            with torch.no_grad():one=tower.forward(torch.from_numpy(images[face:face+1]))['regions_al'].cpu().numpy()
            require(len(captured)==1,'unexpected B1 pooling calls')
            pt,pooled=captured.pop();require(np.array_equal(one,pooled),'B1 capture mismatch')
            singles.append(one);patch1.append(pt);pool1.append(pooled)
        teacher_patch=[];teacher_pool=[]
        for i in range(3):
            with torch.no_grad():one=tower.forward(torch.from_numpy(teacher_pixels[i:i+1]))['regions_al'].cpu().numpy()
            require(len(captured)==1,'unexpected teacher-pixel B1 pooling calls')
            pt,pooled=captured.pop();require(np.array_equal(one,pooled),'teacher-pixel B1 capture mismatch')
            teacher_patch.append(pt);teacher_pool.append(pooled)
    finally:X.pool_regions=base_pool
    patch1=np.concatenate(patch1);pool1=np.concatenate(pool1)
    teacher_patch=np.concatenate(teacher_patch);teacher_pool=np.concatenate(teacher_pool)

    def original_score(pooled):
        q,sc=X.quantize_int8_np(pooled)
        tokens=X.dequantize_np(q,sc).reshape(-1,1024)
        norms=np.linalg.norm(tokens,axis=1).astype(np.float16)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.set_float32_matmul_precision('highest')
        codes=encode_rows(params,tokens,batch=256)
        batch,supported,bits,evidence=make_batch(codes,roles,norms)
        scores=np.full((len(pooled),2112),np.nan,np.float32)
        if len(supported):
            tb=M.as_torch(batch,'cuda')
            with torch.no_grad():
                sol=M._solve_views(tb,state,M.shrink_of('kappa',tb),None,tabs,M.GEMM,need_a=True,route='auto')
                theta=torch.cat([sol['a'],sol['q']],1)
                scores[supported]=((theta-mean)@V).cpu().numpy().astype(np.float32)
        return dict(scores=scores,bits=bits,evidence=evidence,supported=supported,q=q,scale=sc,tokens=tokens)
    orig4=original_score(b4)
    orig1=[]
    for i in range(3):orig1.append(original_score(pool1[i:i+1]))
    orig1=dict(scores=np.concatenate([x['scores'] for x in orig1]),
               bits=np.concatenate([x['bits'] for x in orig1]),
               evidence=np.concatenate([x['evidence'] for x in orig1]))
    orig_teacher=[]
    for i in range(3):orig_teacher.append(original_score(teacher_pool[i:i+1]))
    orig_teacher=dict(scores=np.concatenate([x['scores'] for x in orig_teacher]),
                      bits=np.concatenate([x['bits'] for x in orig_teacher]),
                      evidence=np.concatenate([x['evidence'] for x in orig_teacher]))
    bridge4=score_from_aligned_patches(patch4,view_ids=(0,1,2,3),sae_params=params,
        roles=roles,visual_state=state,scene_mean=mean_np,scene_V=V_np)
    bridge3=score_from_aligned_patches(patch4[1:],view_ids=(1,2,3),sae_params=params,
        roles=roles,visual_state=state,scene_mean=mean_np,scene_V=V_np)
    bridge1=[]
    for i in range(3):
        bridge1.append(score_from_aligned_patches(patch1[i:i+1],view_ids=(i+1,),sae_params=params,
            roles=roles,visual_state=state,scene_mean=mean_np,scene_V=V_np))
    bridge1=dict(scores=np.concatenate([x['scores'] for x in bridge1]),
                 bits=np.concatenate([x['support_bits'] for x in bridge1]),
                 evidence=np.concatenate([x['evidence'] for x in bridge1]))
    bridge_teacher=[]
    for i in range(3):
        bridge_teacher.append(score_from_aligned_patches(teacher_patch[i:i+1],view_ids=(i+1,),sae_params=params,
            roles=roles,visual_state=state,scene_mean=mean_np,scene_V=V_np))
    bridge_teacher=dict(scores=np.concatenate([x['scores'] for x in bridge_teacher]),
                        bits=np.concatenate([x['support_bits'] for x in bridge_teacher]),
                        evidence=np.concatenate([x['evidence'] for x in bridge_teacher]))
    torch.cuda.synchronize()
    comparisons={}
    for name,got,expected in (
        ('b4_patch_vs_retained',patch4[1:],retained),('b1_patch_vs_retained',patch1,retained),
        ('b4_patch_vs_b1_patch',patch4[1:],patch1),
        ('teacher_pixel_b1_patch_vs_retained',teacher_patch,retained),
        ('teacher_pixel_b1_patch_vs_standard_b1',teacher_patch,patch1),
        ('original_b4_scores_vs_saved',orig4['scores'][1:],ref['scores'][1:]),
        ('original_b4_evidence_vs_saved',orig4['evidence'][1:],ref['evidence'][1:]),
        ('original_b4_bits_vs_saved',orig4['bits'][1:],ref['support_bits'][1:]),
        ('original_b1_scores_vs_saved',orig1['scores'],ref['scores'][1:]),
        ('original_b1_evidence_vs_saved',orig1['evidence'],ref['evidence'][1:]),
        ('original_teacher_pixel_b1_scores_vs_saved',orig_teacher['scores'],ref['scores'][1:]),
        ('original_teacher_pixel_b1_evidence_vs_saved',orig_teacher['evidence'],ref['evidence'][1:]),
        ('original_teacher_pixel_b1_evidence_vs_old_bridge',orig_teacher['evidence'],old['computed_evidence']),
        ('bridge_b4_vs_original_b4_scores',bridge4['scores'],orig4['scores']),
        ('bridge_b4_vs_original_b4_evidence',bridge4['evidence'],orig4['evidence']),
        ('bridge_b3_vs_original_b4_scores',bridge3['scores'],orig4['scores'][1:]),
        ('bridge_b3_vs_original_b4_evidence',bridge3['evidence'],orig4['evidence'][1:]),
        ('bridge_b3_vs_saved_scores',bridge3['scores'],ref['scores'][1:]),
        ('bridge_b3_vs_saved_evidence',bridge3['evidence'],ref['evidence'][1:]),
        ('bridge_b3_vs_saved_bits',bridge3['support_bits'],ref['support_bits'][1:]),
        ('bridge_b1_vs_original_b1_scores',bridge1['scores'],orig1['scores']),
        ('bridge_b1_vs_original_b1_evidence',bridge1['evidence'],orig1['evidence']),
        ('bridge_teacher_pixel_b1_vs_original_teacher_pixel_b1_scores',bridge_teacher['scores'],orig_teacher['scores']),
        ('bridge_teacher_pixel_b1_vs_original_teacher_pixel_b1_evidence',bridge_teacher['evidence'],orig_teacher['evidence']),
        ('old_bridge_vs_original_b1_evidence',old['computed_evidence'],orig1['evidence']),
    ):comparisons[name]=compare(got,expected)
    OUTPUT.mkdir()
    np.savez_compressed(OUTPUT/'arrays.npz',original_b4_patches=patch4,original_b1_patches=patch1,
        teacher_pixel_b1_patches=teacher_patch,
        original_b4_pooled=b4,original_b1_pooled=pool1,teacher_pixel_b1_pooled=teacher_pool,
        original_b4_scores=orig4['scores'],original_b4_evidence=orig4['evidence'],original_b4_bits=orig4['bits'],
        original_b1_scores=orig1['scores'],original_b1_evidence=orig1['evidence'],original_b1_bits=orig1['bits'],
        teacher_pixel_b1_scores=orig_teacher['scores'],teacher_pixel_b1_evidence=orig_teacher['evidence'],
        teacher_pixel_b1_bits=orig_teacher['bits'],
        bridge_b4_scores=bridge4['scores'],bridge_b4_evidence=bridge4['evidence'],bridge_b4_bits=bridge4['support_bits'],
        bridge_b3_scores=bridge3['scores'],bridge_b3_evidence=bridge3['evidence'],
        bridge_b3_bits=bridge3['support_bits'],bridge_b3_native=bridge3['native_scores'],
        bridge_b1_scores=bridge1['scores'],bridge_b1_evidence=bridge1['evidence'],bridge_b1_bits=bridge1['bits'],
        bridge_teacher_pixel_b1_scores=bridge_teacher['scores'],
        bridge_teacher_pixel_b1_evidence=bridge_teacher['evidence'],bridge_teacher_pixel_b1_bits=bridge_teacher['bits'])
    metadata=dict(schema='task7_original_tower_diagnostic_result_v1',card=card,
        runtime_python=str(Path(sys.executable).resolve()),torch=torch.__version__,
        elapsed_seconds=time.monotonic()-started,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
        comparisons=comparisons,arrays_sha256=sha(OUTPUT/'arrays.npz'),
        stage_scope='standard-decoded original B4/B1 and teacher-decoded B1 via original tower/scorer; diagnostic only')
    (OUTPUT/'result.json').write_text(json.dumps(metadata,indent=2,sort_keys=True)+'\n')
    require(sum(p.stat().st_size for p in OUTPUT.iterdir())<=256<<20,'output cap exceeded')
    print(json.dumps(dict(output=str(OUTPUT),comparisons=comparisons),sort_keys=True),flush=True)


if __name__=='__main__':
    started=time.monotonic()
    main()
