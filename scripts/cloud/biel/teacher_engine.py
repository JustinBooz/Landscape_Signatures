"""One resident ViT-L/DINO.txt + MoGe engine for the native Biel cloud lane.

Library interface, not an auto-launcher. Uses frozen original scene measurement
functions. CPU fixtures certify its primitives; real CUDA/batch equivalence must
be checked before this implementation is used for a production generation.
"""
from concurrent.futures import ThreadPoolExecutor
import importlib
import inspect
import json
import os
from pathlib import Path
import sys

import numpy as np

from common import sha,asset_snapshot
from teacher_core import encode_sparse, mask_from_codes, quantize, dequantize, reduce_attention, support33, MASK_ROLES

LAYERS=(6,12,18,24)


def require_hook_evidence(forward,limit):
    errors=forward.get('hook_rel_err',{})
    if set(errors)!=set(LAYERS) or any(e is None or not np.isfinite(e) or e>=limit for e in errors.values()):
        raise ValueError('attention hook equivalence failed or lacks evidence')


def bind_caches(root, cache_root=None):
    """Keep Hub/JIT/cache writes on the payload's persistent parent volume."""
    cache=Path(cache_root) if cache_root is not None else root.parent/'teacher_cache';cache.mkdir(parents=True,exist_ok=True)
    values={'TORCH_HOME':cache/'torch','HF_HOME':cache/'hf','TMPDIR':cache/'tmp',
        'TRITON_CACHE_DIR':cache/'triton','TORCHINDUCTOR_CACHE_DIR':cache/'inductor'}
    for key,path in values.items():path.mkdir(parents=True,exist_ok=True);os.environ[key]=str(path)
    (cache/'flex_gemm').mkdir(exist_ok=True)
    os.environ['FLEX_GEMM_AUTOTUNE_CACHE_PATH']=str(cache/'flex_gemm/autotune_cache.json')
    checkpoints=cache/'torch/hub/checkpoints';checkpoints.mkdir(parents=True,exist_ok=True)
    for name in ('dinotxt.pth','vitl.pth'):
        weight=root/'weights'/name;dest=checkpoints/name
        if dest.exists() or dest.is_symlink():
            if dest.resolve()!=weight.resolve():raise ValueError('preserving foreign torch Hub cache entry')
        else:dest.symlink_to(weight.resolve())
    return cache


def portable_tower(torch,CP,X,model,device):
    # Only the constructor is made portable: the original constructor imports a
    # national causal-analysis pipeline just for two ImageNet constants. Forward,
    # RoPE hooks, intermediate normalization and decomposition checks are inherited.
    class Tower(CP.Tower):
        def __init__(self):
            self.torch,self.model,self.device,self.X=torch,model,device,X
            self.vm=model.visual_model;self.bb=self.vm.backbone
            self.P_patch=int(self.bb.patch_size);self.layers=list(LAYERS)
            self.blocks0=[L-1 for L in LAYERS]
            self.mean=torch.tensor([.485,.456,.406],dtype=torch.float32,device=device).reshape(1,3,1,1)
            self.std=torch.tensor([.229,.224,.225],dtype=torch.float32,device=device).reshape(1,3,1,1)
            self.scale={};self.cap_qk={};self.cap_x={};self.err={};self.check=False;self.decomp_checked=None
            for li in self.blocks0:self._hook(li)
    return Tower()


def load_assets(root,device='cuda:0',moge_batch=1,cpu_workers=4,expected_gpu='H100',cache_root=None,assets_receipt=None):
    """Offline load from an explicitly hash-verified source/weight bundle.

    The caller restores the bundled attention_pass conda runtime. No pip/conda
    commands and no fallback to unpinned Hub/model paths occur here.
    """
    import torch
    import pandas as pd
    root=Path(root).resolve();rec=json.loads((root/'assets.json').read_text())
    if assets_receipt is not None:rec=asset_snapshot(root,assets_receipt)
    else:
        for name,entry in rec['files'].items():
            if sha(root/name)!=entry['sha256']:raise ValueError(f'teacher asset checksum mismatch: {name}')
    if expected_gpu not in ('H100','L40S'):
        raise ValueError('unregistered GPU type')
    if device.startswith('cuda') and (not torch.cuda.is_available() or expected_gpu not in torch.cuda.get_device_name(device)):
        raise ValueError('cloud engine requires the explicitly selected GPU')
    cache=bind_caches(root,cache_root)
    # DINOv3 parses its architecture variant from the original filename suffix.
    backbone_path=cache/'torch/hub/checkpoints'/Path(rec['source_paths']['weights/vitl.pth']).name
    if backbone_path.exists() or backbone_path.is_symlink():
        if backbone_path.resolve()!=(root/'weights/vitl.pth').resolve():
            raise ValueError('preserving foreign backbone cache entry')
    else:backbone_path.symlink_to((root/'weights/vitl.pth').resolve())
    # Source paths win over the original environment's editable-install finder.
    sys.path[:0]=[str(root/'vendor/dinov3'),str(root/'vendor/MoGe'),str(root/'vendor/FlexGEMM'),
        str(root/'reference/graph_pipeline/attention_lane'),str(root/'reference/graph_pipeline'),
        str(root/'reference/scripts/archive_ingestion')]
    os.environ['DR_VARIANT']='t1369_r1';os.environ['HF_HUB_OFFLINE']='1'
    from dinov3.hub.dinotxt import dinov3_vitl16_dinotxt_tet1280d20h24l
    model,_=dinov3_vitl16_dinotxt_tet1280d20h24l(pretrained=True,
        weights=str(root/'weights/dinotxt.pth'),backbone_weights=str(backbone_path),
        bpe_path_or_url=str(root/'weights/bpe.gz'))
    model.text_model=None;model=model.eval().to(device)
    import corpus_pass as CP
    import extract_vitl_patch_stream as X
    import depth_reliability as DR
    import scene_graph_contract as SC
    if DR.MOGE_CFG.get('variant')!='t1369_r1':raise ValueError('MoGe imported with the wrong configuration')
    # MoGe's own from_pretrained loads strict=False. Check the keys explicitly,
    # as depth_env_smoke.load_model does, before accepting the resident teacher.
    from moge.model.v3 import MoGeModel
    moge=MoGeModel.from_pretrained(str(root/'weights/moge.pt')).to(device).eval()
    weights=torch.load(root/'weights/moge.pt',map_location='cpu',weights_only=True)
    if set(moge.state_dict())!=set(weights['model']):raise ValueError('MoGe weight key mismatch')
    del weights
    if (set(inspect.signature(moge.infer).parameters)-{'self'}) != set(DR.MOGE_CFG['infer_kwargs'])|{'image','fov_x'}:
        raise ValueError('MoGe inference signature changed')
    if list(moge.num_tokens_range)!=DR.MOGE_CFG['not_infer_kwargs']['num_tokens_range']:
        raise ValueError('MoGe token range changed')
    if moge.refiner_depth_resolution!=DR.MOGE_CFG['not_infer_kwargs']['refiner_depth_resolution']:
        raise ValueError('MoGe refinement geometry changed')
    params={name:torch.load(root/f'weights/{file}.pt',map_location=device,weights_only=False)
            for name,file in (('national','national_mask_atoms'),('biel','biel_native_atoms'))}
    roles=pd.read_parquet(root/'weights/national_atom_roles.parquet').sort_values('atom')
    if not np.array_equal(roles.atom,np.arange(32768)):raise ValueError('atom-role dictionary identity broken')
    rr=np.array([MASK_ROLES.index(s) for s in roles.corrected_role],np.uint8)
    CP.CFG['moge']['batch_size']=int(moge_batch)
    return TeacherEngine(torch,CP,SC,DR,portable_tower(torch,CP,X,model,device),moge,params,rr,device,cpu_workers)


class TeacherEngine:
    def __init__(self,torch,CP,SC,DR,tower,moge,params,roles,device,cpu_workers):
        self.torch,self.CP,self.SC,self.DR=torch,CP,SC,DR
        self.tower,self.moge,self.params,self.roles,self.device=tower,moge,params,roles,device
        self.pool=ThreadPoolExecutor(max_workers=cpu_workers)

    def close(self):self.pool.shutdown(wait=True)

    def frame_geometry(self,row):
        CP=self.CP
        reference=row.get('reference_camera_json')
        if isinstance(reference,str) and reference:
            if row.get('reference_pixel_sha256')!=row['pixel_sha256']:
                raise ValueError('native frame geometry lacks matching pixel identity')
            camera=json.loads(reference)
            if camera.get('gravity_source_code')==2:
                camera['recorded_gravity_up']=camera['gravity_up']
            return camera
        code={'archive_manifest':1,'native_manifest':1,'lens_estimated':2,'lens_imputed':3,'unavailable':0}[row['fov_source']]
        geo=CP.frame_geometry(row['source'],row['stored_hfov_deg'],row['stored_width'],row['stored_height'],code)
        if row['source']=='apple':
            up=CP.apple_recorded_gravity(json.loads(row['metadata_json']),row['image_type'])
            if up is not None:
                geo['recorded_gravity_up']=up['up'].tolist()
                geo['recorded_gravity_face']=up['face']
        return geo

    def cut_and_measure(self,tokens,support,run,geo):
        CP=self.CP;ix=np.flatnonzero(support>=.5)
        if len(ix)<8:raise ValueError('fewer than eight supported native patches')
        labels=np.full((4,1089),255,np.uint8);ncut=[];lam=[]
        for li,L in enumerate(LAYERS):
            W=CP.affinity(tokens[L][ix])
            slots,nc,ev=CP.nested_cuts(W,depth=3,min_n=CP.CFG['min_split_patches'],solver=CP.CFG['split_solver'])
            labels[li,ix]=slots;ncut.append(nc);lam.append(ev)
        measured,camera=self.SC.spatial_measurements(labels,run,geo)
        return dict(labels=labels,ncut=np.asarray(ncut,np.float32),lam=np.asarray(lam,np.float32),**measured),camera

    def batch(self,chws,rows,check_hooks=False):
        """Return every input as mask-excluded or measured, in identical order.

        ViT-L forward is shared by mask pooling, native tokens and attention.
        Geometry runs only for admitted masks. CPU cuts overlap GPU atom coding.
        Caller owns bounded batch/checkpoint scheduling and failure receipts.
        """
        torch=self.torch;CP=self.CP
        if len(rows)!=len(chws) or chws.dtype!=np.uint8 or chws.shape[1:]!=(3,518,518):
            raise ValueError('image/metadata batch alignment is invalid')
        fw=self.tower.forward(torch.from_numpy(chws),check=check_hooks)
        if check_hooks:require_hook_evidence(fw,CP.CFG['gates']['hook_rel_err'])
        P=torch.from_numpy(self.tower.X.pool_operator()).to(self.device)
        pooled=self.tower.X.pool_regions(fw['pt_al'],P).cpu().numpy()
        q8,s8=quantize(pooled); vectors8=dequantize(q8,s8)
        with CP.moge_precision(torch,self.device):
            ids8,acts8=encode_sparse(self.params['national'],vectors8,self.device,batch=4096,mode='national_mask')
        norms=np.linalg.norm(vectors8,axis=-1).astype(np.float16)
        masks=mask_from_codes(ids8,acts8,self.roles,np.isfinite(norms)&(norms>0))
        mask_origins=[];mask_disagreement=[]
        for i,row in enumerate(rows):
            if row.get('generation')=='native_corpus':
                if row.get('reference_pixel_sha256')!=row['pixel_sha256']:
                    raise ValueError('native mask reuse lacks verified pixel identity')
                difference=0
                for family in ('E','C','U','invalid'):
                    value=int(row[f'historical_{family}_bits_hex'],16)
                    original=np.array([bool((value>>j)&1) for j in range(64)])
                    difference+=int((masks[family][i]!=original).sum())
                    masks[family][i]=original
                masks['eligible'][i]=(masks['E'][i].sum()>=8 and masks['U'][i].sum()<=8)
                mask_origins.append('historical_pixel_verified');mask_disagreement.append(difference)
            else:
                mask_origins.append('new_national_dictionary_inference');mask_disagreement.append(None)
        support=support33(masks['E'])
        selected=np.flatnonzero(masks['eligible'])
        geos=[self.frame_geometry(rows[i]) for i in selected]
        runs,_=CP.run_moge_batch(torch,self.moge,self.DR,[chws[i] for i in selected],
                                [g['crop_hfov_deg'] for g in geos],self.device)
        futures={}
        for i,geo,run in zip(selected,geos,runs):
            tokens={L:fw['tokens'][L][i].cpu().numpy() for L in LAYERS}
            futures[i]=self.pool.submit(self.cut_and_measure,tokens,support[i],run,geo)
        results=[]
        for i,row in enumerate(rows):
            result=dict(observation_id=row['observation_id'],pixel_sha256=row['pixel_sha256'],
                        status='mask_excluded',E=masks['E'][i],U=masks['U'][i],C=masks['C'][i],
                        invalid=masks['invalid'][i],recomputed_mask_scores=masks['scores'][i],
                        tower_hook_rel_error=fw.get('hook_rel_err'),
                        tower_l24_vs_raw_maxabs=fw.get('l24_tokens_vs_pt_raw_maxabs'),
                        mask_origin=mask_origins[i],recomputed_mask_flag_disagreements=mask_disagreement[i],
                        mask_atom_ids=ids8[i],mask_atom_values=acts8[i])
            if i not in futures:
                results.append(result);continue
            al=fw['pt_al'][i].cpu().numpy();raw=fw['pt_raw'][i].cpu().numpy()
            aq,asc=quantize(al)
            with CP.moge_precision(torch,self.device):
                biel_ids,biel_values=encode_sparse(self.params['biel'],dequantize(aq,asc),
                                                    self.device,batch=4096,mode='biel_native')
            measured,camera=futures[i].result()
            attention=[];part_al=[];part_raw=[]
            for li,L in enumerate(LAYERS):
                lab=measured['labels'][li];q,k=fw['qk'][L]
                with CP.moge_precision(torch,self.device):
                    att=reduce_attention(q[i],k[i],self.tower.scale[L-1],np.where(lab==255,-1,lab.astype(np.int64)))
                attention.append({n:v.cpu().numpy() for n,v in att.items()})
                va=np.zeros((8,1024),np.float32);vr=va.copy()
                for part in range(8):
                    ix=lab==part
                    if ix.any():va[part]=al[ix].mean(0);vr[part]=raw[ix].mean(0)
                part_al.append(va);part_raw.append(vr)
            pa,ps=quantize(np.stack(part_al),'part');pr,prs=quantize(np.stack(part_raw),'part')
            result.update(status='measured',al_q=aq,al_s=asc,biel_atom_ids=biel_ids,biel_atom_values=biel_values,
                support33=support[i].astype(np.float32),global_al=fw['global'][i].cpu().numpy().astype(np.float16),
                cls_raw=fw['cls_raw'][i].cpu().numpy().astype(np.float16),camera=camera,
                part_al_q=pa,part_al_s=ps,part_raw_q=pr,part_raw_s=prs,**measured)
            for name in attention[0]:result[name]=np.stack([v[name] for v in attention])
            results.append(result)
        return results
