#!/usr/bin/env python3
"""Production extractor of the attention scene-graph campaign (Goal 8; production treatment = original photograph + E filter,
decided by the paired pilot 2026-09-28; registration v2/attention_campaign_eligibility_and_pilot_registration_20260927.md).
Per eligible row of a shard (native identity from the ledger): one ViT-L + DINO.txt forward on the original 518 view; per
layer 6/12/18/24 nested Lanczos cuts to depth 3 restricted to the E support (patches with >= 0.5 area in E cells, exact
overlap of the 33x33 patch grid with the 8x8 cells); per depth-3 part: aligned / raw vectors (int8 + fp16 scale), CLS
attention per head, part-to-part attention mean and 16-head dispersion, the share of attention on non-E patches
(leakage, stored, never filtered), support size and boundary share; the atom join by exact area overlap with the
retained 8x8 cells (top-16 atoms per part with area-weighted activation normalized by the atom's firing area, and the
landscape / mixed / capture / weak / tunnel masses from the corrected roles); MoGe-3 t1369_r1 on the same original
(33x33 cell medians, per-part median distance, log-depth MAD / IQR, registered tier). Writes per shard, atomically, with a
sha256 receipt and a native-row identity sidecar (every eligible row present as ok / undecodable / failed with reason).
Resumable per shard. GPU only. Modes: battery | extract --shard-range a:b [--root DIR] [--rule U4E8] | smoke --shards N
"""
import argparse,json,os,sys,time,hashlib,importlib
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path('/home/jubooz/landscape_signatures');sys.path[:0]=[str(ROOT/'graph_pipeline/attention_lane'),str(ROOT/'graph_pipeline'),str(ROOT/'scripts/archive_ingestion'),str(ROOT/'scripts/one_off')]
CAMP=ROOT/'graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign';LAYERS=[6,12,18,24];G=33;NP=G*G;CROP=518;SUPPORT_MIN=0.5;TOPK_ATOMS=16;VERSION='sg_pass_v2_20260928'
from scene_graph_contract import SCHEMA, cells_of, spatial_measurements, resume_matches, code_hashes, digest, sha_file
ROLES=['landscape-consistent','mixed','capture-consistent','weak or uncertain','tunnel-associated']
def save_json(p,d):Path(p).parent.mkdir(parents=True,exist_ok=True);tmp=str(p)+'.tmp';Path(tmp).write_text(json.dumps(d,indent=1,default=str));os.replace(tmp,p)

# ---------------------------------------------------------------------------------------------- geometry (shared with the pilot)
def overlap_matrix():
    import corpus_pass as CP
    e=CP.EDGES.astype(float);ce=np.arange(9)*CROP/8
    def ov1(a0,a1,b0,b1):return max(0.,min(a1,b1)-max(a0,b0))
    W=np.zeros((NP,64));A=np.zeros(NP)
    for py in range(G):
        for px in range(G):
            area=(e[py+1]-e[py])*(e[px+1]-e[px]);A[py*G+px]=area
            for i in range(8):
                oy=ov1(e[py],e[py+1],ce[i],ce[i+1])
                if oy<=0:continue
                for j in range(8):
                    ox=ov1(e[px],e[px+1],ce[j],ce[j+1])
                    if ox>0:W[py*G+px,i*8+j]=oy*ox/area
    return W,A
def boundary_patches(sup):
    m=sup.reshape(G,G);b=np.zeros_like(m);b[1:,:]|=m[1:,:]&~m[:-1,:];b[:-1,:]|=m[:-1,:]&~m[1:,:];b[:,1:]|=m[:,1:]&~m[:,:-1];b[:,:-1]|=m[:,:-1]&~m[:,1:];return b.ravel()&sup

# ---------------------------------------------------------------------------------------------- atom join
class AtomArchive:
    """Sparse codes of every retained cell (uint16 atom ids, float16 activations) by native row; roles from the tunnel amendment."""
    def __init__(self):
        F=Path('/media/jubooz/DISK_1/v2_direct_atom_codes_flat_20260925')   # the frozen lossless code archive (direct_atom_flat_codes)
        self.layout=json.loads((F/'layout.json').read_text());self.ptr=np.load(F/'indptr.npy',mmap_mode='r');self.ix=np.memmap(F/'indices_uint16.mmap',dtype=np.uint16,mode='r',shape=(self.layout['nnz'],));self.val=np.memmap(F/'values_uint16.mmap',dtype=np.uint16,mode='r',shape=(self.layout['nnz'],))
        self.bits=np.load(ROOT/'graph_pipeline/outputs_v2_vitl_exterior_mask_v1_20260925/primary_bits.npy',mmap_mode='r')
        r=pd.read_parquet(ROOT/'graph_pipeline/outputs_v2_vitl_tunnel_filtered_20260924/atom_roles.parquet').sort_values('atom');assert (r.atom.to_numpy()==np.arange(32768)).all()
        self.role=np.array([ROLES.index(x) for x in r.corrected_role],np.int8);self.hist=np.array([ROLES.index(x) for x in r.historical_tier],np.int8)
        evidence=ROOT/'graph_pipeline/outputs_v2_7b/landscape_content_separation_20260923/evidence_synthesis/atoms.parquet'
        self.evidence=r.merge(pd.read_parquet(evidence)[['atom','L_count','K_count','badges']],on='atom',validate='one_to_one').set_index('atom')
        assert len(self.evidence)==32768
        self.provenance={str(p):sha_file(p) for p in (F/'layout.json',ROOT/'graph_pipeline/outputs_v2_vitl_exterior_mask_v1_20260925/primary_bits.npy',ROOT/'graph_pipeline/outputs_v2_vitl_tunnel_filtered_20260924/atom_roles.parquet',evidence)}
    def cells(self,row):
        """{cell: (atom ids int64, activations float32)} for the row's retained cells."""
        out={};mask=int(self.bits[row])
        for c in range(64):
            if not (mask>>c)&1:continue
            t=row*64+c;lo,hi=int(self.ptr[t]),int(self.ptr[t+1])
            if hi>lo:out[c]=(np.asarray(self.ix[lo:hi]).astype(np.int64),np.asarray(self.val[lo:hi]).view(np.float16).astype(np.float32))
        return out
def atom_join(cells,members,W,A,ce_area,role):
    """Per part: top-K atoms by area-weighted activation normalized by the atom's firing area, and role masses (5)."""
    K=len(members);top_id=np.full((K,TOPK_ATOMS),-1,np.int32);top_w=np.zeros((K,TOPK_ATOMS),np.float32);mass=np.zeros((K,5),np.float32)
    if not cells:return top_id,top_w,mass
    fire_area={}
    for c,(ids,acts) in cells.items():
        for a in ids:fire_area[a]=fire_area.get(a,0.)+ce_area
    for k,m in enumerate(members):
        if len(m)==0:continue
        inter=(W[m]*A[m,None]).sum(0)   # (64,) intersection area of the part with each cell
        acc={}
        for c,(ids,acts) in cells.items():
            if inter[c]<=0:continue
            for a,v in zip(ids,acts):acc[a]=acc.get(a,0.)+v*inter[c]
        if not acc:continue
        ids=np.array(list(acc.keys()));ev=np.array([acc[a]/fire_area[a] for a in ids],np.float32)
        for r_ in range(5):mass[k,r_]=ev[role[ids]==r_].sum()
        o=np.argsort(-ev)[:TOPK_ATOMS];top_id[k,:len(o)]=ids[o];top_w[k,:len(o)]=ev[o]
    return top_id,top_w,mass

def full_atom_join(cells,members,W,A,archive):
    """Lossless firing-cell support and activation evidence; no top-K truncation.

    One row per node/atom. Parallel cell, activation and overlap-area lists preserve
    every contributing firing cell, including small fractional intersections.
    """
    firing={}
    for cell,(ids,acts) in cells.items():
        for atom,act in zip(ids,acts):firing.setdefault(int(atom),[]).append((int(cell),float(act)))
    ce_area=(CROP/8)**2;result=[]
    for slot,m in enumerate(members):
        intersection=(W[m]*A[m,None]).sum(0)
        for atom,values in firing.items():
            hits=[(cell,act,float(intersection[cell])) for cell,act in values if intersection[cell]>0]
            if not hits:continue
            ev=archive.evidence.loc[atom]
            result.append(dict(slot=slot,atom=atom,activation=sum(v*area for _,v,area in hits)/(len(values)*ce_area),
                firing_area_px=len(values)*ce_area,overlap_area_px=sum(area for _,_,area in hits),
                support_cells=[c for c,_,_ in hits],cell_activations=[v for _,v,_ in hits],cell_overlap_px=[area for _,_,area in hits],
                corrected_role=ev.corrected_role,historical_tier=ev.historical_tier,L_count=int(ev.L_count),K_count=int(ev.K_count),badges=str(ev.badges),tunnel_evidence=bool(ev.tunnel_evidence)))
    return result

# ---------------------------------------------------------------------------------------------- extraction
def shard_rows(rule,stem):
    led=pd.read_parquet(CAMP/f'ledger_{rule}.parquet',filters=[('embedding_file','==',stem+'.pt'),('eligible','==',True)])
    return led.sort_values('row_index_in_file').reset_index(drop=True)

def extract_shard(stem,rule,root,tower,CP,X,W,A,archive,torch,moge=None,DR=None,log=print):
    """One shard: every eligible row → arrays + sidecar + receipt, written atomically; resume = skip when the receipt exists."""
    dev='cuda:0';out=Path(root)/'store';out.mkdir(parents=True,exist_ok=True);rec_p=out/f'{stem}.receipt.json'
    rows=shard_rows(rule,stem)
    scope_path=Path(root)/'scope.json'
    if scope_path.exists():
        scope=json.loads(scope_path.read_text())
        if scope.get('kind') not in ('smoke','gallery') or scope.get('rule')!=rule:raise ValueError('invalid extraction scope')
        rows=rows[rows.global_index.isin(scope['global_indices'])].reset_index(drop=True)
    dependencies=dict(schema=SCHEMA,code=code_hashes(),rule=rule,ledger_rows=digest(rows.to_dict('records')),
                      models=tower.provenance,atom_inputs=archive.provenance)
    if resume_matches(rec_p,dependencies,{'npz_sha256':out/f'{stem}.npz','sidecar_sha256':out/f'{stem}.sidecar.parquet'}):return 'done'
    if len(rows)==0:return 'empty'
    t0=time.time();tar=X.resolve_tar(stem);wanted={X.member_name(r.sample_key,r.image_type):int(i) for i,r in rows.iterrows()};row_key={int(i):(r.sample_key,r.image_type) for i,r in rows.iterrows()}
    q,stop=CP.prefetch_tar(tar,wanted,depth=8,row_key=row_key);ce_area=(CROP/8)**2
    fov_map={}
    try:fov_map={k:v[1] for k,v in CP.manifest_rows_for(stem).items()}
    except Exception:pass
    n=len(rows);status=np.array(['missing']*n,dtype=object);reason=np.array(['']*n,dtype=object);got=np.zeros(n,bool)
    labels=np.full((n,4,NP),255,np.uint8);ncut=np.full((n,4,7),np.nan,np.float16);lam=np.full((n,4,7),np.nan,np.float16)
    al_q=np.zeros((n,4,8,1024),np.int8);al_s=np.zeros((n,4,8),np.float16);raw_q=np.zeros((n,4,8,1024),np.int8);raw_s=np.zeros((n,4,8),np.float16)
    cls_part=np.full((n,4,16,8),np.nan,np.float16);pp=np.full((n,4,8,8),np.nan,np.float16);pp_sd=np.full((n,4,8,8),np.nan,np.float16);nonE=np.full((n,4,8),np.nan,np.float16);cnt=np.zeros((n,4,8),np.uint16);bshare=np.full((n,4,8),np.nan,np.float16)
    support=np.zeros((n,NP),bool);ident=np.full(n,np.nan,np.float32);atom_id=np.full((n,4,8,TOPK_ATOMS),-1,np.int32);atom_w=np.zeros((n,4,8,TOPK_ATOMS),np.float16);atom_mass=np.zeros((n,4,8,5),np.float16)
    cell_depth=np.full((n,G,G),np.inf,np.float16);cell_valid=np.zeros((n,G,G),np.uint8);node_dist=np.full((n,4,8),np.nan,np.float16);node_mad=np.full((n,4,8),np.nan,np.float16);node_iqr=np.full((n,4,8),np.nan,np.float16);node_tier=np.full((n,4,8),255,np.uint8);fov_known=np.zeros(n,bool);fov_out=np.full(n,np.nan,np.float16)
    spatial={}; cameras=['']*n; pixel_hash=['']*n; code_hash=['']*n
    cls_removed=np.full((n,4,16,2),np.nan,np.float32)
    patch_removed=np.full((n,4,16,8,2),np.nan,np.float32)
    side=None
    try:side=CP.stream_sidecar_rows(stem,rows.row_index_in_file.to_numpy().tolist())
    except Exception as e:log(f'{stem}: stream sidecar unavailable ({type(e).__name__})')
    P8=X.pool_operator(G,8);done_n=0
    while True:
        item=q.get()
        if item is None:break
        if isinstance(item,tuple) and item and item[0]=='error':stop.set();raise RuntimeError(f'reader failed on {stem}: {item[1]}')
        i,chw,wh,lens,meta=item;got[i]=True
        if chw is None:status[i]='undecodable';reason[i]='canonical archive member could not be decoded';continue
        try:
            r=rows.iloc[i];cells=cells_of(r.E_bits_hex);share=W[:,cells].sum(1);sup=share>=SUPPORT_MIN;support[i]=sup;idx=np.flatnonzero(sup);bnd=boundary_patches(sup)
            if len(idx)<8:status[i]='failed';reason[i]='support below 8 patches';continue
            x=torch.from_numpy(chw[None]).to(dev)
            with torch.no_grad():fw=tower.forward(x,check=False)
            if side is not None:
                pooled=P8@fw['pt_al'][0].cpu().numpy();v=side['aligned'][i];a_=pooled/np.maximum(np.linalg.norm(pooled,axis=1,keepdims=True),1e-9);b_=v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-9);ident[i]=float(np.median((a_*b_).sum(1)))
            al=fw['pt_al'][0].cpu().numpy();raw=fw['pt_raw'][0].cpu().numpy();supt=torch.from_numpy(sup).to(dev);cl=archive.cells(int(r.global_index))
            pixel_hash[i]=hashlib.sha256(chw.tobytes()).hexdigest()
            if scope_path.exists() and scope.get('kind')=='gallery' and scope.get('input_views',True):   # a large scoped population can decline the 518-px view copies
                from PIL import Image
                views=Path(root)/'input_views';views.mkdir(exist_ok=True)
                Image.fromarray(chw.transpose(1,2,0)).save(views/f'{int(r.global_index)}.png')
            code_hash[i]=digest({str(c):[ids.tolist(),v.tolist()] for c,(ids,v) in cl.items()})
            if moge is not None:
                fov=fov_map.get((r.sample_key,r.image_type));fsrc=1 if fov is not None else None
                if fov is None and lens is not None:fov,fsrc=lens
                geo=CP.frame_geometry(r.source,fov,wh[0],wh[1],fsrc)
                if r.source=='apple':
                    rg=CP.apple_recorded_gravity(meta,r.image_type)
                    if rg is not None:geo['recorded_gravity_up']=rg['up'].tolist();geo['recorded_gravity_face']=rg['face']
                # MoGe sees the 518 crop, not the uncropped image's horizontal FOV.
                res,mmeta=DR.run_moge(torch,moge,dev,chw,geo['crop_hfov_deg']);fov_known[i]=geo['crop_hfov_deg'] is not None
                cd,cv,cn=CP.pool_cells(res['depth'],res['mask'],res['normal'])
                fov_out[i]=mmeta.get('fov_x_out_deg',np.nan) if isinstance(mmeta,dict) else np.nan;cdf=np.asarray(cd).ravel()
            for li,L in enumerate(LAYERS):
                tokens=fw['tokens'][L][0].cpu().numpy();Wf=CP.affinity(tokens[idx]);slot_s,nc,lm=CP.nested_cuts(Wf,depth=3,min_n=CP.CFG['min_split_patches'],solver=CP.CFG['split_solver']);slot=np.full(NP,255,np.uint8);slot[idx]=slot_s
                labels[i,li]=slot;ncut[i,li]=nc;lam[i,li]=lm;members=[np.flatnonzero(slot==s) for s in range(8)];cnt[i,li]=[len(m) for m in members]
                q_,k_=fw['qk'][L]
                with torch.no_grad():
                    At=torch.softmax((q_[0].float()@k_[0].float().transpose(-1,-2))*tower.scale[L-1],-1)   # (H,1094,1094)
                    Ap=At[:,5:,5:];Ap=Ap/Ap.sum(-1,keepdim=True).clamp_min(1e-12);S=torch.zeros(NP,8,device=dev)
                    for s in range(8):
                        if len(members[s]):S[torch.from_numpy(members[s]).to(dev),s]=1.
                    cntt=S.sum(0).clamp_min(1);ppH=(S.T@Ap@S)/cntt[:,None]          # mean over queries of the part's attention mass on each part
                    cls_removed[i,li]=torch.stack((At[:,0,0],At[:,0,1:5].sum(-1)),-1).cpu().numpy()
                    rem=torch.stack((At[:,5:,0],At[:,5:,1:5].sum(-1)),-1)
                    patch_removed[i,li]=torch.einsum('hpc,ps->hsc',rem,S).div(cntt[None,:,None]).cpu().numpy()
                    nonE_q=Ap[:,:,~supt].sum(-1);nonE_p=(nonE_q@S)/cntt            # (H,8) → mean over heads
                    clsp=At[:,0,5:];clsp=clsp/clsp.sum(-1,keepdim=True).clamp_min(1e-12);clsP=clsp@S                   # (H,8)
                    pp[i,li]=ppH.mean(0).cpu().numpy();pp_sd[i,li]=ppH.std(0,unbiased=False).cpu().numpy();nonE[i,li]=nonE_p.mean(0).cpu().numpy();cls_part[i,li]=clsP.cpu().numpy()
                for s,m in enumerate(members):
                    if len(m)==0:continue
                    va=al[m].mean(0);vr=raw[m].mean(0);qa,sa=CP.quant8(va[None]);qr,sr=CP.quant8(vr[None]);al_q[i,li,s]=qa[0];al_s[i,li,s]=sa[0];raw_q[i,li,s]=qr[0];raw_s[i,li,s]=sr[0];bshare[i,li,s]=bnd[m].mean()
                tid,tw,tm=atom_join(cl,members,W,A,ce_area,archive.role);atom_id[i,li]=tid;atom_w[i,li]=tw;atom_mass[i,li]=tm
            if moge is not None:
                measured,camera=spatial_measurements(labels[i],res,geo)
                for name,value in measured.items():
                    if name not in spatial:spatial[name]=np.full((n,*value.shape),np.nan,dtype=value.dtype) if value.dtype.kind=='f' else np.full((n,*value.shape),255,dtype=value.dtype)
                    spatial[name][i]=value
                cameras[i]=json.dumps(camera,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x))
            status[i]='ok';done_n+=1
        except Exception as e:
            status[i]='failed';reason[i]=f'{type(e).__name__}: {str(e)[:100]}'
        if done_n%200==0 and done_n:log(f'{stem}: {done_n}/{n} {time.time()-t0:.0f}s')
    status[~got]='missing from archive'
    reason[~got]='eligible identity not found in canonical archive'
    # Partial measurements from a failed row must never enter the word reference.
    cnt[status!='ok']=0;labels[status!='ok']=255
    ok=status=='ok';arrays=dict(labels=labels,ncut=ncut,lam=lam,al_q=al_q,al_s=al_s,raw_q=raw_q,raw_s=raw_s,cls_part=cls_part,pp=pp,pp_sd=pp_sd,nonE_share=nonE,cnt=cnt,boundary_share=bshare,support=np.packbits(support,axis=1),stream_identity_cos=ident,atom_id=atom_id,atom_w=atom_w,atom_mass=atom_mass,cell_depth=cell_depth,cell_valid=cell_valid,node_dist=node_dist,node_logdepth_mad=node_mad,node_logdepth_iqr=node_iqr,node_tier=node_tier,fov_known=fov_known,fov_x_out=fov_out,global_index=rows.global_index.to_numpy(np.int32))
    arrays.update(spatial);arrays.update(cls_removed=cls_removed,patch_removed=patch_removed,row_ok=status=='ok')
    if moge is None:raise ValueError('MoGe is required for the scene-graph contract')
    tmp=out/f'{stem}.tmp.npz';np.savez(tmp,**arrays);final=out/f'{stem}.npz';os.replace(tmp,final)   # np.savez appends .npz unless the name ends with it
    sc=rows[['global_index','image_uid','embedding_file','row_index_in_file','sample_key','image_type','E','U','C','E_bits_hex','place','source']].copy();sc['status']=status;sc['reason']=reason;sc['support_patches']=support.sum(1);sc['stream_identity_cos']=ident;sc['array_row']=np.arange(n);sc.to_parquet(out/f'{stem}.sidecar.parquet',index=False)
    sc['camera_json']=cameras;sc['pixel_sha256']=pixel_hash;sc['atom_codes_sha256']=code_hash
    sc.to_parquet(out/f'{stem}.sidecar.parquet.tmp',index=False);os.replace(out/f'{stem}.sidecar.parquet.tmp',out/f'{stem}.sidecar.parquet')
    save_json(rec_p,dict(complete=True,schema=SCHEMA,dependencies=dependencies,stem=stem,rows=int(n),ok=int(ok.sum()),undecodable=int((status=='undecodable').sum()),failed=int((status=='failed').sum()),missing=int((status=='missing from archive').sum()),identity_cos_median=(float(np.nanmedian(ident)) if np.isfinite(ident).any() else None),npz_sha256=sha_file(final),sidecar_sha256=sha_file(out/f'{stem}.sidecar.parquet'),version=VERSION,rule=rule,moge=(DR.MOGE_CFG['variant'] if DR else None),seconds=time.time()-t0,written=time.strftime('%Y-%m-%dT%H:%M:%S')))
    return 'ok'

def load_models(torch,with_moge=True):
    import corpus_pass as CP,extract_vitl_patch_stream as X
    dev='cuda:0';model,tok,meta=CP.load_dinotxt(torch,dev,keep_text=False);tower=CP.Tower(torch,model,dev,LAYERS);moge=DR=None
    import glob
    for key in ('head','backbone'):
        candidates=glob.glob('/media/jubooz/DISK_2/hf_cache/hub/models--PIA-SPACE-LAB--*/snapshots/*/'+meta[key])
        if len(candidates)!=1:raise ValueError(f'ambiguous model provenance: {key}')
        meta[key+'_sha256']=sha_file(candidates[0])
    if with_moge:
        os.environ['DR_VARIANT']='t1369_r1';import depth_reliability as DR;DR=importlib.reload(DR);assert DR.MOGE_CFG['variant']=='t1369_r1';moge,mrec=DR.load_moge(torch,dev)
    # Runtime timings/VRAM are diagnostics, never content identity. Including
    # ckpt_sha256_s made identical model loads look like stale inputs on resume.
    pinned=('ckpt_sha256','moge_commit','flexgemm_commit','versions','infer_signature','num_tokens_range','refiner_depth_resolution')
    tower.provenance=dict(dinotxt=meta,moge={k:mrec[k] for k in pinned} if with_moge else None,moge_config=DR.MOGE_CFG if DR else None)
    return CP,X,tower,moge,DR

def stems_for(rule):
    s=pd.read_parquet(CAMP/f'shards_{rule}.parquet');return [x.replace('.pt','') for x in sorted(s.index)]

def extract(rule,shard_range,root,with_moge=True,limit_rows=None,log=print):
    import torch
    assert os.environ.get('CUDA_DEVICE_ORDER')=='PCI_BUS_ID','set CUDA_DEVICE_ORDER=PCI_BUS_ID' ;assert torch.cuda.is_available()
    CP,X,tower,moge,DR=load_models(torch,with_moge);W,A=overlap_matrix();archive=AtomArchive();stems=stems_for(rule);a,b=[int(v) for v in shard_range.split(':')];stems=stems[a:b]
    for stem in stems:
        try:r=extract_shard(stem,rule,root,tower,CP,X,W,A,archive,torch,moge,DR,log);log(f'shard {stem}: {r}')
        except Exception as e:log(f'shard {stem}: FAILED {type(e).__name__}: {str(e)[:160]}');raise

def battery():
    """Overlap geometry, the atom join on a planted case, support boundary, and the ledger verdict integration."""
    W,A=overlap_matrix();assert W.shape==(NP,64) and np.allclose(W.sum(1),1,atol=1e-9) and abs(A.sum()-CROP*CROP)<1e-6
    cells=np.zeros(64,bool);cells[0]=True;share=W[:,cells].sum(1);assert share[0]>0.99 and share[NP-1]==0 and (share>=0.5).sum() in (16,20,25)
    ce_area=(CROP/8)**2;members=[np.flatnonzero(share>=0.5)]+[np.array([],int)]*7;cl={0:(np.array([5,7]),np.array([2.,1.],np.float32))};role=np.zeros(32768,np.int8);role[7]=2
    tid,tw,tm=atom_join(cl,members,W,A,ce_area,role);assert tid[0,0]==5 and tid[0,1]==7 and tw[0,0]>tw[0,1]>0 and tm[0,0]>0 and tm[0,2]>0 and tm[0,1]==0
    sup=np.zeros(NP,bool);sup[:G*3]=True;b=boundary_patches(sup);assert b.sum()==G and b[G*2:G*3].all()
    save_json(CAMP/'pass_battery.json',dict(complete=True,checks=4,version=VERSION,script_sha256=sha_file(__file__)));print('scene-graph pass battery PASS 4',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['battery','extract','smoke']);ap.add_argument('--shard-range',default='0:1');ap.add_argument('--root',default=str(CAMP));ap.add_argument('--rule',default='U4E8');ap.add_argument('--no-moge',action='store_true');ap.add_argument('--shards',type=int,default=2);ap.add_argument('--smoke-ids',help='Explicit native row IDs for a bounded validation smoke, never a production sample');a=ap.parse_args()
    if a.mode=='battery':battery()
    elif a.mode=='smoke':
        target=Path(a.root) if a.root!=str(CAMP) else CAMP/'smoke_v2'
        stems=stems_for(a.rule)[:a.shards]
        scope=dict(kind='smoke',rule=a.rule,global_indices=pd.concat([shard_rows(a.rule,s) for s in stems]).global_index.astype(int).tolist())
        if a.smoke_ids:
            selected=[int(v) for v in a.smoke_ids.split(',')]
            if not set(selected).issubset(scope['global_indices']):raise ValueError('smoke IDs not eligible in selected shards')
            scope['global_indices']=selected
        if (target/'scope.json').exists() and json.loads((target/'scope.json').read_text())!=scope:raise ValueError('smoke scope changed; use a new root')
        if not (target/'scope.json').exists():save_json(target/'scope.json',scope)
        extract(a.rule,f'0:{a.shards}',str(target),with_moge=not a.no_moge)
    else:extract(a.rule,a.shard_range,a.root,with_moge=not a.no_moge)
