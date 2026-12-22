#!/usr/bin/env python3
"""Paired input pilot for the attention scene-graph campaign (Goal 8; v2/attention_campaign_eligibility_and_pilot_registration_20260927.md).
Identical photographs through: A = original view; A_shift = original translated by one pixel (the arm's own stability
reference); B_mean / B_grey / B_blur / B_noise = non-E pixels covered with a fill. Every arm restricts partitions, node
support, vector pooling and reported relations to the patches whose exact area overlap with E cells is >= 0.5.
Reuses corpus_pass.py (frozen settings: ViT-L layers 6/12/18/24, Lanczos nested cuts to depth 3, int8 vectors) and
depth_reliability.py (MoGe-3). Runs in the attention_pass environment on one GPU. Modes:
  smoke N | extract | words | measure | report      (moge stage is added once t1369_r1 is certified)
"""
import argparse,json,os,sys,time,hashlib
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path('/home/jubooz/landscape_signatures');sys.path[:0]=[str(ROOT/'graph_pipeline/attention_lane'),str(ROOT/'graph_pipeline'),str(ROOT/'scripts/archive_ingestion'),str(ROOT/'scripts/one_off')]
import corpus_pass as CP,extract_vitl_patch_stream as X
PILOT=ROOT/'graph_pipeline/outputs_v2_vitl/attention_lane/pilot_paired_20260927';STORE=Path('/media/jubooz/DISK_2/v2_attention_pilot_20260927')
LAYERS=CP.CFG['layers'];G=33;NP=G*G;CROP=518;ARMS=['A','A_shift','B_mean','B_grey','B_blur','B_noise'];SUPPORT_MIN=0.5;SEED=20260927
IMAGENET_MEAN=np.array([0.485,0.456,0.406])*255
def receipt(stage):return (PILOT/'smoke' if os.environ.get('PILOT_SMOKE')=='1' else PILOT)/f'{stage}_complete.json'
def save_json(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,indent=1,default=str))
def sha_file(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

# ----------------------------------------------------------------------------------------------- geometry of the two grids
def overlap_matrix():
    """(1089, 64) exact area overlap of each 33×33 attention patch (CP.EDGES on the 518 crop) with each 8×8 atom cell
    (cell edges at i*518/8), as a share of the patch area. Row-major patch p = y*33+x, cell c = i*8+j."""
    e=CP.EDGES.astype(float);ce=np.arange(9)*CROP/8
    def ov1(a0,a1,b0,b1):return max(0.,min(a1,b1)-max(a0,b0))
    W=np.zeros((NP,64))
    for py in range(G):
        for px in range(G):
            area=(e[py+1]-e[py])*(e[px+1]-e[px])
            for i in range(8):
                oy=ov1(e[py],e[py+1],ce[i],ce[i+1])
                if oy<=0:continue
                for j in range(8):
                    ox=ov1(e[px],e[px+1],ce[j],ce[j+1])
                    if ox>0:W[py*G+px,i*8+j]=oy*ox/area
    return W

def support_of(e_bits_hex,W):
    """Patch support (bool 1089) from the image's 64-cell E bitmap (little-endian hex) and the overlap matrix."""
    cells=np.unpackbits(np.frombuffer(bytes.fromhex(e_bits_hex),dtype=np.uint8),bitorder='little')[:64].astype(bool)
    share=W[:,cells].sum(1);return share>=SUPPORT_MIN,share,cells

def pixel_mask(cells):
    """(518,518) bool: pixels inside E cells."""
    m=np.zeros((CROP,CROP),bool);ce=np.round(np.arange(9)*CROP/8).astype(int)
    for i in range(8):
        for j in range(8):
            if cells[i*8+j]:m[ce[i]:ce[i+1],ce[j]:ce[j+1]]=True
    return m

def fill_views(chw,cells):
    """Arm inputs from one decoded (3,518,518) uint8 view: original, 1-px shift, and four covered variants."""
    from scipy.ndimage import gaussian_filter
    m=pixel_mask(cells);out={'A':chw}
    sh=np.empty_like(chw);sh[:,:,1:]=chw[:,:,:-1];sh[:,:,0]=chw[:,:,0];out['A_shift']=sh
    img=chw.astype(np.float32);mean_e=img[:,m].mean(1) if m.any() else img.mean((1,2));std_e=img[:,m].std(1) if m.any() else img.std((1,2))
    def cover(vals):
        v=img.copy();v[:,~m]=vals[:,~m] if vals.ndim==3 else vals[:,None];return np.clip(np.rint(v),0,255).astype(np.uint8)
    out['B_mean']=cover(mean_e);out['B_grey']=cover(IMAGENET_MEAN.astype(np.float32))
    blur=np.stack([gaussian_filter(img[c],25) for c in range(3)]);out['B_blur']=cover(blur)
    rng=np.random.default_rng(SEED);noise=np.stack([rng.normal(mean_e[c],max(std_e[c],1.),(CROP,CROP)) for c in range(3)]).astype(np.float32);out['B_noise']=cover(noise)
    return out

# ----------------------------------------------------------------------------------------------- extraction
def load_sample(n=None):
    df=pd.read_parquet(PILOT/'sample.parquet')
    if n:df=df.groupby('source',group_keys=False).apply(lambda g:g.head(max(1,n//8)))
    return df.reset_index(drop=True)

def read_images(df):
    """Yield (sample row index, chw uint8, (w,h)) by streaming each archive once with CP.prefetch_tar."""
    for stem,g in df.groupby('embedding_file'):
        st=stem.replace('.pt','');tar=X.resolve_tar(st);wanted={X.member_name(r.sample_key,r.image_type):int(i) for i,r in g.iterrows()};row_key={int(i):(r.sample_key,r.image_type) for i,r in g.iterrows()}
        q,stop=CP.prefetch_tar(tar,wanted,depth=8,row_key=row_key);got=0
        while True:
            item=q.get()
            if item is None:break
            if isinstance(item,tuple) and item and item[0]=='error':raise RuntimeError(f'reader failed on {st}: {item[1]}')
            row,chw,wh,lens,meta=item
            if chw is None:yield row,None,None;got+=1;continue
            yield row,chw,wh;got+=1
        if got<len(wanted):print('archive',st,'yielded',got,'of',len(wanted),flush=True)

def extract(n=None,smoke=False):
    """Six arms per image; per arm and layer: support-restricted nested cuts, node aligned/raw vectors, CLS→patch attention,
    part attention on support, non-E incoming attention share per node, non-E mean aligned vector; identity check of the
    arm-A 8×8 pooled aligned vectors against the frozen stream sidecar where present."""
    import torch
    out_dir=(PILOT/'smoke') if smoke else STORE;out_dir.mkdir(parents=True,exist_ok=True)
    if not smoke:
        link=PILOT/'store'
        if not link.exists():link.symlink_to(STORE)
    dev='cuda:0';assert torch.cuda.is_available(),'GPU required';t0=time.time()
    model,tok,meta=CP.load_dinotxt(torch,dev,keep_text=False);tower=CP.Tower(torch,model,dev,LAYERS);W=overlap_matrix();df=load_sample(n)
    ledger=[];done_uids=set()
    if (out_dir/'ledger.parquet').exists():
        prev=pd.read_parquet(out_dir/'ledger.parquet');done_uids=set(prev[prev.status=='ok'].image_uid);ledger=prev.to_dict('records')
    for row,chw,wh in read_images(df[~df.image_uid.isin(done_uids)]):
        r=df.iloc[row];uid=r.image_uid
        if chw is None:ledger.append(dict(image_uid=uid,global_index=int(r.global_index),status='undecodable'));continue
        try:
            sup,share,cells=support_of(r.E_bits,W);views=fill_views(chw,cells);rec={}
            x=torch.from_numpy(np.stack([views[a] for a in ARMS])).to(dev)
            with torch.no_grad():fw=tower.forward(x,check=False)
            idx=np.flatnonzero(sup);nonE=np.flatnonzero(~sup)
            for ai,arm in enumerate(ARMS):
                per={}
                for li,L in enumerate(LAYERS):
                    tokens=fw['tokens'][L][ai].cpu().numpy();ptal=fw['pt_al'][ai].cpu().numpy() if L==24 else None
                    Wf=CP.affinity(tokens[idx]);slot_s,ncut,lam=CP.nested_cuts(Wf,depth=3,min_n=CP.CFG['min_split_patches'],solver=CP.CFG['split_solver']);slot=np.full(NP,255,np.uint8);slot[idx]=slot_s
                    q,k=fw['qk'][L];qq=q[ai:ai+1].to(dev);kk=k[ai:ai+1].to(dev)
                    with torch.no_grad():
                        A=torch.softmax((qq[0].float()@kk[0].float().transpose(-1,-2))*tower.scale[L-1],-1)   # (H,1094,1094)
                        Ap=A[:,5:,5:];Ap=Ap/Ap.sum(-1,keepdim=True).clamp_min(1e-12);supt=torch.from_numpy(sup).to(dev)
                        nonE_in=Ap[:,:,~supt].sum(-1).mean(0).cpu().numpy()                                  # per query patch: share of attention on non-E patches
                        cls_p=A[:,0,5:];cls_p=(cls_p/cls_p.sum(-1,keepdim=True).clamp_min(1e-12)).cpu().numpy()   # (H,1089) CLS→patch
                        An=A.cpu().numpy()
                    members=[np.flatnonzero(slot==s) for s in range(8)];md={s:m for s,m in enumerate(members) if len(m)};pa=CP.pool_attention_direct(An,md)
                    H=An.shape[0];pp=np.full((H,8,8),np.nan,np.float32);cls8=np.full((H,8),np.nan,np.float32)
                    for ka in md:
                        cls8[:,ka]=pa[('cls',ka)]
                        for kb in md:pp[:,ka,kb]=pa[('pp',ka,kb)]
                    al=fw['pt_al'][ai].cpu().numpy();raw=fw['pt_raw'][ai].cpu().numpy()
                    node_al=np.stack([al[m].mean(0) if len(m) else np.full(1024,np.nan,np.float32) for m in members]);node_raw=np.stack([raw[m].mean(0) if len(m) else np.full(1024,np.nan,np.float32) for m in members])
                    node_nonE=np.array([nonE_in[m].mean() if len(m) else np.nan for m in members]);nonE_al=al[nonE].mean(0) if len(nonE) else np.full(1024,np.nan,np.float32)
                    per[L]=dict(slot=slot,ncut=ncut.astype(np.float32),lam=lam.astype(np.float32),node_al=node_al.astype(np.float16),node_raw=node_raw.astype(np.float16),node_nonE_share=node_nonE.astype(np.float32),cls_patch=cls_p.astype(np.float16),
                                pp=pp.mean(0),pp_head_sd=pp.std(0),cls_part=cls8.astype(np.float32),cnt=np.array([len(m) for m in members]),nonE_al=nonE_al.astype(np.float16))
                rec[arm]=per
            # identity: arm-A 8×8 pooled aligned vs the stream sidecar (when present)
            ident=None
            try:
                P8=X.pool_operator(G,8);pooled=P8@fw['pt_al'][0].cpu().numpy();side=CP.stream_sidecar_rows(r.embedding_file.replace('.pt',''),[int(r.row_index_in_file)])
                if side is not None:
                    v=side['aligned'][0];a=pooled/np.maximum(np.linalg.norm(pooled,axis=1,keepdims=True),1e-9);b=v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-9);ident=float(np.median((a*b).sum(1)))
                else:ident='no sidecar index entry'
            except Exception as e:ident=f'unavailable: {type(e).__name__}'
            np.savez_compressed(out_dir/f'{uid}.npz',**{f'{arm}/{L}/{k_}':v_ for arm,per in rec.items() for L,d in per.items() for k_,v_ in d.items() if v_ is not None},support=sup,support_share=share.astype(np.float32),cells=cells,wh=np.array(wh))
            ledger.append(dict(image_uid=uid,global_index=int(r.global_index),status='ok',support_patches=int(sup.sum()),identity_cos=ident if isinstance(ident,float) else None,identity_note=(ident if isinstance(ident,str) else '')))
        except Exception as e:
            ledger.append(dict(image_uid=uid,global_index=int(r.global_index),status=f'failed: {type(e).__name__}: {str(e)[:120]}'))
        if len(ledger)%50==0:pd.DataFrame(ledger).to_parquet(out_dir/'ledger.parquet',index=False);print('extract',len(ledger),f'{time.time()-t0:.0f}s',flush=True)
    led=pd.DataFrame(ledger);led.to_parquet(out_dir/'ledger.parquet',index=False)
    save_json((PILOT/'smoke_extract_complete.json') if smoke else receipt('extract'),dict(complete=True,rows=int(len(led)),status=led.status.str.split(':').str[0].value_counts().to_dict(),identity_cos_median=float(led.identity_cos.dropna().median()) if led.identity_cos.notna().any() else None,arms=ARMS,layers=LAYERS,support_min=SUPPORT_MIN,seconds=time.time()-t0,code_sha1=CP.code_sha1() if hasattr(CP,'code_sha1') else None,script_sha256=sha_file(__file__)))
    print('extract done',led.status.value_counts().to_dict(),f'{time.time()-t0:.0f}s',flush=True)


# ----------------------------------------------------------------------------------------------- helpers for the later stages
def store_dir():return PILOT/'smoke' if os.environ.get('PILOT_SMOKE')=='1' else STORE
def receipt_dir():return PILOT/'smoke' if os.environ.get('PILOT_SMOKE')=='1' else PILOT
def load_rec(uid):return np.load(store_dir()/f'{uid}.npz')
def node_parents(node_al,cnt):
    """Depth-2 and depth-1 node vectors as count-weighted means of the depth-3 slots (heap order 1..14: d1 (2), d2 (4), d3 (8))."""
    out=[];n_out=[]
    for d,(k,step) in ((1,(2,4)),(2,(4,2))):
        for j in range(k):
            sl=slice(j*step,(j+1)*step);w=cnt[sl].astype(float);v=node_al[sl].astype(np.float32);ok=w>0
            out.append((v[ok]*w[ok,None]).sum(0)/w[ok].sum() if ok.any() else np.full(1024,np.nan,np.float32));n_out.append(int(w.sum()))
    return np.stack(out+[x for x in node_al.astype(np.float32)]),np.array(n_out+list(cnt))   # 14 nodes: d1 (2), d2 (4), d3 (8)
def labels_depth(slot,d):
    lab=slot.astype(np.int32).copy();ok=slot!=255;lab[ok]=slot[ok]>>(3-d);lab[~ok]=-1;return lab

# ----------------------------------------------------------------------------------------------- words
def words():
    """DINO.txt CSLS scores for every node (14 per layer per arm) with the registered families (measured.templated, open.bare),
    the reference being the arm-A nodes of the calibration half (a validation reference, labelled as such)."""
    import torch
    if receipt('words').exists():print('words done');return
    t0=time.time();dev='cuda:0';rng=np.random.default_rng(SEED);df=load_sample();led=pd.read_parquet(store_dir()/'ledger.parquet');ok=set(led[led.status=='ok'].image_uid);df=df[df.image_uid.isin(ok)].reset_index(drop=True)
    ffs=[CP.FamilyForm(torch,'measured','templated',rng,dev),CP.FamilyForm(torch,'open','bare',rng,dev)]
    # reference: arm-A nodes of the calibration half
    RX=[];RL=[];RD=[];RN=[]
    for r in df[df.half=='calibration'].itertuples():
        z=load_rec(r.image_uid)
        for L in LAYERS:
            v,n=node_parents(z[f'A/{L}/node_al'],z[f'A/{L}/cnt']);ok_=np.isfinite(v).all(1)&(n>0);RX.append(v[ok_]);RL.extend([L]*int(ok_.sum()));RD.extend([1]*int(ok_[:2].sum())+[2]*int(ok_[2:6].sum())+[3]*int(ok_[6:].sum()));RN.extend(n[ok_].tolist())
    RX=np.concatenate(RX).astype(np.float16);ref=CP.Reference(torch,RX,np.array(RL),np.array(RD),np.array(RN),ffs,rng,dev);print('reference nodes',len(RX),flush=True)
    out={}
    for i,r in enumerate(df.itertuples()):
        z=load_rec(r.image_uid);rec={}
        for arm in ARMS:
            for L in LAYERS:
                v,n=node_parents(z[f'{arm}/{L}/node_al'],z[f'{arm}/{L}/cnt']);depths=np.array([1,1,2,2,2,2,3,3,3,3,3,3,3,3]);ok_=np.isfinite(v).all(1)&(n>0)
                if not ok_.any():continue
                keys=[ref.resolve(L,int(d),CP.size_band(np.array([int(nn)]))[0])[0] for d,nn in zip(depths[ok_],n[ok_])]
                sc=CP.score_nodes(torch,v[ok_],keys,ffs,ref)
                for ff in ffs:
                    ids=np.full((14,sc[ff.name]['ids'].shape[1]),-1,np.int32);s_=np.full_like(ids,np.nan,dtype=np.float32);ids[ok_]=sc[ff.name]['ids'];s_[ok_]=sc[ff.name]['score']
                    rec[f'{arm}/{L}/{ff.name}/ids']=ids;rec[f'{arm}/{L}/{ff.name}/score']=s_;rec[f'{arm}/{L}/{ff.name}/p_node']=np.where(ok_[:,None],np.pad(sc[ff.name]['p_node'],((0,0),(0,0))) if False else np.full_like(s_,np.nan),np.nan)
        np.savez_compressed(store_dir()/f'{r.image_uid}.words.npz',**rec)
        if i%100==0:print('words',i,f'{time.time()-t0:.0f}s',flush=True)
    save_json(receipt('words'),dict(complete=True,images=int(len(df)),reference_nodes=int(len(RX)),reference='arm-A nodes of the calibration half (validation reference, not the production streaming reference)',families=[ff.name for ff in ffs],top_k=int(CP.CFG['words']['top_k']),terms={ff.name:len(ff.terms) for ff in ffs},seconds=time.time()-t0))
    print('words done',len(df),f'{time.time()-t0:.0f}s',flush=True)

# ----------------------------------------------------------------------------------------------- measure
def boundary_patches(sup):
    m=sup.reshape(G,G);b=np.zeros_like(m)
    b[1:,:]|=m[1:,:]&~m[:-1,:];b[:-1,:]|=m[:-1,:]&~m[1:,:];b[:,1:]|=m[:,1:]&~m[:,:-1];b[:,:-1]|=m[:,:-1]&~m[:,1:];return b.ravel()&sup
def label_boundary_f(la,lb,sup):
    """F-measure between the two partitions' internal boundaries (edges between 4-adjacent support patches with different labels)."""
    A=la.reshape(G,G);B=lb.reshape(G,G);S=sup.reshape(G,G)
    def edges(Lb):
        h=(Lb[:,1:]!=Lb[:,:-1])&S[:,1:]&S[:,:-1];v=(Lb[1:,:]!=Lb[:-1,:])&S[1:,:]&S[:-1,:];return np.r_[h.ravel(),v.ravel()]
    ea,eb=edges(A),edges(B);tp=(ea&eb).sum();p=tp/max(eb.sum(),1);r=tp/max(ea.sum(),1);return float(2*p*r/max(p+r,1e-9)) if (ea.sum() and eb.sum()) else (1.0 if ea.sum()==eb.sum() else 0.0)
def match_nodes(sa,sb,sup):
    """Match depth-3 parts across arms by maximal support overlap (greedy on the Jaccard matrix)."""
    J=np.zeros((8,8));ia=[np.flatnonzero((sa==s)&sup) for s in range(8)];ib=[np.flatnonzero((sb==s)&sup) for s in range(8)]
    for a in range(8):
        for b in range(8):
            if len(ia[a]) and len(ib[b]):inter=len(np.intersect1d(ia[a],ib[b]));J[a,b]=inter/max(len(ia[a])+len(ib[b])-inter,1)
    pairs=[];used=set();order=np.dstack(np.unravel_index(np.argsort(-J.ravel()),J.shape))[0]
    for a,b in order:
        if J[a,b]<=0:break
        if a in [p[0] for p in pairs] or b in used:continue
        pairs.append((int(a),int(b),float(J[a,b])));used.add(b)
    return pairs
def cos(a,b):
    a=np.asarray(a,np.float32);b=np.asarray(b,np.float32);return float(a@b/max(np.linalg.norm(a)*np.linalg.norm(b),1e-9)) if np.isfinite(a).all() and np.isfinite(b).all() else np.nan

def measure():
    """Per image × comparison arm × layer: part preservation (ARI at depths 1–3 on support, boundary F), node-vector and
    term preservation on matched depth-3 parts, excluded-content leakage (non-E attention share; residual cosine of
    retained nodes to the excluded content's own arm-A vectors), CLS→patch attention stability on support, head
    dispersion, fill-boundary artifacts (CLS attention on boundary vs interior support patches; node support on the
    boundary); the arm's own shift reliability (A vs A_shift) beside every B arm."""
    def adjusted_rand_score(a,b):
        a=np.asarray(a);b=np.asarray(b)
        if len(a)==0:return np.nan
        ua,ia=np.unique(a,return_inverse=True);ub,ib=np.unique(b,return_inverse=True);C=np.zeros((len(ua),len(ub)));np.add.at(C,(ia,ib),1)
        comb=lambda x:x*(x-1)/2;sij=comb(C).sum();sa=comb(C.sum(1)).sum();sb=comb(C.sum(0)).sum();n=comb(len(a))
        exp=sa*sb/max(n,1e-12);mx=(sa+sb)/2;return float((sij-exp)/max(mx-exp,1e-12)) if mx!=exp else 1.0
    if receipt('measure').exists():print('measure done');return
    t0=time.time();df=load_sample();led=pd.read_parquet(store_dir()/'ledger.parquet');ok=set(led[led.status=='ok'].image_uid);df=df[df.image_uid.isin(ok)].reset_index(drop=True);rows=[];has_words=(store_dir()/f'{df.image_uid.iloc[0]}.words.npz').exists()
    for i,r in enumerate(df.itertuples()):
        z=load_rec(r.image_uid);sup=z['support'];bnd=boundary_patches(sup);interior=sup&~bnd;wz=np.load(store_dir()/f'{r.image_uid}.words.npz') if has_words else None
        for arm in ARMS[1:]:
            for L in LAYERS:
                sa,sb=z[f'A/{L}/slot'],z[f'{arm}/{L}/slot'];rec=dict(image_uid=r.image_uid,source=r.source,U=int(r.U),E=int(r.E),C=int(r.C),fragmented=bool(r.fragmented),mixed=bool(r.mixed),half=r.half,arm=arm,layer=L,support=int(sup.sum()),boundary_patches=int(bnd.sum()))
                for d in (1,2,3):la,lb=labels_depth(sa,d)[sup],labels_depth(sb,d)[sup];rec[f'ari_d{d}']=float(adjusted_rand_score(la,lb)) if len(la) else np.nan
                rec['boundary_f_d3']=label_boundary_f(labels_depth(sa,3),labels_depth(sb,3),sup)
                pairs=match_nodes(sa,sb,sup);wsum=0;vc=0;tc=0;oc=0;lkA=0;lkB=0;resA=0;resB=0;bndA=0;bndB=0
                nonE_al_A=z[f'A/{L}/nonE_al'].astype(np.float32)
                for a,b,j in pairs:
                    w=int(z[f'A/{L}/cnt'][a]);wsum+=w;vc+=w*cos(z[f'A/{L}/node_al'][a],z[f'{arm}/{L}/node_al'][b])
                    lkA+=w*float(z[f'A/{L}/node_nonE_share'][a]);lkB+=w*float(z[f'{arm}/{L}/node_nonE_share'][b])
                    if np.isfinite(nonE_al_A).all():resA+=w*cos(z[f'A/{L}/node_al'][a],nonE_al_A);resB+=w*cos(z[f'{arm}/{L}/node_al'][b],nonE_al_A)
                    ma=np.flatnonzero((sa==a)&sup);mb=np.flatnonzero((sb==b)&sup);bndA+=w*(bnd[ma].mean() if len(ma) else 0);bndB+=w*(bnd[mb].mean() if len(mb) else 0)
                    if wz is not None:
                        ia=wz[f'A/{L}/measured.templated/ids'][6+a];ib=wz[f'{arm}/{L}/measured.templated/ids'][6+b];tc+=w*(len(np.intersect1d(ia[ia>=0],ib[ib>=0]))/max(len(np.union1d(ia[ia>=0],ib[ib>=0])),1))
                        oa=wz[f'A/{L}/open.bare/ids'][6+a];ob=wz[f'{arm}/{L}/open.bare/ids'][6+b];oc+=w*(len(np.intersect1d(oa[oa>=0],ob[ob>=0]))/max(len(np.union1d(oa[oa>=0],ob[ob>=0])),1))
                W_=max(wsum,1);rec.update(matched_parts=len(pairs),node_cos=vc/W_,term_overlap_measured=(tc/W_ if wz is not None else np.nan),term_overlap_open=(oc/W_ if wz is not None else np.nan),nonE_share_A=lkA/W_,nonE_share_arm=lkB/W_,residual_cos_A=resA/W_,residual_cos_arm=resB/W_,node_on_boundary_A=bndA/W_,node_on_boundary_arm=bndB/W_)
                ca,cb=z[f'A/{L}/cls_patch'].astype(np.float32),z[f'{arm}/{L}/cls_patch'].astype(np.float32);rec['cls_attn_cos_support']=float(np.mean([cos(ca[h][sup],cb[h][sup]) for h in range(ca.shape[0])]))
                rec['head_sd_A']=float(np.nanmean(z[f'A/{L}/pp_head_sd']));rec['head_sd_arm']=float(np.nanmean(z[f'{arm}/{L}/pp_head_sd']))
                def bratio(cp_):
                    if bnd.sum()==0 or interior.sum()==0:return np.nan
                    m=cp_.mean(0);return float(m[bnd].mean()/max(m[interior].mean(),1e-12))
                rec['cls_boundary_ratio_A']=bratio(ca);rec['cls_boundary_ratio_arm']=bratio(cb);rows.append(rec)
        if i%100==0:print('measure',i,f'{time.time()-t0:.0f}s',flush=True)
    m=pd.DataFrame(rows);m.to_parquet(receipt_dir()/'measures.parquet',index=False)
    # summaries: by arm × layer (median, p10) for calibration and held-out; strata
    agg=lambda d:d.groupby(['half','arm','layer'])[['ari_d1','ari_d2','ari_d3','boundary_f_d3','node_cos','term_overlap_measured','term_overlap_open','nonE_share_A','nonE_share_arm','residual_cos_A','residual_cos_arm','cls_attn_cos_support','cls_boundary_ratio_A','cls_boundary_ratio_arm','node_on_boundary_A','node_on_boundary_arm','head_sd_A','head_sd_arm']].median()
    summ=agg(m);summ.to_parquet(receipt_dir()/'measures_summary.parquet');p10=m.groupby(['half','arm','layer'])[['ari_d3','node_cos','term_overlap_measured','cls_attn_cos_support']].quantile(0.1);p10.to_parquet(receipt_dir()/'measures_p10.parquet')
    strata=[]
    for col in ('source','U','fragmented','mixed'):
        s=m[m.layer.isin([12,18])].groupby([col,'arm'])[['ari_d3','node_cos','term_overlap_measured','nonE_share_arm','residual_cos_arm','cls_boundary_ratio_arm']].median().reset_index();s['stratum']=col;strata.append(s)
    pd.concat(strata).to_parquet(receipt_dir()/'measures_strata.parquet',index=False)
    # decision rule on the calibration half (L12/L18): each B arm against the shift reliability of A; then the held-out half
    dec={}
    for half in ('calibration','heldout'):
        c=m[(m.half==half)&m.layer.isin([12,18])];ref=c[c.arm=='A_shift']
        for arm in ARMS[2:]:
            b=c[c.arm==arm]
            dec[f'{half}/{arm}']=dict(parts_preserved=bool(b.ari_d3.median()>=ref.ari_d3.median()-0.05),terms_preserved=bool(np.nan_to_num(b.term_overlap_measured.median())>=np.nan_to_num(ref.term_overlap_measured.median())-0.05),
                leakage_reduced=bool((b.nonE_share_arm.median()<b.nonE_share_A.median())and(b.residual_cos_arm.median()<b.residual_cos_A.median())),artifacts_within_interior=bool(b.cls_boundary_ratio_arm.median()<=max(b.cls_boundary_ratio_A.median(),1.0)*1.1),
                ari_d3_median=float(b.ari_d3.median()),shift_ari_d3_median=float(ref.ari_d3.median()),node_cos_median=float(b.node_cos.median()),shift_node_cos_median=float(ref.node_cos.median()),term_overlap_median=float(np.nan_to_num(b.term_overlap_measured.median())),shift_term_overlap_median=float(np.nan_to_num(ref.term_overlap_measured.median())),
                nonE_share_A=float(b.nonE_share_A.median()),nonE_share_arm=float(b.nonE_share_arm.median()),residual_cos_A=float(b.residual_cos_A.median()),residual_cos_arm=float(b.residual_cos_arm.median()),cls_boundary_ratio_A=float(b.cls_boundary_ratio_A.median()),cls_boundary_ratio_arm=float(b.cls_boundary_ratio_arm.median()))
    save_json(receipt('measure'),dict(complete=True,images=int(df.image_uid.nunique()),rows=int(len(m)),decision=dec,rule='a B arm is promotable only if parts and terms are preserved within 0.05 of the shift reliability of A on the calibration half, leakage falls (non-E attention share and residual cosine to the excluded content) and fill-boundary attention stays within 10 % of the interior ratio; the held-out half must repeat it',seconds=time.time()-t0))
    print('measure done',len(m),json.dumps({k:{kk:v[kk] for kk in ('parts_preserved','terms_preserved','leakage_reduced','artifacts_within_interior')} for k,v in dec.items()}),f'{time.time()-t0:.0f}s',flush=True)

# ----------------------------------------------------------------------------------------------- moge (shared depth on the originals)
def moge():
    """MoGe-3 t1369_r1 on the original views; 33×33 cell medians; per depth-3 node (arm A and B_mean supports) median distance,
    log-depth MAD/IQR and registered distance tier; the same depth field serves both arms."""
    import torch,importlib
    if receipt('moge').exists():print('moge done');return
    os.environ['DR_VARIANT']='t1369_r1';import depth_reliability as DR;DR=importlib.reload(DR);assert DR.MOGE_CFG['variant']=='t1369_r1',DR.MOGE_CFG['variant'];sha=DR.cfg_sha1(DR.MOGE_CFG) if hasattr(DR,'cfg_sha1') else None
    t0=time.time();dev='cuda:0';model,mrec=DR.load_moge(torch,dev);df=load_sample();led=pd.read_parquet(store_dir()/'ledger.parquet');ok=set(led[led.status=='ok'].image_uid);df=df[df.image_uid.isin(ok)].reset_index(drop=True);rows=[]
    fov_of={}
    for stem in df.embedding_file.unique():
        try:fov_of.update({(k,v[1]) for k,v in CP.manifest_rows_for(stem.replace('.pt','')).items()} if False else {k:v[1] for k,v in CP.manifest_rows_for(stem.replace('.pt','')).items()})
        except Exception:pass
    need=df.set_index('image_uid')
    for row,chw,wh in read_images(df):
        r=df.iloc[row];uid=r.image_uid
        if chw is None:continue
        fov=fov_of.get((r.sample_key,r.image_type));res,meta=DR.run_moge(torch,model,dev,chw,fov)
        depth=res['depth'];mask=res['mask'];cell_d,cell_valid,cell_n=CP.pool_cells(depth,mask,res['normal']) if hasattr(CP,'pool_cells') else (None,None,None)
        z=load_rec(uid);rec=dict(image_uid=uid,fov_known=fov is not None,fov_x_out=meta.get('fov_x_out_deg') if isinstance(meta,dict) else None,valid_share=float(mask.mean()),moge_cfg_sha1=sha)
        for arm in ('A','B_mean'):
            for L in (12,18):
                slot=z[f'{arm}/{L}/slot'];sup=z['support'];cd=np.asarray(cell_d).ravel() if cell_d is not None else None
                for s in range(8):
                    m=np.flatnonzero((slot==s)&sup)
                    if cd is None or len(m)==0:continue
                    v=cd[m];v=v[np.isfinite(v)]
                    if len(v)==0:rec[f'{arm}/{L}/{s}/dist']=np.nan;continue
                    med=float(np.median(v));ld=np.log(np.maximum(v,1e-3));rec[f'{arm}/{L}/{s}/dist']=med;rec[f'{arm}/{L}/{s}/logdepth_mad']=float(np.median(np.abs(ld-np.median(ld))));rec[f'{arm}/{L}/{s}/logdepth_iqr']=float(np.subtract(*np.percentile(ld,[75,25])))
                    rec[f'{arm}/{L}/{s}/tier']=('metric' if med<=(45 if fov is not None else 30) else ('rough' if med<=100 else 'order_only'))
        np.savez_compressed(store_dir()/f'{uid}.moge.npz',cell_depth=np.asarray(cell_d,np.float16) if cell_d is not None else np.zeros(0),cell_valid=np.asarray(cell_valid,np.float16) if cell_valid is not None else np.zeros(0));rows.append(rec)
        if len(rows)%100==0:print('moge',len(rows),f'{time.time()-t0:.0f}s',flush=True)
    m=pd.DataFrame(rows);m.to_parquet(receipt_dir()/'moge_nodes.parquet',index=False)
    tiers=pd.Series([v for k,v in m.filter(like='/tier').stack().items()]).value_counts().to_dict() if len(m) else {}
    save_json(receipt('moge'),dict(complete=True,images=int(len(m)),variant='t1369_r1',moge_cfg_sha1=sha,model_record={k:str(v)[:80] for k,v in (mrec or {}).items()} if isinstance(mrec,dict) else str(mrec)[:200],node_tiers=tiers,fov_known_share=float(m.fov_known.mean()) if len(m) else None,seconds=time.time()-t0))
    print('moge done',len(m),tiers,f'{time.time()-t0:.0f}s',flush=True)

# ----------------------------------------------------------------------------------------------- photographs + report
def photos(n_bad=24,n_good=12):
    """Counterexamples and confirmations: re-read the selected photographs, save A and B_mean views with depth-3 partition overlays (L12)."""
    from PIL import Image
    if receipt('photos').exists():print('photos done');return
    m=pd.read_parquet(receipt_dir()/'measures.parquet');sel=m[(m.arm=='B_mean')&(m.layer==12)&(m.half=='heldout')].sort_values('ari_d3');bad=sel.head(n_bad).image_uid.tolist();good=sel.tail(n_good).image_uid.tolist();want=set(bad+good)
    df=load_sample();df=df[df.image_uid.isin(want)].reset_index(drop=True);(receipt_dir()/'photos').mkdir(exist_ok=True);W=overlap_matrix();out=[]
    cmap=np.array([[230,25,75],[60,180,75],[255,225,25],[0,130,200],[245,130,48],[145,30,180],[70,240,240],[240,50,230]],np.uint8)
    for row,chw,wh in read_images(df):
        r=df.iloc[row]
        if chw is None:continue
        sup,share,cells=support_of(r.E_bits,W);views=fill_views(chw,cells);z=load_rec(r.image_uid)
        for arm in ('A','B_mean'):
            img=views[arm].transpose(1,2,0).copy();slot=z[f'{arm}/12/slot'];lab=labels_depth(slot,3)
            ov=img.astype(np.float32)
            for p in range(NP):
                if lab[p]<0:continue
                y,x=divmod(p,G);y0,y1=CP.EDGES[y],CP.EDGES[y+1];x0,x1=CP.EDGES[x],CP.EDGES[x+1];ov[y0:y1,x0:x1]=0.55*ov[y0:y1,x0:x1]+0.45*cmap[lab[p]]
            Image.fromarray(np.clip(ov,0,255).astype(np.uint8)).save(receipt_dir()/'photos'/f'{r.image_uid}_{arm}.jpg',quality=85)
        out.append(dict(image_uid=r.image_uid,kind='counterexample' if r.image_uid in bad else 'confirmation',source=r.source,U=int(r.U),E=int(r.E),ari_d3=float(sel[sel.image_uid==r.image_uid].ari_d3.iloc[0])))
    pd.DataFrame(out).to_parquet(receipt_dir()/'photos.parquet',index=False);save_json(receipt('photos'),dict(complete=True,rows=len(out)));print('photos',len(out),flush=True)

def report():
    R_=receipt_dir();d=json.loads(receipt('measure').read_text());s=pd.read_parquet(R_/'measures_summary.parquet').reset_index();p10=pd.read_parquet(R_/'measures_p10.parquet').reset_index();st=pd.read_parquet(R_/'measures_strata.parquet');ex=json.loads((receipt('extract') if receipt('extract').exists() else PILOT/'smoke_extract_complete.json').read_text());sm=json.loads((PILOT/'sample_complete.json').read_text());mg=json.loads(receipt('moge').read_text()) if receipt('moge').exists() else {};wd=json.loads(receipt('words').read_text()) if receipt('words').exists() else {}
    ph=pd.read_parquet(R_/'photos.parquet') if (R_/'photos.parquet').exists() else pd.DataFrame()
    html=['<html><head><meta charset="utf-8"><title>paired pilot</title><style>body{font-family:sans-serif;background:#111;color:#ddd;max-width:1700px;margin:auto;padding:8px} td,th{padding:2px 6px;font-size:11px;border:1px solid #333} table{border-collapse:collapse} img{margin:2px} .card{display:inline-block;width:270px;font-size:10px;vertical-align:top}</style></head><body>',
          f"<h1>Attention campaign, stage 2: paired input pilot on {ex['rows']} photographs</h1><p>Sample: {sm['rows']} rows, 125 per source, U levels {sm['by_U_level']}, E levels {sm['by_E_level']}, fragmented {sm['fragmented']}, mixed {sm['mixed']}, intact {sm['intact']}; halves {sm['halves']} by place (captures never straddling; {sm['place_straddles']} place straddle). Extraction status {ex['status']}; identity against the frozen stream (8×8 pooled aligned cosine, median) {ex['identity_cos_median']}. Arms: A original + E filter (support = patches with ≥ 0.5 area in E cells); A_shift = A translated by one pixel (the arm's own stability); B_mean / B_grey / B_blur / B_noise = non-E pixels covered. Words: {wd.get('reference','')} ({wd.get('reference_nodes','')} nodes). MoGe-3: {mg.get('variant','pending')} sha {str(mg.get('moge_cfg_sha1',''))[:8]}, node tiers {mg.get('node_tiers','')}.</p>",
          '<h2>Decision rule (calibration half decides, held-out half must repeat; L12/L18)</h2><table><tr><th>half / arm</th><th>parts preserved</th><th>terms preserved</th><th>leakage reduced</th><th>fill artifacts within interior</th><th>ARI d3 (shift ref)</th><th>node cos (shift ref)</th><th>term overlap (shift ref)</th><th>non-E attention share A → arm</th><th>residual cos to excluded content A → arm</th><th>CLS boundary/interior ratio A → arm</th></tr>']
    for k,v in d['decision'].items():html.append(f"<tr><td>{k}</td><td>{v['parts_preserved']}</td><td>{v['terms_preserved']}</td><td>{v['leakage_reduced']}</td><td>{v['artifacts_within_interior']}</td><td>{v['ari_d3_median']:.3f} ({v['shift_ari_d3_median']:.3f})</td><td>{v['node_cos_median']:.3f} ({v['shift_node_cos_median']:.3f})</td><td>{v['term_overlap_median']:.3f} ({v['shift_term_overlap_median']:.3f})</td><td>{v['nonE_share_A']:.3f} → {v['nonE_share_arm']:.3f}</td><td>{v['residual_cos_A']:.3f} → {v['residual_cos_arm']:.3f}</td><td>{v['cls_boundary_ratio_A']:.2f} → {v['cls_boundary_ratio_arm']:.2f}</td></tr>")
    html.append('</table><p>'+d['rule']+'</p><h2>Medians by half × arm × layer</h2>'+s.round(3).to_html(index=False,border=0)+'<h2>10th percentiles</h2>'+p10.round(3).to_html(index=False,border=0)+'<h2>Strata (L12/L18 medians)</h2>'+st.round(3).to_html(index=False,border=0))
    if len(ph):
        html.append('<h2>Photographs: held-out counterexamples (lowest depth-3 agreement A vs B_mean at L12) and confirmations; overlays = depth-3 parts on the E support</h2>')
        for r in ph.sort_values('ari_d3').itertuples():html.append(f'<div class="card"><img src="photos/{r.image_uid}_A.jpg" width="260"><img src="photos/{r.image_uid}_B_mean.jpg" width="260"><br>{r.kind} · {r.source} · U {r.U} · E {r.E} · ARI {r.ari_d3:.2f}</div>')
    html.append('</body></html>');(R_/'index.html').write_text('\n'.join(html));save_json(receipt('report'),dict(complete=True));print('report written',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['smoke','extract','words','measure','moge','photos','report']);ap.add_argument('--n',type=int,default=16);a=ap.parse_args()
    if a.mode=='smoke':extract(n=a.n,smoke=True)
    else:dict(extract=extract,words=words,measure=measure,moge=moge,photos=photos,report=report)[a.mode]()
