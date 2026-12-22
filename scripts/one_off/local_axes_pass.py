#!/usr/bin/env python3
"""Release 2026-09-27 §3: local explanatory axes fitted directly to the retained sparse atom tokens within
contexts (families of geographic / visual / source×region contexts), with held-out incremental accounting
against the global exact directions (v2/release_20260927_registration.md §3).

Passes over the token archive (GPU):
  pass 1  shared Omega = P G (G Gaussian 32,768 x 64, P = I - V V^T, V = global top-256): per (context, half)
          Z = X^T X Omega, n, S = sum x, and the global coverage sums sum ||V_R^T x||^2 at R in CUTS.
  pass 2,3  per-(context, half) Omega = Q (orthonormal residual basis from the previous pass): subspace iteration
          on the residual covariance P C P; after pass 3 a Rayleigh-Ritz step gives the local directions W.
  pass 4  cross-evaluation: half h is scored with the other half's W -> held-out captured variance per direction.
  scores  per-image mean token scores on the leading LOCAL_TOP directions of every context (for the atlas instrument).
Contexts are built by `prepare` from finished outputs; every token belongs to at most one context per family.
Modes: battery | prepare | pass --iter k | algebra --iter k | scores | report
"""
import argparse,json,os,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'scripts/one_off'),str(ROOT/'graph_pipeline')]
import build_exterior_mask_v1 as M
import build_region_first_exterior_sensitivity as B
import direct_atom_flat_codes as F
import sparse_atom_full_gram as G

OUT=G.OUT/os.environ.get('LOCAL_AXES_OUT','local_axes')
GEO=ROOT/'graph_pipeline/outputs_v2_vitl_exterior_v1_geometry'
MASK=ROOT/'graph_pipeline/outputs_v2_vitl_maskaware_regionmean_geometry'
D=32768;K=64;CUTS=[64,128,256,512,1024];R_GLOBAL=256;MIN_IMAGES=10000;LOCAL_TOP=4;SEED=20260927
NNZ_CHUNK=4_000_000

# ----------------------------------------------------------------------------------------------- contexts
def cell_lookup(run,h,Kc):
    """image (compact row) -> region label from a finished spatial regionalization run."""
    import spatial_field_regions as S,pyarrow.parquet as pq
    z=np.load(G.OUT/run/'regions'/f'h{h:02d}_labels.npz');cells=z['cells'];lab=z['labels'][list(z['K']).index(Kc)]
    man=pq.read_table(GEO/'manifest.parquet',columns=['lv95_easting','lv95_northing']).to_pandas()
    xy=np.stack([man.lv95_easting.to_numpy(np.float64),man.lv95_northing.to_numpy(np.float64)],1)
    ix,iy,ok,H,W=S.cell_index(xy);flat=np.where(ok,iy*W+ix,-1)
    table=np.full(H*W,-1,np.int32);table[cells]=lab
    out=np.full(len(flat),-1,np.int32);out[ok]=table[flat[ok]];return out

def keep_min(labels,min_images):
    """Relabel densely, dropping contexts with fewer than min_images images (-1)."""
    labels=np.asarray(labels).astype(np.int64);u,inv,c=np.unique(labels,return_inverse=True,return_counts=True)
    keep=(u>=0)&(c>=min_images);new=np.full(len(u),-1,np.int32);new[keep]=np.arange(int(keep.sum()),dtype=np.int32)
    return new[inv],[int(x) for x in u[keep]]

def prepare():
    import pyarrow.parquet as pq
    from sparse_atom_direction_atlas import load_place
    (OUT/'contexts').mkdir(parents=True,exist_ok=True)
    original=np.load(GEO/'original_row.npy');Ncomp=len(original);N16=B.N
    fold=np.load(G.OUT/'row_fold.npy',mmap_mode='r');half=(np.asarray(fold)%2).astype(np.int8)   # folds 0,2 -> A(0); 1,3 -> B(1)
    np.save(OUT/'contexts'/'half.npy',half)
    P=load_place();src=P['cats']['source'][1];canton=P['cats']['canton'][1];bio=P['cats']['biogreg_c6'][1]
    fam={}
    def add(name,labels_compact,names=None,min_images=MIN_IMAGES):
        lab,kept=keep_min(labels_compact,min_images);ctx16=np.full(N16,-1,np.int32);ctx16[original]=lab
        np.save(OUT/'contexts'/f'{name}.npy',ctx16);sizes=np.bincount(lab[lab>=0]).tolist()
        fam[name]=dict(n_contexts=len(kept),original_labels=kept,names=[(names[k] if names else str(k)) for k in kept],images=sizes)
        print('family',name,len(kept),'contexts',flush=True)
    r5=cell_lookup('spatial_regions',5,10);r2=cell_lookup('spatial_regions',2,20)
    add('region_h5_K10',r5,min_images=1);add('region_h2_K20',r2,min_images=1)
    add('canton',canton,names=P['cats']['canton'][0]);add('biogreg_c6',bio,names=P['cats']['biogreg_c6'][0],min_images=1)
    for res in ('010','100'):   # file names carry the resolution x 100, three digits
        lab=np.load(MASK/f'leiden_sketch2048_atomtoken_exact_k50_snn_jaccard_res{res}_seed0.npy');assert len(lab)==Ncomp
        add(f'leiden_res{int(res)/100:g}',lab)
    leaf=np.load(MASK/'hdbscan_full_sketch2048_atomtoken_exact_hdbscan_mcs1000_ms50_leaf_labels.npy');assert len(leaf)==Ncomp
    add('hdbscan_leaf_mcs1000',np.where(leaf<0,-1,leaf))
    sxr=np.where((src>=0)&(r5>=0),src*16+r5,-1);names_s=P['cats']['source'][0]
    add('source_x_region_h5_K10',sxr,names=[f'{names_s[c//16]}×r{c%16}' for c in range(16*len(names_s))])
    M.save(OUT/'contexts'/'contexts.json',dict(complete=True,families=fam,min_images=MIN_IMAGES,half='5-km fold parity (folds 0,2 = A; 1,3 = B)',script_sha256=M.sha(__file__)))
    print('contexts prepared',{k:v['n_contexts'] for k,v in fam.items()},flush=True)

def ctx_range(tot):
    """Global context index range [a, b) this process owns (env LOCAL_AXES_CTX_RANGE=a:b; default all) and its file suffix.
    Ranges keep the float64 accumulators (33.5 MB per context and half) inside the 4090's memory."""
    r=os.environ.get('LOCAL_AXES_CTX_RANGE')
    if not r:return 0,tot,''
    a,b=[int(x) for x in r.split(':')];b=min(b,tot);return a,b,f'_r{a}_{b}'

def load_contexts(dev):
    import torch
    cj=json.loads((OUT/'contexts'/'contexts.json').read_text());fams=list(cj['families']);offs={};tot=0
    for f in fams:offs[f]=tot;tot+=cj['families'][f]['n_contexts']
    ctx=[torch.as_tensor(np.load(OUT/'contexts'/f'{f}.npy'),device=dev) for f in fams]
    half=torch.as_tensor(np.load(OUT/'contexts'/'half.npy'),device=dev)
    return cj,fams,offs,tot,ctx,half

# ----------------------------------------------------------------------------------------------- GPU pass
def run_pass(it,limit_parts=None):
    import torch
    dev=torch.device('cuda',0);torch.manual_seed(SEED)
    cj,fams,offs,tot,ctx,half=load_contexts(dev);a0,b0,suf=ctx_range(tot);nctx=b0-a0
    layout,ptr,ix,val,norms,bits,fold=G.open_archive()
    V=torch.as_tensor(np.load(G.OUT/'full_exact/rayleigh.npz')['atom_loadings'][:,:(CUTS[-1] if it==1 else R_GLOBAL)].astype(np.float32),device=dev)   # D x 1024 (pass 1: coverage cuts); D x 256 otherwise
    if it==1:
        Gm=torch.randn(D,K,generator=torch.Generator(device=dev).manual_seed(SEED),device=dev,dtype=torch.float32)
        Om=Gm-V[:,:R_GLOBAL]@(V[:,:R_GLOBAL].T@Gm);Om,_=torch.linalg.qr(Om);Om=Om.contiguous()          # shared, projected
        if not (OUT/'omega_pass1.npy').exists():np.save(OUT/'omega_pass1.npy',Om.cpu().numpy())
        Om=torch.as_tensor(np.load(OUT/'omega_pass1.npy'),device=dev);Om64=Om.double();omega=None            # one shared start for every range
    else:
        omega=torch.as_tensor(np.load(OUT/f'omega_pass{it}{suf}.npy'),device=dev)     # (nctx*2) x D x K float32
    # LOCAL_AXES_Z_ON_CPU=1 (2026-09-27 03:35): the float64 accumulators of all contexts live in host RAM (32 GB for 483
    # contexts) and per-part products are added there, so one archive pass serves every context; the card holds
    # only the per-context bases (8 GB) and the part's working set.
    zdev=torch.device('cpu') if os.environ.get('LOCAL_AXES_Z_ON_CPU')=='1' else dev
    Z=torch.zeros(nctx*2*D,K,dtype=torch.float64,device=zdev);S=torch.zeros(nctx*2,D,dtype=torch.float64,device=zdev)
    n=torch.zeros(nctx*2,dtype=torch.float64,device=dev);cov=torch.zeros(nctx*2,len(CUTS),dtype=torch.float64,device=dev)
    done_file=OUT/f'pass{it}{suf}_progress.json';done=set(json.loads(done_file.read_text())['parts']) if done_file.exists() else set()
    if done:   # resume: reload the partial accumulators
        z=np.load(OUT/f'pass{it}{suf}_partial.npz');Z.copy_(torch.as_tensor(z['Z'],device=dev));S.copy_(torch.as_tensor(z['S'],device=dev));n.copy_(torch.as_tensor(z['n'],device=dev));cov.copy_(torch.as_tensor(z['cov'],device=dev))
    t0=time.time();parts=layout['parts'][:limit_parts] if limit_parts else layout['parts']
    for j,part in enumerate(parts):
        if part['stem'] in done:continue
        p,a,v,nr,b,f=G.read_part(part,ptr,ix,val,norms,bits,fold)
        T=len(nr);rows=part['row_start']+np.arange(T)//64;cells=np.arange(T)%64
        keep=((b[np.arange(T)//64]>>cells.astype(np.uint64))&np.uint64(1)).astype(bool)&(nr>0)
        if not keep.any():done.add(part['stem']);continue
        tk=np.flatnonzero(keep);lens=np.diff(p)[tk];starts=p[:-1][tk]
        nnz_idx=(np.repeat(starts-np.concatenate([[0],np.cumsum(lens)[:-1]]),lens)+np.arange(int(lens.sum()))) if len(tk) else np.zeros(0,np.int64)   # vectorized range concatenation
        tok_of_nnz=np.repeat(np.arange(len(tk)),lens)
        ntok=len(tk);optr=np.concatenate([[0],np.cumsum(lens)]);TOK_CHUNK=250_000
        # the part is processed in token chunks so the card's working set stays bounded whatever the part size
        # (2026-09-27 03:50: an 84 M-nonzero part overflowed the 4090 with whole-part index arrays)
        for ts in range(0,ntok,TOK_CHUNK):
            te=min(ts+TOK_CHUNK,ntok);s0,e0=int(optr[ts]),int(optr[te]);nt=te-ts
            TN=torch.as_tensor(tok_of_nnz[s0:e0]-ts,device=dev);rows_t=torch.as_tensor(rows[tk[ts:te]],device=dev);h=half[rows_t].long()
            A=torch.as_tensor(a[nnz_idx[s0:e0]],device=dev).long();W=torch.as_tensor(v[nnz_idx[s0:e0]],device=dev)/torch.as_tensor(nr[tk[ts:te]],device=dev)[TN]   # cosine-space weights, on the card
            lens_t=torch.as_tensor(lens[ts:te],device=dev);crow0=torch.cat([torch.zeros(1,dtype=torch.int64,device=dev),torch.cumsum(lens_t,0)])
            if it==1:   # global coverage: X V by cuSPARSE, ||V_R^T x||^2 at the cuts, per token
                yv=torch.sparse.mm(torch.sparse_csr_tensor(crow0,A,W,size=(nt,D)),V);cs=torch.cumsum(yv**2,1);covtok=torch.stack([cs[:,c-1] for c in CUTS],1).double();del yv,cs
            for fi,fam in enumerate(fams):
                cid=ctx[fi][rows_t];gid=offs[fam]+cid
                m=(cid>=0)&(gid>=a0)&(gid<b0)
                if not m.any():continue
                gidx=(gid-a0)*2+h                              # (context, half) accumulator index per token, range-local
                mt=torch.nonzero(m,as_tuple=True)[0];tokset=torch.zeros(nt,dtype=torch.bool,device=dev);tokset[mt]=True
                nz=torch.nonzero(tokset[TN],as_tuple=True)[0];t=TN[nz];aa=A[nz];w=W[nz].double();g=gidx[t];tc=torch.searchsorted(mt,t)   # compact token row per nnz
                if it==1:
                    crow=torch.cat([torch.zeros(1,dtype=torch.int64,device=dev),torch.cumsum(torch.bincount(tc,minlength=len(mt)),0)])
                    Y=torch.sparse.mm(torch.sparse_csr_tensor(crow,aa,w,size=(len(mt),D)),Om64)
                else:
                    Y=torch.zeros(len(mt),K,dtype=torch.float64,device=dev)
                    for s in range(0,len(nz),NNZ_CHUNK//4):
                        e=min(s+NNZ_CHUNK//4,len(nz));Y.index_add_(0,tc[s:e],w[s:e,None]*omega[g[s:e],aa[s:e]].double())
                key=g*D+aa;order=torch.argsort(key);key=key[order];t2=tc[order];w2=w[order]
                uk,inv,cnt=torch.unique_consecutive(key,return_inverse=True,return_counts=True)
                crow2=torch.cat([torch.zeros(1,dtype=torch.int64,device=dev),torch.cumsum(cnt,0)])
                Zc=torch.sparse.mm(torch.sparse_csr_tensor(crow2,t2,w2,size=(len(uk),len(mt))),Y);Sc=torch.bincount(inv,weights=w2,minlength=len(uk))
                Z.index_add_(0,uk.to(zdev),Zc.to(zdev));S.view(-1).index_add_(0,uk.to(zdev),Sc.to(zdev))
                n.index_add_(0,gidx[mt],torch.ones(len(mt),dtype=torch.float64,device=dev))
                if it==1:cov.index_add_(0,gidx[mt],covtok[mt])
                del Y,Zc,key,order,t2,w2,uk,inv,cnt,nz,t,aa,w,g,tc
            del TN,A,W,rows_t,h
        done.add(part['stem'])
        ck=400 if zdev.type=='cpu' else 50     # a 32 GB host accumulator is checkpointed less often
        if (j+1)%ck==0 or j==len(parts)-1:
            np.savez(OUT/f'pass{it}{suf}_partial.npz',Z=Z.cpu().numpy(),S=S.cpu().numpy(),n=n.cpu().numpy(),cov=cov.cpu().numpy());M.save(done_file,dict(parts=sorted(done)))
        if (j+1)%50==0 or j==len(parts)-1:print('pass',it,'parts',j+1,'/',len(parts),f'{time.time()-t0:.0f}s',flush=True)
    (OUT/f'pass{it}{suf}_partial.npz').unlink(missing_ok=True)   # the checkpoint (up to 32 GB) goes before the final file is written
    np.savez(OUT/f'pass{it}{suf}.npz',Z=Z.cpu().numpy(),S=S.cpu().numpy(),n=n.cpu().numpy(),cov=cov.cpu().numpy())
    M.save(OUT/f'pass{it}{suf}_complete.json',dict(complete=True,parts=len(parts),contexts=nctx,range=[a0,b0],seconds=time.time()-t0,script_sha256=M.sha(__file__)))
    print('pass',it,'complete',f'{time.time()-t0:.0f}s',flush=True)

# ----------------------------------------------------------------------------------------------- algebra
def residual_of(Z,S,n,Om,V):
    """P (C Omega) for one (context, half): C = Z/n - mu mu^T Omega... centered covariance applied to Omega."""
    mu=S/max(n,1);CO=Z/max(n,1)-np.outer(mu,mu@Om);return CO-V@(V.T@CO)

def algebra(it):
    cj=json.loads((OUT/'contexts'/'contexts.json').read_text());tot=sum(v['n_contexts'] for v in cj['families'].values());a0,b0,suf=ctx_range(tot)
    z=np.load(OUT/f'pass{it}{suf}.npz');Z=z['Z'];S=z['S'];n=z['n'];cov=z['cov'];tot2=len(n);V=np.load(G.OUT/'full_exact/rayleigh.npz')['atom_loadings'][:,:R_GLOBAL].astype(np.float64)
    Z=Z.reshape(tot2,D,K);del z;(OUT/f'pass{it}{suf}.npz').unlink(missing_ok=True)   # loaded into RAM; the 32 GB file is not needed on disk while the products are written
    if it in (1,2):
        # next Omega = orthonormal residual basis per (context, half)
        if it==1:Om_prev=np.load(OUT/'omega_pass1.npy').astype(np.float64)
        else:Om_all=np.load(OUT/f'omega_pass{it}{suf}.npy')
        nxt=np.zeros((tot2,D,K),np.float32)
        for g in range(tot2):
            if n[g]<1:continue
            Om=Om_prev if it==1 else Om_all[g].astype(np.float64)
            R=residual_of(Z[g],S[g],n[g],Om,V);Q,_=np.linalg.qr(R);nxt[g]=Q.astype(np.float32)
        np.save(OUT/f'omega_pass{it+1}{suf}.npy',nxt);print('omega for pass',it+1,suf,'written',flush=True)
    elif it==3:
        Om_all=np.load(OUT/f'omega_pass3{suf}.npy');W_all=np.zeros((tot2,D,K),np.float32);lam=np.full((tot2,K),np.nan)
        for g in range(tot2):
            if n[g]<1:continue
            Q=Om_all[g].astype(np.float64);R=residual_of(Z[g],S[g],n[g],Q,V);T=Q.T@R;T=(T+T.T)/2;w,U=np.linalg.eigh(T);o=np.argsort(-w)
            W_all[g]=(Q@U[:,o]).astype(np.float32);lam[g]=w[o]
        np.save(OUT/f'W_local{suf}.npy',W_all);np.save(OUT/f'lambda_local_insample{suf}.npy',lam)
        # pass 4 Omega: each half scored with the OTHER half's directions
        om4=np.zeros_like(W_all)
        for g in range(tot2):om4[g]=W_all[g^1]
        np.save(OUT/f'omega_pass4{suf}.npy',om4);print('local directions and pass-4 omega written',suf,flush=True)
    elif it==4:
        Om4=np.load(OUT/f'omega_pass4{suf}.npy');held=np.full((tot2,K),np.nan)
        for g in range(tot2):
            if n[g]<1:continue
            Wo=Om4[g].astype(np.float64);R=residual_of(Z[g],S[g],n[g],Wo,V);held[g]=np.einsum('ij,ij->j',Wo,R)   # w_j^T C_perp,h w_j with w from the other half
        np.save(OUT/f'held_out_captured{suf}.npy',held);print('held-out captured variance written',suf,flush=True)
    np.savez(OUT/f'pass{it}{suf}_stats.npz',S=S,n=n,cov=cov)                        # what report() needs (S, n, cov); Z is not kept
    if it>=2:(OUT/f'omega_pass{it}{suf}.npy').unlink(missing_ok=True)                  # consumed by this pass
    M.save(OUT/f'algebra{it}{suf}_complete.json',dict(complete=True,range=[a0,b0],script_sha256=M.sha(__file__)))

def report():
    import pandas as pd
    cj=json.loads((OUT/'contexts'/'contexts.json').read_text());fams=list(cj['families'])
    tot=sum(v['n_contexts'] for v in cj['families'].values());ranges=json.loads((OUT/'ranges.json').read_text())['ranges'] if (OUT/'ranges.json').exists() else [[0,tot]]
    def cat(name,key=None):
        parts=[]
        for a0,b0 in ranges:
            suf='' if (a0,b0)==(0,tot) and not (OUT/'ranges.json').exists() else f'_r{a0}_{b0}';f=OUT/f'{name}{suf}_stats.npz' if key else OUT/f'{name}{suf}.npy';parts.append(np.load(f)[key] if key else np.load(f))
        return np.concatenate(parts)
    n=cat('pass1','n');S=cat('pass1','S');cov=cat('pass1','cov');V=np.load(G.OUT/'full_exact/rayleigh.npz')['atom_loadings'][:,:CUTS[-1]].astype(np.float64)
    lam=cat('lambda_local_insample');held=cat('held_out_captured');rows=[];g=0
    for fam in fams:
        info=cj['families'][fam]
        for c in range(info['n_contexts']):
            rec=dict(family=fam,context=c,name=info['names'][c],images=info['images'][c])
            for h,hn in ((0,'A'),(1,'B')):
                i=g*2+h;nn=n[i];mu=S[i]/max(nn,1);trC=1-mu@mu;vm=V.T@mu
                rec[f'tokens_{hn}']=int(nn);rec[f'total_var_{hn}']=float(trC)
                for k_,R in enumerate(CUTS):rec[f'global_cov_R{R}_{hn}']=float((cov[i,k_]/max(nn,1)-vm[:R]@vm[:R])/max(trC,1e-12))
                res=trC-(cov[i,2]/max(nn,1)-vm[:256]@vm[:256]);rec[f'residual_var_{hn}']=float(res)
                for r in (1,2,4,8,16,32,64):
                    rec[f'local_insample_r{r}_{hn}']=float(np.nansum(lam[i,:r])/max(trC,1e-12));rec[f'local_heldout_r{r}_{hn}']=float(np.nansum(held[i,:r])/max(trC,1e-12))
            g+=1;rows.append(rec)
    df=pd.DataFrame(rows);df.to_parquet(OUT/'local_axes_accounting.parquet',index=False)
    M.save(OUT/'report_complete.json',dict(complete=True,contexts=len(df),script_sha256=M.sha(__file__)))
    print(df[['family','name','images','global_cov_R256_A','residual_var_A','local_heldout_r4_A','local_heldout_r16_A','local_heldout_r64_A']].round(3).to_string(index=False)[:6000],flush=True)

# ----------------------------------------------------------------------------------------------- battery
def battery():
    """Dense numpy reference on a tiny synthetic archive-like problem: the pass-1 accumulators and the
    residual/held-out algebra equal their dense counterparts."""
    rng=np.random.default_rng(0);Dd=64;Kk=8;n_tok=500;R=4
    X=np.abs(rng.normal(size=(n_tok,Dd)))*(rng.random((n_tok,Dd))<0.1);X=X/np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-12)
    ctx=rng.integers(0,3,n_tok);half=rng.integers(0,2,n_tok);V=np.linalg.qr(rng.normal(size=(Dd,R)))[0]
    Om=rng.normal(size=(Dd,Kk));Om=Om-V@(V.T@Om);Om=np.linalg.qr(Om)[0]
    # dense per (context, half)
    for c in range(3):
        for h in range(2):
            m=(ctx==c)&(half==h);Xs=X[m];n=m.sum();Z=Xs.T@(Xs@Om);S=Xs.sum(0)
            mu=S/n;C=Xs.T@Xs/n-np.outer(mu,mu);P=np.eye(Dd)-V@V.T;ref=P@C@Om
            got=residual_of(Z,S,n,Om,V);assert np.allclose(got,ref,atol=1e-10)
            covR=(np.linalg.norm(Xs@V,axis=1)**2).sum();trC=np.trace(C);assert abs((covR/n-(V.T@mu)@(V.T@mu))-np.trace(V.T@C@V))<1e-10 and abs(trC-(1-mu@mu))<1e-10
    # subspace iteration on P C P recovers the leading residual eigenvectors of the dense residual covariance
    m=(ctx==0)&(half==0);Xs=X[m];n=m.sum();S=Xs.sum(0);mu=S/n;C=Xs.T@Xs/n-np.outer(mu,mu);P=np.eye(Dd)-V@V.T;Cp=P@C@P
    Q=np.linalg.qr(residual_of(Xs.T@(Xs@Om),S,n,Om,V))[0]
    for _ in range(40):Q=np.linalg.qr(residual_of(Xs.T@(Xs@Q),S,n,Q,V))[0]   # the algebra converges to the dense residual spectrum; the release uses 3 iterations (approximate directions, exact held-out accounting)
    T=Q.T@residual_of(Xs.T@(Xs@Q),S,n,Q,V);T=(T+T.T)/2;w=np.sort(np.linalg.eigvalsh(T))[::-1];wd=np.sort(np.linalg.eigvalsh(Cp))[::-1]
    assert np.allclose(w[:3],wd[:3],rtol=1e-3),(w[:3],wd[:3])
    # keep_min / relabel
    lab,kept=keep_min(np.array([5,5,5,7,-1,9,9]),2);assert lab.tolist()==[0,0,0,-1,-1,1,1] and kept==[5,9]
    OUT.mkdir(parents=True,exist_ok=True);M.save(OUT/'battery.json',dict(complete=True,checks=5,script_sha256=M.sha(__file__)));print('local axes battery PASS 5',flush=True)

def check(parts_n=1):
    """Known-answer check on real data: the GPU pass over the first part(s) equals a CPU scipy recomputation."""
    from scipy import sparse
    run_pass(1,limit_parts=parts_n);cj=json.loads((OUT/'contexts'/'contexts.json').read_text())
    fams=list(cj['families']);offs={};tot=0
    for f in fams:offs[f]=tot;tot+=cj['families'][f]['n_contexts']
    a0,b0,suf=ctx_range(tot);nctx=b0-a0;z=np.load(OUT/f'pass1{suf}.npz')
    layout,ptr,ix,val,norms,bits,fold=G.open_archive();half=np.load(OUT/'contexts'/'half.npy');ctx={f:np.load(OUT/'contexts'/f'{f}.npy',mmap_mode='r') for f in fams}
    V=np.load(G.OUT/'full_exact/rayleigh.npz')['atom_loadings'][:,:CUTS[-1]].astype(np.float64);Om=np.load(OUT/'omega_pass1.npy').astype(np.float64)
    Zr=np.zeros((nctx*2,D,K));Sr=np.zeros((nctx*2,D));nr_=np.zeros(nctx*2);covr=np.zeros((nctx*2,len(CUTS)))
    for part in layout['parts'][:parts_n]:
        p,a,v,nr,b,f=G.read_part(part,ptr,ix,val,norms,bits,fold);T=len(nr);rows=part['row_start']+np.arange(T)//64;cells=np.arange(T)%64
        keep=((b[np.arange(T)//64]>>cells.astype(np.uint64))&np.uint64(1)).astype(bool)&(nr>0);tk=np.flatnonzero(keep)
        X=sparse.csr_matrix((v.astype(np.float64),a.astype(np.int64),p),shape=(T,D))[tk];X=sparse.diags(1/nr[tk])@X
        XV=X@V;cs=np.cumsum(XV**2,1);covtok=np.stack([cs[:,c-1] for c in CUTS],1);XO=X@Om
        for fam in fams:
            cid=np.asarray(ctx[fam][rows[tk]]);gid=offs[fam]+cid;m=(cid>=0)&(gid>=a0)&(gid<b0);gl=(gid-a0)*2+half[rows[tk]]
            for g in np.unique(gl[m]):
                sel=np.flatnonzero(m&(gl==g));Xs=X[sel]
                Zr[g]+=Xs.T@XO[sel];Sr[g]+=np.asarray(Xs.sum(0)).ravel();nr_[g]+=len(sel);covr[g]+=covtok[sel].sum(0)
    Zg=z['Z'].reshape(nctx*2,D,K)
    ok=dict(Z=float(np.abs(Zg-Zr).max()),S=float(np.abs(z['S']-Sr).max()),n=float(np.abs(z['n']-nr_).max()),cov=float(np.abs(z['cov']-covr).max()/max(covr.max(),1)))
    ok['S_rel']=float(ok['S']/max(np.abs(Sr).max(),1e-12));print('check max abs diff',ok,'tokens',int(nr_.sum()),flush=True);assert ok['Z']<1e-6 and ok['S_rel']<1e-8 and ok['n']==0 and ok['cov']<1e-5
    M.save(OUT/'check.json',dict(pass_=True,parts=parts_n,**ok))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['battery','prepare','pass','algebra','report','check']);ap.add_argument('--iter',type=int,default=1);ap.add_argument('--parts',type=int,default=None);a=ap.parse_args()
    if a.mode=='battery':battery()
    elif a.mode=='prepare':prepare()
    elif a.mode=='check':check(a.parts or 1)
    elif a.mode=='pass':run_pass(a.iter,a.parts)
    elif a.mode=='algebra':algebra(a.iter)
    else:report()
