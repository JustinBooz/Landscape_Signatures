# Read-only. specificity_v2 with a MATCHED control: pseudo-atoms from the same 8x8 dino.txt-aligned region tokens
# (fit8_aligned.npy) that channel B's atom profiles use, same image centering (mu_img) and centered text vectors (Tc).
# Residual mismatch: unweighted means (real atoms use activation weights). Chunked; RSS target < 3 GB.
import numpy as np, pandas as pd, json, time
G="/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl"
RT=G+"/region_terms"; SP="/tmp/claude-652631/-home-jubooz-landscape-signatures/d37f0411-181c-448e-af5c-41e4ba2a091e/scratchpad"
ref=np.load(RT+"/channel_b_reference.npz"); mu_img=ref["mu_img"].astype(np.float32); mu_txt=ref["mu_txt"].astype(np.float32)
Tp=np.load(RT+"/text_patch_matrix.npy").astype(np.float32); Tp/=np.maximum(np.linalg.norm(Tp,axis=1,keepdims=True),1e-6)
Tc=Tp-mu_txt; Tc/=np.maximum(np.linalg.norm(Tc,axis=1,keepdims=True),1e-6); del Tp
v=pd.read_parquet(RT+"/atom_terms_channel_b_validation.parquet",columns=["atom","n_regions"]).sort_values("atom")
ks=np.clip(v.n_regions.to_numpy().astype(int),20,2000); n=len(ks)
print("k median",np.median(ks),flush=True)
rng=np.random.default_rng(0)
import os
FN=G+"/region_axes/gather/fit8_aligned.npy"; NROW=12800000; HDR=os.path.getsize(FN)-NROW*1024*2; fd=os.open(FN,os.O_RDONLY)
POOL=200000; idx=np.sort(rng.choice(NROW,POOL,replace=False))
t0=time.time(); pool=np.empty((POOL,1024),np.float16)
for b in range(0,POOL,20000):
    x=np.stack([np.frombuffer(os.pread(fd,2048,HDR+int(i)*2048),np.float16) for i in idx[b:b+20000]]).astype(np.float32)
    x/=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-6); x-=mu_img
    x/=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-6); pool[b:b+20000]=x.astype(np.float16)
print("pool",pool.shape,round(time.time()-t0),"s",flush=True)
pseudo=np.empty((n,Tc.shape[0]),np.float16); B=2048
for b0 in range(0,n,B):
    b1=min(b0+B,n); M=np.empty((b1-b0,1024),np.float32)
    for i in range(b0,b1): M[i-b0]=pool[rng.integers(0,POOL,size=ks[i])].astype(np.float32).mean(0)
    pseudo[b0:b1]=(M@Tc.T).astype(np.float16)
print("pseudo done",round(time.time()-t0),"s",flush=True)
del pool
def spec(P):
    n,T=P.shape; s1=np.zeros(T); s2=np.zeros(T)
    for b in range(0,n,1024):
        x=np.asarray(P[b:b+1024],dtype=np.float32); nr=np.linalg.norm(x,axis=1,keepdims=True); nr[nr==0]=1; r=x/nr
        s1+=r.sum(0,dtype=np.float64); s2+=(r.astype(np.float64)**2).sum(0)
    mu=s1/n; sd=np.sqrt(np.maximum(s2/n-mu**2,0)); sd[sd==0]=1; mx=np.empty(n,np.float32)
    for b in range(0,n,1024):
        x=np.asarray(P[b:b+1024],dtype=np.float32); nr=np.linalg.norm(x,axis=1,keepdims=True); nr[nr==0]=1
        mx[b:b+1024]=((x/nr-mu.astype(np.float32))/sd.astype(np.float32)).max(1)
    return mx
s_ps=spec(pseudo); bar=float(np.percentile(s_ps,95))
s_real=np.load(SP+"/spec_real_mx.npy"); ok=s_real>bar
a=pd.read_parquet("/media/jubooz/DISK_1/v2_region_sae_conv/lattice8_vitl_m32768_k64_s0_conv/atoms.parquet",columns=["atom","consensus_mutual_best","seed_stable","nuisance_suspect"]).set_index("atom").reindex(np.arange(n))
core=(a.consensus_mutual_best|a.seed_stable).fillna(False).to_numpy(bool)
res={"matched_bar_95":bar,"pseudo_median":float(np.median(s_ps)),"pseudo_p99":float(np.percentile(s_ps,99)),"n_pass":int(ok.sum()),
     "core_pass":int((core&ok).sum()),"shells":[float(ok[lo:hi].mean()) for lo,hi in [(0,4096),(4096,8192),(8192,16384),(16384,n)]],
     "bands":{f"{lo}-{hi}":[int(((ks>=lo)&(ks<hi)).sum()),float(ok[(ks>=lo)&(ks<hi)].mean())] for lo,hi in [(0,200),(200,400),(400,800),(800,2001)] if ((ks>=lo)&(ks<hi)).sum()}}
for q in (99,99.9): res[f"bar_{q}"]=float(np.percentile(s_ps,q)); res[f"n_pass_{q}"]=int((s_real>np.percentile(s_ps,q)).sum()); res[f"core_pass_{q}"]=int((core&(s_real>np.percentile(s_ps,q))).sum())
print(json.dumps(res,indent=1))
json.dump(res,open(SP+"/spec_matched.json","w"),indent=1)
