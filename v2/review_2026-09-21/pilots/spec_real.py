# Read-only: recompute the REAL-atom half of specificity_v2 chunkwise (low RAM), apply the reported pseudo bar 5.567,
# and cross-tab with the converged core / matryoshka shells / nuisance badge.
import numpy as np, pandas as pd, json, sys
RT="/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl/region_terms"
P=np.load(RT+"/atom_term_profile_channel_b.npy", mmap_mode="r")
n,T=P.shape; B=1024
s1=np.zeros(T); s2=np.zeros(T)
for b in range(0,n,B):
    X=np.asarray(P[b:b+B],dtype=np.float32); nr=np.linalg.norm(X,axis=1,keepdims=True); nr[nr==0]=1; R=X/nr
    s1+=R.sum(0,dtype=np.float64); s2+=(R.astype(np.float64)**2).sum(0)
mu=s1/n; sd=np.sqrt(np.maximum(s2/n-mu**2,0)); sd[sd==0]=1
mx=np.empty(n,np.float32); am=np.empty(n,np.int64)
for b in range(0,n,B):
    X=np.asarray(P[b:b+B],dtype=np.float32); nr=np.linalg.norm(X,axis=1,keepdims=True); nr[nr==0]=1
    Z=(X/nr-mu[None].astype(np.float32))/sd[None].astype(np.float32); mx[b:b+B]=Z.max(1); am[b:b+B]=Z.argmax(1)
bar=5.567; ok=mx>bar
a=pd.read_parquet("/media/jubooz/DISK_1/v2_region_sae_conv/lattice8_vitl_m32768_k64_s0_conv/atoms.parquet",columns=["atom","consensus_mutual_best","seed_stable","nuisance_suspect","dead","n_fire"]).set_index("atom").reindex(np.arange(n))
core=(a.consensus_mutual_best|a.seed_stable).fillna(False).to_numpy(bool)
nuis=a.nuisance_suspect.fillna(False).to_numpy(bool)
voc=pd.read_parquet(RT+"/vocabulary.parquet")
term=voc.term.to_numpy() if "term" in voc.columns else None
out={"n_pass":int(ok.sum()),"median_s":float(np.median(mx)),"p99_s":float(np.percentile(mx,99)),
 "core":int(core.sum()),"core_and_pass":int((core&ok).sum()),"pass_not_core":int((ok&~core).sum()),
 "core_pass_nonnuis":int((core&ok&~nuis).sum()),"core_nuis":int((core&nuis).sum())}
for lo,hi in [(0,4096),(4096,8192),(8192,16384),(16384,n)]:
    m=np.zeros(n,bool); m[lo:hi]=True
    out[f"shell_{lo}"]={"pass_rate":float(ok[m].mean()),"core":int(core[m].sum()),"core_pass":int((core&ok&m).sum()),"pass":int((ok&m).sum())}
print(json.dumps(out,indent=1))
if term is not None:
    idx=np.flatnonzero(core&ok&~nuis)[:25]
    print([(int(i),str(term[am[i]]),round(float(mx[i]),1)) for i in idx])
np.save("/tmp/claude-652631/-home-jubooz-landscape-signatures/d37f0411-181c-448e-af5c-41e4ba2a091e/scratchpad/spec_real_mx.npy",mx)
