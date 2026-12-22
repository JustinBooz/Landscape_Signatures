import numpy as np, pandas as pd, os, resource
os.chdir("/home/jubooz/landscape_signatures/graph_pipeline")
atoms = pd.read_parquet("outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv/atoms.parquet").set_index("atom")
core = atoms.index[atoms.consensus_mutual_best.fillna(False).astype(bool) | atoms.seed_stable.fillna(False).astype(bool)].to_numpy()
print("core atoms", len(core))
fit="/media/jubooz/EXTERNAL_3/v2_native_seeds/fit"
allst=sorted(f[:-10] for f in os.listdir(fit) if f.endswith(".seeds.npz"))
rng=np.random.default_rng(0); pick=list(rng.choice(allst,6,replace=False))
coremask=np.zeros(32768,bool); coremask[core]=True
tot=0; totc=0; nfr=0; nb=0; ntok=0; nneg=0; ncore_lab=0
for s in pick:
    z=np.load(f"{fit}/{s}.seeds.npz"); sd=z["seeds"]
    if sd.dtype.names is None:
        print("seeds dtype", sd.dtype, sd.shape); a=sd[:,0]
    else:
        a=sd["atom"]
    tot+=len(a); totc+=int(coremask[a.astype(np.int64)].sum()); nfr+=len(z["fit_idx"]); nb+=os.path.getsize(f"{fit}/{s}.seeds.npz")
    L=np.load(f"{fit}/{s}.labels33.npz"); la=L["atom"].astype(np.int64)
    ntok+=la.size; nneg+=int((la<0).sum()); ncore_lab+=int(coremask[np.clip(la,0,None)][la>=0].sum())
print("seeds dtype", sd.dtype, "itemsize", sd.dtype.itemsize)
print("shards",pick)
print("seeds",tot,"core seeds",totc,"core share %.4f"%(totc/tot),"frames",nfr,"seeds/frame %.1f"%(tot/nfr),"bytes/frame %.0f"%(nb/nfr))
print("labels tokens",ntok,"share label<0 %.4f"%(nneg/ntok),"share core top1 %.4f"%(ncore_lab/ntok))
print("corpus projection all seeds GB %.0f; core-only seeds GB (est, proportional) %.0f"%(nb/nfr*16576564/1e9, nb/nfr*16576564/1e9*totc/tot))
print("maxrss MB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
