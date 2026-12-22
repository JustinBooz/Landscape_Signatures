import numpy as np, pandas as pd, os, glob
GATHER="/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl/region_axes/gather"
frames=pd.read_parquet(os.path.join(GATHER,"frames.parquet"),columns=["stem","source"])
n=2000; rng=np.random.default_rng(20260917); pick=[]
for src,g in pd.Series(np.arange(len(frames))).groupby(frames.source.to_numpy()):
    pick+=list(rng.choice(g.to_numpy(), min(len(g), max(50,int(n*len(g)/len(frames)))), replace=False))
tot=len(pick); pick=sorted(pick)[:n]
st=frames.stem.to_numpy()[pick]; u=np.unique(st)
sizes={}
for r in ["/media/jubooz/EXTERNAL_4/v2_patch_vitl","/media/jubooz/DISK_1/v2_patch_vitl"]:
    for s in u:
        f=os.path.join(r,f"{s}.vitl.sample8x8_fp16.pt")
        if s not in sizes and os.path.exists(f): sizes[s]=os.path.getsize(f)
cs=sum(os.path.getsize(f"/media/jubooz/EXTERNAL_3/v2_native_seeds/fit/{s}.contrib.npy") for s in u)
print(f"frames {len(frames):,}; picked before truncation {tot}, after {len(pick)}; distinct shards {len(u)}; sidecar bytes {sum(sizes.values())/1e9:.1f} GB (found {len(sizes)}); contrib bytes for those shards {cs/1e9:.1f} GB")
print("source mix of pick:", pd.Series(frames.source.to_numpy()[pick]).value_counts().to_dict())
print("source mix of fit :", (frames.source.value_counts(normalize=True)*2000).round().astype(int).to_dict())
