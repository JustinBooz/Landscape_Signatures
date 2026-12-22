import numpy as np, pandas as pd, glob, os, sys, resource, time
FIT="/media/jubooz/EXTERNAL_3/v2_native_seeds/fit"
CFG="/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv"
atoms=pd.read_parquet(os.path.join(CFG,"atoms.parquet"))
print("atoms cols:", list(atoms.columns)[:60])
core=atoms.atom[atoms.consensus_mutual_best.fillna(False).astype(bool)|atoms.seed_stable.fillna(False).astype(bool)].to_numpy()
print("core atoms:", len(core))
coreset=np.zeros(32768,bool); coreset[core]=True
stems=["fov90__corrected-google-000001","fov90__corrected-mapillary_pano_ch-000050","fov_capped__corrected-apple-000020",
       "native__corrected-commonscore-000010","native__corrected-flickrcore-000030","native__corrected-mapillary_sequence-000040",
       "native_corrected__expansion-mapillary_expansion-000500","native_corrected__expansion-mapillary_expansion-001000"]
allp=sorted(glob.glob(os.path.join(FIT,"*.seeds.npz")))
names=[os.path.basename(p).split(".seeds")[0] for p in allp]
stems=[s if s in names else [n for n in names if n.startswith(s.rsplit('-',1)[0])][len([n for n in names if n.startswith(s.rsplit('-',1)[0])])//2] for s in stems]
rows=[]
for s in stems:
    z=np.load(os.path.join(FIT,s+".seeds.npz")); sd=z["seeds"]; fi=z["fit_idx"]
    df=pd.DataFrame(sd)
    per=df.groupby("fit_idx").size()
    df["core"]=coreset[df.atom.to_numpy()]
    percore=df[df.core].groupby("fit_idx").size().reindex(fi, fill_value=0)
    atoms_pf=df.groupby("fit_idx").atom.nunique()
    coreatoms_pf=df[df.core].groupby("fit_idx").atom.nunique().reindex(fi, fill_value=0)
    nt=df.n_tokens.to_numpy()
    rows.append(dict(stem=s, frames=len(fi), seeds=len(df), seeds_pf_med=per.median(), seeds_pf_mean=per.mean(), core_seeds_pf_med=percore.median(),
        core_share=df.core.mean(), distinct_atoms_pf_med=atoms_pf.median(), core_atoms_pf_med=coreatoms_pf.median(),
        ntok_med=np.median(nt), ntok_p90=np.quantile(nt,0.9), ntok_ge9=(nt>=9).mean(), ntok_2=(nt==2).mean(),
        big_gt_half=(nt>544).mean(), itemsize=sd.dtype.itemsize))
    print(rows[-1], flush=True)
R=pd.DataFrame(rows); pd.set_option("display.width",250); print(R.to_string())
print("maxrss MB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
