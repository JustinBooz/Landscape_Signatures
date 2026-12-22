import numpy as np, pandas as pd, os, time, resource, sys
from scipy import ndimage
FIT="/media/jubooz/EXTERNAL_3/v2_native_seeds/fit"
CFG="/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv"
G=33; TOKEN_PX=16.0*518.0/528.0; TOK_R,TOK_C=np.divmod(np.arange(G*G),G)
atoms=pd.read_parquet(os.path.join(CFG,"atoms.parquet"),columns=["atom","consensus_mutual_best","seed_stable"])
core=np.zeros(32768,bool); core[atoms.atom[atoms.consensus_mutual_best.fillna(False).astype(bool)|atoms.seed_stable.fillna(False).astype(bool)].to_numpy()]=True
GROUP_J=0.5
def group_seeds(recs):   # verbatim logic of s40b_sam3_masks.group_seeds (lines 77-99)
    n=len(recs); parent=list(range(n)); sets=[set(r["tokens"].tolist()) for r in recs]
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]; i=parent[i]
        return i
    for i in range(n):
        for j in range(i+1,n):
            if recs[i]["atom"]==recs[j]["atom"]: continue
            inter=len(sets[i]&sets[j])
            if inter and inter/len(sets[i]|sets[j])>=GROUP_J:
                parent[find(i)]=find(j)
    groups={}
    for i in range(n): groups.setdefault(find(i),[]).append(i)
    out=[]
    for members in groups.values():
        toks=set().union(*(sets[i] for i in members)); rr,cc=TOK_R[list(toks)],TOK_C[list(toks)]
        box=[cc.min()*TOKEN_PX, rr.min()*TOKEN_PX,(cc.max()+1)*TOKEN_PX,(rr.max()+1)*TOKEN_PX]
        out.append({"n":len(members),"box":box,"ntok":len(toks)})
    return out
def nms_groups(recs):   # non-transitive alternative: greedy by mass, a seed joins the first kept seed with token-Jaccard>=0.5
    order=np.argsort([-r["mass"] for r in recs]); kept=[]; ks=[]
    for i in order:
        s=set(recs[i]["tokens"].tolist()); hit=False
        for t in ks:
            inter=len(s&t)
            if inter and inter/len(s|t)>=GROUP_J: hit=True; break
        if not hit: kept.append(i); ks.append(s)
    return kept
stems=sys.argv[1:]
res=[]
for stem in stems:
    t0=time.time(); C=np.load(os.path.join(FIT,stem+".contrib.npy"),allow_pickle=True); tl=time.time()-t0
    fi=np.array([int(c[0]) for c in C]); uf=np.unique(fi)
    lab=np.load(os.path.join(FIT,stem+".labels33.npz")); labatom=lab["atom"]; sd=np.load(os.path.join(FIT,stem+".seeds.npz"))
    fit_idx_rows=sd["fit_idx"]
    print(f"{stem}: {len(C):,} seeds, {len(uf)} frames, load {tl:.1f}s, maxrss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.0f} MB",flush=True)
    for f in uf[:: max(1,len(uf)//3)][:3]:
        idx=np.flatnonzero(fi==f)
        recs=[{"atom":int(C[i][1]),"tokens":np.asarray(C[i][2],np.int64),"mass":float(np.asarray(C[i][3],np.float32).sum())} for i in idx]
        cov=np.zeros(G*G,int)
        for r in recs: cov[r["tokens"]]+=1
        t0=time.time(); gr=group_seeds(recs); tg=time.time()-t0
        area=np.array([(g["box"][2]-g["box"][0])*(g["box"][3]-g["box"][1])/518.0**2 for g in gr]); sizes=np.array([g["n"] for g in gr])
        crecs=[r for r in recs if core[r["atom"]]]
        t0=time.time(); gc=group_seeds(crecs); tgc=time.time()-t0
        t0=time.time(); kn=nms_groups(recs); tn=time.time()-t0
        # label-map components (zero-GPU alternative): 8-connected components of the top-1 atom map, >=2 tokens
        row=int(np.flatnonzero(fit_idx_rows==f)[0]); L=labatom[row].reshape(G,G); ncomp=0; ncomp_core=0; ncomp_big=0
        for a in np.unique(L):
            if a<0: continue
            lb,n=ndimage.label(L==a,structure=np.ones((3,3),bool)); sz=np.bincount(lb.ravel())[1:]
            ncomp+=int((sz>=2).sum()); ncomp_core+=int(((sz>=2)&core[a]).sum()); ncomp_big+=int((sz>=9).sum())
        d=dict(stem=stem[-30:],fit_idx=int(f),seeds=len(recs),core_seeds=len(crecs),tok_cov_mean=cov.mean(),tok_cov_max=int(cov.max()),
               groups_all=len(gr),group_max=int(sizes.max()),boxes_gt50=int((area>0.5).sum()),boxes_gt75=int((area>0.75).sum()),
               groups_core=len(gc),nms_prompts=len(kn),label_comps=ncomp,label_comps_core=ncomp_core,label_comps_ge9=ncomp_big,
               distinct_label_atoms=int((np.unique(L)>=0).sum()),t_group_s=round(tg,2),t_group_core_s=round(tgc,2),t_nms_s=round(tn,2))
        print(d,flush=True); res.append(d)
    del C
R=pd.DataFrame(res); pd.set_option("display.width",300); print(R.to_string())
print(R.describe().T[["mean","50%","min","max"]].to_string())
print("maxrss MB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
