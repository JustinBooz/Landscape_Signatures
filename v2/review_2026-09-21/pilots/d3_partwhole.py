import os, sys, json, time, numpy as np, pandas as pd
from scipy import sparse
FIT="/media/jubooz/EXTERNAL_3/v2_native_seeds/fit"; R="/home/jubooz/landscape_signatures/graph_pipeline"; G=33
atoms=pd.read_parquet(os.path.join(R,"outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv/atoms.parquet"))
el=(atoms.consensus_mutual_best&~atoms.layout&~atoms.nuisance_suspect).to_numpy(bool)
# 8-neighbour dilation operator on the 33x33 grid
r,c=np.divmod(np.arange(G*G),G); rows=[];cols=[]
for dr in (-1,0,1):
    for dc in (-1,0,1):
        rr,cc=r+dr,c+dc; ok=(rr>=0)&(rr<G)&(cc>=0)&(cc<G); rows+=list(np.arange(G*G)[ok]); cols+=list((rr*G+cc)[ok])
DIL=sparse.csr_matrix((np.ones(len(rows),np.float32),(rows,cols)),shape=(G*G,G*G))
cont={}; adj={}; nfr=0; t_frame=[]; n_cont=[]; n_adj=[]; n_seeds=[]; frames_with_pair={}
for stem in sys.argv[1:]:
    C=np.load(os.path.join(FIT,f"{stem}.contrib.npy"),allow_pickle=True)
    at=C[:,1].astype(np.int64); C=C[el[at]]; fi=C[:,0].astype(np.int64)
    for f in np.unique(fi):
        t0=time.time(); sub=C[fi==f]; A=sub[:,1].astype(np.int64); n=len(sub)
        indptr=np.cumsum([0]+[len(x) for x in sub[:,2]]); idx=np.concatenate([x.astype(np.int64) for x in sub[:,2]])
        S=sparse.csr_matrix((np.ones(len(idx),np.float32),idx,indptr),shape=(n,G*G))
        size=np.asarray(S.sum(1)).ravel()
        O=(S@S.T).tocoo()                                   # token overlaps between seeds
        m=(O.row!=O.col)&(A[O.row]!=A[O.col])
        i,j,o=O.row[m],O.col[m],O.data[m]
        cm=(o>=0.9*size[i])&(size[j]>=2*size[i])            # seed i (part) inside seed j (whole)
        n_cont.append(int(cm.sum()))
        for a,b in set(zip(A[i[cm]].tolist(),A[j[cm]].tolist())):
            cont[(a,b)]=cont.get((a,b),0)+1
        Sd=(S@DIL)>0                                          # dilated footprints
        T=(Sd.astype(np.float32)@S.T).tocoo(); mm=(T.row<T.col)&(A[T.row]!=A[T.col])
        ov=set(zip(i.tolist(),j.tolist()))
        pairs=set((min(A[x],A[y]),max(A[x],A[y])) for x,y in zip(T.row[mm],T.col[mm]) if (x,y) not in ov and (y,x) not in ov)
        n_adj.append(len(pairs))
        for p in pairs: adj[p]=adj.get(p,0)+1
        n_seeds.append(n); nfr+=1; t_frame.append(time.time()-t0)
cv=np.array(list(cont.values())); av=np.array(list(adj.values()))
top=sorted(cont.items(),key=lambda kv:-kv[1])[:10]
print(json.dumps({"frames":nfr,"eligible_seeds_per_frame_median":float(np.median(n_seeds)),"sec_per_frame_median":float(np.median(t_frame)),
 "containment_events_per_frame_q50":float(np.median(n_cont)),"distinct_containment_atom_pairs":len(cont),
 "containment_pairs_seen_in_>=5_frames":int((cv>=5).sum()),"containment_pairs_seen_in_>=20_frames":int((cv>=20).sum()),
 "adjacent_distinct_atom_pairs_per_frame_q50":float(np.median(n_adj)),"distinct_adjacency_pairs":len(adj),
 "top_containment_pairs(part,whole,frames)":[(a,b,v) for (a,b),v in top]},indent=1))
