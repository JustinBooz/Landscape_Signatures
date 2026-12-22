import os, sys, json, numpy as np, pandas as pd
FIT="/media/jubooz/EXTERNAL_3/v2_native_seeds/fit"; R="/home/jubooz/landscape_signatures"; G=33; L=8
def aw(G,Lo):
    W=np.zeros((Lo,G))
    for i in range(Lo):
        for g in range(G):
            ov=min((i+1)/Lo,(g+1)/G)-max(i/Lo,g/G)
            if ov>0: W[i,g]=ov
    return W/W.sum(1,keepdims=True)
W1=aw(G,L); HOME=np.kron(W1,W1).argmax(0); HR,HC=np.divmod(HOME,L)
S=pd.read_parquet(os.path.join(R,"v2_data/caption_campaign/targeted/region_crops/sample.parquet"),columns=["crop_id","frame_row","cell","cell_r","cell_c","is_control","atoms","act_max"])
S=S[~S.is_control]
tau=pd.read_parquet(os.path.join(R,"graph_pipeline/outputs_v2_vitl/native_seeds/tau.parquet")).set_index("atom").tau.fillna(np.inf).to_numpy(np.float32)
rows=[]
for stem in sys.argv[1:]:
    fidx=np.load(os.path.join(FIT,f"{stem}.seeds.npz"))["fit_idx"]; fset=set(int(x) for x in fidx)
    sub=S[S.frame_row.isin(fset)]
    if sub.empty: continue
    C=np.load(os.path.join(FIT,f"{stem}.contrib.npy"),allow_pickle=True)
    keep=np.isin(C[:,0].astype(np.int64),sub.frame_row.unique())
    by={}
    best={}
    for fi,at,toks,vals in C[keep]:
        by.setdefault((int(fi),int(at)),[]).append(toks.astype(np.int64))
        b=best.setdefault(int(fi),(np.full(1089,-np.inf),np.full(1089,-1)))
        r=vals.astype(np.float32)/tau[at]; t=toks.astype(np.int64); m=r>b[0][t]; b[0][t[m]]=r[m]; b[1][t[m]]=at
    for _,c in sub.iterrows():
        win=(np.abs(HR-c.cell_r)<=1)&(np.abs(HC-c.cell_c)<=1); cen=HOME==c.cell
        for a in c.atoms:
            t=np.concatenate(by.get((int(c.frame_row),int(a)),[np.zeros(0,np.int64)]))
            m=np.zeros(1089,bool); m[t]=True
            top=best[int(c.frame_row)][1]
            rows.append({"atom":int(a),"win_cov":m[win].mean(),"cen_cov":m[cen].mean(),"frame_cov":m.mean(),"cen_top1":(top[cen]==a).mean(),"win_top1":(top[win]==a).mean()})
D=pd.DataFrame(rows)
q=lambda s: [round(float(x),3) for x in s.quantile([.1,.25,.5,.75,.9])]
per=D.groupby("atom").win_cov.agg(["count","std","min","max"])
print(json.dumps({"crop_atom_pairs":len(D),"atoms":int(D.atom.nunique()),
 "window_coverage_q10_25_50_75_90":q(D.win_cov),"centre_region_coverage_q":q(D.cen_cov),"frame_coverage_q":q(D.frame_cov),
 "centre_top1_share_q":q(D.cen_top1),"window_top1_share_q":q(D.win_top1),
 "share_crops_centre_cov_lt_0.25":float((D.cen_cov<0.25).mean()),"share_crops_window_cov_gt_0.9":float((D.win_cov>0.9).mean()),
 "share_crops_frame_cov_gt_0.5":float((D.frame_cov>0.5).mean())},indent=1))
