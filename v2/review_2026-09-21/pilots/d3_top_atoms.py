import os, sys, json, numpy as np, pandas as pd
FIT="/media/jubooz/EXTERNAL_3/v2_native_seeds/fit"; R="/home/jubooz/landscape_signatures/graph_pipeline"
atoms=pd.read_parquet(os.path.join(R,"outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv/atoms.parquet"))
tau=pd.read_parquet(os.path.join(R,"outputs_v2_vitl/native_seeds/tau.parquet")).set_index("atom")
cnt=np.zeros(32768,np.int64); frames_with=np.zeros(32768,np.int64); rowsum=np.zeros(33,np.float64); rowcnt={}
rows_by_atom=np.zeros((32768,33),np.int64)
n=0
for stem in sys.argv[1:]:
    A=np.load(os.path.join(FIT,f"{stem}.labels33.npz"))["atom"].astype(np.int64)
    n+=A.shape[0]
    for i in range(A.shape[0]):
        a=A[i]; c=np.bincount(a[a>=0],minlength=32768); cnt+=c; frames_with+=(c>0)
        r=np.arange(1089)//33
        np.add.at(rows_by_atom,(a,r),1)
tot=cnt.sum(); order=np.argsort(-cnt)
cum=np.cumsum(cnt[order])/tot
print("frames",n,"atoms ever top-1",int((cnt>0).sum()),"top10 share",round(cum[9],3),"top50",round(cum[49],3),"top100",round(cum[99],3),"top500",round(cum[499],3), "n for 50%",int(np.searchsorted(cum,0.5))+1, "n for 90%",int(np.searchsorted(cum,0.9))+1)
cols=["freq","n_fire","layout","position_r2","nuisance_suspect","seed_stable","consensus_mutual_best","top_source","top_source_share","frames_present_frac","mean_cells_when_present","cls_atom","top_axis"]
for a in order[:25]:
    rr=rows_by_atom[a]; mrow=(rr*np.arange(33)).sum()/max(rr.sum(),1)
    d=atoms.loc[a,cols].to_dict()
    print(int(a), f"tokshare={cnt[a]/tot:.4f} frames={frames_with[a]/n:.2f} meanrow={mrow:.1f} tau={tau.loc[a,'tau']:.4f} encdec={tau.loc[a,'enc_dec_cos']:.2f}", {k:(round(v,3) if isinstance(v,float) else v) for k,v in d.items()})
