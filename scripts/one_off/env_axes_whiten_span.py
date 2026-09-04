# Diagnostic (env-axes, 2026-09-03): containment of the s34 within-zone axes in each backbone's PCA span at ranks 128-2048 — is the s32 rank-512 whitening where the corpus-scale frame loses them? Run from graph_pipeline/.
import sys, os, time, numpy as np, pandas as pd
sys.path.insert(0,'.'); sys.path.insert(0,'interrogation')
import s38_environment_axes as S
d='outputs_v2_7b/env_axes/F3'; rows=np.load(f'{d}/rows_7b.npy')
part=S.partners(S.FRAMES['F3'])
sm=pd.read_parquet('outputs_v2_7b/local_axes/local_axes_summary.parquet'); sm=sm[sm.shipped]
out=[]
for v in S.FRAMES['F3']:
    t0=time.time(); X=S.load_view(v, part[v][rows]); mu=X.mean(0,dtype=np.float64)
    C=np.zeros((X.shape[1],X.shape[1]),np.float64)
    for s_ in range(0,len(X),100000):
        B=X[s_:s_+100000].astype(np.float64)-mu; C+=B.T@B
    del X; w,V=np.linalg.eigh(C/(len(rows)-1)); V=V[:,::-1]; w=w[::-1]
    print(v,'cov+eigh',f'{time.time()-t0:.0f}s','var share top512',round(float(w[:512].sum()/w.sum()),3),'top1024',round(float(w[:1024].sum()/w.sum()),3), flush=True)
    for r in sm.itertuples():
        Al=np.load(f'outputs_v2_7b/local_axes/zone_{int(r.zone):02d}/rung_{r.rung}/axes_{v}.npy')[:, :int(r.K)]
        for K in (128,256,512,1024, min(2048,V.shape[1])):
            c=np.linalg.norm(V[:,:K].T@Al,axis=0)/np.maximum(np.linalg.norm(Al,axis=0),1e-12)
            for k,ck in enumerate(c): out.append({'view':v,'zone':r.zone,'rung':r.rung,'k':k,'pca_rank':K,'cos':float(ck)})
    rng=np.random.default_rng(0); R=rng.standard_normal((V.shape[0],100)); R/=np.linalg.norm(R,axis=0)
    print(v,'random baseline', {K:round(float(np.median(np.linalg.norm(V[:,:K].T@R,axis=0))),3) for K in (128,256,512,1024)}, flush=True)
df=pd.DataFrame(out); df.to_parquet(f'{d}/s34_whitening_span_containment.parquet',index=False)
print(df.groupby(['view','pca_rank']).cos.median().unstack().round(3).to_string())
print('frac>=0.8', df.groupby(['view','pca_rank']).cos.apply(lambda c:(c>=0.8).mean()).unstack().round(3).to_string())
