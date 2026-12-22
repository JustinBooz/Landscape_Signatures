import numpy as np, pandas as pd, sys
REPO="/home/jubooz/landscape_signatures"; FIT="/media/jubooz/EXTERNAL_3/v2_native_seeds/fit"
tau = pd.read_parquet(f"{REPO}/graph_pipeline/outputs_v2_vitl/native_seeds/tau.parquet").set_index("atom").tau.to_numpy()
A=[];V=[];N=[]
for s in sys.argv[1:]:
    z=np.load(f"{FIT}/{s}.labels33.npz"); A.append(z["atom"].astype(np.int64)); V.append(z["val"].astype(np.float32)); N.append(z["norm"].astype(np.float32))
A=np.concatenate(A).ravel(); V=np.concatenate(V).ravel(); N=np.concatenate(N).ravel()
print("frames", len(A)//1089, "tokens", len(A))
print("tokens with no firing atom in home region:", float(np.mean(A<0)))
below = (A<0) | (V < tau[np.maximum(A,0)])
print("tokens whose top-1 contribution is below that atom's bar (approx. no meaningful atom):", round(float(below.mean()),4))
thr = np.quantile(N, 0.9); hi = N >= thr
print("top-decile-norm tokens (pooled over these frames): approx orphan share", round(float(below[hi].mean()),4), "; bottom 90%:", round(float(below[~hi].mean()),4))
