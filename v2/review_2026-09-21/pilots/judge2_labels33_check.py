# judge 2: read-only check of the D3 claim that stored labels33 top-1 map is scale-dominated (atom 3213 ~25.7% of tokens)
import os, glob, numpy as np, pandas as pd, resource
D = "/media/jubooz/EXTERNAL_3/v2_native_seeds/fit"
fs = sorted(glob.glob(os.path.join(D, "*.labels33.npz")))
print("n labels33 files", len(fs))
pick = [f for f in fs if "google-000147" in f or "flickrcore-000082" in f or "mapillary_pano_ch-000149" in f or "apple-000093" in f]
if len(pick) < 3:
    rng = np.random.default_rng(2); pick = list(rng.choice(fs, 4, replace=False))
z0 = np.load(pick[0]); print("keys", {k: (z0[k].shape, z0[k].dtype) for k in z0.files})
cnt = {}; tot = 0
for f in pick:
    z = np.load(f)
    k = [k for k in z.files if "atom" in k or "label" in k][0]
    a = z[k].ravel().astype(np.int64)
    a = a[a >= 0]
    u, c = np.unique(a, return_counts=True)
    for x, y in zip(u, c): cnt[int(x)] = cnt.get(int(x), 0) + int(y)
    tot += len(a)
s = pd.Series(cnt).sort_values(ascending=False) / tot
print("shards", [os.path.basename(p) for p in pick], "tokens", tot)
print("top10 share", s.head(10).round(4).to_dict())
cs = s.cumsum(); print("atoms to reach 50% of tokens:", int((cs < 0.5).sum()) + 1)
tau = pd.read_parquet("/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl/native_seeds/tau.parquet")
print(tau.columns.tolist()[:20])
tc = [c for c in tau.columns if c.startswith("tau")][0]
t = tau.set_index("atom")[tc] if "atom" in tau.columns else tau[tc]
print("tau col", tc, "median", float(t.median()), "tau[3213]", float(t.get(3213, np.nan)), "tau[1708]", float(t.get(1708, np.nan)))
print("maxrss MB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
