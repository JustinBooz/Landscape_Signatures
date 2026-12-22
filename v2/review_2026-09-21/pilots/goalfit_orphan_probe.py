"""Orphan-energy proxies on real frames: high-DINO-norm tokens (top decile per frame) that no meaningful component covers,
or whose top-1 atom is below its own bar."""
import os, sys, json
import numpy as np, pandas as pd
FIT = "/media/jubooz/EXTERNAL_3/v2_native_seeds/fit"; G = 33
tau = pd.read_parquet("/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl/native_seeds/tau.parquet").set_index("atom").tau.reindex(range(32768)).to_numpy(np.float32)
unc, below = [], []
for stem in sys.argv[1:]:
    lab = np.load(os.path.join(FIT, f"{stem}.labels33.npz")); fidx = np.load(os.path.join(FIT, f"{stem}.seeds.npz"))["fit_idx"]
    c = np.load(os.path.join(FIT, f"{stem}.contrib.npy"), allow_pickle=True); cov = {}
    for fi, at, toks, vals in c:
        m = cov.setdefault(int(fi), np.zeros(G * G, bool)); m[np.asarray(toks, np.int64)] = True
    del c
    for i, fi in enumerate(fidx):
        nrm = lab["norm"][i].astype(np.float32); hi = nrm >= np.quantile(nrm, 0.9)
        m = cov.get(int(fi), np.zeros(G * G, bool)); unc.append(float((~m[hi]).mean()))
        a = lab["atom"][i]; v = lab["val"][i].astype(np.float32); ok = a >= 0
        below.append(float((v[hi & ok] < tau[a[hi & ok]]).mean()))
q = lambda x: [round(float(np.quantile(x, p)), 4) for p in (0.5, 0.9, 0.99)]
print(json.dumps({"frames": len(unc), "high_norm_tokens_uncovered_by_any_seed(p50,p90,p99)": q(unc), "high_norm_tokens_top1_below_tau(p50,p90,p99)": q(below)}, indent=1))
