import numpy as np, pandas as pd, sys, os, time, torch
sys.path.insert(0, "graph_pipeline"); import s35_region_axes as S
G = "graph_pipeline/outputs_v2_vitl/region_axes/gather"
fr = pd.read_parquet(f"{G}/frames.parquet", columns=["block5km"]); blocks = np.repeat(fr.block5km.values, 16)
names = ["fit4_vitl"] + [f"fit4_{b}" for b in ("7b", "aim", "vjepa2")]
views = [np.load(f"{G}/{n}.centered.npy", mmap_mode="r") for n in names]
print("views", [v.shape for v in views], flush=True)
t0 = time.time(); axes, proj, lam, Zs = S.S32.mcca(views, 256, n_comp=8); print("mcca done", round(time.time()-t0), "s; Zs", [z.shape for z in Zs], [z.dtype for z in Zs], flush=True)
for Z in Zs: print("  finite", np.isfinite(Z).all(), "absmax", float(np.abs(Z).max()), flush=True)
Zd = S.S32.deflate_whiten(Zs, proj, 1); print("deflated", [z.shape for z in Zd], [bool(np.isfinite(z).all()) for z in Zd], flush=True)
f = S.nested_null_factory(16)
tops = f(Zd, blocks, 3, np.random.default_rng(0)); print("null ok", tops, flush=True)
